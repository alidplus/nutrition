"""Inspect and preserve Ultralytics Stage-1 checkpoints.

Ultralytics 8.4.225 resumes only when ``epoch >= 0`` and ``optimizer`` is present.
``trainer.final_eval()`` calls ``strip_optimizer``, which sets ``epoch = -1`` and
``optimizer = None``. A pause that lets that run leaves a file YOLO will not resume.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

RESUME_SIDECAR_NAME = "last.resume.pt"
FORBIDDEN_DATASETS = ("coco8-seg.yaml", "coco8.yaml", "coco8-seg", "coco8")


class SegCheckpointError(RuntimeError):
    """A Stage-1 checkpoint cannot be used the way the caller asked."""


def sidecar_path(checkpoint: str | Path) -> Path:
    path = Path(checkpoint)
    return path.with_name(RESUME_SIDECAR_NAME)


def load_seg_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load an Ultralytics ``.pt`` dict on CPU. Does not train."""
    import torch

    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise SegCheckpointError(f"Stage-1 checkpoint not found: {ckpt_path}")
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    except Exception as exc:
        raise SegCheckpointError(f"Could not read Stage-1 checkpoint {ckpt_path}: {exc}") from exc
    if not isinstance(ckpt, dict):
        raise SegCheckpointError(f"Stage-1 checkpoint {ckpt_path} is not a dict")
    return ckpt


def checkpoint_epoch(ckpt: dict[str, Any]) -> int:
    try:
        return int(ckpt.get("epoch", -1))
    except (TypeError, ValueError):
        return -1


def checkpoint_is_resumable(ckpt: dict[str, Any]) -> bool:
    """True when Ultralytics 8.4.225 will honour ``resume=True``."""
    return checkpoint_epoch(ckpt) >= 0 and ckpt.get("optimizer") is not None


def inspect_seg_checkpoint(path: str | Path) -> dict[str, Any]:
    ckpt = load_seg_checkpoint(path)
    train_args = ckpt.get("train_args") or {}
    if not isinstance(train_args, dict):
        train_args = {}
    return {
        "path": str(Path(path)),
        "epoch": checkpoint_epoch(ckpt),
        "optimizer_present": ckpt.get("optimizer") is not None,
        "ema_present": ckpt.get("ema") is not None,
        "scaler_present": ckpt.get("scaler") is not None,
        "resumable": checkpoint_is_resumable(ckpt),
        "completed_epochs": completed_epochs(ckpt),
        "planned_epochs": _planned_epochs(ckpt, train_args),
        "data": train_args.get("data"),
        "has_model": ckpt.get("model") is not None or ckpt.get("ema") is not None,
    }


def completed_epochs(ckpt: dict[str, Any], job_epoch: int | None = None) -> int | None:
    """1-based count of finished epochs, or None if unknown."""
    results = ckpt.get("train_results")
    last = _last_results_epoch(results)
    if last is not None:
        return last
    epoch = checkpoint_epoch(ckpt)
    if epoch >= 0:
        return epoch + 1
    if job_epoch:
        return int(job_epoch)
    return None


def remaining_epochs(planned: int, completed: int) -> int:
    left = int(planned) - int(completed)
    if left <= 0:
        raise SegCheckpointError(
            f"No remaining epochs: planned {planned}, completed {completed}."
        )
    return left


def assert_project_dataset(data_yaml: str | Path) -> Path:
    """Require a real project data.yaml. Never accept Ultralytics coco8 defaults."""
    if data_yaml is None or str(data_yaml).strip() == "":
        raise SegCheckpointError(
            "Stage-1 training needs the project dataset YAML "
            "(cache/yolo_seg_v1_640/data.yaml). Refusing to fall back to coco8-seg.yaml."
        )
    path = Path(data_yaml)
    name = path.name.lower()
    lowered = str(path).replace("\\", "/").lower()
    if name in FORBIDDEN_DATASETS or any(token in lowered for token in ("coco8-seg", "/coco8.")):
        raise SegCheckpointError(
            f"Refusing dataset {path}: Stage-1 must use the project YOLO dataset, not coco8-seg.yaml."
        )
    if not path.is_file():
        raise SegCheckpointError(
            f"Project dataset YAML not found: {path}. "
            "Resume and continuation need cache/yolo_seg_v1_640/data.yaml."
        )
    return path


def assert_resumable_checkpoint(path: str | Path) -> dict[str, Any]:
    info = inspect_seg_checkpoint(path)
    if info["resumable"]:
        return info
    raise SegCheckpointError(
        f"Checkpoint {path} is not resumable by Ultralytics "
        f"(epoch={info['epoch']}, optimizer={'present' if info['optimizer_present'] else 'missing'}). "
        "Refusing to start new training. "
        "If this file still has the learned weights, continue from those weights for the remaining epochs; "
        "that is not an exact resume."
    )


def snapshot_resume_checkpoint(last_pt: str | Path) -> Path | None:
    """Copy a still-resumable last.pt beside itself before final_eval can strip it."""
    last = Path(last_pt)
    if not last.is_file():
        return None
    try:
        ckpt = load_seg_checkpoint(last)
    except SegCheckpointError:
        return None
    if not checkpoint_is_resumable(ckpt):
        return None
    dest = sidecar_path(last)
    shutil.copy2(last, dest)
    return dest


def restore_resume_checkpoint(last_pt: str | Path) -> Path | None:
    """Put the unstripped sidecar back over last.pt after a pause."""
    last = Path(last_pt)
    sidecar = sidecar_path(last)
    if sidecar.is_file():
        try:
            if checkpoint_is_resumable(load_seg_checkpoint(sidecar)):
                last.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sidecar, last)
                return last
        except SegCheckpointError:
            pass
    if last.is_file():
        try:
            if checkpoint_is_resumable(load_seg_checkpoint(last)):
                return last
        except SegCheckpointError:
            return None
    return None


def preferred_resume_checkpoint(last_checkpoint: str | Path | None) -> Path | None:
    """Pick a resumable file: last.pt, or the sidecar saved before strip_optimizer."""
    if not last_checkpoint:
        return None
    path = Path(last_checkpoint)
    candidates = [path]
    if path.name != RESUME_SIDECAR_NAME:
        candidates.append(sidecar_path(path) if path.suffix == ".pt" else path.parent / "weights" / RESUME_SIDECAR_NAME)
        if path.name == "last.pt":
            candidates.append(sidecar_path(path))
        weights = path.parent if path.name.endswith(".pt") else path
        candidates.append(weights / "last.pt")
        candidates.append(weights / RESUME_SIDECAR_NAME)
    seen: set[Path] = set()
    resumable: list[Path] = []
    existing: list[Path] = []
    for candidate in candidates:
        resolved = candidate if candidate.is_absolute() else candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_file():
            continue
        existing.append(resolved)
        try:
            if checkpoint_is_resumable(load_seg_checkpoint(resolved)):
                resumable.append(resolved)
        except SegCheckpointError:
            continue
    if resumable:
        return resumable[0]
    return existing[0] if existing else path


def _planned_epochs(ckpt: dict[str, Any], train_args: dict[str, Any]) -> int | None:
    for source in (train_args, ckpt):
        value = source.get("epochs") if isinstance(source, dict) else None
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def _last_results_epoch(results: Any) -> int | None:
    if results is None:
        return None
    epochs = None
    if isinstance(results, dict):
        epochs = results.get("epoch")
    elif isinstance(results, list) and results and isinstance(results[0], dict):
        try:
            return int(results[-1].get("epoch"))
        except (TypeError, ValueError, AttributeError):
            return len(results)
    if epochs is None:
        return None
    try:
        if hasattr(epochs, "__len__") and not isinstance(epochs, (str, bytes)):
            if len(epochs) == 0:
                return None
            return int(epochs[-1])
        return int(epochs)
    except (TypeError, ValueError, IndexError):
        return None
