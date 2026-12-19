"""Enqueue GTX 1050 baseline Stage-1 / Stage-2 jobs. Never starts training by itself."""
from __future__ import annotations

from pathlib import Path

from ..config import PROJECT_ROOT, class_space, load_config, resolve_path
from ..data.v1_manifest import DEFAULT_CACHE_DIR, DEFAULT_MANIFEST_DIR, V1_CONTAINERS, is_v1_source
from .store import Store

SEG_CONFIG = PROJECT_ROOT / "configs" / "baseline_seg_v1.yaml"
VOLUME_CONFIG = PROJECT_ROOT / "configs" / "baseline_volume_v1.yaml"


class BaselineError(ValueError):
    """Invalid enqueue-baseline request."""


def _require_confirm(confirm_real: bool) -> None:
    if not confirm_real:
        raise BaselineError(
            "Refusing to enqueue a real baseline job without --confirm-real. "
            "This guard is the same one used by manifest jobs in the queue."
        )


def plan_baseline_jobs(
    *,
    confirm_real: bool,
    sanity_check: bool = False,
    stages: str = "both",
    volume_target: str = "vol1_visual_ml",
    manifest: str | Path | None = None,
    cache_dir: str | Path | None = None,
    yolo_dir: str | Path | None = None,
    seed: int = 42,
) -> list[dict]:
    """Validate inputs and return the job specs that would be submitted. Does not train."""
    _require_confirm(confirm_real)
    if stages not in {"seg", "volume", "both"}:
        raise BaselineError("stages must be seg, volume or both")
    if volume_target not in {"vol1_visual_ml", "vol3_real_ml"}:
        raise BaselineError("volume_target must be vol1_visual_ml or vol3_real_ml")

    manifest_dir = resolve_path(manifest) if manifest else DEFAULT_MANIFEST_DIR
    cache = resolve_path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    yolo = resolve_path(yolo_dir) if yolo_dir else (PROJECT_ROOT / "cache" / "yolo_seg_v1_640")
    if not is_v1_source(manifest_dir):
        raise BaselineError(f"v1 manifest not found at {manifest_dir}")

    jobs = []
    if stages in {"seg", "both"}:
        cfg = load_config(SEG_CONFIG)
        classes = class_space(cfg)
        missing = [p for p in V1_CONTAINERS if p not in classes.plates]
        if missing:
            raise BaselineError(f"baseline_seg_v1.yaml is missing containers {missing}")
        if cfg.seg.amp not in (False, "false"):
            raise BaselineError("baseline seg config must keep amp: false on the GTX 1050")
        epochs = 1 if sanity_check else int(cfg.seg.epochs)
        jobs.append({
            "name": "baseline-seg-v1-sanity" if sanity_check else "baseline-seg-v1",
            "model": "seg",
            "job_type": "from_scratch",
            "dataset_label": "manifest",
            "seed": int(seed),
            "config": {
                "config_path": str(SEG_CONFIG),
                "epochs": epochs,
                "batch_size": int(cfg.seg.batch),
                "yolo_data": str(yolo / "data.yaml"),
                "manifest": str(manifest_dir),
                "confirm_real": True,
                "overrides": {
                    "paths.cache_dir": str(cache),
                    "paths.yolo_dir": str(yolo),
                    "seg.amp": "false",
                    "train.amp": "false",
                },
            },
        })
    if stages in {"volume", "both"}:
        cfg = load_config(VOLUME_CONFIG)
        classes = class_space(cfg)
        missing = [p for p in V1_CONTAINERS if p not in classes.plates]
        if missing:
            raise BaselineError(f"baseline_volume_v1.yaml is missing containers {missing}")
        if cfg.train.amp not in (False, "false"):
            raise BaselineError("baseline volume config must keep amp: false on the GTX 1050")
        epochs = 1 if sanity_check else int(cfg.train.epochs)
        jobs.append({
            "name": "baseline-volume-v1-sanity" if sanity_check else "baseline-volume-v1",
            "model": "volume",
            "job_type": "from_scratch",
            "dataset_label": "manifest",
            "seed": int(seed),
            "config": {
                "config_path": str(VOLUME_CONFIG),
                "epochs": epochs,
                "batch_size": int(cfg.train.batch_size),
                "lr": float(cfg.train.lr),
                "manifest": str(manifest_dir),
                "volume_target": volume_target,
                "confirm_real": True,
                "overrides": {
                    "paths.cache_dir": str(cache),
                    "volume.target": volume_target,
                    "train.amp": "false",
                },
            },
        })
    return jobs


def enqueue_baseline(store: Store, **kwargs) -> list[str]:
    jobs = plan_baseline_jobs(**kwargs)
    ids = []
    for spec in jobs:
        ids.append(store.submit(
            name=spec["name"], model=spec["model"], job_type=spec["job_type"], seed=spec["seed"],
            dataset_label=spec["dataset_label"], config=spec["config"], split_label="v1-fixed",
        ))
    return ids
