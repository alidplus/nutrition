"""Stage-1 jobs go through train_seg.train. Ultralytics resume is epoch-granular.

Pause sets `trainer.stop` at `on_train_epoch_end`, not mid-batch. Ultralytics continues a
resume at checkpoint_epoch + 1, so a mid-epoch stop would drop the rest of that epoch and
still repeat it. The queue therefore waits for the epoch boundary and says so.

Ultralytics `final_eval()` strips optimizer state from last.pt when training stops, including
a pause. The job copies a resumable last.pt to last.resume.pt on save and restores last.pt
after a pause so the next resume still has epoch and optimizer state.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..seg_checkpoint import (
    SegCheckpointError,
    assert_project_dataset,
    assert_resumable_checkpoint,
    completed_epochs,
    inspect_seg_checkpoint,
    load_seg_checkpoint,
    preferred_resume_checkpoint,
    remaining_epochs,
    restore_resume_checkpoint,
    snapshot_resume_checkpoint,
)
from ..train_seg import train
from .provenance import read_host_facts
from .runlog import RunLog
from .store import Store
from .volume_job import _finish, config_from_job

CONTINUE_FROM_WEIGHTS_NOTE = (
    "Continuation from weights only: the checkpoint has no optimizer state, so this is not "
    "an exact resume and is not identical to uninterrupted training."
)


def run_seg_job(store: Store, job: dict, run_dir: Path) -> str:
    spec = job["config"]
    if job["dataset_label"] == "synthetic":
        raise RuntimeError(
            "Stage-1 YOLO has no synthetic trainer. Submit job_type=simulated for the demo, "
            "or a manifest job with yolo_data pointing at a data.yaml."
        )
    if job["dataset_label"] == "manifest" and not spec.get("confirm_real"):
        raise RuntimeError("Refusing to train YOLO on a real dataset without confirm_real=true.")
    data_yaml = spec.get("yolo_data")
    if not data_yaml:
        raise RuntimeError("seg job needs config.yolo_data (path to data.yaml).")
    data_yaml = str(assert_project_dataset(data_yaml))
    cfg = config_from_job(job)
    log = RunLog(run_dir)
    facts = read_host_facts()
    facts.update({"model": "seg", "seed": job["seed"], "resume_granularity": "epoch", "simulated": False})
    log.write_json("provenance.json", facts)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(json.loads(json.dumps(cfg)), fh, sort_keys=False)
    store.add_event(job["id"], "resume_granularity",
                    "YOLO pause and crash recovery wait for an epoch boundary (Ultralytics last.pt).")

    continue_weights = bool(spec.get("continue_from_weights"))
    checkpoint = preferred_resume_checkpoint(job.get("last_checkpoint"))
    noted = {"pause": False}
    callbacks = _callbacks(store, job, run_dir, log, noted)
    overrides = {}
    if continue_weights:
        _run_continue_from_weights(store, job, cfg, data_yaml, checkpoint, callbacks, log)
    elif checkpoint is not None:
        if not Path(checkpoint).exists():
            raise SegCheckpointError(
                f"Checkpoint {job.get('last_checkpoint')} is missing. "
                "Refusing to start new Stage-1 training."
            )
        info = assert_resumable_checkpoint(checkpoint)
        store.add_event(
            job["id"], "resume",
            f"Resuming Stage-1 after epoch {info['epoch'] + 1} on {data_yaml} with optimizer state.",
            payload={"checkpoint": str(checkpoint), "data": data_yaml, "epoch": info["epoch"]},
        )
        train(cfg, data_yaml, name=job["id"], callbacks=callbacks, resume_from=str(checkpoint))
    else:
        if job["job_type"] == "finetune":
            overrides["model"] = job["init_checkpoint"]
            store.add_event(job["id"], "finetune_init", "Starting YOLO from the given weights, not Ultralytics resume.")
        train(cfg, data_yaml, name=job["id"], callbacks=callbacks, resume_from=None, **overrides)

    current = store.get(job["id"])
    if current and current["status"] == "paused":
        _keep_pause_checkpoint_resumable(store, job["id"], current.get("last_checkpoint"))
        current = store.get(job["id"])
    if current and current["status"] in ("paused", "cancelled", "failed"):
        return current["status"]
    _finish(store, job["id"], "completed")
    return "completed"


def queue_continue_from_weights(store: Store, job_id: str, *, confirm_real: bool) -> dict:
    """Requeue a Stage-1 job to train remaining epochs from saved weights. Does not train."""
    if not confirm_real:
        raise RuntimeError(
            "Refusing to continue Stage-1 from weights without confirm_real. "
            "This path trains; it is not a dry inspection."
        )
    job = store.get(job_id)
    if job is None:
        raise KeyError(job_id)
    if job["model"] != "seg":
        raise RuntimeError("continue-from-weights is only for Stage-1 segmentation jobs.")
    if job["status"] not in ("failed", "paused"):
        raise RuntimeError(f"cannot continue a {job['status']} job from weights")
    if job["dataset_label"] == "manifest" and not (job["config"].get("confirm_real") or confirm_real):
        raise RuntimeError("Refusing to train YOLO on a real dataset without confirm_real=true.")
    data_yaml = job["config"].get("yolo_data")
    assert_project_dataset(data_yaml)
    checkpoint = preferred_resume_checkpoint(job.get("last_checkpoint"))
    if checkpoint is None or not Path(checkpoint).exists():
        raise SegCheckpointError("No Stage-1 checkpoint is available to continue from weights.")
    info = inspect_seg_checkpoint(checkpoint)
    if info["resumable"]:
        raise SegCheckpointError(
            f"Checkpoint {checkpoint} is still resumable (epoch={info['epoch']}, optimizer present). "
            "Resume or retry that job instead of continuing from weights only."
        )
    if not info["has_model"]:
        raise SegCheckpointError(f"Checkpoint {checkpoint} has no model weights to continue from.")
    ckpt = load_seg_checkpoint(checkpoint)
    done = completed_epochs(ckpt, job_epoch=job.get("epoch"))
    planned = int(job.get("epochs_planned") or job["config"].get("epochs") or info.get("planned_epochs") or 0)
    if done is None:
        raise SegCheckpointError(
            f"Cannot tell how many epochs {checkpoint} already finished. "
            "Refusing to guess the remaining epoch count."
        )
    left = remaining_epochs(planned, done)
    spec = dict(job["config"])
    spec["continue_from_weights"] = True
    spec["continue_epochs"] = left
    spec["continue_completed_epochs"] = done
    spec["confirm_real"] = True
    store.requeue_continue_from_weights(job_id, spec, checkpoint=str(checkpoint), remaining=left, completed=done)
    store.add_event(
        job_id, "continue_from_weights",
        f"{CONTINUE_FROM_WEIGHTS_NOTE} Completed {done} of {planned} epochs; "
        f"will train {left} remaining epochs on {data_yaml} from {checkpoint}.",
        payload={"checkpoint": str(checkpoint), "completed_epochs": done, "remaining_epochs": left,
                 "planned_epochs": planned, "data": data_yaml, "exact_resume": False},
    )
    return store.get(job_id)


def retry_seg_checkpoint_or_raise(job: dict) -> None:
    """Retry must not start unrelated training from a stripped Stage-1 checkpoint."""
    if job.get("model") != "seg" or job.get("simulated"):
        return
    checkpoint = job.get("last_checkpoint")
    if not checkpoint:
        return
    path = preferred_resume_checkpoint(checkpoint)
    if path is None or not Path(path).exists():
        raise SegCheckpointError(
            f"Checkpoint {checkpoint} is missing. Retry will not start new Stage-1 training."
        )
    try:
        assert_resumable_checkpoint(path)
    except SegCheckpointError as exc:
        raise SegCheckpointError(
            f"{exc} Retry will not start new training on another dataset. "
            "Use continue-from-weights to train the remaining epochs from the saved weights."
        ) from exc


def _run_continue_from_weights(store: Store, job: dict, cfg, data_yaml: str, checkpoint,
                               callbacks: dict, log: RunLog) -> None:
    spec = job["config"]
    if checkpoint is None or not Path(checkpoint).exists():
        raise SegCheckpointError("continue-from-weights needs the saved Stage-1 checkpoint.")
    left = int(spec.get("continue_epochs") or 0)
    if left <= 0:
        raise SegCheckpointError("continue-from-weights needs a positive remaining epoch count.")
    store.add_event(
        job["id"], "continue_from_weights",
        f"{CONTINUE_FROM_WEIGHTS_NOTE} Training {left} remaining epochs on {data_yaml} from {checkpoint}.",
        payload={"checkpoint": str(checkpoint), "remaining_epochs": left, "data": data_yaml,
                 "exact_resume": False},
    )
    log.append_event({"kind": "continue_from_weights", "message": CONTINUE_FROM_WEIGHTS_NOTE})
    train(cfg, data_yaml, name=f"{job['id']}-from-weights", callbacks=callbacks,
          continue_from_weights=str(checkpoint), continue_epochs=left)


def _keep_pause_checkpoint_resumable(store: Store, job_id: str, last_checkpoint: str | None) -> None:
    last = _last_pt_path(last_checkpoint)
    if last is None:
        return
    restored = restore_resume_checkpoint(last)
    target = restored or last
    if target.is_file():
        store.set_checkpoint(job_id, str(target if target.name == "last.pt" else last))
        try:
            info = inspect_seg_checkpoint(target if Path(target).is_file() else last)
        except SegCheckpointError:
            info = None
        if info and not info["resumable"]:
            sidecar = restore_resume_checkpoint(last)
            if sidecar is None:
                raise SegCheckpointError(
                    f"Pause left {last} without epoch/optimizer state, so Ultralytics cannot resume it."
                )
            store.set_checkpoint(job_id, str(last))
        else:
            store.set_checkpoint(job_id, str(last if last.is_file() else target))
        store.add_event(job_id, "pause_checkpoint",
                        f"Pause kept a resumable Stage-1 checkpoint at {store.get(job_id)['last_checkpoint']}.")


def _last_pt_path(last_checkpoint: str | None) -> Path | None:
    if not last_checkpoint:
        return None
    path = Path(last_checkpoint)
    if path.name == "last.resume.pt":
        return path.with_name("last.pt")
    if path.name == "last.pt":
        return path
    candidate = path.parent / "last.pt"
    return candidate if candidate.exists() or path.exists() else path


def _callbacks(store: Store, job: dict, run_dir: Path, log: RunLog, noted: dict) -> dict:
    job_id = job["id"]
    # Ultralytics 8.4 keeps the batch index as a loop variable, not on the trainer.
    state = {"in_epoch": 0}

    def on_train_epoch_start(_trainer) -> None:
        state["in_epoch"] = 0

    def on_train_batch_end(trainer) -> None:
        state["in_epoch"] += 1
        epoch = int(getattr(trainer, "epoch", 0)) + 1
        epochs = int(getattr(trainer, "epochs", 1)) or 1
        per = _loader_len(trainer) or 1
        step_in_epoch = state["in_epoch"]
        global_step = (epoch - 1) * per + step_in_epoch
        loss = _loss(trainer)
        progress = {
            "epoch": epoch,
            "epochs_planned": epochs,
            "global_step": global_step,
            "steps_planned": epochs * per,
            "samples_seen": global_step * int(getattr(trainer, "batch_size", None) or job["config"].get("batch_size") or 1),
            "samples_planned": epochs * per * int(job["config"].get("batch_size") or 1),
            "unique_dishes_seen": min(step_in_epoch, per),
            "unique_dishes_total": per,
            "dataset_coverage_ratio": min(1.0, step_in_epoch / per),
            "pct_complete": global_step / (epochs * per),
            "eta_sec": None,
            "loss": loss,
        }
        store.update_progress(job_id, progress)
        store.add_metric(job_id, epoch=epoch, step=global_step, split="train", name="loss",
                         value=loss, unit="1", simulated=False)
        log.append_metric({"ts": "", "epoch": epoch, "step": global_step, "split": "train",
                           "name": "loss", "value": loss, "unit": "1", "simulated": 0})
        store.set_finals(job_id, loss=loss, mae_ml=None)
        if store.wants_pause(job_id) and not noted["pause"]:
            store.add_event(job_id, "pause_deferred",
                            "YOLO will pause at the end of this epoch. Mid-epoch resume is not available.")
            noted["pause"] = True

    def on_train_epoch_end(trainer) -> None:
        epoch = int(getattr(trainer, "epoch", 0)) + 1
        metrics = getattr(trainer, "metrics", None) or {}
        for key, value in metrics.items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            store.add_metric(job_id, epoch=epoch, step=int(store.get(job_id)["step"] or epoch),
                             split="val", name=_safe_name(key), value=number, unit="1", simulated=False)
        epochs = int(getattr(trainer, "epochs", 1)) or 1
        finished_plan = epoch >= epochs
        if store.wants_cancel(job_id):
            trainer.stop = True
            store.mark_cancelled(job_id)
        elif store.wants_pause(job_id) and not finished_plan:
            # on_train_epoch_end runs before save_model. Ultralytics then writes last.pt with this epoch
            # and resume continues at epoch + 1. Setting stop here does not drop a partial epoch.
            # final_eval() still runs after the loop and strips last.pt; on_model_save snapshots first.
            trainer.stop = True
            store.mark_paused(job_id)
        elif store.wants_pause(job_id) and finished_plan:
            trainer.stop = True
            store.mark_completed(job_id)

    def on_model_save(trainer) -> None:
        save_dir = getattr(trainer, "save_dir", None)
        if not save_dir:
            return
        last = Path(save_dir) / "weights" / "last.pt"
        if last.exists():
            snapshot_resume_checkpoint(last)
            store.set_checkpoint(job_id, str(last))
            log.append_event({"kind": "checkpoint", "message": str(last)})

    return {
        "on_train_epoch_start": on_train_epoch_start,
        "on_train_batch_end": on_train_batch_end,
        "on_train_epoch_end": on_train_epoch_end,
        "on_model_save": on_model_save,
    }


def _loader_len(trainer) -> int:
    loader = getattr(trainer, "train_loader", None)
    try:
        return int(len(loader)) if loader is not None else 0
    except TypeError:
        return 0


def _loss(trainer) -> float:
    loss = getattr(trainer, "loss", None)
    if loss is not None and hasattr(loss, "item"):
        try:
            return float(loss.item())
        except Exception:
            pass
    items = getattr(trainer, "loss_items", None)
    if items is not None:
        try:
            return float(sum(float(x) for x in items))
        except TypeError:
            try:
                return float(items)
            except (TypeError, ValueError):
                return 0.0
    tloss = getattr(trainer, "tloss", None)
    if tloss is not None:
        try:
            return float(tloss.mean().item()) if hasattr(tloss, "mean") else float(tloss)
        except Exception:
            return 0.0
    return 0.0


def _safe_name(key: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._" else "_" for ch in str(key))[:80]
