"""Stage-1 jobs go through train_seg.train. Ultralytics resume is epoch-granular.

Pause sets `trainer.stop` at `on_train_epoch_end`, not mid-batch. Ultralytics continues a
resume at checkpoint_epoch + 1, so a mid-epoch stop would drop the rest of that epoch and
still repeat it. The queue therefore waits for the epoch boundary and says so.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..train_seg import train
from .provenance import read_host_facts
from .runlog import RunLog
from .store import Store
from .volume_job import _finish, config_from_job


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
    cfg = config_from_job(job)
    log = RunLog(run_dir)
    facts = read_host_facts()
    facts.update({"model": "seg", "seed": job["seed"], "resume_granularity": "epoch", "simulated": False})
    log.write_json("provenance.json", facts)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(json.loads(json.dumps(cfg)), fh, sort_keys=False)
    store.add_event(job["id"], "resume_granularity",
                    "YOLO pause and crash recovery wait for an epoch boundary (Ultralytics last.pt).")

    resume_from = job["last_checkpoint"] if job["last_checkpoint"] and Path(job["last_checkpoint"]).exists() else None
    overrides = {}
    if job["job_type"] == "finetune" and not resume_from:
        overrides["model"] = job["init_checkpoint"]
        store.add_event(job["id"], "finetune_init", "Starting YOLO from the given weights, not Ultralytics resume.")
    noted = {"pause": False}
    callbacks = _callbacks(store, job, run_dir, log, noted)
    train(cfg, data_yaml, name=job["id"], callbacks=callbacks, resume_from=resume_from, **overrides)
    current = store.get(job["id"])
    if current and current["status"] in ("paused", "cancelled", "failed"):
        return current["status"]
    _finish(store, job["id"], "completed")
    return "completed"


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
