"""Run a volume job by calling train_volume.fit. Does not reimplement the model."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from ..config import load_config
from ..train_volume import FitHooks, fit, load_resume, prepare_run, seed_everything
from .provenance import read_host_facts
from .runlog import RunLog
from .store import Store
from .synthetic import SyntheticDishDataset, TinyVolumeNet, tensor_preview

FOODS = ("polo", "ghormeh", "gheymeh", "estamboli")


def config_from_job(job: dict):
    spec = job["config"]
    overrides = [f"seed={int(job['seed'])}"]
    if spec.get("epochs") is not None:
        overrides.append(f"train.epochs={int(spec['epochs'])}")
    if spec.get("batch_size") is not None:
        overrides.append(f"train.batch_size={int(spec['batch_size'])}")
    if spec.get("lr") is not None:
        overrides.append(f"train.lr={spec['lr']}")
    for key, value in (spec.get("overrides") or {}).items():
        overrides.append(f"{key}={value}")
    if job["dataset_label"] == "synthetic" and not any(item.startswith("train.num_workers=") for item in overrides):
        overrides.append("train.num_workers=0")
    return load_config(spec.get("config_path"), overrides)


def run_volume_job(store: Store, job: dict, run_dir: Path) -> str:
    spec = job["config"]
    if job["dataset_label"] == "manifest" and not spec.get("confirm_real"):
        raise RuntimeError(
            "Refusing to train on a real manifest without confirm_real=true. "
            "Use a simulated job for the demo, or synthetic for a real loop on dummy tensors."
        )
    cfg = config_from_job(job)
    log = RunLog(run_dir)
    facts = read_host_facts()
    facts.update({"seed": job["seed"], "job_type": job["job_type"], "dataset_label": job["dataset_label"],
                  "device": str(cfg.train.device), "amp": cfg.train.amp, "simulated": False})
    log.write_json("provenance.json", facts)
    log.write_json("job.json", {"id": job["id"], "config": spec, "seed": job["seed"]})
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(json.loads(json.dumps(cfg)), fh, sort_keys=False)
    store.add_event(job["id"], "provenance",
                    f"governor={facts['cpu_governor']} device={cfg.train.device} amp={cfg.train.amp}",
                    payload=facts)

    resume_from = job["last_checkpoint"]
    synthetic = job["dataset_label"] == "synthetic"
    if synthetic:
        syn = spec.get("synthetic") or {}
        img = int(syn.get("img_size") or 16)
        n = int(syn.get("n_dishes") or 8)
        if resume_from is None:
            seed_everything(int(cfg.seed))
        model = TinyVolumeNet(img_size=img)
        dataset = SyntheticDishDataset(n, img_size=img, seed=int(cfg.seed),
                                       consume_rng=bool(syn.get("consume_rng")))
        device = _device(cfg)
        amp = False
        classes = None
        val_suite = None
    else:
        ctx = prepare_run(cfg, spec.get("manifest"), run_dir, no_pretrained=not bool(cfg.volume.get("pretrained", True)))
        model, dataset = ctx["model"], ctx["train_ds"]
        device, amp, classes, val_suite = ctx["device"], ctx["amp"], ctx["classes"], ctx["val_suite"]

    if job["job_type"] == "finetune" and not resume_from:
        weights = load_resume(job["init_checkpoint"])
        model.load_state_dict(weights["model"])
        store.add_event(job["id"], "finetune_init",
                        "Loaded model weights only. Optimizer, schedule and sampler start new. This is not a resume.")

    if int(cfg.train.get("num_workers") or 0) > 0:
        store.add_event(job["id"], "resume_granularity",
                        "num_workers>0: optimizer state and batch cursor resume; augmentation RNG inside workers does not.")

    state = {"step": int(job["step"] or 0)}
    pause_at = spec.get("debug_pause_after_steps")

    def on_step(progress: dict) -> None:
        state["step"] = int(progress["global_step"])
        progress = dict(progress)
        progress["progress_note"] = job["progress_note"]
        store.update_progress(job["id"], progress)
        for name, unit in (("loss", "1"), ("loss_volume", "1"), ("loss_cls", "1"), ("lr", "1")):
            store.add_metric(job["id"], epoch=progress["epoch"], step=progress["global_step"], split="train",
                             name=name, value=float(progress[name]), unit=unit, simulated=False)
            log.append_metric({"ts": "", "epoch": progress["epoch"], "step": progress["global_step"],
                               "split": "train", "name": name, "value": progress[name], "unit": unit, "simulated": 0})
        store.set_finals(job["id"], loss=float(progress["loss"]), mae_ml=None)

    def on_epoch(rec: dict) -> None:
        val = rec.get("val") or {}
        for split, block in val.items():
            if not block:
                continue
            store.add_metric(job["id"], epoch=rec["epoch"], step=rec.get("global_step") or state["step"],
                             split=split, name="mae_ml", value=float(block["mae_ml"]), unit="mL", simulated=False)
            store.set_finals(job["id"], loss=float(rec["loss"]), mae_ml=float(block["mae_ml"]))
        if synthetic:
            _synthetic_preview(model, dataset, device, run_dir, store, job, state["step"])

    def on_checkpoint(path: Path) -> None:
        store.set_checkpoint(job["id"], str(path))
        log.append_event({"kind": "checkpoint", "message": str(path)})

    def should_pause() -> bool:
        if store.wants_pause(job["id"]):
            return True
        return pause_at is not None and state["step"] == int(pause_at)

    hooks = FitHooks(should_pause=should_pause, should_cancel=lambda: store.wants_cancel(job["id"]),
                     on_step=on_step, on_epoch=on_epoch, on_checkpoint=on_checkpoint,
                     checkpoint_every=int(cfg.train.get("checkpoint_every") or 5))
    result = fit(model, dataset, cfg=cfg, device=device, run_dir=run_dir, classes=classes, val_suite=val_suite,
                 resume_from=resume_from, hooks=hooks, amp=amp if not synthetic else False)
    _finish(store, job["id"], result["status"])
    return result["status"]


def _finish(store: Store, job_id: str, status: str) -> None:
    if status == "paused":
        store.mark_paused(job_id)
    elif status == "cancelled":
        store.mark_cancelled(job_id)
    elif status == "completed":
        store.mark_completed(job_id)
    else:
        store.fail(job_id, f"unexpected fit status {status}")


def _device(cfg) -> torch.device:
    if str(cfg.train.device) == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _synthetic_preview(model, dataset, device, run_dir: Path, store: Store, job: dict, step: int) -> None:
    """A preview must not advance the training RNGs, or a resumed run would diverge."""
    py, npy, th = random.getstate(), np.random.get_state(), torch.get_rng_state()
    was_training = model.training
    try:
        model.eval()
        item = dataset[0]
        batch = {k: v.unsqueeze(0).to(device) if torch.is_tensor(v) else v for k, v in item.items()}
        with torch.no_grad():
            volume, *_rest = model(batch["images"], batch["geo"], batch["food_idx"], batch["plate_idx"], batch["view_mask"])
    finally:
        random.setstate(py)
        np.random.set_state(npy)
        torch.set_rng_state(th)
        model.train(was_training)
    dish = dataset.dish_ids[0]
    image_name = f"{dish}-step{step}.png"
    tensor_preview(item["images"], run_dir / "previews" / image_name, "SYNTHETIC")
    food = FOODS[int(item["food_target"]) % len(FOODS)]
    store.add_prediction(job["id"], dish_id=dish, food_class=food, gt_volume_ml=float(item["volume_ml"]),
                         pred_volume_ml=float(volume.view(-1)[0]), n_views=1, image_name=image_name, simulated=False)
