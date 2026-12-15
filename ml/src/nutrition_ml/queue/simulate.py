"""Seeded fake metrics for the demo. Every row is flagged simulated. Nothing here is a measurement."""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

from PIL import Image, ImageDraw

from .progress import PROGRESS_NOTE, estimate_eta_sec
from .runlog import RunLog
from .store import Store, now_iso

FOODS = (
    ("polo", (214, 176, 74)),
    ("ghormeh", (46, 102, 62)),
    ("gheymeh", (184, 112, 42)),
    ("estamboli", (168, 64, 48)),
)


def sim_value(seed: int, step: int, total: int, name: str) -> float:
    """One point on a seeded curve. Independent of process RNG, so pause/resume replays the same series."""
    tag = {"loss": 1, "mae_ml": 2, "lr": 3, "map50": 4}[name]
    rng = random.Random((int(seed) + 1) * 100_003 + int(step) * 97 + tag)
    t = step / max(int(total), 1)
    if name == "loss":
        return 1.15 * math.exp(-2.2 * t) + 0.08 + rng.uniform(-0.012, 0.012)
    if name == "mae_ml":
        return 90.0 * math.exp(-1.6 * t) + 18.0 + rng.uniform(-1.2, 1.2)
    if name == "map50":
        return 0.15 + 0.55 * (1 - math.exp(-2.0 * t)) + rng.uniform(-0.01, 0.01)
    warm = 0.1
    base = 3e-4
    if t < warm:
        return base * (t / warm)
    cos = 0.5 * (1 + math.cos(math.pi * (t - warm) / (1 - warm)))
    return base * (0.05 + 0.95 * cos)


def sim_prediction(seed: int, step: int, total: int, index: int) -> dict:
    food, _color = FOODS[index % len(FOODS)]
    gt = 80.0 + index * 37.0
    rng = random.Random((int(seed) + 3) * 100_003 + int(step) * 17 + index)
    shrink = 1.0 - step / max(int(total), 1)
    signed = 1.0 if index % 2 == 0 else -1.0
    pred = max(0.0, gt + signed * (shrink * 40.0 + rng.uniform(-2.0, 2.0)))
    return {"dish_id": f"sim-{index:02d}", "food_class": food, "gt_volume_ml": gt,
            "pred_volume_ml": pred, "n_views": 1 + (index % 3)}


def draw_simulated_plate(path: Path, food: str, dish_id: str) -> None:
    """Abstract plate. The word SIMULATED is part of the pixels, not only a UI badge."""
    color = dict(FOODS)[food]
    img = Image.new("RGB", (320, 220), (28, 26, 24))
    draw = ImageDraw.Draw(img)
    draw.ellipse((40, 36, 280, 184), fill=(72, 64, 56))
    draw.ellipse((78, 62, 230, 158), fill=color)
    draw.rectangle((0, 188, 320, 220), fill=(18, 16, 14))
    draw.text((10, 196), f"SIMULATED  {dish_id}  {food}", fill=(236, 224, 200))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def planned_steps(job: dict) -> tuple[int, int, int, int]:
    """Return steps, steps_per_epoch, batch, n_dishes."""
    spec = job["config"]
    sim = spec.get("sim") or {}
    n_dishes = int(sim.get("n_dishes") or 12)
    batch = int(spec.get("batch_size") or sim.get("batch") or 4)
    steps_per_epoch = int(sim.get("steps_per_epoch") or max(1, math.ceil(n_dishes / batch)))
    if sim.get("steps"):
        steps = int(sim["steps"])
    else:
        steps = int(spec.get("epochs") or 2) * steps_per_epoch
    return steps, steps_per_epoch, batch, n_dishes


def _progress(job: dict, step: int, total: int, steps_per_epoch: int, batch: int, n_dishes: int,
              step_seconds: list[float]) -> dict:
    epoch = (step - 1) // steps_per_epoch + 1
    step_in_epoch = (step - 1) % steps_per_epoch + 1
    epochs_planned = max(1, math.ceil(total / steps_per_epoch))
    seen_this_epoch = min(n_dishes, step_in_epoch * batch)
    return {
        "progress_basis": "optimizer_steps",
        "samples_seen_meaning": "example_presentations_with_replacement_across_epochs",
        "progress_note": PROGRESS_NOTE,
        "epoch": epoch,
        "epochs_planned": epochs_planned,
        "global_step": step,
        "steps_planned": total,
        "samples_seen": step * batch,
        "samples_planned": total * batch,
        "unique_dishes_seen": seen_this_epoch,
        "unique_dishes_total": n_dishes,
        "dataset_coverage_ratio": seen_this_epoch / n_dishes if n_dishes else 0.0,
        "pct_complete": step / total if total else 0.0,
        "eta_sec": estimate_eta_sec(step_seconds, step, total),
    }


def run_simulated(store: Store, job: dict, run_dir: Path) -> str:
    log = RunLog(run_dir)
    total, per_epoch, batch, n_dishes = planned_steps(job)
    names = ("loss", "mae_ml", "lr") if job["model"] == "volume" else ("loss", "map50", "lr")
    units = {"loss": "1", "mae_ml": "mL", "lr": "1", "map50": "1"}
    start = int(job["step"] or 0)
    step_ms = int((job["config"].get("sim") or {}).get("step_ms") or 0)
    step_seconds: list[float] = []
    preview_every = max(1, total // 4)
    for step in range(start + 1, total + 1):
        if store.wants_cancel(job["id"]):
            store.mark_cancelled(job["id"])
            return "cancelled"
        if store.wants_pause(job["id"]):
            store.mark_paused(job["id"])
            return "paused"
        t0 = time.perf_counter()
        if step_ms:
            time.sleep(step_ms / 1000.0)
        step_seconds.append(max(time.perf_counter() - t0, step_ms / 1000.0))
        progress = _progress(job, step, total, per_epoch, batch, n_dishes, step_seconds)
        store.update_progress(job["id"], progress)
        loss_value = None
        mae_value = None
        for name in names:
            value = sim_value(job["seed"], step, total, name)
            if name == "loss":
                loss_value = value
            if name == "mae_ml":
                mae_value = value
            row = {"ts": now_iso(), "epoch": progress["epoch"], "step": step, "split": "train",
                   "name": name, "value": value, "unit": units[name], "simulated": 1}
            store.add_metric(job["id"], epoch=progress["epoch"], step=step, split="train", name=name,
                             value=value, unit=units[name], simulated=True)
            log.append_metric(row)
        if step == 1 or step % preview_every == 0 or step == total:
            _write_previews(store, job, run_dir, step, total)
        store.set_finals(job["id"], loss=loss_value, mae_ml=mae_value)
    store.mark_completed(job["id"])
    return "completed"


def _write_previews(store: Store, job: dict, run_dir: Path, step: int, total: int) -> None:
    for index in range(4):
        pred = sim_prediction(job["seed"], step, total, index)
        image_name = f"{pred['dish_id']}.png"
        draw_simulated_plate(run_dir / "previews" / image_name, pred["food_class"], pred["dish_id"])
        store.add_prediction(job["id"], image_name=image_name, simulated=True, **pred)


def seed_demo(store: Store) -> list[str]:
    """Two finished simulated runs plus one queued live run. No-op when the queue already has jobs."""
    if store.count():
        return []
    created = []
    specs = [
        {"name": "Rehearsal · volume", "model": "volume", "seed": 11, "steps": 36, "step_ms": 0},
        {"name": "Rehearsal · segmentation", "model": "seg", "seed": 19, "steps": 20, "step_ms": 0},
    ]
    for spec in specs:
        job_id = store.submit(
            name=spec["name"], model=spec["model"], job_type="simulated", seed=spec["seed"],
            dataset_label="simulated", split_label="demo", priority=0,
            config={"epochs": 3, "batch_size": 4, "sim": {"steps": spec["steps"], "step_ms": 0,
                                                          "n_dishes": 12, "steps_per_epoch": 12}},
        )
        store._update(job_id, status="running")
        run_simulated(store, store.get(job_id), store.run_dir(job_id))
        created.append(job_id)
    live = store.submit(
        name="Live demo", model="volume", job_type="simulated", seed=3, dataset_label="simulated",
        split_label="demo", priority=10,
        config={"epochs": 4, "batch_size": 4, "lr": 3e-4,
                "sim": {"steps": 48, "step_ms": 250, "n_dishes": 12, "steps_per_epoch": 12}},
    )
    created.append(live)
    return created
