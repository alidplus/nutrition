"""Stage 2: train + evaluate the multi-view volume regressor.

    uv run python -m nutrition_ml.train_volume --manifest /path/manifest.csv [--set train.epochs=80 ...]

Reports overall MAE (mL), %MAE (= MAE / mean GT, as in Nutrition5k), median APE, per-food MAE,
food/plate accuracy of the auxiliary image-only heads, separately for K=1 (every photo alone)
and K>=2 (all photos of dishes that have 2+ photos).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, default_collate

from .config import PROJECT_ROOT, ClassSpace, class_space, load_config, resolve_amp, resolve_path
from .data.dataset import MultiViewVolumeDataset, assert_no_leakage, split_by_dish
from .data.v1_manifest import load_training_manifest
from .depth_features import DEPTH_FEATURE_NAMES
from .geometry import FEATURE_NAMES, N_GEO
from .models.volume_net import FastMultiViewVolumeNet, build_model
from .plate_ruler import METRIC_FEATURE_NAMES


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def run_model(model, b: dict, device: torch.device, amp: bool):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        return model(b["images"], b["geo"], b["food_idx"], b["plate_idx"], b["view_mask"])


def volume_loss(pred, target, scale: float, kind: str = "smooth_l1", beta: float = 0.05):
    p, t = pred.float() / scale, target.float() / scale
    return F.l1_loss(p, t) if kind == "l1" else F.smooth_l1_loss(p, t, beta=beta)


def compute_loss(model, b, out, tcfg, scale: float):
    vol, _, fl, pl = out
    loss_v = volume_loss(vol, b["volume_ml"], scale, tcfg.get("loss", "smooth_l1"), tcfg.get("smooth_l1_beta", 0.05))
    w = float(tcfg.get("aux_cls_weight", 0.0))
    loss_c = F.cross_entropy(fl.float(), b["food_target"]) + F.cross_entropy(pl.float(), b["plate_target"])
    return loss_v + w * loss_c, loss_v.detach(), loss_c.detach()


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, loader, device, amp: bool) -> pd.DataFrame:
    model.eval()
    parts = []
    for b in loader:
        b = to_device(b, device)
        vol, attn, fl, pl = run_model(model, b, device, amp)
        parts.append(pd.DataFrame({
            "dish_index": b["dish_index"].cpu().numpy(), "n_views": b["n_views"].cpu().numpy(),
            "pred_ml": vol.float().cpu().numpy(), "gt_ml": b["volume_ml"].cpu().numpy(),
            "food_target": b["food_target"].cpu().numpy(), "food_pred": fl.argmax(1).cpu().numpy(),
            "plate_target": b["plate_target"].cpu().numpy(), "plate_pred": pl.argmax(1).cpu().numpy()}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def summarize(p: pd.DataFrame, classes: ClassSpace) -> dict | None:
    if p.empty:
        return None
    err = (p["pred_ml"] - p["gt_ml"]).abs()
    out = {"n": int(len(p)), "mae_ml": float(err.mean()), "pct_mae": float(100 * err.mean() / p["gt_ml"].mean()),
           "median_ape": float(100 * (err / p["gt_ml"]).median()),
           "rmse_ml": float(np.sqrt(((p["pred_ml"] - p["gt_ml"]) ** 2).mean())),
           "food_acc": float((p["food_pred"] == p["food_target"]).mean()),
           "plate_acc": float((p["plate_pred"] == p["plate_target"]).mean()), "per_food": {}}
    for i, name in enumerate(classes.foods):
        sel = p["food_target"] == i
        if sel.any():
            e = err[sel]
            out["per_food"][name] = {"n": int(sel.sum()), "mae_ml": float(e.mean()),
                                     "pct_mae": float(100 * e.mean() / p.loc[sel, "gt_ml"].mean())}
    return out


class EvalSuite:
    """K=1 (each photo alone) and K>=2 (all photos of multi-photo dishes) views of one split."""

    def __init__(self, df: pd.DataFrame, common: dict, batch_size: int, workers: int):
        self.single = MultiViewVolumeDataset(df, mode="single", **common)
        self.multi = MultiViewVolumeDataset(df, mode="all", min_views=2, **common)
        mk = lambda ds, bs: DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                                       pin_memory=True, persistent_workers=workers > 0) if len(ds) else None
        self.single_loader = mk(self.single, batch_size * common["max_views"])
        self.multi_loader = mk(self.multi, batch_size)

    def __call__(self, model, device, amp, classes) -> dict:
        res = {}
        for key, loader in (("single_view", self.single_loader), ("multi_view", self.multi_loader)):
            res[key] = summarize(predict(model, loader, device, amp), classes) if loader else None
        return res


def selection_score(res: dict) -> float:
    vals = [r["pct_mae"] for r in res.values() if r]
    return float(np.mean(vals)) if vals else float("inf")


def fmt(res: dict) -> str:
    s = []
    for key, r in res.items():
        if r:
            s.append(f"{key}: MAE {r['mae_ml']:.1f} mL ({r['pct_mae']:.1f}%) food_acc {r['food_acc']:.3f}")
    return " | ".join(s) or "n/a"


# ------------------------------------------------------------------ training
def param_groups(model: FastMultiViewVolumeNet, lr: float, wd: float, backbone_mult: float):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = name.startswith("backbone.")
        no_decay = p.ndim <= 1 or name.endswith(".bias") or "emb" in name.split(".")[0]
        key = (is_bb, no_decay)
        groups.setdefault(key, []).append(p)
    return [{"params": ps, "lr": lr * (backbone_mult if bb else 1.0), "weight_decay": 0.0 if nd else wd}
            for (bb, nd), ps in groups.items()]


def _volume_flag(cfg, name: str, default: bool = False) -> bool:
    volume = cfg.volume if hasattr(cfg, "volume") else cfg.get("volume", {})
    if hasattr(volume, "get"):
        return bool(volume.get(name, default))
    return bool(getattr(volume, name, default))


def use_plate_ruler(cfg) -> bool:
    return _volume_flag(cfg, "use_plate_ruler", False) or use_depth_features(cfg)


def use_depth_features(cfg) -> bool:
    return _volume_flag(cfg, "use_depth_features", False)


def geo_feature_names(cfg) -> list[str]:
    names = list(FEATURE_NAMES)
    if use_plate_ruler(cfg):
        names.extend(METRIC_FEATURE_NAMES)
    if use_depth_features(cfg):
        names.extend(DEPTH_FEATURE_NAMES)
    return names


def n_geo_for(cfg) -> int:
    n_geo = N_GEO
    if use_plate_ruler(cfg):
        n_geo += len(METRIC_FEATURE_NAMES)
    if use_depth_features(cfg):
        n_geo += len(DEPTH_FEATURE_NAMES)
    return n_geo


def save_ckpt(path: Path, model, cfg, classes, epoch: int, metrics: dict) -> None:
    torch.save({"model": model.state_dict(), "model_kwargs": {k: v for k, v in model.hparams.items()},
                "classes": classes.to_dict(), "feature_names": geo_feature_names(cfg),
                "use_plate_ruler": use_plate_ruler(cfg),
                "use_depth_features": use_depth_features(cfg),
                "geo_mean": model.geo_mean.detach().cpu().tolist(),
                "geo_std": model.geo_std.detach().cpu().tolist(),
                "img_size": int(cfg.preprocess.img_size), "crop_pad": float(cfg.preprocess.crop_pad),
                "mask_threshold": int(cfg.preprocess.mask_threshold), "max_views": int(cfg.volume.max_views),
                "epoch": epoch, "metrics": metrics}, path)


# ---------------------------------------------------------------- resume loop
@dataclass
class FitHooks:
    """Pause, cancel and logging hooks for `fit`. Defaults run a full training job."""

    should_pause: Callable[[], bool] | None = None
    should_cancel: Callable[[], bool] | None = None
    on_step: Callable[[dict], None] | None = None
    on_epoch: Callable[[dict], None] | None = None
    on_checkpoint: Callable[[Path], None] | None = None
    checkpoint_every: int = 5


def _flag(fn: Callable[[], bool] | None) -> bool:
    return bool(fn and fn())


def _emit(fn, arg) -> None:
    if fn is not None:
        fn(arg)


def epoch_permutation(n: int, seed: int, epoch: int) -> list[int]:
    """Shuffle dataset indices for one epoch without touching the global RNG."""
    g = torch.Generator()
    g.manual_seed((int(seed) + 1) * 1_000_003 + int(epoch))
    return torch.randperm(n, generator=g).tolist()


def make_batches(permutation: list[int], batch_size: int, drop_last: bool) -> list[list[int]]:
    batches: list[list[int]] = []
    for i in range(0, len(permutation), batch_size):
        sl = permutation[i:i + batch_size]
        if len(sl) < batch_size and drop_last:
            break
        batches.append(sl)
    return batches


def dish_id_for(dataset, index: int) -> str:
    """Dish id for one dataset index. Falls back to the index when the dataset has no ids."""
    items = getattr(dataset, "items", None)
    if items is not None:
        return str(items[index][0])
    ids = getattr(dataset, "dish_ids", None)
    if ids is not None:
        return str(ids[index])
    return str(index)


def capture_rng(device_type: str) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device_type == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict, device_type: str) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") and device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_resume(path: Path, payload: dict) -> Path:
    """Atomic checkpoint write. A crash mid-write keeps the previous file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_resume(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _move_optimizer_state(opt, device: torch.device) -> None:
    for state in opt.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _build_scheduler(opt, epochs: int, steps_per_epoch: int, warmup_epochs: int, min_frac: float):
    total = max(1, int(epochs) * int(steps_per_epoch))
    warm = int(warmup_epochs) * int(steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / max(1, warm)
        t = (step - warm) / max(1, total - warm)
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda), lr_lambda


def _restore_scheduler(sched, lr_lambda, last_epoch: int, opt) -> None:
    sched.last_epoch = int(last_epoch)
    for group, base in zip(opt.param_groups, sched.base_lrs):
        group["initial_lr"] = base
        group["lr"] = base * float(lr_lambda(int(last_epoch)))


def _iter_batches(dataset, batches: list[list[int]], start: int, num_workers: int, pin_memory: bool):
    """Yield (batch_cursor, indices, batch) for the not-yet-consumed part of the epoch."""
    remaining = batches[start:]
    if num_workers <= 0:
        for offset, indices in enumerate(remaining):
            yield start + offset, indices, default_collate([dataset[i] for i in indices])
        return

    class _Indexed(torch.utils.data.Dataset):
        def __len__(self):
            return len(dataset)

        def __getitem__(self, i):
            item = dict(dataset[i])
            item["_index"] = torch.tensor(i, dtype=torch.int64)
            return item

    loader = DataLoader(_Indexed(), batch_sampler=remaining, num_workers=num_workers, pin_memory=pin_memory)
    for offset, batch in enumerate(loader):
        indices = [int(i) for i in batch.pop("_index").tolist()]
        yield start + offset, indices, batch


def fit(model, train_ds, *, cfg, device: torch.device, run_dir: Path, classes=None, val_suite=None,
        resume_from: str | Path | None = None, hooks: FitHooks | None = None, amp: bool | None = None) -> dict:
    """Train `model` on `train_ds`. Resume restores optimizer, schedule, scaler, RNG and sampler cursor.

    `num_workers=0` is required for bitwise continuation (augmentation and dropout share the process RNG).
    With workers, weights and the batch cursor still resume; worker augmentation RNG does not.
    """
    hooks = hooks or FitHooks()
    tcfg, vcfg = cfg.train, cfg.volume
    if amp is None:
        amp = resolve_amp(tcfg.amp, device.type)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(tcfg.batch_size)
    epochs = int(tcfg.epochs)
    drop_last = len(train_ds) > batch_size
    num_workers = int(tcfg.get("num_workers", 0) or 0)
    every = int(tcfg.get("checkpoint_every", hooks.checkpoint_every) or 0)
    scale = float(vcfg.volume_scale_ml)
    pin = device.type == "cuda"

    def fresh_optimizer():
        opt = torch.optim.AdamW(
            param_groups(model, tcfg.lr, tcfg.weight_decay, tcfg.backbone_lr_mult), lr=float(tcfg.lr))
        # steps_per_epoch is filled in once the first permutation exists; placeholder replaced below.
        return opt

    model.to(device)
    ckpt = load_resume(resume_from) if resume_from else None
    if ckpt is not None:
        if int(ckpt["dataset_len"]) != len(train_ds) or int(ckpt["batch_size"]) != batch_size \
                or int(ckpt["seed"]) != int(cfg.seed) or bool(ckpt["drop_last"]) != drop_last:
            raise RuntimeError(
                "Cannot resume: dataset length, batch size, seed or drop_last changed "
                f"(checkpoint dataset_len={ckpt['dataset_len']}, batch={ckpt['batch_size']}, seed={ckpt['seed']}; "
                f"now len={len(train_ds)}, batch={batch_size}, seed={cfg.seed}). "
                "Submit a finetune job to continue from these weights on a new dataset."
            )
        model.load_state_dict(ckpt["model"])
        permutation = ckpt["permutation"]
        cursor = int(ckpt["batch_cursor"])
        epoch = int(ckpt["epoch"])
        global_step = int(ckpt["global_step"])
        samples_seen = int(ckpt["samples_seen"])
        seen = set(ckpt["seen_dish_ids"])
        best = float(ckpt["best_score"])
        history = list(ckpt["history"])
        step_losses = list(ckpt["step_losses"])
        step_lrs = list(ckpt["step_lrs"])
        steps_per_epoch = int(ckpt["steps_per_epoch"])
        epoch_sums = np.array(ckpt.get("epoch_sums") or [0.0, 0.0, 0.0], dtype=np.float64)
        epoch_batches = int(ckpt.get("epoch_batches") or 0)
    else:
        seed_everything(int(cfg.seed))
        permutation = None
        cursor = 0
        epoch = 1
        global_step = 0
        samples_seen = 0
        seen = set()
        best = float("inf")
        history = []
        step_losses = []
        step_lrs = []
        epoch_sums = np.zeros(3)
        epoch_batches = 0
        # Length is stable across epochs; compute it from a throwaway permutation.
        steps_per_epoch = len(make_batches(epoch_permutation(len(train_ds), int(cfg.seed), 1), batch_size, drop_last))

    opt = fresh_optimizer()
    sched, lr_lambda = _build_scheduler(opt, epochs, steps_per_epoch, int(tcfg.warmup_epochs), float(tcfg.min_lr_frac))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(amp) and device.type == "cuda")
    if ckpt is not None:
        opt.load_state_dict(ckpt["optimizer"])
        _move_optimizer_state(opt, device)
        _restore_scheduler(sched, lr_lambda, int(ckpt["sched_last_epoch"]), opt)
        scaler.load_state_dict(ckpt["scaler"])
        restore_rng(ckpt["rng"], device.type)

    examples_per_epoch = 0
    if steps_per_epoch:
        # Equal-sized batches except a possible short tail when drop_last is false.
        probe = make_batches(list(range(len(train_ds))), batch_size, drop_last)
        examples_per_epoch = sum(len(b) for b in probe)
    samples_planned = epochs * examples_per_epoch
    steps_planned = epochs * steps_per_epoch
    step_times: list[float] = []
    status = "completed"
    ckpt_path: Path | None = None
    resume_path = run_dir / "resume.pt"

    def snapshot() -> Path:
        payload = {
            "format": "nutrition-volume-resume-v1",
            "model": model.state_dict(),
            "model_kwargs": dict(getattr(model, "hparams", {}) or {}),
            "optimizer": opt.state_dict(),
            "sched_last_epoch": int(sched.last_epoch),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "batch_cursor": cursor,
            "permutation": permutation,
            "global_step": global_step,
            "samples_seen": samples_seen,
            "seen_dish_ids": sorted(seen),
            "best_score": best,
            "history": history,
            "step_losses": step_losses,
            "step_lrs": step_lrs,
            "epoch_sums": [float(x) for x in epoch_sums],
            "epoch_batches": int(epoch_batches),
            "rng": capture_rng(device.type),
            "dataset_len": len(train_ds),
            "batch_size": batch_size,
            "seed": int(cfg.seed),
            "epochs_planned": epochs,
            "steps_per_epoch": steps_per_epoch,
            "drop_last": drop_last,
        }
        return save_resume(resume_path, payload)

    def close_epoch(epoch_t0: float) -> str | None:
        """Validation and epoch checkpoint. Returns a terminal status when pause or cancel lands here."""
        nonlocal epoch, permutation, cursor, seen, best, ckpt_path, epoch_sums, epoch_batches
        val = val_suite(model, device, amp, classes) if val_suite is not None else None
        score = selection_score(val) if val is not None else float("nan")
        rec = {"epoch": epoch, "loss": float(epoch_sums[0] / max(epoch_batches, 1)),
               "loss_volume": float(epoch_sums[1] / max(epoch_batches, 1)),
               "loss_cls": float(epoch_sums[2] / max(epoch_batches, 1)),
               "val": val, "score": score, "sec": time.time() - epoch_t0,
               "global_step": global_step}
        history.append(rec)
        print(f"[{epoch:3d}] loss {rec['loss']:.4f} | val {fmt(val) if val else 'n/a'} | {rec['sec']:.0f}s")
        if classes is not None:
            save_ckpt(run_dir / "last.pt", model, cfg, classes, epoch, rec)
            if not math.isfinite(best) or (math.isfinite(score) and score < best):
                best = score
                save_ckpt(run_dir / "best.pt", model, cfg, classes, epoch, rec)
        elif math.isfinite(score) and score < best:
            best = score
        _emit(hooks.on_epoch, rec)
        epoch += 1
        permutation = None
        cursor = 0
        seen = set()
        epoch_sums = np.zeros(3)
        epoch_batches = 0
        ckpt_path = snapshot()
        _emit(hooks.on_checkpoint, ckpt_path)
        if _flag(hooks.should_pause) or _flag(hooks.should_cancel):
            return "paused" if _flag(hooks.should_pause) else "cancelled"
        return None

    while epoch <= epochs:
        if permutation is None:
            permutation = epoch_permutation(len(train_ds), int(cfg.seed), epoch)
            cursor = 0
            seen = set()
            epoch_sums = np.zeros(3)
            epoch_batches = 0
        batches = make_batches(permutation, batch_size, drop_last)
        epoch_t0 = time.time()
        if cursor >= len(batches):
            # Paused or killed on the last step of the epoch: training batches are done, bookkeeping is not.
            terminal = close_epoch(epoch_t0)
            if terminal:
                return _fit_result(terminal, global_step, samples_seen, history, ckpt_path, step_losses, step_lrs, best)
            continue
        model.train()
        for cursor, indices, batch in _iter_batches(train_ds, batches, cursor, num_workers, pin):
            t0 = time.perf_counter()
            batch = to_device(batch, device)
            out = run_model(model, batch, device, amp)
            loss, lv, lc = compute_loss(model, batch, out, tcfg, scale)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.grad_clip))
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_v, lv_v, lc_v = float(loss.item()), float(lv.item()), float(lc.item())
            epoch_sums += [loss_v, lv_v, lc_v]
            epoch_batches += 1
            cursor = cursor + 1
            global_step += 1
            samples_seen += len(indices)
            for index in indices:
                seen.add(dish_id_for(train_ds, index))
            step_times.append(time.perf_counter() - t0)
            lr = float(opt.param_groups[0]["lr"])
            step_losses.append(loss_v)
            step_lrs.append(lr)
            recent = step_times[-20:]
            eta = (sum(recent) / len(recent)) * max(0, steps_planned - global_step) if recent else None
            coverage = (len(seen) / len(train_ds)) if len(train_ds) else 0.0
            progress = {
                "progress_basis": "optimizer_steps",
                "samples_seen_meaning": "example_presentations_with_replacement_across_epochs",
                "epoch": epoch,
                "epochs_planned": epochs,
                "step_in_epoch": cursor,
                "steps_per_epoch": steps_per_epoch,
                "global_step": global_step,
                "steps_planned": steps_planned,
                "samples_seen": samples_seen,
                "samples_planned": samples_planned,
                "unique_dishes_seen": len(seen),
                "unique_dishes_total": len(train_ds),
                "dataset_coverage_ratio": coverage,
                "pct_complete": (global_step / steps_planned) if steps_planned else 0.0,
                "eta_sec": eta,
                "loss": loss_v,
                "loss_volume": lv_v,
                "loss_cls": lc_v,
                "lr": lr,
                "step_sec": step_times[-1],
                "split": "train",
            }
            _emit(hooks.on_step, progress)
            pause, cancel = _flag(hooks.should_pause), _flag(hooks.should_cancel)
            if every and global_step % every == 0 or pause or cancel:
                ckpt_path = snapshot()
                _emit(hooks.on_checkpoint, ckpt_path)
            if pause or cancel:
                status = "paused" if pause else "cancelled"
                return _fit_result(status, global_step, samples_seen, history, ckpt_path, step_losses, step_lrs, best)

        terminal = close_epoch(epoch_t0)
        if terminal:
            return _fit_result(terminal, global_step, samples_seen, history, ckpt_path, step_losses, step_lrs, best)

    return _fit_result(status, global_step, samples_seen, history, ckpt_path, step_losses, step_lrs, best)


def _fit_result(status, global_step, samples_seen, history, ckpt_path, step_losses, step_lrs, best) -> dict:
    return {
        "status": status,
        "global_step": global_step,
        "samples_seen": samples_seen,
        "history": history,
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "step_losses": step_losses,
        "step_lrs": step_lrs,
        "best_score": best,
    }


def prepare_run(cfg, manifest: str | Path | None, run_dir: Path, *, no_pretrained: bool = False):
    """Build the real volume dataset and model. Does not train. Refuses nothing by itself."""
    seed_everything(int(cfg.seed))
    classes = class_space(cfg)
    tcfg, vcfg, pcfg = cfg.train, cfg.volume, cfg.preprocess
    device = torch.device(tcfg.device if torch.cuda.is_available() and tcfg.device == "cuda" else "cpu")
    amp = resolve_amp(tcfg.amp, device.type)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    cache_dir = cfg.paths.get("cache_dir") if hasattr(cfg.paths, "get") else None
    volume_target = str(vcfg.get("target", "vol1_visual_ml") or "vol1_visual_ml")
    df = load_training_manifest(
        manifest or cfg.paths.manifest, classes, check_files=True,
        cache_dir=cache_dir, volume_target=volume_target, purpose="volume",
    )
    if "split" not in df.columns or df["split"].isna().any():
        df = split_by_dish(df, cfg.split.val_frac, cfg.split.test_frac, cfg.seed, tuple(cfg.split.stratify_by))
    else:
        assert_no_leakage(df)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(run_dir / "manifest_with_splits.csv", index=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(json.loads(json.dumps(cfg)), fh, allow_unicode=True, sort_keys=False)
    depth = use_depth_features(cfg)
    ruler = use_plate_ruler(cfg)
    dishes_csv = None
    dataset_dir = cfg.paths.get("dataset_dir") if hasattr(cfg.paths, "get") else None
    candidates = []
    if dataset_dir:
        cand = resolve_path(dataset_dir)
        candidates.append(cand / "dishes.csv" if cand.is_dir() else cand)
    candidates.append(PROJECT_ROOT / "data_manifest" / "dishes.csv")
    dishes_csv = next((path for path in candidates if path is not None and Path(path).is_file()), None)
    depth_cache = None
    depth_backend = "dav2_small"
    if hasattr(cfg.paths, "get"):
        depth_cache = cfg.paths.get("depth_cache")
    if hasattr(cfg.volume, "get"):
        depth_backend = str(cfg.volume.get("depth_backend", depth_backend) or depth_backend)
    if hasattr(cfg.paths, "get") and cfg.paths.get("depth_backend"):
        depth_backend = str(cfg.paths.get("depth_backend"))
    depth_cache = resolve_path(depth_cache) if depth_cache else (PROJECT_ROOT / "cache" / "depth")
    common = dict(img_size=pcfg.img_size, max_views=vcfg.max_views, crop_pad=pcfg.crop_pad,
                  mask_threshold=pcfg.mask_threshold, use_cache=tcfg.cache_in_ram,
                  use_plate_ruler=ruler, dishes_csv=dishes_csv,
                  use_depth_features=depth, depth_cache=depth_cache, depth_backend=depth_backend)
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    train_ds = MultiViewVolumeDataset(parts["train"], mode="random", p_single=vcfg.p_single_view, augment=True, **common)
    if tcfg.cache_in_ram:
        MultiViewVolumeDataset(df, mode="single", **common).precompute()
    model = build_model(cfg, classes, n_geo_for(cfg), pretrained=False if no_pretrained else None)
    model.set_geo_stats(*_geo_mean_std(train_ds))
    model.to(device)
    workers = int(tcfg.num_workers)
    bs = int(tcfg.batch_size)
    val_suite = EvalSuite(parts["val"], common, bs, workers)
    return {"model": model, "train_ds": train_ds, "val_suite": val_suite, "classes": classes,
            "device": device, "amp": amp, "parts": parts, "common": common, "df": df}


def _geo_mean_std(train_ds: MultiViewVolumeDataset):
    feats = train_ds.all_features()
    return feats.mean(0), feats.std(0)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train the multi-view volume net")
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=None, help="defaults to paths.manifest")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", default=None, help="resume.pt written by fit (same dataset, batch size and seed)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    run_dir = resolve_path(cfg.paths.runs_dir) / "volume" / (args.run_name or time.strftime("%Y%m%d-%H%M%S"))
    ctx = prepare_run(cfg, args.manifest, run_dir, no_pretrained=args.no_pretrained)
    print(f"device={ctx['device']} amp={ctx['amp']}")
    print({s: f"{d['dish_id'].nunique()} dishes / {len(d)} photos" for s, d in ctx["parts"].items()})
    result = fit(ctx["model"], ctx["train_ds"], cfg=cfg, device=ctx["device"], run_dir=run_dir,
                 classes=ctx["classes"], val_suite=ctx["val_suite"], resume_from=args.resume, amp=ctx["amp"])
    if result["status"] != "completed":
        print(f"{result['status']} at step {result['global_step']} | checkpoint {result['checkpoint']}")
        return
    best_path = run_dir / "best.pt"
    ckpt = torch.load(best_path, map_location=ctx["device"], weights_only=False)
    ctx["model"].load_state_dict(ckpt["model"])
    bs = int(cfg.train.batch_size)
    workers = int(cfg.train.num_workers)
    test = EvalSuite(ctx["parts"]["test"], ctx["common"], bs, workers)(
        ctx["model"], ctx["device"], ctx["amp"], ctx["classes"])
    metrics = {"best_epoch": ckpt["epoch"], "val": ckpt["metrics"]["val"], "test": test, "history": result["history"]}
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    print(f"best epoch {ckpt['epoch']} | test {fmt(test)}\nrun dir: {run_dir}")


if __name__ == "__main__":
    main()
