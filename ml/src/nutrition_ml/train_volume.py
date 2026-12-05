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
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import ClassSpace, class_space, load_config, resolve_amp, resolve_path
from .data.dataset import MultiViewVolumeDataset, assert_no_leakage, load_manifest, split_by_dish
from .geometry import FEATURE_NAMES, N_GEO
from .models.volume_net import FastMultiViewVolumeNet, build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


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


def save_ckpt(path: Path, model, cfg, classes, epoch: int, metrics: dict) -> None:
    torch.save({"model": model.state_dict(), "model_kwargs": {k: v for k, v in model.hparams.items()},
                "classes": classes.to_dict(), "feature_names": list(FEATURE_NAMES),
                "img_size": int(cfg.preprocess.img_size), "crop_pad": float(cfg.preprocess.crop_pad),
                "mask_threshold": int(cfg.preprocess.mask_threshold), "max_views": int(cfg.volume.max_views),
                "epoch": epoch, "metrics": metrics}, path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train the multi-view volume net")
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=None, help="defaults to paths.manifest")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    classes = class_space(cfg)
    tcfg, vcfg, pcfg = cfg.train, cfg.volume, cfg.preprocess
    seed_everything(cfg.seed)
    device = torch.device(tcfg.device if torch.cuda.is_available() else "cpu")
    amp = resolve_amp(tcfg.amp, device.type)
    print(f"device={device} amp={amp}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    df = load_manifest(args.manifest or cfg.paths.manifest, classes, check_files=True)
    if "split" not in df.columns or df["split"].isna().any():
        df = split_by_dish(df, cfg.split.val_frac, cfg.split.test_frac, cfg.seed, tuple(cfg.split.stratify_by))
    else:
        assert_no_leakage(df)

    run_dir = resolve_path(cfg.paths.runs_dir) / "volume" / (args.run_name or time.strftime("%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(run_dir / "manifest_with_splits.csv", index=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(json.loads(json.dumps(cfg)), fh, allow_unicode=True, sort_keys=False)

    common = dict(img_size=pcfg.img_size, max_views=vcfg.max_views, crop_pad=pcfg.crop_pad,
                  mask_threshold=pcfg.mask_threshold, use_cache=tcfg.cache_in_ram)
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    print({s: f"{d['dish_id'].nunique()} dishes / {len(d)} photos" for s, d in parts.items()})
    train_ds = MultiViewVolumeDataset(parts["train"], mode="random", p_single=vcfg.p_single_view, augment=True, **common)
    if tcfg.cache_in_ram:
        MultiViewVolumeDataset(df, mode="single", **common).precompute()
    feats = train_ds.all_features()

    model = build_model(cfg, classes, N_GEO, pretrained=False if args.no_pretrained else None)
    model.set_geo_stats(feats.mean(0), feats.std(0))
    model.to(device)

    workers = int(tcfg.num_workers)
    bs = int(tcfg.batch_size)
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True,
                        drop_last=len(train_ds) > bs, persistent_workers=workers > 0, worker_init_fn=_worker_init)
    val_suite = EvalSuite(parts["val"], common, bs, workers)

    opt = torch.optim.AdamW(param_groups(model, tcfg.lr, tcfg.weight_decay, tcfg.backbone_lr_mult), lr=tcfg.lr)
    total = max(1, int(tcfg.epochs) * len(loader))
    warm = int(tcfg.warmup_epochs) * len(loader)
    min_frac = float(tcfg.min_lr_frac)

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / max(1, warm)
        t = (step - warm) / max(1, total - warm)
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    scale = float(vcfg.volume_scale_ml)
    best, history = float("inf"), []

    for epoch in range(1, int(tcfg.epochs) + 1):
        model.train()
        t0, sums, n = time.time(), np.zeros(3), 0
        for b in tqdm(loader, desc=f"epoch {epoch}", leave=False):
            b = to_device(b, device)
            out = run_model(model, b, device, amp)
            loss, lv, lc = compute_loss(model, b, out, tcfg, scale)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.grad_clip))
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums += [loss.item(), lv.item(), lc.item()]
            n += 1
        val = val_suite(model, device, amp, classes)
        score = selection_score(val)
        rec = {"epoch": epoch, "loss": sums[0] / max(n, 1), "loss_volume": sums[1] / max(n, 1),
               "loss_cls": sums[2] / max(n, 1), "val": val, "score": score, "sec": time.time() - t0}
        history.append(rec)
        print(f"[{epoch:3d}] loss {rec['loss']:.4f} | val {fmt(val)} | {rec['sec']:.0f}s")
        save_ckpt(run_dir / "last.pt", model, cfg, classes, epoch, rec)
        if score < best or not math.isfinite(best):
            best = score
            save_ckpt(run_dir / "best.pt", model, cfg, classes, epoch, rec)

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = EvalSuite(parts["test"], common, bs, workers)(model, device, amp, classes)
    metrics = {"best_epoch": ckpt["epoch"], "val": ckpt["metrics"]["val"], "test": test, "history": history}
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    print(f"best epoch {ckpt['epoch']} | test {fmt(test)}\nrun dir: {run_dir}")


if __name__ == "__main__":
    main()
