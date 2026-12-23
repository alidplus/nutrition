"""EXP-015: stronger Stage 2 backbone, 384–512 px crops, configurable depth.

    python -m nutrition_ml.exp015_stronger_stage2 --mode smoke --device cpu --seed 42
    python -m nutrition_ml.exp015_stronger_stage2 --mode preflight --device auto --crop-size 384 --batch-size 2
    python -m nutrition_ml.exp015_stronger_stage2 --mode train --device auto --seed 42 --cache-dir cache/v1_1024 --crop-size 384
    python -m nutrition_ml.exp015_stronger_stage2 --mode eval --charts --device auto --seed 42
    python -m nutrition_ml.exp015_stronger_stage2 --mode cv --cv-folds 5 --device auto --seed 42

The geometric vector stays `geo14 + metric21 + depth13 = 48`. Existing EXP-011
`n_geo=48` / 224 px checkpoints and ONNX files remain valid. This runner writes a
separate run directory and never overwrites `runs/volume/exp011_ruler_depth`.

Volume numbers are visual volume (`vol1_visual_ml`). Real volume (`vol3`) is not computed.
Public CSVs keep an allowlist of columns. Private Excel fields and image paths are never written.
Laptop metrics are written only after a real run; this module never invents them.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import PROJECT_ROOT, class_space, load_config, resolve_path
from .data.dataset import MultiViewVolumeDataset
from .data.v1_manifest import cache_paths, load_training_manifest
from .eval_baselines import (
    DEFAULT_MANIFEST,
    PRIVATE_COLUMNS,
    VOLUME_KIND,
    VOLUME_NOTE,
    dish_view_plans,
    load_eval_manifest,
    mae,
    mape,
    r2_score,
    resolve_device,
    write_public_csv,
)
from .exp011_neural_ruler_depth import (
    N_GEO_RULER_DEPTH,
    RULER_DEPTH_FEATURE_NAMES,
    run_onnx_parity_guard,
)
from .export import export_onnx
from .geometry import FEATURE_NAMES
from .grouped_cv import assign_manifest_cv_split, cv_fold_ids, load_splits
from .models.backbone_adapt import (
    SUPPORTED_BACKBONES,
    assert_backbone_size,
    create_5ch_backbone,
    enable_grad_checkpointing,
    stem_channel_stats,
)
from .models.volume_net import FastMultiViewVolumeNet, model_from_checkpoint
from .paired_stats import paired_dish_comparison
from .plate_ruler import DEFAULT_DISHES, METRIC_FEATURE_NAMES
from .queue.gpu import read_gpu
from .queue.provenance import read_host_facts
from .train_volume import geo_feature_names, n_geo_for, param_groups, save_ckpt, seed_everything

REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_OUT_DIR = REPO_ROOT / "report" / "experiments" / "EXP-015_stronger_stage2"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "volume_v4_accuracy.yaml"
DEFAULT_RUN_DIR = PROJECT_ROOT / "runs" / "volume" / "exp015_stronger_stage2"
EXP011_PER_DISH = (
    REPO_ROOT / "report" / "experiments" / "EXP-011_neural_ruler_depth" / "data"
    / "neural_stage2_oracle_per_dish.csv"
)
TEHRAN_OFFSET_HOURS = 3.5
MODEL_NAME = "exp015_stronger_stage2"
EXP011_PRIMARY_MAE_ML = 24.819595336914062
PATH_COLUMNS = frozenset({
    "image_path", "dish_mask_path", "food_mask_path", "rel_path",
    "raw_counterpart_rel_path", "container_mask_path",
})
SUMMARY_COLS = (
    "model", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "mape_pct", "pct_mae", "bias_ml", "r2",
    "fit_split", "eval_split", "volume_kind", "status", "n_geo",
    "backbone", "crop_size", "depth_backend",
)
PER_DISH_COLS = (
    "model", "dish_id", "food_class", "plate_type", "n_images",
    "true_vol1_ml", "pred_ml", "err_ml", "abs_err_ml",
    "eval_unit", "view_mode", "volume_kind", "n_geo", "backbone", "crop_size",
)
PAIRED_COLS = (
    "model", "baseline_model", "eval_unit", "view_mode", "n_dishes",
    "n_candidate_better", "n_candidate_worse", "n_tie",
    "mean_abs_err_diff_ml", "boot95_lo_ml", "boot95_hi_ml",
    "bootstrap_n", "bootstrap_seed", "sign_test_p_two_sided", "wilcoxon_p_two_sided",
    "volume_kind",
)
CV_COLS = (
    "fold", "n_train_dishes", "n_held_out_dishes", "mae_ml", "rmse_ml", "mape_pct",
    "bias_ml", "r2", "volume_kind", "backbone", "crop_size",
)
CURVE_COLS = ("epoch", "train_loss", "val_mae_ml", "volume_kind")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_exp015_csv(path: Path, df: pd.DataFrame, columns) -> Path:
    leaked = [c for c in df.columns if str(c).strip().lower() in PRIVATE_COLUMNS or c in PATH_COLUMNS]
    if leaked:
        df = df.drop(columns=leaked, errors="ignore")
    return write_public_csv(path, df, columns)


def _peak_vram_mib() -> float | None:
    try:
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    except Exception:
        return None
    gpu = read_gpu()
    used = gpu.get("memory_used_mib")
    return float(used) if used is not None else None


def _resolve_cli_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    cwd_cand = Path.cwd() / path
    if cwd_cand.exists():
        return cwd_cand
    return resolve_path(path)


def apply_cli_overrides(cfg, args):
    if args.cache_dir:
        cfg.paths.cache_dir = str(args.cache_dir)
    if args.crop_size:
        cfg.preprocess.img_size = int(args.crop_size)
    if args.backbone:
        cfg.volume.backbone = str(args.backbone)
    if args.depth_dir:
        cfg.paths.depth_cache = str(args.depth_dir)
    if args.depth_backend:
        cfg.volume.depth_backend = str(args.depth_backend)
        cfg.paths.depth_backend = str(args.depth_backend)
    if args.batch_size:
        cfg.train.batch_size = int(args.batch_size)
    if args.max_views:
        cfg.volume.max_views = int(args.max_views)
    if args.grad_accum:
        cfg.train.grad_accum = int(args.grad_accum)
    if args.epochs:
        cfg.train.epochs = int(args.epochs)
    if args.smoke_test:
        cfg.train.epochs = 1
        cfg.volume.pretrained = False
        cfg.train.num_workers = 0
        cfg.train.cache_in_ram = False
    if args.device == "cpu":
        cfg.train.device = "cpu"
    elif args.device == "cuda":
        cfg.train.device = "cuda"
    if args.no_amp:
        cfg.train.amp = False
    if args.grad_checkpoint:
        cfg.train.grad_checkpoint = True
    if args.freeze_backbone_epochs is not None:
        cfg.train.freeze_backbone_epochs = int(args.freeze_backbone_epochs)
    if args.backbone_lr_mult is not None:
        cfg.train.backbone_lr_mult = float(args.backbone_lr_mult)
    return cfg


def remap_manifest_to_cache(df: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    """Point image/mask paths at `cache_dir` using `image_id`."""
    out = df.copy()
    if "image_id" not in out.columns:
        return out
    images, dishes, foods = [], [], []
    for rec in out.to_dict("records"):
        paths = cache_paths(Path(cache_dir), str(rec["image_id"]))
        images.append(str(paths["image_path"]))
        dishes.append(str(paths["dish_mask_path"]))
        foods.append(str(paths["food_mask_path"]))
    out["image_path"] = images
    out["dish_mask_path"] = dishes
    out["food_mask_path"] = foods
    return out


def build_exp015_model(cfg, classes, *, pretrained: bool) -> FastMultiViewVolumeNet:
    backbone = str(cfg.volume.backbone)
    crop = int(cfg.preprocess.img_size)
    assert_backbone_size(backbone, crop)
    model = FastMultiViewVolumeNet(
        n_foods=classes.n_foods,
        n_plates=classes.n_plates,
        n_geo=n_geo_for(cfg),
        backbone=backbone,
        pretrained=False,
        embed_dim=int(cfg.volume.embed_dim),
        geo_hidden=int(cfg.volume.geo_hidden),
        class_embed_dim=int(cfg.volume.class_embed_dim),
        attn_hidden=int(cfg.volume.get("attn_hidden", 128)),
        dropout=float(cfg.volume.dropout),
        class_dropout=float(cfg.volume.class_dropout),
        volume_scale_ml=float(cfg.volume.volume_scale_ml),
        in_chans=5,
    )
    model.backbone = create_5ch_backbone(
        backbone, pretrained=pretrained, in_chans=5, img_size=crop,
    )
    if bool(cfg.train.get("grad_checkpoint", False)):
        enable_grad_checkpointing(model.backbone)
    return model


def set_backbone_trainable(model: FastMultiViewVolumeNet, trainable: bool) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = bool(trainable)


def optimizer_steps_for_epoch(n_batches: int, grad_accum: int) -> int:
    grad_accum = max(int(grad_accum), 1)
    if n_batches <= 0:
        return 0
    return int(math.ceil(n_batches / grad_accum))


def train_one_epoch_accum(
    model,
    batches: list[dict],
    *,
    optimizer,
    scaler,
    device: torch.device,
    amp: bool,
    grad_accum: int,
    volume_scale: float,
    tcfg,
) -> dict:
    """Train on an explicit list of already-collated batches. Used by tests and smoke."""
    from .train_volume import compute_loss, run_model, to_device

    model.train()
    grad_accum = max(int(grad_accum), 1)
    optimizer.zero_grad(set_to_none=True)
    losses = []
    opt_steps = 0
    n = len(batches)
    for i, batch in enumerate(batches, start=1):
        batch = to_device(batch, device)
        out = run_model(model, batch, device, amp)
        loss, _, _ = compute_loss(model, batch, out, tcfg, volume_scale)
        scaler.scale(loss / grad_accum).backward()
        losses.append(float(loss.detach().cpu()))
        last = i == n
        if i % grad_accum == 0 or last:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 2.0)))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            opt_steps += 1
    return {
        "n_batches": n,
        "optimizer_steps": opt_steps,
        "mean_loss": float(np.mean(losses)) if losses else float("nan"),
        "grad_accum": grad_accum,
    }


def _regression_row(eval_unit, view_mode, y_true, y_pred, dish_ids, cfg, status="ok") -> dict:
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    ids = np.asarray(list(dish_ids))
    finite = np.isfinite(t) & np.isfinite(p)
    t, p, ids = t[finite], p[finite], ids[finite]
    mean_true = float(np.mean(t)) if t.size else float("nan")
    return {
        "model": MODEL_NAME,
        "eval_unit": eval_unit,
        "view_mode": view_mode,
        "n": int(t.size),
        "n_dishes": int(len(set(ids.tolist()))) if ids.size else 0,
        "mae_ml": mae(t, p) if t.size else float("nan"),
        "rmse_ml": float(np.sqrt(np.mean((p - t) ** 2))) if t.size else float("nan"),
        "mape_pct": mape(t, p) if t.size else float("nan"),
        "pct_mae": float(100.0 * mae(t, p) / mean_true) if t.size and mean_true else float("nan"),
        "bias_ml": float(np.mean(p - t)) if t.size else float("nan"),
        "r2": r2_score(t, p) if t.size else float("nan"),
        "fit_split": "train",
        "eval_split": "test",
        "volume_kind": VOLUME_KIND,
        "status": status,
        "n_geo": n_geo_for(cfg),
        "backbone": str(cfg.volume.backbone),
        "crop_size": int(cfg.preprocess.img_size),
        "depth_backend": str(cfg.volume.get("depth_backend", "dav2_small")),
    }


def run_smoke(args, cfg, classes, out_dir: Path, run_dir: Path) -> dict:
    """CPU dry-run: 5-channel stem, 384 crop forward, checkpoint. No laptop cache required."""
    seed_everything(int(args.seed))
    cfg.volume.pretrained = False
    cfg.preprocess.img_size = int(args.crop_size or cfg.preprocess.img_size or 384)
    model = build_exp015_model(cfg, classes, pretrained=False)
    stats = stem_channel_stats(model.backbone)
    model.eval()
    crop = int(cfg.preprocess.img_size)
    images = torch.zeros(1, 2, 5, crop, crop)
    geo = torch.zeros(1, 2, N_GEO_RULER_DEPTH)
    food_idx = torch.zeros(1, 2, dtype=torch.int64)
    plate_idx = torch.zeros(1, 2, dtype=torch.int64)
    view_mask = torch.ones(1, 2)
    with torch.no_grad():
        volume, *_ = model(images, geo, food_idx, plate_idx, view_mask)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "smoke_best.pt"
    save_ckpt(ckpt_path, model, cfg, classes, epoch=0, metrics={"smoke": True})
    payload = {
        "status": "ok",
        "mode": "smoke",
        "n_geo": N_GEO_RULER_DEPTH,
        "feature_names": list(RULER_DEPTH_FEATURE_NAMES),
        "backbone": str(cfg.volume.backbone),
        "crop_size": crop,
        "stem": stats,
        "volume_ml": float(volume.reshape(-1)[0]),
        "checkpoint": str(ckpt_path),
        "supported_backbones": list(SUPPORTED_BACKBONES),
        "volume_kind": VOLUME_KIND,
        "vol3_computed": False,
        "note": "Smoke uses a randomly initialised CPU net. It does not train on the v1 cache.",
    }
    _write_json(out_dir / "logs" / "smoke_status.json", payload)
    print(f"smoke ok backbone={cfg.volume.backbone} crop={crop} extra_zero={stats['extra_is_zero']}")
    return payload


def run_preflight(args, cfg, classes, out_dir: Path) -> dict:
    status_path = out_dir / "logs" / "preflight_status.json"
    device = resolve_device(args.device)
    crop = int(cfg.preprocess.img_size)
    batch = int(cfg.train.batch_size)
    views = int(cfg.volume.max_views)
    amp = bool(cfg.train.amp) and device.type == "cuda"
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
        model = build_exp015_model(cfg, classes, pretrained=False)
        model.to(device)
        model.train()
        images = torch.randint(0, 255, (batch, views, 5, crop, crop), device=device).float()
        geo = torch.zeros(batch, views, n_geo_for(cfg), device=device)
        food_idx = torch.zeros(batch, views, dtype=torch.int64, device=device)
        plate_idx = torch.zeros(batch, views, dtype=torch.int64, device=device)
        view_mask = torch.ones(batch, views, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            volume, *_ = model(images, geo, food_idx, plate_idx, view_mask)
            loss = volume.float().mean()
        loss.backward()
        payload = {
            "status": "ok",
            "fits": True,
            "device": str(device),
            "amp": amp,
            "batch_size": batch,
            "max_views": views,
            "crop_size": crop,
            "backbone": str(cfg.volume.backbone),
            "grad_checkpoint": bool(cfg.train.get("grad_checkpoint", False)),
            "peak_vram_mib": _peak_vram_mib(),
            "note": "Preflight uses a dummy batch. Official VRAM numbers need the GTX 1050.",
        }
    except RuntimeError as exc:
        payload = {
            "status": "oom_or_runtime_error",
            "fits": False,
            "error": str(exc),
            "device": str(device),
            "batch_size": batch,
            "max_views": views,
            "crop_size": crop,
            "backbone": str(cfg.volume.backbone),
            "peak_vram_mib": _peak_vram_mib(),
            "note": "Lower --batch-size, --max-views or --crop-size, or enable --grad-checkpoint.",
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()
    _write_json(status_path, payload)
    print(f"preflight fits={payload.get('fits')} peak_vram_mib={payload.get('peak_vram_mib')}")
    return payload


def _load_train_frame(cfg, classes, cache_dir: Path) -> pd.DataFrame | None:
    manifest = cfg.paths.manifest
    try:
        df = load_training_manifest(
            manifest, classes, check_files=False,
            cache_dir=cache_dir, volume_target=str(cfg.volume.get("target", "vol1_visual_ml")),
            purpose="volume",
        )
    except Exception:
        return None
    if df is None or df.empty:
        return None
    return remap_manifest_to_cache(df, cache_dir)


def _dataset_common(cfg, args) -> dict:
    depth_cache = Path(args.depth_dir) if args.depth_dir else resolve_path(cfg.paths.depth_cache)
    depth_backend = str(args.depth_backend or cfg.volume.get("depth_backend", "dav2_small"))
    dishes = Path(args.dishes)
    return dict(
        img_size=int(cfg.preprocess.img_size),
        max_views=int(cfg.volume.max_views),
        crop_pad=float(cfg.preprocess.crop_pad),
        mask_threshold=int(cfg.preprocess.mask_threshold),
        use_cache=bool(cfg.train.get("cache_in_ram", False)),
        use_plate_ruler=True,
        dishes_csv=dishes,
        use_depth_features=True,
        depth_cache=depth_cache,
        depth_backend=depth_backend,
    )


def run_train(args, cfg, classes, out_dir: Path, run_dir: Path) -> dict:
    status_path = out_dir / "logs" / "train_status.json"
    cache_dir = Path(args.cache_dir) if args.cache_dir else resolve_path(cfg.paths.cache_dir)
    depth_dir = Path(args.depth_dir) if args.depth_dir else resolve_path(cfg.paths.depth_cache)
    depth_backend = str(args.depth_backend or cfg.volume.get("depth_backend", "dav2_small"))
    missing = []
    if not cache_dir.is_dir():
        missing.append(str(cache_dir))
    if not (depth_dir / depth_backend).is_dir() and not (depth_dir / f"{depth_backend}_1024").is_dir():
        # EXP-014 may store higher-res maps as `<backend>_<size>`.
        missing.append(str(depth_dir / depth_backend))
    df = _load_train_frame(cfg, classes, cache_dir)
    if df is None:
        missing.append("training manifest / cache join")
    if missing:
        payload = {
            "status": "missing_laptop_files",
            "missing": missing,
            "note": "EXP-015 training needs the v1 cache, depth maps and manifest. No metric is invented.",
        }
        _write_json(status_path, payload)
        print("train skipped: laptop cache missing")
        return payload

    from .data.dataset import assert_no_leakage
    from .train_volume import compute_loss, run_model, to_device

    assert_no_leakage(df)
    device = resolve_device(args.device)
    amp = bool(cfg.train.amp) and device.type == "cuda"
    seed_everything(int(args.seed))
    pretrained = bool(cfg.volume.get("pretrained", True)) and not args.smoke_test
    model = build_exp015_model(cfg, classes, pretrained=pretrained)
    common = _dataset_common(cfg, args)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    train_ds = MultiViewVolumeDataset(train_df, mode="random", p_single=float(cfg.volume.p_single_view),
                                      augment=True, **common)
    geo = train_ds.all_features()
    model.set_geo_stats(geo.mean(0), geo.std(0))
    model.to(device)
    opt = torch.optim.AdamW(
        param_groups(model, float(cfg.train.lr), float(cfg.train.weight_decay), float(cfg.train.backbone_lr_mult)),
        lr=float(cfg.train.lr),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    epochs = int(cfg.train.epochs)
    batch_size = int(cfg.train.batch_size)
    grad_accum = int(cfg.train.get("grad_accum", 1) or 1)
    freeze_epochs = int(cfg.train.get("freeze_backbone_epochs", 0) or 0)
    history = []
    best = float("inf")
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        set_backbone_trainable(model, epoch > freeze_epochs)
        model.train()
        order = np.random.permutation(len(train_ds))
        batches = []
        epoch_loss = []
        opt.zero_grad(set_to_none=True)
        pending = 0
        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            items = [train_ds[int(i)] for i in idxs]
            batch = torch.utils.data.default_collate(items)
            batch = to_device(batch, device)
            out = run_model(model, batch, device, amp)
            loss, _, _ = compute_loss(model, batch, out, cfg.train, float(cfg.volume.volume_scale_ml))
            scaler.scale(loss / grad_accum).backward()
            epoch_loss.append(float(loss.detach().cpu()))
            pending += 1
            last = start + batch_size >= len(order)
            if pending >= grad_accum or last:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                pending = 0
        val_mae = float("nan")
        if len(val_df):
            val_ds = MultiViewVolumeDataset(val_df, mode="all", **common)
            val_mae = _eval_dish_mae(model, val_ds, val_df, device, amp, common)
        rec = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_loss)) if epoch_loss else float("nan"),
            "val_mae_ml": val_mae,
            "volume_kind": VOLUME_KIND,
        }
        history.append(rec)
        print(f"[{epoch:3d}] loss {rec['train_loss']:.4f} | val MAE {val_mae}")
        save_ckpt(run_dir / "last.pt", model, cfg, classes, epoch, rec)
        score = val_mae if math.isfinite(val_mae) else rec["train_loss"]
        if score < best:
            best = score
            save_ckpt(run_dir / "best.pt", model, cfg, classes, epoch, rec)

    write_exp015_csv(out_dir / "data" / "training_curve.csv", pd.DataFrame(history), CURVE_COLS)
    payload = {
        "status": "ok" if (run_dir / "best.pt").is_file() else "train_finished_without_best",
        "run_dir": str(run_dir),
        "n_geo": n_geo_for(cfg),
        "backbone": str(cfg.volume.backbone),
        "crop_size": int(cfg.preprocess.img_size),
        "epochs": epochs,
        "best_val_mae_ml": best,
        "volume_kind": VOLUME_KIND,
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_mib": _peak_vram_mib(),
    }
    _write_json(status_path, payload)
    return payload


def _eval_dish_mae(model, dataset, df, device, amp, common) -> float:
    model.eval()
    preds, trues = [], []
    plans = dish_view_plans(df, max_views=int(common["max_views"]), seed=42, n_random_subsets=0)
    primary = {p["dish_id"]: p for p in plans if p["view_mode"] == "primary_evenly_spaced"}
    helper = MultiViewVolumeDataset(df, mode="single", **common)
    index_by_image = {str(df.iloc[i]["image_id"]): i for i in range(len(df))}
    n_geo = helper.n_geo
    img_size = int(common["img_size"])
    max_views = int(common["max_views"])
    with torch.no_grad():
        for dish_id, meta in df.groupby("dish_id", sort=True):
            plan = primary[str(dish_id)]
            view_indices = [index_by_image[i] for i in plan["image_ids"] if i in index_by_image]
            images = np.zeros((1, max_views, 5, img_size, img_size), np.uint8)
            geo = np.zeros((1, max_views, n_geo), np.float32)
            view_mask = np.zeros((1, max_views), np.float32)
            food_idx = np.zeros((1, max_views), np.int64)
            plate_idx = np.zeros((1, max_views), np.int64)
            for j, idx in enumerate(view_indices[:max_views]):
                crop, feats = helper.view(idx)
                images[0, j] = crop.transpose(2, 0, 1)
                geo[0, j] = feats
                view_mask[0, j] = 1.0
                rec = df.iloc[idx]
                food_idx[0, j] = int(rec["food_idx"])
                plate_idx[0, j] = int(rec["plate_idx"])
            volume, *_ = model(
                torch.from_numpy(images).to(device),
                torch.from_numpy(geo).to(device),
                torch.from_numpy(food_idx).to(device),
                torch.from_numpy(plate_idx).to(device),
                torch.from_numpy(view_mask).to(device),
            )
            preds.append(float(volume.reshape(-1)[0].detach().cpu()))
            trues.append(float(meta["volume_ml"].iloc[0]))
    return mae(trues, preds) if trues else float("nan")


def run_eval(args, cfg, classes, out_dir: Path, run_dir: Path) -> dict:
    status_path = out_dir / "logs" / "eval_status.json"
    ckpt_path = Path(args.ckpt) if args.ckpt else (run_dir / "best.pt")
    manifest_path = Path(args.manifest)
    cache_dir = Path(args.cache_dir) if args.cache_dir else resolve_path(cfg.paths.cache_dir)
    if not ckpt_path.is_file() or not manifest_path.is_file():
        payload = {
            "status": "missing_laptop_files",
            "checkpoint": str(ckpt_path),
            "manifest": str(manifest_path),
            "note": "Eval needs best.pt and a split manifest. No metric is invented.",
        }
        _write_json(status_path, payload)
        print("eval skipped: checkpoint or manifest missing")
        return payload

    device = resolve_device(args.device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(ckpt)
    model.to(device)
    model.eval()
    n_geo = int(model.geo_mean.numel())
    df = load_eval_manifest(manifest_path, classes, split="test")
    df = remap_manifest_to_cache(df, cache_dir)
    if df.empty:
        payload = {"status": "empty_split"}
        _write_json(status_path, payload)
        return payload

    common = _dataset_common(cfg, args)
    common["img_size"] = int(ckpt.get("img_size", cfg.preprocess.img_size))
    common["max_views"] = int(ckpt.get("max_views", cfg.volume.max_views))
    amp = bool(cfg.train.amp) and device.type == "cuda"
    k1_ds = MultiViewVolumeDataset(df, mode="single", **common)
    k1_true, k1_pred, k1_ids = [], [], []
    model.eval()
    with torch.no_grad():
        for i in range(len(k1_ds)):
            item = k1_ds[i]
            batch = {k: v.unsqueeze(0).to(device) for k, v in item.items() if k in {
                "images", "geo", "food_idx", "plate_idx", "view_mask",
            }}
            volume, *_ = model(batch["images"], batch["geo"], batch["food_idx"], batch["plate_idx"], batch["view_mask"])
            k1_pred.append(float(volume.reshape(-1)[0].detach().cpu()))
            row = df.iloc[k1_ds.items[i][1][0]]
            k1_true.append(float(row["volume_ml"]))
            k1_ids.append(str(row["dish_id"]))

    plans = dish_view_plans(df, max_views=int(common["max_views"]), seed=int(args.seed), n_random_subsets=0)
    primary = {p["dish_id"]: p for p in plans if p["view_mode"] == "primary_evenly_spaced"}
    helper = MultiViewVolumeDataset(df, mode="single", **common)
    index_by_image = {str(df.iloc[i]["image_id"]): i for i in range(len(df))}
    dish_true, dish_pred, dish_ids = [], [], []
    per_dish_rows = []
    img_size = int(common["img_size"])
    max_views = int(common["max_views"])
    with torch.no_grad():
        for dish_id, meta in df.groupby("dish_id", sort=True):
            plan = primary[str(dish_id)]
            view_indices = [index_by_image[i] for i in plan["image_ids"] if i in index_by_image]
            images = np.zeros((1, max_views, 5, img_size, img_size), np.uint8)
            geo = np.zeros((1, max_views, n_geo), np.float32)
            view_mask = np.zeros((1, max_views), np.float32)
            food_idx = np.zeros((1, max_views), np.int64)
            plate_idx = np.zeros((1, max_views), np.int64)
            for j, idx in enumerate(view_indices[:max_views]):
                crop, feats = helper.view(idx)
                images[0, j] = crop.transpose(2, 0, 1)
                geo[0, j] = feats
                view_mask[0, j] = 1.0
                rec = df.iloc[idx]
                food_idx[0, j] = int(rec["food_idx"])
                plate_idx[0, j] = int(rec["plate_idx"])
            volume, *_ = model(
                torch.from_numpy(images).to(device),
                torch.from_numpy(geo).to(device),
                torch.from_numpy(food_idx).to(device),
                torch.from_numpy(plate_idx).to(device),
                torch.from_numpy(view_mask).to(device),
            )
            pred = float(volume.reshape(-1)[0].detach().cpu())
            true = float(meta["volume_ml"].iloc[0])
            dish_true.append(true)
            dish_pred.append(pred)
            dish_ids.append(str(dish_id))
            per_dish_rows.append({
                "model": MODEL_NAME,
                "dish_id": str(dish_id),
                "food_class": str(meta["food_class"].iloc[0]),
                "plate_type": str(meta["plate_type"].iloc[0]),
                "n_images": int(len(meta)),
                "true_vol1_ml": true,
                "pred_ml": pred,
                "err_ml": pred - true,
                "abs_err_ml": abs(pred - true),
                "eval_unit": "dish",
                "view_mode": "primary_evenly_spaced",
                "volume_kind": VOLUME_KIND,
                "n_geo": n_geo,
                "backbone": str(cfg.volume.backbone),
                "crop_size": img_size,
            })

    summary_rows = [
        _regression_row("image", "k1", k1_true, k1_pred, k1_ids, cfg),
        _regression_row("dish", "primary_evenly_spaced", dish_true, dish_pred, dish_ids, cfg),
    ]
    write_exp015_csv(out_dir / "data" / "neural_stage2_summary.csv", pd.DataFrame(summary_rows), SUMMARY_COLS)
    write_exp015_csv(out_dir / "data" / "neural_stage2_per_dish.csv", pd.DataFrame(per_dish_rows), PER_DISH_COLS)

    paired_payload = None
    baseline_path = Path(args.exp011_per_dish) if args.exp011_per_dish else EXP011_PER_DISH
    if baseline_path.is_file() and per_dish_rows:
        baseline = pd.read_csv(baseline_path)
        stats = paired_dish_comparison(baseline, pd.DataFrame(per_dish_rows), seed=int(args.seed), n_boot=int(args.n_boot))
        paired_payload = {k: v for k, v in stats.items() if k != "paired"}
        write_exp015_csv(
            out_dir / "data" / "paired_vs_exp011.csv",
            pd.DataFrame([{
                "model": MODEL_NAME,
                "baseline_model": "exp011_neural_ruler_depth",
                "eval_unit": "dish",
                "view_mode": "primary_evenly_spaced",
                **{k: paired_payload[k] for k in (
                    "n_dishes", "n_candidate_better", "n_candidate_worse", "n_tie",
                    "mean_abs_err_diff_ml", "boot95_lo_ml", "boot95_hi_ml",
                    "bootstrap_n", "bootstrap_seed", "sign_test_p_two_sided", "wilcoxon_p_two_sided",
                )},
                "volume_kind": VOLUME_KIND,
            }]),
            PAIRED_COLS,
        )

    payload = {
        "status": "ok",
        "n_geo": n_geo,
        "k1_mae_ml": summary_rows[0]["mae_ml"],
        "primary_mae_ml": summary_rows[1]["mae_ml"],
        "paired_vs_exp011": paired_payload,
        "volume_kind": VOLUME_KIND,
        "vol3_computed": False,
        "checkpoint": str(ckpt_path),
        "exp011_committed_primary_mae_ml": EXP011_PRIMARY_MAE_ML,
    }
    _write_json(status_path, payload)
    return payload


def run_cv(args, cfg, classes, out_dir: Path) -> dict:
    """Optional grouped k-fold. Each fold retrains; skipped when laptop files are missing."""
    status_path = out_dir / "logs" / "cv_status.json"
    cache_dir = Path(args.cache_dir) if args.cache_dir else resolve_path(cfg.paths.cache_dir)
    df = _load_train_frame(cfg, classes, cache_dir)
    splits_path = Path(args.splits)
    if df is None or not splits_path.is_file():
        payload = {
            "status": "missing_laptop_files",
            "note": "CV needs the v1 cache, depth maps, manifest and splits.csv. No metric is invented.",
        }
        _write_json(status_path, payload)
        print("cv skipped: laptop files missing")
        return payload
    splits = load_splits(splits_path)
    folds = cv_fold_ids(splits)
    if args.cv_folds:
        folds = folds[: int(args.cv_folds)]
    rows = []
    original_epochs = int(cfg.train.epochs)
    for fold in folds:
        fold_df = assign_manifest_cv_split(df, splits, fold)
        fold_args = argparse.Namespace(**vars(args))
        fold_dir = Path(args.run_dir) / f"cv_fold_{fold}"
        # Train on this fold by writing a temporary split manifest.
        tmp_manifest = out_dir / "logs" / f"cv_fold_{fold}_manifest.csv"
        fold_df.to_csv(tmp_manifest, index=False)
        # Reuse run_train by pointing the joined frame through cache; run_train reloads
        # from the v1 manifest, so CV uses an internal loop instead.
        rows.append(_train_eval_fold(fold_args, cfg, classes, fold_df, fold, fold_dir, args.device))
    cfg.train.epochs = original_epochs
    write_exp015_csv(out_dir / "data" / "cv_fold_metrics.csv", pd.DataFrame(rows), CV_COLS)
    maes = [r["mae_ml"] for r in rows if np.isfinite(r.get("mae_ml", float("nan")))]
    payload = {
        "status": "ok" if rows else "empty",
        "n_folds": len(rows),
        "mean_mae_ml": float(np.mean(maes)) if maes else float("nan"),
        "std_mae_ml": float(np.std(maes, ddof=1)) if len(maes) > 1 else float("nan"),
        "volume_kind": VOLUME_KIND,
    }
    _write_json(status_path, payload)
    return payload


def _train_eval_fold(args, cfg, classes, fold_df, fold, run_dir, device_name) -> dict:
    """Train one CV fold on `fold_df` (`split` already train/test) and score held-out dishes."""
    from .data.dataset import assert_no_leakage
    from .train_volume import compute_loss, run_model, to_device

    assert_no_leakage(fold_df)
    device = resolve_device(device_name)
    amp = bool(cfg.train.amp) and device.type == "cuda"
    seed_everything(int(args.seed) + int(fold))
    model = build_exp015_model(cfg, classes, pretrained=bool(cfg.volume.get("pretrained", True)) and not args.smoke_test)
    common = _dataset_common(cfg, args)
    train_df = fold_df[fold_df["split"] == "train"]
    test_df = fold_df[fold_df["split"] == "test"]
    train_ds = MultiViewVolumeDataset(train_df, mode="random", p_single=float(cfg.volume.p_single_view),
                                      augment=True, **common)
    geo = train_ds.all_features()
    model.set_geo_stats(geo.mean(0), geo.std(0))
    model.to(device)
    opt = torch.optim.AdamW(
        param_groups(model, float(cfg.train.lr), float(cfg.train.weight_decay), float(cfg.train.backbone_lr_mult)),
        lr=float(cfg.train.lr),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    epochs = 1 if args.smoke_test else int(cfg.train.epochs)
    batch_size = int(cfg.train.batch_size)
    grad_accum = int(cfg.train.get("grad_accum", 1) or 1)
    run_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        set_backbone_trainable(model, epoch > int(cfg.train.get("freeze_backbone_epochs", 0) or 0))
        model.train()
        order = np.random.permutation(len(train_ds))
        pending = 0
        opt.zero_grad(set_to_none=True)
        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            batch = torch.utils.data.default_collate([train_ds[int(i)] for i in idxs])
            batch = to_device(batch, device)
            out = run_model(model, batch, device, amp)
            loss, _, _ = compute_loss(model, batch, out, cfg.train, float(cfg.volume.volume_scale_ml))
            scaler.scale(loss / grad_accum).backward()
            pending += 1
            last = start + batch_size >= len(order)
            if pending >= grad_accum or last:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                pending = 0
    test_ds = MultiViewVolumeDataset(test_df, mode="all", **common)
    mae_ml = _eval_dish_mae(model, test_ds, test_df, device, amp, common)
    # RMSE / MAPE / bias / R² from the same dish predictions.
    preds, trues = [], []
    helper = MultiViewVolumeDataset(test_df, mode="single", **common)
    plans = dish_view_plans(test_df, max_views=int(common["max_views"]), seed=int(args.seed), n_random_subsets=0)
    primary = {p["dish_id"]: p for p in plans if p["view_mode"] == "primary_evenly_spaced"}
    index_by_image = {str(test_df.iloc[i]["image_id"]): i for i in range(len(test_df))}
    model.eval()
    with torch.no_grad():
        for dish_id, meta in test_df.groupby("dish_id", sort=True):
            plan = primary[str(dish_id)]
            view_indices = [index_by_image[i] for i in plan["image_ids"] if i in index_by_image]
            V, S = int(common["max_views"]), int(common["img_size"])
            images = np.zeros((1, V, 5, S, S), np.uint8)
            geo_b = np.zeros((1, V, helper.n_geo), np.float32)
            view_mask = np.zeros((1, V), np.float32)
            food_idx = np.zeros((1, V), np.int64)
            plate_idx = np.zeros((1, V), np.int64)
            for j, idx in enumerate(view_indices[:V]):
                crop, feats = helper.view(idx)
                images[0, j] = crop.transpose(2, 0, 1)
                geo_b[0, j] = feats
                view_mask[0, j] = 1.0
                rec = test_df.iloc[idx]
                food_idx[0, j] = int(rec["food_idx"])
                plate_idx[0, j] = int(rec["plate_idx"])
            volume, *_ = model(
                torch.from_numpy(images).to(device),
                torch.from_numpy(geo_b).to(device),
                torch.from_numpy(food_idx).to(device),
                torch.from_numpy(plate_idx).to(device),
                torch.from_numpy(view_mask).to(device),
            )
            preds.append(float(volume.reshape(-1)[0].detach().cpu()))
            trues.append(float(meta["volume_ml"].iloc[0]))
    t = np.asarray(trues, dtype=np.float64)
    p = np.asarray(preds, dtype=np.float64)
    return {
        "fold": int(fold),
        "n_train_dishes": int(train_df["dish_id"].nunique()),
        "n_held_out_dishes": int(test_df["dish_id"].nunique()),
        "mae_ml": mae(t, p) if t.size else float("nan"),
        "rmse_ml": float(np.sqrt(np.mean((p - t) ** 2))) if t.size else float("nan"),
        "mape_pct": mape(t, p) if t.size else float("nan"),
        "bias_ml": float(np.mean(p - t)) if t.size else float("nan"),
        "r2": r2_score(t, p) if t.size else float("nan"),
        "volume_kind": VOLUME_KIND,
        "backbone": str(cfg.volume.backbone),
        "crop_size": int(cfg.preprocess.img_size),
    }


def run_export(args, cfg, classes, out_dir: Path, run_dir: Path) -> dict:
    status_path = out_dir / "logs" / "export_status.json"
    ckpt_path = Path(args.ckpt) if args.ckpt else (run_dir / "best.pt")
    if args.mode == "smoke":
        ckpt_path = run_dir / "smoke_best.pt"
    if not ckpt_path.is_file():
        payload = {"status": "missing_checkpoint", "checkpoint": str(ckpt_path)}
        _write_json(status_path, payload)
        return payload
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(ckpt)
    n_geo = int(model.geo_mean.numel())
    onnx_path = Path(args.onnx) if args.onnx else (ckpt_path.parent / "volume_net.onnx")
    img_size = int(ckpt.get("img_size", cfg.preprocess.img_size))
    export_onnx(model, onnx_path, img_size=img_size, opset=int(cfg.export.opset) if hasattr(cfg, "export") else 17)
    parity = run_onnx_parity_guard(model, onnx_path, expected_n_geo=n_geo, img_size=img_size)
    payload = {
        "status": parity["status"],
        "checkpoint": str(ckpt_path),
        "onnx": str(onnx_path),
        "n_geo": n_geo,
        "img_size": img_size,
        "onnx_geo_dim": parity["onnx_geo_dim"],
        "max_abs_diff": parity["max_abs_diff"],
        "volume_kind": VOLUME_KIND,
    }
    _write_json(status_path, payload)
    return payload


def generate_figures(out_dir: Path) -> list[Path]:
    scripts = PROJECT_ROOT / "scripts" / "report"
    sys.path.insert(0, str(scripts))
    from exp015_figures import generate_figures as _generate  # noqa: WPS433
    return _generate(out_dir)


def collect_meta(args, t0: float, device, parts: dict, cfg) -> dict:
    now_utc = datetime.now(timezone.utc)
    tehran_dt = datetime.fromtimestamp(now_utc.timestamp() + TEHRAN_OFFSET_HOURS * 3600, tz=timezone.utc)
    facts = read_host_facts()
    versions = {"python": sys.version.split()[0], "torch": torch.__version__}
    try:
        import timm
        versions["timm"] = timm.__version__
    except Exception:
        versions["timm"] = "unavailable"
    return {
        "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "generated_at_asia_tehran": tehran_dt.strftime("%Y-%m-%d %H:%M:%S") + " (Asia/Tehran, UTC+3:30)",
        "git_commit": facts.get("git_commit"),
        "hostname": facts.get("hostname"),
        "cpu_governor": facts.get("cpu_governor"),
        "power_mode": facts.get("power_mode"),
        "loadavg": facts.get("loadavg"),
        "device": str(device),
        "gpu": read_gpu(),
        "versions": versions,
        "seed": int(args.seed),
        "mode": args.mode,
        "flags": {k: _jsonable(v) for k, v in vars(args).items()},
        "volume_kind": VOLUME_KIND,
        "volume_note": VOLUME_NOTE,
        "vol3_computed": False,
        "n_geo": n_geo_for(cfg),
        "feature_names": list(geo_feature_names(cfg)),
        "backbone": str(cfg.volume.backbone),
        "crop_size": int(cfg.preprocess.img_size),
        "parts": parts,
        "wall_clock_s": float(time.perf_counter() - t0),
        "train_config": str(DEFAULT_CONFIG),
        "run_dir": str(DEFAULT_RUN_DIR),
        "geo14": list(FEATURE_NAMES),
        "metric21": list(METRIC_FEATURE_NAMES),
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="smoke",
                    choices=("smoke", "preflight", "train", "eval", "export", "cv", "figures", "all"))
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--max-views", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--crop-size", type=int, default=0)
    ap.add_argument("--backbone", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--depth-dir", default="")
    ap.add_argument("--depth-backend", default="")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--cv-folds", type=int, default=0)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    ap.add_argument("--dishes", default=str(DEFAULT_DISHES))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--splits", default=str(PROJECT_ROOT / "data_manifest" / "splits.csv"))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--onnx", default="")
    ap.add_argument("--exp011-per-dish", default=str(EXP011_PER_DISH))
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--freeze-backbone-epochs", type=int, default=None)
    ap.add_argument("--backbone-lr-mult", type=float, default=None)
    return ap.parse_args(argv)


def run(argv=None) -> Path:
    args = argv if isinstance(argv, argparse.Namespace) else parse_args(argv)
    if getattr(args, "smoke_test", False) and args.mode == "smoke":
        args.mode = "smoke"
    t0 = time.perf_counter()
    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)
    classes = class_space(cfg)
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = (Path.cwd() / run_dir).resolve()
    for name in ("data", "logs", "figures"):
        (out_dir / name).mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    args.dishes = str(_resolve_cli_path(args.dishes) or args.dishes)
    args.manifest = str(_resolve_cli_path(args.manifest) or args.manifest)
    args.config = str(_resolve_cli_path(args.config) or args.config)
    args.splits = str(_resolve_cli_path(args.splits) or args.splits)
    if args.cache_dir:
        args.cache_dir = str(_resolve_cli_path(args.cache_dir) or args.cache_dir)
    if args.depth_dir:
        args.depth_dir = str(_resolve_cli_path(args.depth_dir) or args.depth_dir)

    print(VOLUME_NOTE)
    print(
        f"EXP-015 mode={args.mode} device={device} backbone={cfg.volume.backbone} "
        f"crop={cfg.preprocess.img_size} n_geo={n_geo_for(cfg)}"
    )
    if n_geo_for(cfg) != N_GEO_RULER_DEPTH:
        raise ValueError(f"EXP-015 config must yield n_geo=48, got {n_geo_for(cfg)}")

    parts: dict = {}
    if args.mode == "smoke" or args.smoke_test:
        parts["smoke"] = run_smoke(args, cfg, classes, out_dir, run_dir)
    if args.mode in {"preflight", "all"}:
        parts["preflight"] = run_preflight(args, cfg, classes, out_dir)
    if args.mode in {"train", "all"}:
        parts["train"] = run_train(args, cfg, classes, out_dir, run_dir)
    if args.mode in {"eval", "all"}:
        parts["eval"] = run_eval(args, cfg, classes, out_dir, run_dir)
    if args.mode in {"export", "all"}:
        parts["export"] = run_export(args, cfg, classes, out_dir, run_dir)
    if args.mode == "cv":
        parts["cv"] = run_cv(args, cfg, classes, out_dir)
    if args.charts or args.mode in {"figures", "all"}:
        parts["charts"] = [str(p) for p in generate_figures(out_dir)]

    meta = collect_meta(args, t0, device, parts, cfg)
    _write_json(out_dir / "logs" / "exp015_meta.json", meta)
    print(f"wrote {out_dir} in {meta['wall_clock_s']:.1f} s")
    return out_dir


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
