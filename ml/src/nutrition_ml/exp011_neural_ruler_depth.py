"""EXP-011 neural Stage 2 with plate-ruler + depth height features (n_geo=48).

    python -m nutrition_ml.exp011_neural_ruler_depth --mode smoke --device cpu --seed 42
    python -m nutrition_ml.exp011_neural_ruler_depth --mode train --device auto --seed 42
    python -m nutrition_ml.exp011_neural_ruler_depth --mode eval --charts --device auto --seed 42
    python -m nutrition_ml.exp011_neural_ruler_depth --mode export --device cpu --seed 42

The geometric vector is `geo14 + metric21 + depth13 = 48`. Food/plate one-hot ids are
not concatenated. Existing `n_geo=14` and `n_geo=35` checkpoints stay valid.

Volume numbers are visual volume (`vol1_visual_ml`). Real volume (`vol3`) is evaluated
separately by `ml/scripts/experiments/diagnose_ghormeh_and_vol3.py`.
Public CSVs keep an allowlist of columns. Private Excel fields and image paths are never written.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import PROJECT_ROOT, class_space, load_config, resolve_path
from .data.dataset import MultiViewVolumeDataset
from .depth_features import DEPTH_FEATURE_NAMES
from .eval_baselines import (
    DEFAULT_MANIFEST,
    PRIVATE_COLUMNS,
    VOLUME_KIND,
    VOLUME_NOTE,
    dish_view_plans,
    load_eval_manifest,
    mae,
    onnx_geo_input_dim,
    r2_score,
    resolve_device,
    write_public_csv,
)
from .export import check_parity, export_onnx
from .exp009_plate_ruler import camera_angle_label
from .geometry import FEATURE_NAMES, N_GEO
from .models.volume_net import FastMultiViewVolumeNet, model_from_checkpoint
from .plate_ruler import DEFAULT_DISHES, METRIC_FEATURE_NAMES
from .queue.provenance import read_host_facts
from .train_volume import geo_feature_names, n_geo_for, save_ckpt, use_depth_features, use_plate_ruler

REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_OUT_DIR = REPO_ROOT / "report" / "experiments" / "EXP-011_neural_ruler_depth"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "volume_v3_ruler_depth.yaml"
DEFAULT_RUN_DIR = PROJECT_ROOT / "runs" / "volume" / "exp011_ruler_depth"
TEHRAN_OFFSET_HOURS = 3.5
N_GEO_V1 = 14
N_GEO_RULER = 35
N_GEO_RULER_DEPTH = 48
RULER_DEPTH_FEATURE_NAMES: tuple[str, ...] = tuple(FEATURE_NAMES) + tuple(METRIC_FEATURE_NAMES) + tuple(DEPTH_FEATURE_NAMES)

# Copied from committed CSVs; never retyped from memory as new measurements.
EXP007_NEURAL_DISH_MAE_ML = 30.165835293856535
EXP009_NEURAL_DISH_MAE_ML = 29.654556274414062
EXP009_RIDGE_DISH_MAE_ML = 28.024979331276633
EXP010_RIDGE_DISH_MAE_ML = 25.397233096036043

SUMMARY_COLS = (
    "model", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2",
    "fit_split", "eval_split", "volume_kind", "status", "n_geo",
)
PER_FOOD_COLS = (
    "model", "food_class", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2", "volume_kind", "n_geo",
)
PER_DISH_COLS = (
    "model", "dish_id", "food_class", "plate_type", "n_images",
    "true_vol1_ml", "pred_ml", "err_ml", "abs_err_ml",
    "eval_unit", "view_mode", "volume_kind", "n_geo",
)
BY_ANGLE_COLS = (
    "model", "camera_angle", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2",
    "eval_unit", "view_mode", "volume_kind", "n_geo",
)
COMPARE_COLS = (
    "model", "source", "n_geo", "eval_unit", "view_mode",
    "mae_ml", "volume_kind", "note",
)
CURVE_COLS = (
    "epoch", "train_loss", "val_mae_ml", "val_pct_mae", "volume_kind",
)
PATH_COLUMNS = frozenset({
    "image_path", "dish_mask_path", "food_mask_path", "rel_path",
    "raw_counterpart_rel_path", "container_mask_path",
})
MODEL_NAME = "exp011_neural_ruler_depth"


def concat_geo_ruler_depth(geo: np.ndarray, metric: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Concatenate geo14 + metric21 + depth13 in the EXP-010 Ridge order."""
    geo = np.asarray(geo, dtype=np.float32).reshape(-1)
    metric = np.asarray(metric, dtype=np.float32).reshape(-1)
    depth = np.asarray(depth, dtype=np.float32).reshape(-1)
    if geo.shape != (N_GEO,) or metric.shape != (len(METRIC_FEATURE_NAMES),) or depth.shape != (len(DEPTH_FEATURE_NAMES),):
        raise ValueError(
            f"expected geo {(N_GEO,)}, metric {(len(METRIC_FEATURE_NAMES),)}, "
            f"depth {(len(DEPTH_FEATURE_NAMES),)}; got {geo.shape}, {metric.shape}, {depth.shape}"
        )
    vec = np.concatenate([geo, metric, depth]).astype(np.float32)
    if vec.shape != (N_GEO_RULER_DEPTH,):
        raise ValueError(f"ruler+depth vector must have length {N_GEO_RULER_DEPTH}, got {vec.shape}")
    return vec


def onnx_n_geo_mismatch_reason(session, *, expected_n_geo: int) -> str | None:
    """Return a reason string when the ONNX `geo` width disagrees with `expected_n_geo`."""
    onnx_n_geo = onnx_geo_input_dim(session)
    if onnx_n_geo is None:
        return f"ONNX geo input dimension is missing or dynamic; expected n_geo={int(expected_n_geo)}"
    if int(onnx_n_geo) != int(expected_n_geo):
        return (
            f"ONNX geo dim {int(onnx_n_geo)} does not match expected n_geo {int(expected_n_geo)}"
        )
    return None


def run_onnx_parity_guard(model, onnx_path: str | Path, *, expected_n_geo: int, img_size: int = 224) -> dict:
    """Export-time guard: ONNX geo width must equal expected_n_geo and match PyTorch."""
    import onnxruntime as ort

    model_n_geo = int(model.geo_mean.numel())
    if model_n_geo != int(expected_n_geo):
        raise ValueError(f"checkpoint n_geo {model_n_geo} does not match expected n_geo {int(expected_n_geo)}")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    mismatch = onnx_n_geo_mismatch_reason(sess, expected_n_geo=int(expected_n_geo))
    if mismatch:
        raise ValueError(mismatch)
    report = check_parity(model, onnx_path, img_size=img_size)
    max_abs = max(float(row["max_abs_diff"]["volume_ml"]) for row in report) if report else float("nan")
    return {
        "n_geo": int(expected_n_geo),
        "onnx_geo_dim": onnx_geo_input_dim(sess),
        "max_abs_diff": max_abs,
        "parity": report,
        "status": "ok" if np.isfinite(max_abs) and max_abs < 1e-3 else "parity_failed",
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_exp011_csv(path: Path, df: pd.DataFrame, columns) -> Path:
    leaked = [c for c in df.columns if str(c).strip().lower() in PRIVATE_COLUMNS or c in PATH_COLUMNS]
    if leaked:
        df = df.drop(columns=leaked, errors="ignore")
    return write_public_csv(path, df, columns)


def _regression_row(eval_unit: str, view_mode: str, y_true, y_pred, dish_ids, n_geo: int,
                    status: str = "ok") -> dict:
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
        "pct_mae": float(100.0 * mae(t, p) / mean_true) if t.size and mean_true else float("nan"),
        "bias_ml": float(np.mean(p - t)) if t.size else float("nan"),
        "r2": r2_score(t, p) if t.size else float("nan"),
        "fit_split": "train",
        "eval_split": "test",
        "volume_kind": VOLUME_KIND,
        "status": status,
        "n_geo": int(n_geo),
    }


def _ensure_out_dirs(out_dir: Path) -> None:
    for name in ("data", "logs", "figures"):
        (out_dir / name).mkdir(parents=True, exist_ok=True)


def _tiny_n48_model(classes) -> FastMultiViewVolumeNet:
    return FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=N_GEO_RULER_DEPTH, pretrained=False,
        embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0, class_dropout=0.0,
        backbone="mobilenetv3_small_100",
    )


def run_smoke(args, cfg, classes, out_dir: Path, run_dir: Path) -> dict:
    """CPU dry-run: n_geo=48 forward, checkpoint, ONNX export, parity. No laptop cache required."""
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    model = _tiny_n48_model(classes)
    model.eval()
    images = torch.zeros(1, 2, 5, 32, 32)
    geo = torch.zeros(1, 2, N_GEO_RULER_DEPTH)
    food_idx = torch.zeros(1, 2, dtype=torch.int64)
    plate_idx = torch.zeros(1, 2, dtype=torch.int64)
    view_mask = torch.ones(1, 2)
    with torch.no_grad():
        volume, *_ = model(images, geo, food_idx, plate_idx, view_mask)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "smoke_best.pt"
    save_ckpt(ckpt_path, model, cfg, classes, epoch=0, metrics={"smoke": True})
    onnx_path = run_dir / "smoke_volume_net.onnx"
    export_onnx(model, onnx_path, img_size=32, opset=int(cfg.export.opset) if hasattr(cfg, "export") else 17)
    parity = run_onnx_parity_guard(model, onnx_path, expected_n_geo=N_GEO_RULER_DEPTH, img_size=32)
    payload = {
        "status": "ok",
        "mode": "smoke",
        "n_geo": N_GEO_RULER_DEPTH,
        "feature_names": list(RULER_DEPTH_FEATURE_NAMES),
        "volume_ml": float(volume.reshape(-1)[0]),
        "checkpoint": str(ckpt_path),
        "onnx": str(onnx_path),
        "onnx_geo_dim": parity["onnx_geo_dim"],
        "max_abs_diff": parity["max_abs_diff"],
        "volume_kind": VOLUME_KIND,
        "vol3_computed": False,
        "note": "Smoke uses a tiny CPU net. It does not train on the v1 cache.",
    }
    _write_json(out_dir / "logs" / "smoke_status.json", payload)
    print(f"smoke ok n_geo={N_GEO_RULER_DEPTH} max_abs_diff={parity['max_abs_diff']:.3e}")
    return payload


def run_train(args, cfg, out_dir: Path, run_dir: Path) -> dict:
    status_path = out_dir / "logs" / "train_status.json"
    cache_dir = resolve_path(cfg.paths.cache_dir) if hasattr(cfg.paths, "cache_dir") else (PROJECT_ROOT / "cache" / "v1_640")
    depth_cache = resolve_path(cfg.paths.depth_cache) if hasattr(cfg.paths, "get") and cfg.paths.get("depth_cache") else (PROJECT_ROOT / "cache" / "depth")
    missing = []
    if not Path(cache_dir).is_dir():
        missing.append(str(cache_dir))
    if not (Path(depth_cache) / str(cfg.volume.get("depth_backend", "dav2_small"))).is_dir():
        missing.append(str(Path(depth_cache) / str(cfg.volume.get("depth_backend", "dav2_small"))))
    if missing:
        payload = {
            "status": "missing_laptop_files",
            "missing": missing,
            "note": "EXP-011 training needs ml/cache/v1_640 and ml/cache/depth/dav2_small. No metric is invented.",
        }
        _write_json(status_path, payload)
        print("train skipped: laptop cache missing")
        return payload

    from .train_volume import main as train_main

    run_dir.mkdir(parents=True, exist_ok=True)
    overrides = [f"train.device={args.device if args.device != 'auto' else cfg.train.device}"]
    if args.device == "cpu":
        overrides.append("train.device=cpu")
    argv = [
        "--config", str(args.config),
        "--run-name", "exp011_ruler_depth",
        "--set", f"paths.runs_dir={PROJECT_ROOT / 'runs'}",
    ]
    for item in overrides:
        argv.extend(["--set", item])
    t0 = time.perf_counter()
    train_main(argv)
    trained = PROJECT_ROOT / "runs" / "volume" / "exp011_ruler_depth"
    payload = {
        "status": "ok" if (trained / "best.pt").is_file() else "train_finished_without_best",
        "run_dir": str(trained),
        "n_geo": n_geo_for(cfg),
        "volume_kind": VOLUME_KIND,
        "wall_clock_s": float(time.perf_counter() - t0),
        "note": "Headline test metrics come from --mode eval (primary_evenly_spaced / k1), not the trainer packing.",
    }
    _write_json(status_path, payload)
    history_path = trained / "metrics.json"
    if history_path.is_file():
        metrics = json.loads(history_path.read_text(encoding="utf-8"))
        rows = []
        for item in metrics.get("history") or []:
            val = item.get("val") or {}
            multi = (val.get("multi_view") or {}) if isinstance(val, dict) else {}
            rows.append({
                "epoch": item.get("epoch"),
                "train_loss": item.get("train_loss", item.get("loss")),
                "val_mae_ml": multi.get("mae_ml") if isinstance(multi, dict) else None,
                "val_pct_mae": multi.get("pct_mae") if isinstance(multi, dict) else None,
                "volume_kind": VOLUME_KIND,
            })
        if rows:
            write_exp011_csv(out_dir / "data" / "training_curve.csv", pd.DataFrame(rows), CURVE_COLS)
    return payload


def _load_eval_frame(manifest_path: Path, classes, split: str = "test") -> pd.DataFrame | None:
    if not manifest_path.is_file():
        return None
    df = load_eval_manifest(manifest_path, classes, split=split)
    return df


def _predict_dataset(model, dataset: MultiViewVolumeDataset, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(dataset)):
            item = dataset[i]
            batch = {k: v.unsqueeze(0).to(device) for k, v in item.items() if k in {
                "images", "geo", "food_idx", "plate_idx", "view_mask",
            }}
            volume, *_ = model(batch["images"], batch["geo"], batch["food_idx"], batch["plate_idx"], batch["view_mask"])
            preds.append(float(volume.reshape(-1)[0].detach().cpu()))
    return np.asarray(preds, dtype=np.float64)


def run_eval(args, cfg, classes, out_dir: Path, run_dir: Path) -> dict:
    status_path = out_dir / "logs" / "eval_status.json"
    ckpt_path = Path(args.ckpt) if args.ckpt else (run_dir / "best.pt")
    if not ckpt_path.is_file():
        alt = PROJECT_ROOT / "runs" / "volume" / "exp011_ruler_depth" / "best.pt"
        ckpt_path = alt if alt.is_file() else ckpt_path
    manifest_path = Path(args.manifest)
    if not ckpt_path.is_file() or not manifest_path.is_file():
        payload = {
            "status": "missing_laptop_files",
            "checkpoint": str(ckpt_path),
            "manifest": str(manifest_path),
            "note": "Eval needs best.pt and manifest_with_splits.csv. No metric is invented.",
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
    if n_geo != N_GEO_RULER_DEPTH:
        payload = {"status": "n_geo_mismatch", "checkpoint_n_geo": n_geo, "expected_n_geo": N_GEO_RULER_DEPTH}
        _write_json(status_path, payload)
        print(f"eval skipped: checkpoint n_geo {n_geo} != {N_GEO_RULER_DEPTH}")
        return payload

    df = _load_eval_frame(manifest_path, classes, split="test")
    if df is None or df.empty:
        payload = {"status": "empty_split", "manifest": str(manifest_path)}
        _write_json(status_path, payload)
        return payload

    depth_cache = Path(args.depth_cache)
    common = dict(
        img_size=int(ckpt.get("img_size", cfg.preprocess.img_size)),
        max_views=int(ckpt.get("max_views", cfg.volume.max_views)),
        crop_pad=float(ckpt.get("crop_pad", cfg.preprocess.crop_pad)),
        mask_threshold=int(ckpt.get("mask_threshold", cfg.preprocess.mask_threshold)),
        use_cache=True,
        use_plate_ruler=True,
        dishes_csv=Path(args.dishes),
        use_depth_features=True,
        depth_cache=depth_cache,
        depth_backend=str(args.backend),
    )
    k1_ds = MultiViewVolumeDataset(df, mode="single", **common)
    k1_pred = _predict_dataset(model, k1_ds, device)
    k1_true, k1_ids, k1_food, k1_angle = [], [], [], []
    for dish, views in k1_ds.items:
        row = df.iloc[views[0]]
        k1_true.append(float(row["volume_ml"]))
        k1_ids.append(str(row["dish_id"]))
        k1_food.append(str(row["food_class"]))
        k1_angle.append(camera_angle_label(str(row["image_id"])))

    plans = dish_view_plans(df, max_views=int(common["max_views"]), seed=int(args.seed), n_random_subsets=0)
    primary = {p["dish_id"]: p for p in plans if p["view_mode"] == "primary_evenly_spaced"}
    dish_true, dish_pred, dish_ids, dish_food = [], [], [], []
    per_dish_rows = []
    img_size = int(common["img_size"])
    max_views = int(common["max_views"])
    helper = MultiViewVolumeDataset(df, mode="single", **common)
    index_by_image = {str(df.iloc[i]["image_id"]): i for i in range(len(df))}

    for dish_id, meta in df.groupby("dish_id", sort=True):
        plan = primary[str(dish_id)]
        view_indices = [index_by_image[image_id] for image_id in plan["image_ids"] if image_id in index_by_image]
        V = max_views
        images = np.zeros((1, V, 5, img_size, img_size), np.uint8)
        geo = np.zeros((1, V, n_geo), np.float32)
        view_mask = np.zeros((1, V), np.float32)
        food_idx = np.zeros((1, V), np.int64)
        plate_idx = np.zeros((1, V), np.int64)
        for j, idx in enumerate(view_indices[:V]):
            crop, feats = helper.view(idx)
            images[0, j] = crop.transpose(2, 0, 1)
            geo[0, j] = feats
            view_mask[0, j] = 1.0
            rec = df.iloc[idx]
            food_idx[0, j] = int(rec["food_idx"])
            plate_idx[0, j] = int(rec["plate_idx"])
        with torch.no_grad():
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
        dish_food.append(str(meta["food_class"].iloc[0]))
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
        })

    summary_rows = [
        _regression_row("image", "k1", k1_true, k1_pred, k1_ids, n_geo),
        _regression_row("dish", "primary_evenly_spaced", dish_true, dish_pred, dish_ids, n_geo),
    ]
    per_food_rows = []
    k1_frame = pd.DataFrame({"food_class": k1_food, "dish_id": k1_ids, "true": k1_true, "pred": k1_pred, "angle": k1_angle})
    for food, part in k1_frame.groupby("food_class", sort=True):
        row = _regression_row("image", "k1", part["true"], part["pred"], part["dish_id"], n_geo)
        row["food_class"] = food
        per_food_rows.append(row)
    dish_frame = pd.DataFrame({"food_class": dish_food, "dish_id": dish_ids, "true": dish_true, "pred": dish_pred})
    for food, part in dish_frame.groupby("food_class", sort=True):
        row = _regression_row("dish", "primary_evenly_spaced", part["true"], part["pred"], part["dish_id"], n_geo)
        row["food_class"] = food
        per_food_rows.append(row)
    by_angle_rows = []
    for angle, part in k1_frame.groupby("angle", sort=True):
        row = _regression_row("image", "k1", part["true"], part["pred"], part["dish_id"], n_geo)
        row["camera_angle"] = angle
        by_angle_rows.append(row)

    write_exp011_csv(out_dir / "data" / "neural_stage2_oracle_summary.csv", pd.DataFrame(summary_rows), SUMMARY_COLS)
    write_exp011_csv(out_dir / "data" / "neural_stage2_oracle_per_food.csv", pd.DataFrame(per_food_rows), PER_FOOD_COLS)
    write_exp011_csv(out_dir / "data" / "neural_stage2_oracle_per_dish.csv", pd.DataFrame(per_dish_rows), PER_DISH_COLS)
    write_exp011_csv(out_dir / "data" / "neural_stage2_oracle_by_angle.csv", pd.DataFrame(by_angle_rows), BY_ANGLE_COLS)

    dish_mae = summary_rows[1]["mae_ml"]
    compare_rows = [
        {"model": "EXP-007 v1 Stage 2", "source": "committed EXP-007", "n_geo": 14,
         "eval_unit": "dish", "view_mode": "primary_evenly_spaced",
         "mae_ml": EXP007_NEURAL_DISH_MAE_ML, "volume_kind": VOLUME_KIND, "note": "baseline"},
        {"model": "EXP-009 plate-ruler Stage 2", "source": "committed EXP-009", "n_geo": 35,
         "eval_unit": "dish", "view_mode": "primary_evenly_spaced",
         "mae_ml": EXP009_NEURAL_DISH_MAE_ML, "volume_kind": VOLUME_KIND, "note": "baseline"},
        {"model": "EXP-009 geo14_plus_ruler_ridge", "source": "committed EXP-009", "n_geo": 35,
         "eval_unit": "dish", "view_mode": "primary_evenly_spaced",
         "mae_ml": EXP009_RIDGE_DISH_MAE_ML, "volume_kind": VOLUME_KIND, "note": "zero-pixel ridge"},
        {"model": "EXP-010 geo14_plus_ruler_plus_depth_ridge", "source": "committed EXP-010", "n_geo": 48,
         "eval_unit": "dish", "view_mode": "primary_evenly_spaced",
         "mae_ml": EXP010_RIDGE_DISH_MAE_ML, "volume_kind": VOLUME_KIND, "note": "zero-pixel ridge"},
        {"model": MODEL_NAME, "source": "this run", "n_geo": 48,
         "eval_unit": "dish", "view_mode": "primary_evenly_spaced",
         "mae_ml": dish_mae, "volume_kind": VOLUME_KIND, "note": "neural Stage 2"},
    ]
    write_exp011_csv(out_dir / "data" / "comparison_vs_baselines.csv", pd.DataFrame(compare_rows), COMPARE_COLS)
    payload = {
        "status": "ok",
        "n_geo": n_geo,
        "n_test_images": int(len(df)),
        "n_test_dishes": int(df["dish_id"].nunique()),
        "k1_mae_ml": summary_rows[0]["mae_ml"],
        "primary_mae_ml": dish_mae,
        "volume_kind": VOLUME_KIND,
        "vol3_computed": False,
        "checkpoint": str(ckpt_path),
    }
    _write_json(status_path, payload)
    return payload


def run_export(args, cfg, classes, out_dir: Path, run_dir: Path) -> dict:
    status_path = out_dir / "logs" / "export_status.json"
    ckpt_path = Path(args.ckpt) if args.ckpt else (PROJECT_ROOT / "runs" / "volume" / "exp011_ruler_depth" / "best.pt")
    if args.mode == "smoke":
        ckpt_path = run_dir / "smoke_best.pt"
    if not ckpt_path.is_file():
        payload = {"status": "missing_checkpoint", "checkpoint": str(ckpt_path)}
        _write_json(status_path, payload)
        print("export skipped: checkpoint missing")
        return payload
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(ckpt)
    n_geo = int(model.geo_mean.numel())
    expected = N_GEO_RULER_DEPTH if n_geo == N_GEO_RULER_DEPTH else n_geo
    if n_geo not in {N_GEO_V1, N_GEO_RULER, N_GEO_RULER_DEPTH}:
        payload = {"status": "unsupported_n_geo", "n_geo": n_geo}
        _write_json(status_path, payload)
        return payload
    onnx_path = Path(args.onnx) if args.onnx else (ckpt_path.parent / "volume_net.onnx")
    img_size = int(ckpt.get("img_size", 224))
    export_onnx(model, onnx_path, img_size=img_size, opset=int(cfg.export.opset) if hasattr(cfg, "export") else 17)
    parity = run_onnx_parity_guard(model, onnx_path, expected_n_geo=expected, img_size=img_size)
    payload = {
        "status": parity["status"],
        "checkpoint": str(ckpt_path),
        "onnx": str(onnx_path),
        "n_geo": n_geo,
        "onnx_geo_dim": parity["onnx_geo_dim"],
        "max_abs_diff": parity["max_abs_diff"],
        "volume_kind": VOLUME_KIND,
    }
    _write_json(status_path, payload)
    write_exp011_csv(
        out_dir / "data" / "onnx_parity.csv",
        pd.DataFrame([{
            "n_geo": n_geo, "onnx_geo_dim": parity["onnx_geo_dim"],
            "max_abs_diff": parity["max_abs_diff"], "status": parity["status"],
            "volume_kind": VOLUME_KIND,
        }]),
        ("n_geo", "onnx_geo_dim", "max_abs_diff", "status", "volume_kind"),
    )
    print(f"export n_geo={n_geo} onnx_geo_dim={parity['onnx_geo_dim']} max_abs_diff={parity['max_abs_diff']:.3e}")
    return payload


def generate_figures(out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, fig_dir = out_dir / "data", out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 8, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
    })
    written: list[Path] = []

    def save(fig, name: str) -> None:
        for ext in ("png", "svg"):
            path = fig_dir / f"{name}.{ext}"
            fig.savefig(path, dpi=300, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

    compare = data / "comparison_vs_baselines.csv"
    if compare.is_file():
        df = pd.read_csv(compare)
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        labels = df["model"].tolist()
        ax.bar(range(len(df)), df["mae_ml"], color="#1f77b4")
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("primary dish MAE (mL)")
        ax.set_title("EXP-011 visual-volume MAE vs committed baselines")
        fig.tight_layout()
        save(fig, "comparison_primary_mae")

    per_food = data / "neural_stage2_oracle_per_food.csv"
    if per_food.is_file():
        df = pd.read_csv(per_food)
        dish = df[df["eval_unit"] == "dish"] if "eval_unit" in df.columns else df
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.bar(dish["food_class"], dish["mae_ml"], color="#2ca02c")
        ax.set_ylabel("primary dish MAE (mL)")
        ax.set_xlabel("food class")
        ax.set_title("EXP-011 neural Stage 2 per-food MAE (vol1)")
        fig.tight_layout()
        save(fig, "per_food_mae")

    by_angle = data / "neural_stage2_oracle_by_angle.csv"
    if by_angle.is_file():
        df = pd.read_csv(by_angle)
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.bar(df["camera_angle"].astype(str), df["mae_ml"], color="#ff7f0e")
        ax.set_ylabel("K=1 MAE (mL)")
        ax.set_xlabel("camera angle")
        ax.set_title("EXP-011 K=1 MAE by camera angle (vol1)")
        fig.tight_layout()
        save(fig, "error_by_angle")

    curve = data / "training_curve.csv"
    if curve.is_file():
        df = pd.read_csv(curve)
        fig, ax_loss = plt.subplots(figsize=(8.0, 5.4))
        ax_mae = ax_loss.twinx()
        # rcParams hide the right spine; the twin MAE axis needs it visible.
        ax_mae.spines["right"].set_visible(True)
        ax_loss.spines["top"].set_visible(False)
        ax_mae.spines["top"].set_visible(False)
        loss_color, mae_color = "#1f77b4", "#d62728"
        if "train_loss" in df.columns and df["train_loss"].notna().any():
            ax_loss.plot(df["epoch"], df["train_loss"], label="train loss", color=loss_color, linewidth=1.8)
        if "val_mae_ml" in df.columns and df["val_mae_ml"].notna().any():
            ax_mae.plot(
                df["epoch"], df["val_mae_ml"], label="val multi-view MAE (mL)",
                color=mae_color, linewidth=1.8,
            )
        ax_loss.set_xlabel("epoch")
        ax_loss.set_ylabel("train loss", color=loss_color)
        ax_mae.set_ylabel("val multi-view MAE (mL)", color=mae_color)
        ax_loss.tick_params(axis="y", labelcolor=loss_color)
        ax_mae.tick_params(axis="y", labelcolor=mae_color)
        ax_mae.grid(False)
        fig.suptitle("EXP-011 training curve", y=0.98)
        handles_l, labels_l = ax_loss.get_legend_handles_labels()
        handles_r, labels_r = ax_mae.get_legend_handles_labels()
        fig.legend(
            handles_l + handles_r,
            labels_l + labels_r,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.925),
            ncol=2,
            frameon=False,
            borderaxespad=0.0,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
        save(fig, "training_curve")
    return written


def collect_meta(args, t0: float, device, parts: dict) -> dict:
    now_utc = datetime.now(timezone.utc)
    tehran_dt = datetime.fromtimestamp(now_utc.timestamp() + TEHRAN_OFFSET_HOURS * 3600, tz=timezone.utc)
    facts = read_host_facts()
    versions = {"python": sys.version.split()[0], "torch": torch.__version__}
    return {
        "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "generated_at_asia_tehran": tehran_dt.strftime("%Y-%m-%d %H:%M:%S") + " (Asia/Tehran, UTC+3:30)",
        "git_commit": facts.get("git_commit"),
        "hostname": facts.get("hostname"),
        "cpu_governor": facts.get("cpu_governor"),
        "power_mode": facts.get("power_mode"),
        "loadavg": facts.get("loadavg"),
        "device": str(device),
        "versions": versions,
        "seed": int(args.seed),
        "mode": args.mode,
        "flags": {k: _jsonable(v) for k, v in vars(args).items()},
        "volume_kind": VOLUME_KIND,
        "volume_note": VOLUME_NOTE,
        "vol3_computed": False,
        "n_geo": N_GEO_RULER_DEPTH,
        "feature_names": list(RULER_DEPTH_FEATURE_NAMES),
        "parts": parts,
        "wall_clock_s": float(time.perf_counter() - t0),
        "train_config": str(DEFAULT_CONFIG),
        "run_dir": str(DEFAULT_RUN_DIR),
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="smoke", choices=("smoke", "train", "eval", "export", "figures", "all"))
    ap.add_argument("--smoke", action="store_true", help="alias for --mode smoke")
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    ap.add_argument("--dishes", default=str(DEFAULT_DISHES))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--onnx", default="")
    ap.add_argument("--depth-cache", default=str(PROJECT_ROOT / "cache" / "depth"))
    ap.add_argument("--backend", default="dav2_small")
    return ap.parse_args(argv)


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


def run(argv=None) -> Path:
    args = argv if isinstance(argv, argparse.Namespace) else parse_args(argv)
    if getattr(args, "smoke", False):
        args.mode = "smoke"
    t0 = time.perf_counter()
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    cfg = load_config(args.config)
    classes = class_space(cfg)
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = (Path.cwd() / run_dir).resolve()
    _ensure_out_dirs(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    args.dishes = str(_resolve_cli_path(args.dishes) or args.dishes)
    args.manifest = str(_resolve_cli_path(args.manifest) or args.manifest)
    args.config = str(_resolve_cli_path(args.config) or args.config)
    args.depth_cache = str(_resolve_cli_path(args.depth_cache) or args.depth_cache)

    print(VOLUME_NOTE)
    print(
        f"mode={args.mode} device={device} seed={args.seed} n_geo={n_geo_for(cfg)} "
        f"use_plate_ruler={use_plate_ruler(cfg)} use_depth_features={use_depth_features(cfg)} "
        f"out_dir={out_dir}"
    )
    if n_geo_for(cfg) != N_GEO_RULER_DEPTH:
        raise ValueError(f"EXP-011 config must yield n_geo=48, got {n_geo_for(cfg)}")
    if list(geo_feature_names(cfg)) != list(RULER_DEPTH_FEATURE_NAMES):
        raise ValueError("EXP-011 feature names drifted from geo14+metric21+depth13")

    parts: dict = {}
    modes = ("smoke",) if args.mode == "smoke" else (
        ("train", "eval", "export") if args.mode == "all" else (args.mode,)
    )
    if "smoke" in modes:
        parts["smoke"] = run_smoke(args, cfg, classes, out_dir, run_dir)
    if "train" in modes:
        parts["train"] = run_train(args, cfg, out_dir, run_dir)
    if "eval" in modes:
        parts["eval"] = run_eval(args, cfg, classes, out_dir, run_dir)
    if "export" in modes:
        parts["export"] = run_export(args, cfg, classes, out_dir, run_dir)
    if args.charts or args.mode == "figures" or args.mode == "all":
        parts["charts"] = [str(p) for p in generate_figures(out_dir)]

    meta = collect_meta(args, t0, device, parts)
    _write_json(out_dir / "logs" / "exp011_meta.json", meta)
    print(f"wrote {out_dir} in {meta['wall_clock_s']:.1f} s")
    return out_dir


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
