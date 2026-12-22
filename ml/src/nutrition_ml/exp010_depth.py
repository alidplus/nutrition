"""EXP-010 depth pre-processing ablation scaffold.

    python -m nutrition_ml.exp010_depth --mode benchmark --limit 20 --backend dav2_small --device auto --seed 42
    python -m nutrition_ml.exp010_depth --mode extract --backend dav2_small --device auto --seed 42
    python -m nutrition_ml.exp010_depth --mode tabular --charts --backend dav2_small --seed 42
    python -m nutrition_ml.exp010_depth --mode all --charts --backend dav2_small --device auto --seed 42

`benchmark` times depth inference on a few cached photos and estimates wall-clock for
the 2,990 volume-split photos and the 3,693 annotated cache photos.
`extract` writes resumable float16 maps under `ml/cache/depth/<backend>/`.
`tabular` is a zero-GPU Ridge ablation on the same grouped v1 split as EXP-007/008/009.

Photos are read from `ml/cache/v1_640/` when the HDD is not mounted. Missing laptop
files are recorded; no metric is invented.

Volume numbers are visual volume (`vol1_visual_ml`). Real volume (`vol3`) is not computed.
Public CSVs keep an allowlist of columns. Private Excel fields and image paths are never written.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, class_space, load_config, resolve_path
from .data.v1_manifest import DEFAULT_CACHE_DIR, cache_paths
from .depth_backends import ANYDEPTH_SETUP, build_backend, time_backend
from .depth_features import (
    DEPTH_FEATURE_NAMES,
    cache_path_for,
    extract_depth_features,
    load_depth_map,
    save_depth_map,
)
from .eval_baselines import (
    DEFAULT_MANIFEST,
    PRIVATE_COLUMNS,
    VOLUME_KIND,
    VOLUME_NOTE,
    dish_view_plans,
    mae,
    r2_score,
    resolve_device,
    write_public_csv,
)
from .exp009_plate_ruler import camera_angle_label, extract_row_features
from .geometry import FEATURE_NAMES, read_rgb
from .plate_ruler import DEFAULT_DISHES, METRIC_FEATURE_NAMES, RULER_FEATURE_NAMES, load_container_tables
from .queue.gpu import read_gpu
from .queue.provenance import read_host_facts
from .shortcut_test import (
    FOODS,
    PLATES,
    _one_hot,
    dish_table,
    fit_ridge,
    load_split_manifest,
    predict_ridge,
)

REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_OUT_DIR = REPO_ROOT / "report" / "experiments" / "EXP-010_depth_height_features"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline_volume_v1.yaml"
DEFAULT_DEPTH_CACHE = PROJECT_ROOT / "cache" / "depth"
TEHRAN_OFFSET_HOURS = 3.5
RIDGE_ALPHA = 1.0
EXP009_GEO14_RULER_DISH_MAE_ML = 28.024979331276633
EXP009_GEO14_RULER_K1_MAE_ML = 32.5621024534141
EXP008_GEOM_PLUS_IDS_DISH_MAE_ML = 31.491371848366477
EXP007_NEURAL_DISH_MAE_ML = 30.165835293856535
N_VOLUME_CACHE_IMAGES = 2990
N_ANNOTATED_CACHE_IMAGES = 3693

TABULAR_MODELS = (
    "geo14_plus_ruler_ridge",
    "geo14_plus_ids_ridge",
    "depth_only_ridge",
    "ruler_plus_depth_ridge",
    "geo14_plus_ruler_plus_depth_ridge",
    "geo14_plus_ruler_plus_depth_plus_ids_ridge",
)

SUMMARY_COLS = (
    "model", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2",
    "fit_split", "eval_split", "volume_kind", "status", "backend",
)
PER_FOOD_COLS = (
    "model", "food_class", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2", "volume_kind", "backend",
)
PER_DISH_COLS = (
    "model", "dish_id", "food_class", "plate_type", "n_images",
    "true_vol1_ml", "pred_ml", "err_ml", "abs_err_ml",
    "eval_unit", "view_mode", "volume_kind", "backend",
)
BY_ANGLE_COLS = (
    "model", "camera_angle", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2",
    "eval_unit", "view_mode", "volume_kind", "backend",
)
FEATURE_STAT_COLS = (
    "food_class", "n_images", "n_dishes", "backend",
    *DEPTH_FEATURE_NAMES,
)
COMPARE_COLS = (
    "backend", "model", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2", "volume_kind", "status",
)
PATH_COLUMNS = frozenset({
    "image_path", "dish_mask_path", "food_mask_path", "rel_path",
    "raw_counterpart_rel_path", "container_mask_path",
})


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_exp010_csv(path: Path, df: pd.DataFrame, columns) -> Path:
    leaked = [c for c in df.columns if str(c).strip().lower() in PRIVATE_COLUMNS or c in PATH_COLUMNS]
    if leaked:
        df = df.drop(columns=leaked, errors="ignore")
    return write_public_csv(path, df, columns)


def fit_ridge_train_only(x_train: np.ndarray, y_train: np.ndarray, alpha: float = RIDGE_ALPHA):
    """StandardScaler + Ridge fit on the train rows only."""
    return fit_ridge(x_train, y_train, alpha=alpha)


def _regression_row(model: str, eval_unit: str, view_mode: str, y_true, y_pred, dish_ids,
                    backend: str, status: str = "ok") -> dict:
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    ids = np.asarray(list(dish_ids))
    finite = np.isfinite(t) & np.isfinite(p)
    t, p, ids = t[finite], p[finite], ids[finite]
    mean_true = float(np.mean(t)) if t.size else float("nan")
    return {
        "model": model,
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
        "backend": backend,
    }


def resolve_view_files(row: dict, cache_dir: Path) -> dict[str, Path] | None:
    """Prefer an existing manifest path; otherwise use `ml/cache/v1_640` by image_id."""
    image_id = str(row.get("image_id") or "")
    cached = cache_paths(cache_dir, image_id) if image_id else {}

    def pick(key: str) -> Path | None:
        raw = row.get(key)
        if raw:
            path = Path(str(raw))
            if path.is_file():
                return path
        alt = cached.get(key)
        if alt is not None and Path(alt).is_file():
            return Path(alt)
        return None

    image = pick("image_path")
    dish = pick("dish_mask_path")
    food = pick("food_mask_path")
    if image is None or dish is None or food is None:
        return None
    return {"image_path": image, "dish_mask_path": dish, "food_mask_path": food}


def _read_masks(paths: dict[str, Path]) -> tuple[np.ndarray, np.ndarray] | None:
    dish = cv2.imread(str(paths["dish_mask_path"]), cv2.IMREAD_GRAYSCALE)
    food = cv2.imread(str(paths["food_mask_path"]), cv2.IMREAD_GRAYSCALE)
    if dish is None or food is None:
        return None
    return dish, food


def _model_vector(model: str, geo: np.ndarray, metric: np.ndarray, depth: np.ndarray,
                  food: str, plate: str) -> np.ndarray:
    metric_map = {name: float(metric[i]) for i, name in enumerate(METRIC_FEATURE_NAMES)}
    ruler = np.asarray([metric_map[name] for name in RULER_FEATURE_NAMES], dtype=np.float32)
    ids = np.concatenate([_one_hot(food, FOODS), _one_hot(plate, PLATES)])
    if model == "geo14_plus_ruler_ridge":
        return np.concatenate([geo, metric])
    if model == "geo14_plus_ids_ridge":
        return np.concatenate([geo, ids])
    if model == "depth_only_ridge":
        return depth
    if model == "ruler_plus_depth_ridge":
        return np.concatenate([ruler, depth])
    if model == "geo14_plus_ruler_plus_depth_ridge":
        return np.concatenate([geo, metric, depth])
    if model == "geo14_plus_ruler_plus_depth_plus_ids_ridge":
        return np.concatenate([geo, metric, depth, ids])
    raise ValueError(model)


def _peak_vram_mib() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    except Exception:
        return None
    gpu = read_gpu()
    used = gpu.get("memory_used_mib")
    return float(used) if used is not None else None


def _load_split_or_none(manifest_path: Path, classes) -> pd.DataFrame | None:
    if not manifest_path.is_file():
        return None
    return load_split_manifest(manifest_path, classes)


def run_benchmark(args, classes, out_dir: Path) -> dict:
    status_path = Path(out_dir) / "logs" / "benchmark_status.json"
    cache_dir = Path(args.cache_dir)
    images_dir = cache_dir / "images"
    if not images_dir.is_dir():
        payload = {
            "status": "missing_cache",
            "cache_dir": str(cache_dir),
            "note": "Benchmark needs ml/cache/v1_640/images. No timing is invented.",
        }
        _write_json(status_path, payload)
        print("benchmark skipped: v1_640 image cache missing")
        return payload
    paths = sorted(images_dir.glob("*.jpg"))
    limit = int(args.limit) if args.limit else 20
    paths = paths[: max(limit, 1)]
    if not paths:
        payload = {"status": "empty_cache", "cache_dir": str(cache_dir)}
        _write_json(status_path, payload)
        print("benchmark skipped: no cached jpg files")
        return payload
    try:
        backend = build_backend(
            args.backend, device=args.device,
            anydepth_repo=args.anydepth_repo, anydepth_checkpoint=args.anydepth_checkpoint,
            anydepth_variant=args.anydepth_variant,
        )
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        payload = {"status": "backend_unavailable", "error": str(exc), "backend": args.backend}
        _write_json(status_path, payload)
        print(f"benchmark skipped: {exc}")
        return payload

    frames = [read_rgb(p) for p in paths]
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
    timing = time_backend(backend, frames, warmup=1)
    sec = float(timing["sec_per_image"])
    payload = {
        "status": "ok",
        "backend": backend.name,
        "model_id": getattr(backend, "model_id", None),
        "output_kind": backend.output_kind,
        "n_timed": timing["n"],
        "sec_per_image": sec,
        "images_per_sec": timing["images_per_sec"],
        "elapsed_s": timing["elapsed_s"],
        "estimate_volume_split_2990_min": (sec * N_VOLUME_CACHE_IMAGES) / 60.0,
        "estimate_annotated_cache_3693_min": (sec * N_ANNOTATED_CACHE_IMAGES) / 60.0,
        "peak_vram_mib": _peak_vram_mib(),
        "device": str(args.device),
        "limit": limit,
        "note": "Timing estimate only. Official numbers need the laptop GTX 1050 and performance governor.",
    }
    _write_json(status_path, payload)
    print(
        f"benchmark {backend.name}: {sec:.3f} s/image on {timing['n']} photos; "
        f"~{payload['estimate_volume_split_2990_min']:.1f} min for 2990, "
        f"~{payload['estimate_annotated_cache_3693_min']:.1f} min for 3693"
    )
    return payload


def run_extract(args, classes, out_dir: Path) -> dict:
    status_path = Path(out_dir) / "logs" / "extract_status.json"
    df = _load_split_or_none(Path(args.manifest), classes)
    if df is None:
        payload = {
            "status": "missing_manifest",
            "manifest": str(args.manifest),
            "note": "Extract needs manifest_with_splits.csv. Cached maps are not invented.",
        }
        _write_json(status_path, payload)
        print("extract skipped: manifest missing")
        return payload

    cache_dir = Path(args.cache_dir)
    depth_root = Path(args.depth_cache)
    try:
        backend = build_backend(
            args.backend, device=args.device,
            anydepth_repo=args.anydepth_repo, anydepth_checkpoint=args.anydepth_checkpoint,
            anydepth_variant=args.anydepth_variant,
        )
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        payload = {"status": "backend_unavailable", "error": str(exc), "backend": args.backend}
        _write_json(status_path, payload)
        print(f"extract skipped: {exc}")
        return payload

    rows = df.to_dict("records")
    if args.limit:
        rows = rows[: int(args.limit)]
    n_skip = n_write = n_missing = 0
    t0 = time.perf_counter()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    for i, rec in enumerate(rows, start=1):
        image_id = str(rec["image_id"])
        dest = cache_path_for(backend.name, image_id, cache_root=depth_root)
        if dest.is_file():
            n_skip += 1
        else:
            files = resolve_view_files(rec, cache_dir)
            if files is None:
                n_missing += 1
            else:
                rgb = read_rgb(files["image_path"])
                depth = backend.predict(rgb)
                save_depth_map(dest, depth, output_kind=backend.output_kind, backend=backend.name)
                n_write += 1
        if i % 100 == 0 or i == len(rows):
            elapsed = time.perf_counter() - t0
            done = n_skip + n_write
            rate = done / elapsed if elapsed > 0 else float("nan")
            remain = len(rows) - i
            eta = remain / rate if rate and np.isfinite(rate) and rate > 0 else float("nan")
            print(
                f"extract {i}/{len(rows)} wrote={n_write} skipped={n_skip} missing={n_missing} "
                f"{rate:.2f} img/s ETA={eta/60.0:.1f} min peak_vram_mib={_peak_vram_mib()}",
                flush=True,
            )

    payload = {
        "status": "ok" if n_missing == 0 else "partial",
        "backend": backend.name,
        "output_kind": backend.output_kind,
        "n_rows": int(len(rows)),
        "n_wrote": int(n_write),
        "n_skipped": int(n_skip),
        "n_missing_images": int(n_missing),
        "depth_cache": str(depth_root / backend.name),
        "peak_vram_mib": _peak_vram_mib(),
        "wall_clock_s": float(time.perf_counter() - t0),
    }
    _write_json(status_path, payload)
    return payload


def run_tabular(manifest_path: Path, dishes_path: Path, classes, cfg, out_dir: Path, seed: int,
                backend: str, cache_root: Path, image_cache: Path | None = None) -> dict:
    status_path = Path(out_dir) / "logs" / "tabular_status.json"
    if classes is None or cfg is None:
        if not Path(manifest_path).is_file():
            payload = {
                "status": "missing_manifest",
                "manifest": str(manifest_path),
                "note": "Tabular ablation needs the laptop manifest_with_splits.csv with train/test splits.",
            }
            _write_json(status_path, payload)
            print(f"tabular skipped: manifest missing ({manifest_path})")
            return payload
    if not Path(manifest_path).is_file():
        payload = {
            "status": "missing_manifest",
            "manifest": str(manifest_path),
            "note": "Tabular ablation needs the laptop manifest_with_splits.csv with train/test splits.",
        }
        _write_json(status_path, payload)
        print(f"tabular skipped: manifest missing ({manifest_path})")
        return payload

    df = load_split_manifest(manifest_path, classes)
    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()
    if train.empty or test.empty:
        payload = {"status": "empty_split", "n_train": int(len(train)), "n_test": int(len(test))}
        _write_json(status_path, payload)
        print("tabular skipped: train or test split is empty")
        return payload

    train_dishes = dish_table(train)
    test_dishes = dish_table(test)
    leaked = set(train_dishes["dish_id"]) & set(test_dishes["dish_id"])
    if leaked:
        raise AssertionError(f"dish leakage between train and test: {sorted(leaked)[:5]}")

    tables = load_container_tables(dishes_path)
    crop_pad = float(cfg.preprocess.crop_pad)
    mask_threshold = int(cfg.preprocess.mask_threshold)
    image_cache = Path(image_cache) if image_cache is not None else DEFAULT_CACHE_DIR
    depth_root = Path(cache_root)

    def collect(split_df: pd.DataFrame) -> tuple[list[dict], str | None]:
        rows = []
        for rec in split_df.to_dict("records"):
            files = resolve_view_files(rec, image_cache)
            if files is None:
                return [], "masks_unavailable"
            rec_paths = {**rec, **{k: str(v) for k, v in files.items()}}
            feats = extract_row_features(rec_paths, crop_pad, mask_threshold, tables)
            if feats is None:
                return [], "masks_unavailable"
            depth_path = cache_path_for(backend, str(rec["image_id"]), cache_root=depth_root)
            if not depth_path.is_file():
                return [], "missing_depth_cache"
            depth_map, meta = load_depth_map(depth_path)
            masks = _read_masks(files)
            if masks is None:
                return [], "masks_unavailable"
            dish, food = masks
            kind = str(meta.get("output_kind") or "disparity")
            metric_map = {name: float(feats["metric"][i]) for i, name in enumerate(METRIC_FEATURE_NAMES)}
            depth_vec, _, debug = extract_depth_features(
                depth_map, dish, food,
                output_kind=kind,
                threshold=mask_threshold,
                px_per_mm=metric_map.get("px_per_mm"),
                food_area_cm2_deproj=metric_map.get("food_area_cm2_deproj"),
                container_inner_depth_mm=metric_map.get("container_inner_depth_mm"),
                camera_elevation_sin=metric_map.get("camera_elevation_sin"),
                camera_elevation_cos=metric_map.get("camera_elevation_cos"),
            )
            rows.append({**rec_paths, **feats, "depth": depth_vec, "depth_debug": debug})
        return rows, None

    train_rows, train_err = collect(train)
    test_rows, test_err = collect(test)
    err = train_err or test_err
    if err or not train_rows or not test_rows:
        payload = {
            "status": err or "empty_features",
            "backend": backend,
            "note": "Tabular depth ablation needs readable cache masks and cached depth maps.",
        }
        _write_json(status_path, payload)
        print(f"tabular skipped: {payload['status']}")
        return payload

    y_train = np.asarray([float(r["volume_ml"]) for r in train_rows], dtype=np.float64)
    fitted = {}
    for model_name in TABULAR_MODELS:
        x_train = np.stack([
            _model_vector(model_name, r["geo"], r["metric"], r["depth"], r["food_class"], r["plate_type"])
            for r in train_rows
        ])
        fitted[model_name] = fit_ridge_train_only(x_train, y_train, alpha=RIDGE_ALPHA)

    plans = dish_view_plans(test, max_views=int(cfg.volume.max_views), seed=seed, n_random_subsets=0)
    primary = {p["dish_id"]: p for p in plans if p["view_mode"] == "primary_evenly_spaced"}
    test_by_image = {str(r["image_id"]): r for r in test_rows}

    summary_rows, per_food_rows, per_dish_rows, by_angle_rows = [], [], [], []
    for model_name in TABULAR_MODELS:
        scaler, ridge = fitted[model_name]
        k1_true, k1_pred, k1_ids, k1_food, k1_angle = [], [], [], [], []
        dish_true, dish_pred, dish_ids, dish_food = [], [], [], []
        for rec in test_rows:
            vec = _model_vector(model_name, rec["geo"], rec["metric"], rec["depth"], rec["food_class"], rec["plate_type"])
            pred = float(predict_ridge(scaler, ridge, vec.reshape(1, -1))[0])
            k1_true.append(float(rec["volume_ml"]))
            k1_pred.append(pred)
            k1_ids.append(rec["dish_id"])
            k1_food.append(rec["food_class"])
            k1_angle.append(camera_angle_label(rec["image_id"]))
        for dish_id, meta in test_dishes.set_index("dish_id").iterrows():
            plan = primary[str(dish_id)]
            preds = []
            for image_id in plan["image_ids"]:
                rec = test_by_image[image_id]
                vec = _model_vector(model_name, rec["geo"], rec["metric"], rec["depth"], rec["food_class"], rec["plate_type"])
                preds.append(float(predict_ridge(scaler, ridge, vec.reshape(1, -1))[0]))
            pred = float(np.mean(preds)) if preds else float("nan")
            true = float(meta["volume_ml"])
            dish_true.append(true)
            dish_pred.append(pred)
            dish_ids.append(str(dish_id))
            dish_food.append(meta["food_class"])
            per_dish_rows.append({
                "model": model_name,
                "dish_id": str(dish_id),
                "food_class": meta["food_class"],
                "plate_type": meta["plate_type"],
                "n_images": int(meta["n_images"]),
                "true_vol1_ml": true,
                "pred_ml": pred,
                "err_ml": pred - true if np.isfinite(pred) else float("nan"),
                "abs_err_ml": abs(pred - true) if np.isfinite(pred) else float("nan"),
                "eval_unit": "dish",
                "view_mode": "primary_evenly_spaced",
                "volume_kind": VOLUME_KIND,
                "backend": backend,
            })
        summary_rows.append(_regression_row(model_name, "image", "k1", k1_true, k1_pred, k1_ids, backend))
        summary_rows.append(_regression_row(
            model_name, "dish", "primary_evenly_spaced", dish_true, dish_pred, dish_ids, backend,
        ))
        k1_frame = pd.DataFrame({
            "food_class": k1_food, "dish_id": k1_ids, "true": k1_true, "pred": k1_pred, "angle": k1_angle,
        })
        for food, part in k1_frame.groupby("food_class", sort=True):
            row = _regression_row(model_name, "image", "k1", part["true"], part["pred"], part["dish_id"], backend)
            row["food_class"] = food
            per_food_rows.append(row)
        dish_frame = pd.DataFrame({
            "food_class": dish_food, "dish_id": dish_ids, "true": dish_true, "pred": dish_pred,
        })
        for food, part in dish_frame.groupby("food_class", sort=True):
            row = _regression_row(
                model_name, "dish", "primary_evenly_spaced", part["true"], part["pred"], part["dish_id"], backend,
            )
            row["food_class"] = food
            per_food_rows.append(row)
        for angle, part in k1_frame.groupby("angle", sort=True):
            row = _regression_row(model_name, "image", "k1", part["true"], part["pred"], part["dish_id"], backend)
            row["camera_angle"] = angle
            by_angle_rows.append(row)

    stat_rows = []
    feat_frame = pd.DataFrame([
        {"food_class": r["food_class"], "dish_id": r["dish_id"],
         **{name: float(r["depth"][i]) for i, name in enumerate(DEPTH_FEATURE_NAMES)}}
        for r in train_rows + test_rows
    ])
    for food, part in feat_frame.groupby("food_class", sort=True):
        row = {
            "food_class": food,
            "n_images": int(len(part)),
            "n_dishes": int(part["dish_id"].nunique()),
            "backend": backend,
        }
        for name in DEPTH_FEATURE_NAMES:
            row[name] = float(pd.to_numeric(part[name], errors="coerce").median())
        stat_rows.append(row)

    write_exp010_csv(Path(out_dir) / "data" / "depth_ablation_summary.csv", pd.DataFrame(summary_rows), SUMMARY_COLS)
    write_exp010_csv(Path(out_dir) / "data" / "depth_ablation_per_food.csv", pd.DataFrame(per_food_rows), PER_FOOD_COLS)
    write_exp010_csv(Path(out_dir) / "data" / "depth_ablation_per_dish.csv", pd.DataFrame(per_dish_rows), PER_DISH_COLS)
    write_exp010_csv(Path(out_dir) / "data" / "depth_ablation_by_angle.csv", pd.DataFrame(by_angle_rows), BY_ANGLE_COLS)
    write_exp010_csv(Path(out_dir) / "data" / "depth_feature_stats.csv", pd.DataFrame(stat_rows), FEATURE_STAT_COLS)

    payload = {
        "status": "ok",
        "backend": backend,
        "n_train_images": int(len(train_rows)),
        "n_test_images": int(len(test_rows)),
        "n_train_dishes": int(train_dishes["dish_id"].nunique()),
        "n_test_dishes": int(test_dishes["dish_id"].nunique()),
        "fit_split": "train",
        "eval_split": "test",
        "ridge_alpha": RIDGE_ALPHA,
        "volume_kind": VOLUME_KIND,
        "exp009_geo14_plus_ruler_dish_mae_ml": EXP009_GEO14_RULER_DISH_MAE_ML,
        "exp008_geom_plus_ids_dish_mae_ml": EXP008_GEOM_PLUS_IDS_DISH_MAE_ML,
        "feature_names_geo14": list(FEATURE_NAMES),
        "feature_names_metric": list(METRIC_FEATURE_NAMES),
        "feature_names_depth": list(DEPTH_FEATURE_NAMES),
        "scaler_fit_on": "train",
    }
    _write_json(status_path, payload)
    return payload


def run_compare_backends(args, classes, cfg, out_dir: Path) -> dict:
    names = [p.strip() for p in str(args.compare_backends).split(",") if p.strip()]
    rows = []
    parts = {}
    for name in names:
        backend_dir = Path(out_dir) / "compare" / name
        (backend_dir / "data").mkdir(parents=True, exist_ok=True)
        (backend_dir / "logs").mkdir(parents=True, exist_ok=True)
        payload = run_tabular(
            Path(args.manifest), Path(args.dishes), classes, cfg, backend_dir, int(args.seed),
            backend=name, cache_root=Path(args.depth_cache), image_cache=Path(args.cache_dir),
        )
        parts[name] = payload
        summary = backend_dir / "data" / "depth_ablation_summary.csv"
        if payload.get("status") == "ok" and summary.is_file():
            part = pd.read_csv(summary)
            rows.extend(part.to_dict("records"))
    if rows:
        write_exp010_csv(Path(out_dir) / "data" / "depth_backend_compare.csv", pd.DataFrame(rows), COMPARE_COLS)
    result = {"status": "ok" if rows else "incomplete", "backends": parts}
    _write_json(Path(out_dir) / "logs" / "compare_status.json", result)
    return result


def collect_meta(args, t0: float, device, parts: dict) -> dict:
    now_utc = datetime.now(timezone.utc)
    tehran_dt = datetime.fromtimestamp(now_utc.timestamp() + TEHRAN_OFFSET_HOURS * 3600, tz=timezone.utc)
    facts = read_host_facts()
    versions = {"python": sys.version.split()[0]}
    try:
        import torch
        versions["torch"] = torch.__version__
    except Exception:
        versions["torch"] = "unavailable"
    try:
        import sklearn
        versions["sklearn"] = sklearn.__version__
    except Exception:
        versions["sklearn"] = "unavailable"
    try:
        import transformers
        versions["transformers"] = transformers.__version__
    except Exception:
        versions["transformers"] = "unavailable"
    gpu = read_gpu()
    return {
        "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "generated_at_asia_tehran": tehran_dt.strftime("%Y-%m-%d %H:%M:%S") + " (Asia/Tehran, UTC+3:30)",
        "git_commit": facts.get("git_commit"),
        "hostname": facts.get("hostname"),
        "cpu_governor": facts.get("cpu_governor"),
        "power_mode": facts.get("power_mode"),
        "loadavg": facts.get("loadavg"),
        "device": str(device),
        "gpu": gpu,
        "versions": versions,
        "seed": int(args.seed),
        "mode": args.mode,
        "backend": args.backend,
        "flags": {k: _jsonable(v) for k, v in vars(args).items()},
        "volume_kind": VOLUME_KIND,
        "volume_note": VOLUME_NOTE,
        "vol3_computed": False,
        "parts": parts,
        "wall_clock_s": float(time.perf_counter() - t0),
        "anydepth_setup": ANYDEPTH_SETUP,
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="tabular", choices=("extract", "tabular", "benchmark", "all"))
    ap.add_argument("--backend", default="dav2_small", choices=("dav2_small", "dav2_base", "anydepth"))
    ap.add_argument("--compare-backends", default="", help="comma list, e.g. dav2_small,anydepth")
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="benchmark/extract: first N images (0 = all)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--dishes", default=str(DEFAULT_DISHES))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--depth-cache", default=str(DEFAULT_DEPTH_CACHE))
    ap.add_argument("--anydepth-repo", default="")
    ap.add_argument("--anydepth-checkpoint", default="")
    ap.add_argument("--anydepth-variant", default="dav2_sdt_vitb", choices=("dav2_sdt_vitb", "da3_sdt_vitl"))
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


def _maybe_charts(out_dir: Path) -> list[Path]:
    scripts = PROJECT_ROOT / "scripts" / "report"
    sys.path.insert(0, str(scripts))
    from exp010_figures import generate_figures  # noqa: WPS433
    return generate_figures(out_dir)


def run(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    np.random.seed(int(args.seed))
    cfg = load_config(args.config)
    classes = class_space(cfg)
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    args.dishes = str(_resolve_cli_path(args.dishes) or args.dishes)
    args.manifest = str(_resolve_cli_path(args.manifest) or args.manifest)
    args.config = str(_resolve_cli_path(args.config) or args.config)
    args.cache_dir = str(_resolve_cli_path(args.cache_dir) or args.cache_dir)
    args.depth_cache = str(_resolve_cli_path(args.depth_cache) or args.depth_cache)

    print(VOLUME_NOTE)
    print(f"mode={args.mode} backend={args.backend} device={device} seed={args.seed} out_dir={out_dir}")

    parts: dict = {}
    modes = ("benchmark", "extract", "tabular") if args.mode == "all" else (args.mode,)
    if "benchmark" in modes:
        if not args.limit:
            args.limit = 20
        parts["benchmark"] = run_benchmark(args, classes, out_dir)
    if "extract" in modes:
        parts["extract"] = run_extract(args, classes, out_dir)
    if "tabular" in modes:
        if args.compare_backends:
            parts["compare"] = run_compare_backends(args, classes, cfg, out_dir)
        parts["tabular"] = run_tabular(
            Path(args.manifest), Path(args.dishes), classes, cfg, out_dir, int(args.seed),
            backend=args.backend, cache_root=Path(args.depth_cache), image_cache=Path(args.cache_dir),
        )

    if args.charts:
        written = _maybe_charts(out_dir)
        parts["charts"] = [str(p) for p in written]

    meta = collect_meta(args, t0, device, parts)
    _write_json(out_dir / "logs" / "exp010_meta.json", meta)
    print(f"wrote {out_dir} in {meta['wall_clock_s']:.1f} s")
    return out_dir


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
