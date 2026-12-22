"""EXP-009 plate-as-metric-ruler ablation.

    python -m nutrition_ml.exp009_plate_ruler --mode audit --charts --seed 42
    python -m nutrition_ml.exp009_plate_ruler --mode tabular --charts --device auto --seed 42
    python -m nutrition_ml.exp009_plate_ruler --mode all --charts --device auto --seed 42

`audit` reads only `ml/data_manifest/dishes.csv` and writes verified container geometry.
`tabular` is a zero-GPU ridge ablation on the same grouped v1 split as EXP-007 / EXP-008.
It needs the laptop `manifest_with_splits.csv` and cached masks; missing files are recorded
and no metric is invented.

Volume numbers are visual volume (`vol1_visual_ml`). Real volume (`vol3`) is not computed.
Public CSVs keep an allowlist of columns. Private Excel fields and image paths are never written.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, class_space, load_config, resolve_path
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
from .geometry import FEATURE_NAMES, mask_features
from .plate_ruler import (
    ANGLE_FEATURE_NAMES,
    DEFAULT_DISHES,
    METRIC_FEATURE_NAMES,
    RULER_FEATURE_NAMES,
    container_geometry_table,
    extract_metric_features,
    load_container_tables,
)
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
DEFAULT_OUT_DIR = REPO_ROOT / "report" / "experiments" / "EXP-009_plate_metric_ruler"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline_volume_v1.yaml"
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "volume_v2_plate_ruler.yaml"
TEHRAN_OFFSET_HOURS = 3.5
RIDGE_ALPHA = 1.0
EXP008_GEOM_PLUS_IDS_DISH_MAE_ML = 31.491371848366477

TABULAR_MODELS = (
    "geo14_ridge",
    "geo14_plus_ids_ridge",
    "geo14_plus_angle_ridge",
    "ruler_only_ridge",
    "geo14_plus_ruler_ridge",
    "geo14_plus_ruler_plus_ids_ridge",
)
ANGLE_EXTRA = (
    "camera_elevation_deg",
    "camera_elevation_sin",
    "camera_elevation_cos",
    "rim_vs_full_ratio_delta",
)

SUMMARY_COLS = (
    "model", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2",
    "fit_split", "eval_split", "volume_kind", "status",
)
PER_FOOD_COLS = (
    "model", "food_class", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2", "volume_kind",
)
PER_DISH_COLS = (
    "model", "dish_id", "food_class", "plate_type", "n_images",
    "true_vol1_ml", "pred_ml", "err_ml", "abs_err_ml",
    "eval_unit", "view_mode", "volume_kind",
)
BY_ANGLE_COLS = (
    "model", "camera_angle", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2",
    "eval_unit", "view_mode", "volume_kind",
)
ELLIPSE_COLS = (
    "image_id", "dish_id", "food_class", "plate_type", "camera_angle",
    "dish_ellipse_ratio_full", "rim_ellipse_ratio", "rim_fit_fallback",
    "rim_vs_full_ratio_delta", "camera_elevation_deg_full", "camera_elevation_deg_rim",
    "full_major_px", "rim_major_px", "split",
)
CONTAINER_COLS = (
    "container", "container_diameter_mm", "container_inner_depth_mm",
    "container_outer_height_mm", "container_hollow_arc_mm",
    "container_outer_bottom_diameter_mm", "container_rim_thickness_mm",
    "rim_thickness_missing", "frustum_capacity_ml", "source_file",
    "unit_length", "unit_capacity",
)
PATH_COLUMNS = frozenset({
    "image_path", "dish_mask_path", "food_mask_path", "rel_path",
    "raw_counterpart_rel_path", "container_mask_path",
})


def camera_angle_label(image_id: str) -> str:
    """Parse A/B/C/top from v1 image ids such as `DISH__food_175_back_A_2__ann`."""
    text = str(image_id)
    if re.search(r"_top(?:_|$)", text):
        return "top"
    match = re.search(r"_([ABC])_", text)
    return match.group(1) if match else "unknown"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_exp009_csv(path: Path, df: pd.DataFrame, columns) -> Path:
    leaked = [c for c in df.columns if str(c).strip().lower() in PRIVATE_COLUMNS or c in PATH_COLUMNS]
    if leaked:
        df = df.drop(columns=leaked, errors="ignore")
    return write_public_csv(path, df, columns)


def _regression_row(model: str, eval_unit: str, view_mode: str, y_true, y_pred, dish_ids,
                    status: str = "ok") -> dict:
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
    }


def run_audit(dishes_path: Path, out_dir: Path) -> dict:
    table = container_geometry_table(dishes_path)
    write_exp009_csv(Path(out_dir) / "data" / "container_dimensions_summary.csv", table, CONTAINER_COLS)
    payload = {
        "status": "ok",
        "n_containers": int(len(table)),
        "source_file": "ml/data_manifest/dishes.csv",
        "frustum_capacity_ml": {
            str(r.container): float(r.frustum_capacity_ml) for r in table.itertuples()
        },
    }
    _write_json(Path(out_dir) / "logs" / "audit_status.json", payload)
    return payload


def _read_masks(row: dict) -> tuple[np.ndarray, np.ndarray] | None:
    dish_path = row.get("dish_mask_path")
    food_path = row.get("food_mask_path")
    if not dish_path or not food_path:
        return None
    dish = cv2.imread(str(dish_path), cv2.IMREAD_GRAYSCALE)
    food = cv2.imread(str(food_path), cv2.IMREAD_GRAYSCALE)
    if dish is None or food is None:
        return None
    return dish, food


def extract_row_features(row: dict, crop_pad: float, mask_threshold: int, tables) -> dict | None:
    masks = _read_masks(row)
    geo = None
    if all(name in row and pd.notna(row[name]) for name in FEATURE_NAMES):
        geo = np.asarray([float(row[name]) for name in FEATURE_NAMES], dtype=np.float32)
    if masks is None:
        if geo is None:
            return None
        return None
    dish, food = masks
    if geo is None:
        geom = mask_features(dish, food, threshold=mask_threshold, crop_pad=crop_pad)
        if not geom.valid:
            return None
        geo = geom.features.astype(np.float32)
    metric, _, debug = extract_metric_features(
        dish, food, str(row["plate_type"]), dish_id=str(row["dish_id"]),
        threshold=mask_threshold, tables=tables,
    )
    return {"geo": geo, "metric": metric, "debug": debug}


def _model_vector(model: str, geo: np.ndarray, metric: np.ndarray, food: str, plate: str) -> np.ndarray:
    metric_map = {name: float(metric[i]) for i, name in enumerate(METRIC_FEATURE_NAMES)}
    angle = np.asarray([metric_map[name] for name in ANGLE_EXTRA], dtype=np.float32)
    ruler = np.asarray([metric_map[name] for name in RULER_FEATURE_NAMES], dtype=np.float32)
    ids = np.concatenate([_one_hot(food, FOODS), _one_hot(plate, PLATES)])
    if model == "geo14_ridge":
        return geo
    if model == "geo14_plus_ids_ridge":
        return np.concatenate([geo, ids])
    if model == "geo14_plus_angle_ridge":
        return np.concatenate([geo, angle])
    if model == "ruler_only_ridge":
        return ruler
    if model == "geo14_plus_ruler_ridge":
        return np.concatenate([geo, metric])
    if model == "geo14_plus_ruler_plus_ids_ridge":
        return np.concatenate([geo, metric, ids])
    raise ValueError(model)


def run_tabular(manifest_path: Path, dishes_path: Path, classes, cfg, out_dir: Path, seed: int) -> dict:
    status_path = Path(out_dir) / "logs" / "tabular_status.json"
    if not manifest_path.is_file():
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

    def collect(split_df: pd.DataFrame) -> tuple[list[dict], bool]:
        rows = []
        for rec in split_df.to_dict("records"):
            feats = extract_row_features(rec, crop_pad, mask_threshold, tables)
            if feats is None:
                return [], False
            rows.append({**rec, **feats})
        return rows, True

    train_rows, train_ok = collect(train)
    test_rows, test_ok = collect(test)
    if not train_ok or not test_ok or not train_rows or not test_rows:
        payload = {
            "status": "masks_unavailable",
            "note": "Metric-ruler features need readable dish and food masks for every train/test photo.",
        }
        _write_json(status_path, payload)
        print("tabular skipped: mask files missing or unreadable")
        return payload

    y_train = np.asarray([float(r["volume_ml"]) for r in train_rows], dtype=np.float64)
    fitted = {}
    for model_name in TABULAR_MODELS:
        x_train = np.stack([
            _model_vector(model_name, r["geo"], r["metric"], r["food_class"], r["plate_type"])
            for r in train_rows
        ])
        fitted[model_name] = fit_ridge(x_train, y_train, alpha=RIDGE_ALPHA)

    plans = dish_view_plans(test, max_views=int(cfg.volume.max_views), seed=seed, n_random_subsets=0)
    primary = {p["dish_id"]: p for p in plans if p["view_mode"] == "primary_evenly_spaced"}
    test_by_image = {str(r["image_id"]): r for r in test_rows}

    summary_rows, per_food_rows, per_dish_rows, by_angle_rows = [], [], [], []
    ellipse_rows = []
    for rec in test_rows:
        debug = rec["debug"]
        ellipse_rows.append({
            "image_id": rec["image_id"],
            "dish_id": rec["dish_id"],
            "food_class": rec["food_class"],
            "plate_type": rec["plate_type"],
            "camera_angle": camera_angle_label(rec["image_id"]),
            "dish_ellipse_ratio_full": debug["dish_ellipse_ratio_full"],
            "rim_ellipse_ratio": debug["rim_ellipse_ratio"],
            "rim_fit_fallback": int(bool(debug["rim_fit_fallback"])),
            "rim_vs_full_ratio_delta": debug["rim_vs_full_ratio_delta"],
            "camera_elevation_deg_full": float(np.degrees(np.arcsin(np.clip(debug["dish_ellipse_ratio_full"], 0.05, 1.0)))),
            "camera_elevation_deg_rim": debug["camera_elevation_deg"],
            "full_major_px": debug["full_major_px"],
            "rim_major_px": debug["rim_major_px"],
            "split": rec["split"],
        })

    for model_name in TABULAR_MODELS:
        scaler, ridge = fitted[model_name]
        k1_true, k1_pred, k1_ids, k1_food, k1_angle = [], [], [], [], []
        dish_true, dish_pred, dish_ids, dish_food = [], [], [], []
        for rec in test_rows:
            vec = _model_vector(model_name, rec["geo"], rec["metric"], rec["food_class"], rec["plate_type"])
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
                vec = _model_vector(model_name, rec["geo"], rec["metric"], rec["food_class"], rec["plate_type"])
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
            })
        summary_rows.append(_regression_row(model_name, "image", "k1", k1_true, k1_pred, k1_ids))
        summary_rows.append(_regression_row(
            model_name, "dish", "primary_evenly_spaced", dish_true, dish_pred, dish_ids,
        ))
        k1_frame = pd.DataFrame({
            "food_class": k1_food, "dish_id": k1_ids, "true": k1_true, "pred": k1_pred, "angle": k1_angle,
        })
        for food, part in k1_frame.groupby("food_class", sort=True):
            row = _regression_row(model_name, "image", "k1", part["true"], part["pred"], part["dish_id"])
            row["food_class"] = food
            per_food_rows.append(row)
        dish_frame = pd.DataFrame({
            "food_class": dish_food, "dish_id": dish_ids, "true": dish_true, "pred": dish_pred,
        })
        for food, part in dish_frame.groupby("food_class", sort=True):
            row = _regression_row(
                model_name, "dish", "primary_evenly_spaced", part["true"], part["pred"], part["dish_id"],
            )
            row["food_class"] = food
            per_food_rows.append(row)
        for angle, part in k1_frame.groupby("angle", sort=True):
            row = _regression_row(model_name, "image", "k1", part["true"], part["pred"], part["dish_id"])
            row["camera_angle"] = angle
            by_angle_rows.append(row)

    write_exp009_csv(Path(out_dir) / "data" / "tabular_ablation_summary.csv", pd.DataFrame(summary_rows), SUMMARY_COLS)
    write_exp009_csv(Path(out_dir) / "data" / "tabular_ablation_per_food.csv", pd.DataFrame(per_food_rows), PER_FOOD_COLS)
    write_exp009_csv(Path(out_dir) / "data" / "tabular_ablation_per_dish.csv", pd.DataFrame(per_dish_rows), PER_DISH_COLS)
    write_exp009_csv(Path(out_dir) / "data" / "tabular_ablation_by_angle.csv", pd.DataFrame(by_angle_rows), BY_ANGLE_COLS)
    write_exp009_csv(Path(out_dir) / "data" / "ellipse_rim_vs_full.csv", pd.DataFrame(ellipse_rows), ELLIPSE_COLS)

    dish_ids_row = next(
        (r for r in summary_rows if r["model"] == "geo14_plus_ids_ridge" and r["eval_unit"] == "dish"),
        None,
    )
    payload = {
        "status": "ok",
        "n_train_images": int(len(train_rows)),
        "n_test_images": int(len(test_rows)),
        "n_train_dishes": int(train_dishes["dish_id"].nunique()),
        "n_test_dishes": int(test_dishes["dish_id"].nunique()),
        "fit_split": "train",
        "eval_split": "test",
        "ridge_alpha": RIDGE_ALPHA,
        "volume_kind": VOLUME_KIND,
        "exp008_geom_plus_ids_dish_mae_ml": EXP008_GEOM_PLUS_IDS_DISH_MAE_ML,
        "geo14_plus_ids_dish_mae_ml": None if dish_ids_row is None else dish_ids_row["mae_ml"],
        "feature_names_geo14": list(FEATURE_NAMES),
        "feature_names_metric": list(METRIC_FEATURE_NAMES),
        "angle_feature_names": list(ANGLE_FEATURE_NAMES),
        "ruler_feature_names": list(RULER_FEATURE_NAMES),
    }
    _write_json(status_path, payload)
    return payload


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
        "parts": parts,
        "wall_clock_s": float(time.perf_counter() - t0),
        "train_config": str(DEFAULT_TRAIN_CONFIG),
        "neural_command": (
            "cd ml && .venv/bin/python -m nutrition_ml.train_volume "
            "--config configs/volume_v2_plate_ruler.yaml --run-name exp009_plate_ruler"
        ),
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="audit", choices=("audit", "tabular", "all", "train-config"))
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--dishes", default=str(DEFAULT_DISHES))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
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
    from exp009_figures import generate_figures  # noqa: WPS433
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

    args.dishes = str(_resolve_cli_path(args.dishes))
    args.manifest = str(_resolve_cli_path(args.manifest))
    args.config = str(_resolve_cli_path(args.config) or args.config)

    print(VOLUME_NOTE)
    print(f"mode={args.mode} device={device} seed={args.seed} out_dir={out_dir}")

    parts: dict = {}
    if args.mode == "train-config":
        parts["train_config"] = {
            "status": "ok",
            "config": str(DEFAULT_TRAIN_CONFIG),
            "command": (
                "cd ml && .venv/bin/python -m nutrition_ml.train_volume "
                "--config configs/volume_v2_plate_ruler.yaml --run-name exp009_plate_ruler"
            ),
            "note": "Opt-in neural run. Compare test MAE against the EXP-007 v1 baseline 30.17 mL.",
        }
        print(parts["train_config"]["command"])
    else:
        modes = ("audit", "tabular") if args.mode == "all" else (args.mode,)
        if "audit" in modes:
            parts["audit"] = run_audit(Path(args.dishes), out_dir)
            print("audit: wrote container_dimensions_summary.csv from", args.dishes)
        if "tabular" in modes:
            parts["tabular"] = run_tabular(
                Path(args.manifest), Path(args.dishes), classes, cfg, out_dir, int(args.seed),
            )

    if args.charts:
        written = _maybe_charts(out_dir)
        parts["charts"] = [str(p) for p in written]

    meta = collect_meta(args, t0, device, parts)
    _write_json(out_dir / "logs" / "exp009_meta.json", meta)
    print(f"wrote {out_dir} in {meta['wall_clock_s']:.1f} s")
    return out_dir


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
