"""Read-only EXP-011 diagnostics: ghormeh overprediction bias and vol3 conversion.

    python scripts/experiments/diagnose_ghormeh_and_vol3.py
    python scripts/experiments/diagnose_ghormeh_and_vol3.py --manifest ml/data_manifest/dishes.csv

Writes under `report/experiments/EXP-011_neural_ruler_depth/data/diagnostics/` when run
on the laptop. Does not train, does not drop dishes, and never writes private columns.
Cooker labels, if present, are mapped to `self-cooked` / `other person` or omitted.

Volume training still targets `vol1_visual_ml`. This script evaluates the class-dependent
`vol3 / vol1` conversion separately. Ratios are fit on the train split only.
When `use_for_volume_real` is present, both fitting and evaluation keep only rows
with `use_for_volume_real == 1`. `GHORMEH-4` stays in segmentation and vol1
(`excluded=0`, `use_for_segmentation=1`, `use_for_volume_visual=1`) with raw
`vol3_real_ml=115` intact; `use_for_volume_real=0` because vol3/vol1 is 0.6765
versus 0.93-1.03 for all other ghormeh dishes (Ali, 2026-12-22). `exclude_reason`
stays empty: loaders in `ml/src/` and `ml/scripts/` do not drop dishes from a
non-empty `exclude_reason`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ML_ROOT.parent
sys.path.insert(0, str(ML_ROOT / "src"))

from nutrition_ml.eval_baselines import PRIVATE_COLUMNS, assert_no_private_columns, mae, r2_score  # noqa: E402

DEFAULT_DISHES = ML_ROOT / "data_manifest" / "dishes.csv"
DEFAULT_SPLITS = ML_ROOT / "data_manifest" / "splits.csv"
DEFAULT_OUT = REPO_ROOT / "report" / "experiments" / "EXP-011_neural_ruler_depth" / "data" / "diagnostics"
DEFAULT_EXP009 = (
    REPO_ROOT / "report" / "experiments" / "EXP-009_plate_metric_ruler" / "data" / "tabular_ablation_per_dish.csv"
)
DEFAULT_EXP009_NEURAL = (
    REPO_ROOT / "report" / "experiments" / "EXP-009_plate_metric_ruler" / "data" / "neural_stage2_oracle_per_dish.csv"
)
DEFAULT_EXP010 = (
    REPO_ROOT / "report" / "experiments" / "EXP-010_depth_height_features" / "data" / "depth_ablation_per_dish.csv"
)
FLAGGED_DISHES = ("GHEIMEH-4a", "GHORMEH-4", "ESTAMBOLI-19", "POLO-3")
DEPTH_STAT_NAMES = ("depth_h_neg_frac", "depth_h_median", "depth_h_rim_to_center")
PATH_COLUMNS = frozenset({
    "image_path", "dish_mask_path", "food_mask_path", "rel_path",
    "raw_counterpart_rel_path", "container_mask_path",
})
COOKER_SELF = {"self_cooked", "self-cooked", "myself", "self"}
COOKER_OTHER = {"other_person", "other person", "other"}
ESTIMATORS = ("median_ratio", "ratio_of_means", "ols_zero_intercept_slope")


def map_cooker_label(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().lower().replace("-", "_")
    text_spaced = str(value).strip().lower()
    if text in COOKER_SELF or text_spaced in COOKER_SELF:
        return "self-cooked"
    if text in COOKER_OTHER or text_spaced in COOKER_OTHER:
        return "other person"
    return None


def strip_private_columns(df: pd.DataFrame) -> pd.DataFrame:
    drop = [
        c for c in df.columns
        if str(c).strip().lower() in PRIVATE_COLUMNS or c in PATH_COLUMNS
    ]
    return df.drop(columns=drop, errors="ignore").copy()


def public_diagnostic_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cooker_src = None
    for col in ("cooker", "source", "cooked_by"):
        if col in out.columns:
            cooker_src = col
            break
    if cooker_src is not None:
        mapped = out[cooker_src].map(map_cooker_label)
        if mapped.notna().any():
            out["cooker"] = mapped
        elif "cooker" in out.columns and cooker_src != "cooker":
            out = out.drop(columns=["cooker"])
    out = strip_private_columns(out)
    if "cooker" in out.columns:
        out["cooker"] = out["cooker"].map(lambda v: v if v in {"self-cooked", "other person"} else np.nan)
    assert_no_private_columns(out)
    return out


def _food_id(value) -> str:
    text = str(value).strip().lower()
    aliases = {"gheimeh": "gheymeh", "gheymeh": "gheymeh", "ghormeh": "ghormeh",
               "polo": "polo", "estamboli": "estamboli"}
    return aliases.get(text, text)


def load_dishes_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    if "food_id" in df.columns:
        df["food_class"] = df["food_id"].map(_food_id)
    elif "food_class" in df.columns:
        df["food_class"] = df["food_class"].map(_food_id)
    if "container" in df.columns and "plate_type" not in df.columns:
        df["plate_type"] = df["container"].astype(str)
    if "vol1_visual_ml" not in df.columns and "volume_ml" in df.columns:
        df["vol1_visual_ml"] = pd.to_numeric(df["volume_ml"], errors="coerce")
    for col in ("vol1_visual_ml", "vol3_real_ml", "weight_g", "ratio_vol3_over_vol1"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["dish_id"] = df["dish_id"].astype(str)
    return df


def attach_splits(dishes: pd.DataFrame, splits: pd.DataFrame | None) -> pd.DataFrame:
    out = dishes.copy()
    if "split" in out.columns and out["split"].notna().any():
        out["split"] = out["split"].astype(str).str.strip().str.lower()
        return out
    if splits is None or splits.empty:
        return out
    table = splits.copy()
    table["dish_id"] = table["dish_id"].astype(str)
    split_col = "fixed_split" if "fixed_split" in table.columns else "split"
    mapping = table.set_index("dish_id")[split_col].astype(str).str.strip().str.lower()
    out["split"] = out["dish_id"].map(mapping)
    return out


def filter_use_for_volume_real(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows allowed for vol3. If the flag column is absent, keep every row."""
    if "use_for_volume_real" not in df.columns:
        return df
    flag = pd.to_numeric(df["use_for_volume_real"], errors="coerce").fillna(0)
    return df.loc[flag.astype(int) == 1].copy()


def vol3_availability(df: pd.DataFrame) -> dict:
    present = "vol3_real_ml" in df.columns and pd.to_numeric(df["vol3_real_ml"], errors="coerce").notna().any()
    return {
        "vol3_present": bool(present),
        "n_vol3": int(pd.to_numeric(df["vol3_real_ml"], errors="coerce").notna().sum()) if "vol3_real_ml" in df.columns else 0,
        "n_dishes": int(len(df)),
    }


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    public = public_diagnostic_frame(df)
    public.to_csv(path, index=False)
    return path


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _prediction_table(path: Path, model: str | None = None) -> pd.DataFrame:
    if path is None or not Path(path).is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = strip_private_columns(df)
    if model and "model" in df.columns:
        df = df[df["model"] == model].copy()
    if "view_mode" in df.columns:
        primary = df[df["view_mode"] == "primary_evenly_spaced"]
        if not primary.empty:
            df = primary
    if "pred_ml" not in df.columns and "pred_mv_ml" in df.columns:
        df["pred_ml"] = df["pred_mv_ml"]
    if "true_vol1_ml" not in df.columns and "true_vol1_ml" not in df.columns:
        pass
    if "err_ml" not in df.columns and {"pred_ml", "true_vol1_ml"} <= set(df.columns):
        df["err_ml"] = df["pred_ml"] - df["true_vol1_ml"]
    return df


def ghormeh_bias_breakdown(dishes: pd.DataFrame, per_dish: pd.DataFrame,
                           depth_stats: pd.DataFrame | None = None) -> pd.DataFrame:
    base = dishes.copy()
    base["food_class"] = base["food_class"].map(_food_id)
    ghormeh = base[base["food_class"] == "ghormeh"].copy()
    preds = per_dish.copy() if per_dish is not None else pd.DataFrame()
    if not preds.empty:
        preds["dish_id"] = preds["dish_id"].astype(str)
        keep = [c for c in ("dish_id", "model", "pred_ml", "err_ml", "true_vol1_ml", "plate_type") if c in preds.columns]
        preds = preds[keep]
        ghormeh = ghormeh.merge(preds, on="dish_id", how="left", suffixes=("", "_pred"))
    if depth_stats is not None and not depth_stats.empty:
        stats = depth_stats.copy()
        stats["dish_id"] = stats["dish_id"].astype(str)
        cols = ["dish_id"] + [c for c in DEPTH_STAT_NAMES if c in stats.columns]
        ghormeh = ghormeh.merge(stats[cols], on="dish_id", how="left")
    if "true_vol1_ml" not in ghormeh.columns:
        ghormeh["true_vol1_ml"] = ghormeh.get("vol1_visual_ml")
    if "err_ml" not in ghormeh.columns and {"pred_ml", "true_vol1_ml"} <= set(ghormeh.columns):
        ghormeh["err_ml"] = ghormeh["pred_ml"] - ghormeh["true_vol1_ml"]
    ghormeh["volume_kind"] = "vol1_visual_ml"
    return public_diagnostic_frame(ghormeh)


def ghormeh_train_test_distribution(dishes: pd.DataFrame) -> pd.DataFrame:
    df = dishes.copy()
    df["food_class"] = df["food_class"].map(_food_id)
    part = df[df["food_class"] == "ghormeh"].copy()
    if "split" not in part.columns:
        part["split"] = "unknown"
    rows = []
    for split, group in part.groupby(part["split"].fillna("unknown"), sort=True):
        rows.append({
            "food_class": "ghormeh",
            "split": split,
            "n_dishes": int(len(group)),
            "vol1_visual_ml": float(pd.to_numeric(group["vol1_visual_ml"], errors="coerce").mean()),
            "weight_g": float(pd.to_numeric(group["weight_g"], errors="coerce").mean()) if "weight_g" in group.columns else float("nan"),
            "vol1_min_ml": float(pd.to_numeric(group["vol1_visual_ml"], errors="coerce").min()),
            "vol1_max_ml": float(pd.to_numeric(group["vol1_visual_ml"], errors="coerce").max()),
            "volume_kind": "vol1_visual_ml",
        })
    # Keep dish-level rows as well so tests can compute means from the returned frame.
    dish_rows = part.copy()
    dish_rows["volume_kind"] = "vol1_visual_ml"
    summary = pd.DataFrame(rows)
    # Tests call `.loc[dist["split"]=="train", "vol1_visual_ml"].mean()` so return dish-level rows.
    return public_diagnostic_frame(dish_rows if not dish_rows.empty else summary)


def fit_vol3_ratios_train_only(dishes: pd.DataFrame, split_col: str = "split") -> pd.DataFrame:
    status = vol3_availability(dishes)
    if not status["vol3_present"]:
        return pd.DataFrame([{
            "food_class": food, "median_ratio": np.nan, "ratio_of_means": np.nan,
            "ols_zero_intercept_slope": np.nan, "n_train": 0, "fit_split": "train",
            "status": "missing_vol3",
        } for food in sorted(set(dishes.get("food_class", pd.Series(dtype=str)).map(_food_id)))])
    df = dishes.copy()
    df["food_class"] = df["food_class"].map(_food_id)
    if split_col not in df.columns:
        raise ValueError(f"missing split column {split_col}")
    train = df[df[split_col].astype(str).str.lower() == "train"].copy()
    train = filter_use_for_volume_real(train)
    train = train[train["vol1_visual_ml"] > 0]
    train = train[train["vol3_real_ml"].notna()]
    rows = []
    for food, part in train.groupby("food_class", sort=True):
        vol1 = part["vol1_visual_ml"].to_numpy(dtype=np.float64)
        vol3 = part["vol3_real_ml"].to_numpy(dtype=np.float64)
        ratio = vol3 / vol1
        denom = float(np.sum(vol1 ** 2))
        slope = float(np.sum(vol1 * vol3) / denom) if denom > 0 else float("nan")
        rows.append({
            "food_class": food,
            "median_ratio": float(np.median(ratio)),
            "ratio_of_means": float(np.mean(vol3) / np.mean(vol1)) if np.mean(vol1) else float("nan"),
            "ols_zero_intercept_slope": slope,
            "n_train": int(len(part)),
            "fit_split": "train",
            "status": "ok",
            "volume_kind": "vol3_real_ml",
        })
    return pd.DataFrame(rows)


def _ratio_for(fitted: pd.DataFrame, food: str, estimator: str) -> float:
    part = fitted[fitted["food_class"] == _food_id(food)]
    if part.empty or estimator not in part.columns:
        return float("nan")
    return float(part.iloc[0][estimator])


def evaluate_vol3_conversion(
    dishes: pd.DataFrame,
    fitted: pd.DataFrame,
    *,
    splits: tuple[str, ...] = ("val", "test"),
    estimator: str = "median_ratio",
    vol1_source: str = "oracle",
    predictions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = dishes.copy()
    df["food_class"] = df["food_class"].map(_food_id)
    df = filter_use_for_volume_real(df)
    rows = []
    pred_map = {}
    if predictions is not None and not predictions.empty:
        pred_map = {
            str(r["dish_id"]): float(r["pred_ml"])
            for r in predictions.to_dict("records")
            if pd.notna(r.get("pred_ml"))
        }
    for split in splits:
        part = df[df["split"].astype(str).str.lower() == split].copy()
        y_true, y_pred, ids = [], [], []
        for rec in part.to_dict("records"):
            if vol1_source == "oracle":
                vol1 = rec.get("vol1_visual_ml")
            else:
                vol1 = pred_map.get(str(rec["dish_id"]))
            ratio = _ratio_for(fitted, rec["food_class"], estimator)
            vol3 = rec.get("vol3_real_ml")
            if vol1 is None or vol3 is None or not np.isfinite(vol1) or not np.isfinite(vol3) or not np.isfinite(ratio):
                continue
            y_true.append(float(vol3))
            y_pred.append(float(vol1) * float(ratio))
            ids.append(str(rec["dish_id"]))
        t = np.asarray(y_true, dtype=np.float64)
        p = np.asarray(y_pred, dtype=np.float64)
        rows.append({
            "eval_split": split,
            "estimator": estimator,
            "vol1_source": vol1_source,
            "n": int(t.size),
            "mae_ml": mae(t, p) if t.size else float("nan"),
            "rmse_ml": float(np.sqrt(np.mean((p - t) ** 2))) if t.size else float("nan"),
            "r2": r2_score(t, p) if t.size else float("nan"),
            "bias_ml": float(np.mean(p - t)) if t.size else float("nan"),
            "fit_split": "train",
            "volume_kind": "vol3_real_ml",
        })
    return pd.DataFrame(rows)


def flag_manifest_outliers(dishes: pd.DataFrame, dish_ids=FLAGGED_DISHES) -> pd.DataFrame:
    df = dishes.copy()
    df["food_class"] = df["food_class"].map(_food_id)
    df["vol1_visual_ml"] = pd.to_numeric(df["vol1_visual_ml"], errors="coerce")
    df["weight_g"] = pd.to_numeric(df.get("weight_g"), errors="coerce")
    df["vol_over_weight"] = df["vol1_visual_ml"] / df["weight_g"].replace(0, np.nan)
    rows = []
    for dish_id in dish_ids:
        hit = df[df["dish_id"] == str(dish_id)]
        if hit.empty:
            rows.append({
                "dish_id": dish_id, "status": "missing", "removed": 0,
                "z_vol1": np.nan, "z_weight_g": np.nan, "z_vol_over_weight": np.nan,
            })
            continue
        rec = hit.iloc[0]
        food = rec["food_class"]
        cohort = df[df["food_class"] == food]
        def zscore(series, value):
            vals = pd.to_numeric(series, errors="coerce").dropna()
            if len(vals) < 2 or not np.isfinite(value):
                return float("nan")
            std = float(vals.std(ddof=0))
            if std < 1e-12:
                return 0.0
            return float((float(value) - float(vals.mean())) / std)
        rows.append({
            "dish_id": str(dish_id),
            "food_class": food,
            "plate_type": rec.get("plate_type"),
            "split": rec.get("split"),
            "weight_g": rec.get("weight_g"),
            "vol1_visual_ml": rec.get("vol1_visual_ml"),
            "vol3_real_ml": rec.get("vol3_real_ml") if "vol3_real_ml" in rec else np.nan,
            "vol_over_weight": rec.get("vol_over_weight"),
            "z_vol1": zscore(cohort["vol1_visual_ml"], rec.get("vol1_visual_ml")),
            "z_weight_g": zscore(cohort["weight_g"], rec.get("weight_g")),
            "z_vol_over_weight": zscore(cohort["vol_over_weight"], rec.get("vol_over_weight")),
            "z_vol1_over_weight": zscore(cohort["vol_over_weight"], rec.get("vol_over_weight")),
            "removed": 0,
            "status": "audited_kept",
            "volume_kind": "vol1_visual_ml",
        })
    return public_diagnostic_frame(pd.DataFrame(rows))


def _load_depth_stats(args) -> pd.DataFrame:
    if args.depth_stats and Path(args.depth_stats).is_file():
        df = pd.read_csv(args.depth_stats)
        return strip_private_columns(df)
    cache = Path(args.depth_cache) / str(args.backend) if args.depth_cache else None
    # Per-image cache is not summarised here unless a stats CSV is supplied.
    _ = cache
    return pd.DataFrame()


def run(args: argparse.Namespace) -> Path:
    dishes_path = Path(args.manifest)
    dishes = load_dishes_table(dishes_path)
    splits = pd.read_csv(args.splits) if args.splits and Path(args.splits).is_file() else None
    dishes = attach_splits(dishes, splits)
    dishes = public_diagnostic_frame(dishes)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp010 = _prediction_table(Path(args.exp010_per_dish), model="geo14_plus_ruler_plus_depth_ridge")
    exp009 = _prediction_table(Path(args.exp009_per_dish), model="geo14_plus_ruler_ridge")
    neural = _prediction_table(Path(args.exp009_neural_per_dish))
    depth_stats = _load_depth_stats(args)

    pred_for_bias = exp010 if not exp010.empty else exp009
    breakdown = ghormeh_bias_breakdown(dishes, pred_for_bias, depth_stats=depth_stats if not depth_stats.empty else None)
    dist = ghormeh_train_test_distribution(attach_splits(load_dishes_table(dishes_path), splits))
    _write_csv(out_dir / "ghormeh_bias_breakdown.csv", breakdown)
    _write_csv(out_dir / "ghormeh_train_test_distribution.csv", dist)

    vol3_status = vol3_availability(load_dishes_table(dishes_path))
    fitted = fit_vol3_ratios_train_only(attach_splits(load_dishes_table(dishes_path), splits))
    _write_csv(out_dir / "vol3_ratios_train_only.csv", fitted if not fitted.empty else pd.DataFrame([{"status": "missing_vol3"}]))

    eval_frames = []
    if vol3_status["vol3_present"] and not fitted.empty and "median_ratio" in fitted.columns:
        joined = attach_splits(load_dishes_table(dishes_path), splits)
        for estimator in ESTIMATORS:
            eval_frames.append(evaluate_vol3_conversion(
                joined, fitted, splits=("val", "test"), estimator=estimator, vol1_source="oracle",
            ))
            if not exp010.empty:
                eval_frames.append(evaluate_vol3_conversion(
                    joined, fitted, splits=("val", "test"), estimator=estimator,
                    vol1_source="exp010_ridge", predictions=exp010,
                ))
    if eval_frames:
        _write_csv(out_dir / "vol3_conversion_eval.csv", pd.concat(eval_frames, ignore_index=True))
    else:
        _write_csv(out_dir / "vol3_conversion_eval.csv", pd.DataFrame([{
            "status": "missing_vol3", "volume_kind": "vol3_real_ml", "fit_split": "train",
        }]))

    outliers = flag_manifest_outliers(attach_splits(load_dishes_table(dishes_path), splits))
    _write_csv(out_dir / "manifest_outlier_audit.csv", outliers)

    payload = {
        "status": "ok",
        "manifest": str(dishes_path),
        "vol3": vol3_status,
        "n_ghormeh_rows": int(len(breakdown)),
        "n_outliers_audited": int(len(outliers)),
        "exp009_rows": int(len(exp009)),
        "exp009_neural_rows": int(len(neural)),
        "exp010_rows": int(len(exp010)),
        "volume_kind_train_target": "vol1_visual_ml",
        "vol3_conversion_evaluated": bool(vol3_status["vol3_present"]),
        "privacy": "source/note/paths dropped; cooker mapped or omitted",
    }
    _write_json(out_dir / "diagnostic_status.json", payload)
    print(f"wrote diagnostics under {out_dir}")
    return out_dir


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DEFAULT_DISHES), help="dishes.csv (vol3 optional)")
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--exp009-per-dish", default=str(DEFAULT_EXP009))
    ap.add_argument("--exp009-neural-per-dish", default=str(DEFAULT_EXP009_NEURAL))
    ap.add_argument("--exp010-per-dish", default=str(DEFAULT_EXP010))
    ap.add_argument("--depth-stats", default="")
    ap.add_argument("--depth-cache", default=str(ML_ROOT / "cache" / "depth"))
    ap.add_argument("--backend", default="dav2_small")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
