"""EXP-008 container-food shortcut test.

    python -m nutrition_ml.shortcut_test --mode audit
    python -m nutrition_ml.shortcut_test --mode all --charts --device auto --seed 42

Part 1 (`audit`) reads only `ml/data_manifest/dishes.csv` and needs no photos or
checkpoints. Parts 2-4 need laptop files (training manifest, YOLO cache, weights)
and report a missing-file status instead of inventing numbers.

Volume probes score visual volume (`vol1_visual_ml`) only. Real volume (`vol3`)
is not computed: the repository does not implement the D-024 conversion.

Public CSVs keep an allowlist of columns. Private Excel fields (`source`, `note`,
home/cafeteria/provider details) and image paths are never written.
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
import torch

from .config import PROJECT_ROOT, ClassSpace, class_space, load_config, resolve_path
from .eval_baselines import (
    DEFAULT_MANIFEST,
    DEFAULT_SEG_WEIGHTS,
    DEFAULT_VOLUME_WEIGHTS,
    DEFAULT_YOLO_DATA,
    PRIVATE_COLUMNS,
    VOLUME_KIND,
    VOLUME_NOTE,
    dish_id_from_image_id,
    dish_view_plans,
    list_yolo_split_images,
    load_eval_manifest,
    load_oracle_view,
    load_volume_model,
    mae,
    predict_volume_torch,
    r2_score,
    resolve_device,
    try_pack_views,
    write_public_csv,
)
from .geometry import FEATURE_NAMES, binarize, mask_features, read_rgb
from .pilot.segment import YoloSegmenter
from .queue.provenance import read_host_facts

REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_OUT_DIR = REPO_ROOT / "report" / "experiments" / "EXP-008_container_food_shortcut"
DEFAULT_DISHES = PROJECT_ROOT / "data_manifest" / "dishes.csv"
DEFAULT_CACHE = PROJECT_ROOT / "cache" / "v1_640"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline_volume_v1.yaml"
DEFAULT_EXP007_DIR = REPO_ROOT / "report" / "experiments" / "EXP-007_baseline_test_eval"
TEHRAN_OFFSET_HOURS = 3.5

NEUTRAL_GRAY = 114
MASK_THRESHOLD = 127
FOOD_CROP_PAD = 0.05
RIDGE_ALPHA = 1.0

FOODS = ("polo", "ghormeh", "gheymeh", "estamboli")
PLATES = (
    "stew_gray_plate",
    "stew_pink_plate",
    "stew_black_bowl",
    "rice_gray_plate",
    "rice_pink_plate",
    "rice_black_plate",
)
RICE_FOODS = frozenset({"polo", "estamboli"})
STEW_FOODS = frozenset({"ghormeh", "gheymeh"})
RICE_PLATES = frozenset({"rice_gray_plate", "rice_pink_plate", "rice_black_plate"})
STEW_PLATES = frozenset({"stew_gray_plate", "stew_pink_plate", "stew_black_bowl"})
WITHIN_GROUP_FOOD = {
    "polo": "estamboli",
    "estamboli": "polo",
    "ghormeh": "gheymeh",
    "gheymeh": "ghormeh",
}

STAGE1_INTERVENTIONS = (
    "baseline",
    "food_only_gray",
    "food_only_black",
    "food_crop_tight_gray",
    "plate_only_no_food_gray",
)
STAGE2_PROBES = (
    "baseline",
    "plate_id_swap_within_type",
    "plate_id_swap_cross_type",
    "food_id_swap_within_group",
    "food_id_swap_cross_group",
    "image_zeroed_gray",
    "image_and_mask_zeroed",
    "geom_zeroed",
    "food_id_unknown",
    "plate_id_unknown",
)
TABULAR_MODELS = (
    "global_mean",
    "food_mean_only",
    "container_mean_only",
    "food_x_container_mean",
    "geom_ridge",
    "geom_plus_ids_ridge",
)

PATH_COLUMNS = frozenset({
    "image_path", "dish_mask_path", "food_mask_path", "rel_path",
    "raw_counterpart_rel_path", "container_mask_path",
})

AUDIT_FOOD_X_CONTAINER_COLS = (
    "food_class", "food_group", "container", "container_group",
    "n_dishes", "n_annotated_photos",
)
AUDIT_SUMMARY_COLS = (
    "n_dishes", "n_annotated_photos", "n_foods", "n_containers",
    "cramers_v_food_container", "chi2_food_container",
    "mutual_info_bits", "normalized_mi",
    "entropy_food_bits", "entropy_container_bits",
    "conditional_entropy_food_given_container_bits",
    "food_group_from_container_accuracy",
    "eta2_vol1_container", "eta2_vol1_food", "eta2_vol1_food_x_container",
    "eta2_vol3_container", "eta2_vol3_food", "eta2_vol3_food_x_container",
    "n_dishes_vol1", "n_dishes_vol3",
    "source_file", "excluded_rule", "unit",
)
AUDIT_VOLUME_COLS = (
    "group_kind", "container", "food_class",
    "n_dishes",
    "n_vol1", "vol1_mean_ml", "vol1_std_ml", "vol1_min_ml", "vol1_max_ml",
    "n_vol3", "vol3_mean_ml", "vol3_std_ml", "vol3_min_ml", "vol3_max_ml",
    "eta2_vol1_container", "eta2_vol1_food", "eta2_vol1_food_x_container",
    "eta2_vol3_container", "eta2_vol3_food", "eta2_vol3_food_x_container",
)
TABULAR_SUMMARY_COLS = (
    "model", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2",
    "fit_split", "eval_split", "volume_kind", "status",
)
TABULAR_PER_DISH_COLS = (
    "model", "dish_id", "food_class", "plate_type", "n_images",
    "true_vol1_ml", "pred_ml", "err_ml", "abs_err_ml",
    "eval_unit", "view_mode", "volume_kind",
)
STAGE1_SUMMARY_COLS = (
    "intervention", "n_images", "n_dishes",
    "detection_rate", "food_acc", "plate_acc",
    "mean_food_confidence", "mean_food_mask_iou",
    "within_group_error_rate", "cross_group_error_rate",
    "hallucinated_food_rate", "volume_kind",
)
STAGE1_PER_FOOD_COLS = (
    "intervention", "food_class", "n_images",
    "detection_rate", "food_acc", "plate_acc",
    "mean_food_confidence", "mean_food_mask_iou",
    "within_group_error_rate", "cross_group_error_rate",
    "hallucinated_food_rate",
)
STAGE1_CONFUSION_COLS = (
    "intervention", "true_food_class", "pred_food_class", "n",
)
STAGE1_PER_IMAGE_COLS = (
    "image_id", "dish_id", "intervention",
    "true_food_class", "true_plate_type",
    "pred_food_class", "pred_plate_type",
    "food_detected", "food_correct", "plate_correct",
    "food_confidence", "food_mask_iou",
    "within_group_error", "cross_group_error", "hallucinated_food",
)
STAGE2_SUMMARY_COLS = (
    "probe", "view_mode", "n", "n_dishes",
    "mae_ml", "r2", "baseline_mae_ml", "delta_mae_ml",
    "mean_signed_shift_ml", "mean_abs_shift_ml",
    "volume_kind",
)
STAGE2_PER_FOOD_COLS = (
    "probe", "view_mode", "food_class", "n",
    "mae_ml", "r2", "baseline_mae_ml", "delta_mae_ml",
    "mean_signed_shift_ml", "mean_abs_shift_ml",
)
STAGE2_PLATE_SWAP_COLS = (
    "probe", "view_mode", "true_plate_type", "swapped_plate_type",
    "n", "n_dishes",
    "mean_signed_shift_ml", "mean_abs_shift_ml",
    "mae_ml", "baseline_mae_ml", "delta_mae_ml", "r2",
    "volume_kind",
)
STAGE2_PER_ITEM_COLS = (
    "probe", "view_mode", "dish_id", "image_id",
    "food_class", "plate_type", "swapped_food_class", "swapped_plate_type",
    "true_vol1_ml", "pred_base_ml", "pred_ml",
    "signed_shift_ml", "abs_shift_ml", "abs_err_ml",
    "k_views", "volume_kind",
)


# --------------------------------------------------------------------------- groups / ids
def food_group(food: str) -> str:
    name = str(food).strip().lower()
    if name in RICE_FOODS:
        return "rice"
    if name in STEW_FOODS:
        return "stew"
    raise ValueError(f"unknown food class: {food!r}")


def container_group(container: str) -> str:
    name = str(container).strip()
    if name in RICE_PLATES:
        return "rice"
    if name in STEW_PLATES:
        return "stew"
    raise ValueError(f"unknown container: {container!r}")


def plates_of_type(group: str) -> tuple[str, ...]:
    if group == "rice":
        return tuple(p for p in PLATES if p in RICE_PLATES)
    if group == "stew":
        return tuple(p for p in PLATES if p in STEW_PLATES)
    raise ValueError(group)


def foods_of_group(group: str) -> tuple[str, ...]:
    if group == "rice":
        return tuple(f for f in FOODS if f in RICE_FOODS)
    if group == "stew":
        return tuple(f for f in FOODS if f in STEW_FOODS)
    raise ValueError(group)


def plate_swap_targets(plate: str, kind: str) -> list[str]:
    """Other containers of the same type (`within_type`) or the opposite type (`cross_type`)."""
    group = container_group(plate)
    if kind == "within_type":
        pool = plates_of_type(group)
    elif kind == "cross_type":
        pool = plates_of_type("stew" if group == "rice" else "rice")
    else:
        raise ValueError(kind)
    return [p for p in pool if p != plate]


def food_swap_targets(food: str, kind: str) -> list[str]:
    """Within-group partner, or every food of the opposite group. Never a self-swap."""
    name = str(food).strip().lower()
    if kind == "within_group":
        partner = WITHIN_GROUP_FOOD[name]
        return [partner] if partner != name else []
    if kind == "cross_group":
        other = "stew" if food_group(name) == "rice" else "rice"
        return [f for f in foods_of_group(other) if f != name]
    raise ValueError(kind)


# --------------------------------------------------------------------------- audit math
def _as_labels(values) -> np.ndarray:
    return np.asarray([str(v) for v in values])


def contingency_counts(x, y) -> tuple[np.ndarray, list[str], list[str]]:
    xs, ys = _as_labels(x), _as_labels(y)
    x_levels = sorted(set(xs.tolist()))
    y_levels = sorted(set(ys.tolist()))
    table = np.zeros((len(x_levels), len(y_levels)), dtype=np.float64)
    x_index = {name: i for i, name in enumerate(x_levels)}
    y_index = {name: i for i, name in enumerate(y_levels)}
    for a, b in zip(xs, ys):
        table[x_index[a], y_index[b]] += 1.0
    return table, x_levels, y_levels


def chi_square_stat(table: np.ndarray) -> float:
    observed = np.asarray(table, dtype=np.float64)
    n = float(observed.sum())
    if n <= 0:
        return float("nan")
    expected = np.outer(observed.sum(1), observed.sum(0)) / n
    mask = expected > 0
    return float(np.sum((observed[mask] - expected[mask]) ** 2 / expected[mask]))


def cramers_v(x, y) -> float:
    """Bias-uncorrected Cramér's V from the contingency table. 0 = independent, 1 = determined."""
    table, _, _ = contingency_counts(x, y)
    n = float(table.sum())
    r, c = table.shape
    denom_k = min(r - 1, c - 1)
    if n <= 0 or denom_k <= 0:
        return float("nan")
    chi2 = chi_square_stat(table)
    return float(np.sqrt(chi2 / (n * denom_k)))


def _entropy_bits(labels) -> float:
    arr = _as_labels(labels)
    if arr.size == 0:
        return float("nan")
    _, counts = np.unique(arr, return_counts=True)
    p = counts.astype(np.float64) / float(arr.size)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def mutual_information_bits(x, y) -> float:
    """I(X;Y) in bits, exact on the empirical joint."""
    xs, ys = _as_labels(x), _as_labels(y)
    if xs.size == 0:
        return float("nan")
    return float(_entropy_bits(xs) + _entropy_bits(ys) - _entropy_bits(
        np.array([f"{a}\t{b}" for a, b in zip(xs, ys)])
    ))


def normalized_mutual_information(x, y) -> float:
    """NMI = I(X;Y) / sqrt(H(X) H(Y)). 1 when either variable determines the other."""
    hx, hy = _entropy_bits(x), _entropy_bits(y)
    mi = mutual_information_bits(x, y)
    denom = float(np.sqrt(hx * hy)) if np.isfinite(hx) and np.isfinite(hy) else 0.0
    if denom <= 0:
        return float("nan")
    return float(mi / denom)


def conditional_entropy_bits(y, given) -> float:
    """H(Y | given) = H(Y, given) - H(given), bits."""
    ys, gs = _as_labels(y), _as_labels(given)
    joint = np.array([f"{a}\t{b}" for a, b in zip(ys, gs)])
    return float(_entropy_bits(joint) - _entropy_bits(gs))


def eta_squared(values, groups) -> float:
    """ANOVA η² = SS_between / SS_total. Share of variance of `values` explained by `groups`."""
    y = np.asarray(values, dtype=np.float64)
    g = _as_labels(groups)
    mask = np.isfinite(y)
    y, g = y[mask], g[mask]
    if y.size < 2:
        return float("nan")
    grand = float(np.mean(y))
    ss_tot = float(np.sum((y - grand) ** 2))
    if ss_tot <= 0:
        return float("nan")
    ss_between = 0.0
    for name in np.unique(g):
        part = y[g == name]
        ss_between += float(part.size) * (float(np.mean(part)) - grand) ** 2
    return float(ss_between / ss_tot)


def food_group_from_container_accuracy(foods, containers) -> float:
    foods = list(foods)
    containers = list(containers)
    if not foods:
        return float("nan")
    correct = 0
    for food, container in zip(foods, containers):
        if food_group(food) == container_group(container):
            correct += 1
    return float(correct / len(foods))


def _volume_stats(series: pd.Series) -> dict:
    vals = pd.to_numeric(series, errors="coerce")
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.empty:
        return {"n": 0, "mean": float("nan"), "std": float("nan"),
                "min": float("nan"), "max": float("nan")}
    return {
        "n": int(vals.size),
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


def load_audit_dishes(path: str | Path) -> pd.DataFrame:
    """Load dishes.csv, drop excluded=1, keep public columns only."""
    raw = pd.read_csv(path)
    present_private = [c for c in raw.columns if str(c).strip().lower() in PRIVATE_COLUMNS]
    if present_private:
        raw = raw.drop(columns=present_private)
    needed = ("dish_id", "food_id", "container", "n_annotated_photos", "excluded")
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValueError(f"dishes.csv is missing columns: {missing}")
    df = raw.copy()
    df["dish_id"] = df["dish_id"].astype(str)
    df["food_class"] = df["food_id"].astype(str).str.strip().str.lower()
    df["container"] = df["container"].astype(str).str.strip()
    df["excluded"] = pd.to_numeric(df["excluded"], errors="coerce").fillna(0).astype(int)
    df["n_annotated_photos"] = pd.to_numeric(df["n_annotated_photos"], errors="coerce").fillna(0).astype(int)
    df["vol1_visual_ml"] = pd.to_numeric(df.get("vol1_visual_ml"), errors="coerce")
    df["vol3_real_ml"] = pd.to_numeric(df.get("vol3_real_ml"), errors="coerce")
    df = df[df["excluded"] != 1].copy()
    df["food_group"] = df["food_class"].map(food_group)
    df["container_group"] = df["container"].map(container_group)
    keep = [
        "dish_id", "food_class", "food_group", "container", "container_group",
        "n_annotated_photos", "vol1_visual_ml", "vol3_real_ml",
    ]
    return df.loc[:, keep].reset_index(drop=True)


def run_audit(dishes_path: str | Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    dishes = load_audit_dishes(dishes_path)
    rows = []
    for (food, container), part in dishes.groupby(["food_class", "container"], sort=True):
        rows.append({
            "food_class": food,
            "food_group": food_group(food),
            "container": container,
            "container_group": container_group(container),
            "n_dishes": int(len(part)),
            "n_annotated_photos": int(part["n_annotated_photos"].sum()),
        })
    food_x_container = pd.DataFrame(rows)

    foods = dishes["food_class"].tolist()
    containers = dishes["container"].tolist()
    vol1 = dishes["vol1_visual_ml"]
    vol3 = dishes["vol3_real_ml"]
    food_x = dishes["food_class"] + "\t" + dishes["container"]
    summary = {
        "n_dishes": int(len(dishes)),
        "n_annotated_photos": int(dishes["n_annotated_photos"].sum()),
        "n_foods": int(dishes["food_class"].nunique()),
        "n_containers": int(dishes["container"].nunique()),
        "cramers_v_food_container": cramers_v(foods, containers),
        "chi2_food_container": chi_square_stat(contingency_counts(foods, containers)[0]),
        "mutual_info_bits": mutual_information_bits(foods, containers),
        "normalized_mi": normalized_mutual_information(foods, containers),
        "entropy_food_bits": _entropy_bits(foods),
        "entropy_container_bits": _entropy_bits(containers),
        "conditional_entropy_food_given_container_bits": conditional_entropy_bits(foods, containers),
        "food_group_from_container_accuracy": food_group_from_container_accuracy(foods, containers),
        "eta2_vol1_container": eta_squared(vol1, dishes["container"]),
        "eta2_vol1_food": eta_squared(vol1, dishes["food_class"]),
        "eta2_vol1_food_x_container": eta_squared(vol1, food_x),
        "eta2_vol3_container": eta_squared(vol3, dishes["container"]),
        "eta2_vol3_food": eta_squared(vol3, dishes["food_class"]),
        "eta2_vol3_food_x_container": eta_squared(vol3, food_x),
        "n_dishes_vol1": int((pd.to_numeric(vol1, errors="coerce") > 0).sum()),
        "n_dishes_vol3": int((pd.to_numeric(vol3, errors="coerce") > 0).sum()),
        "source_file": "ml/data_manifest/dishes.csv",
        "excluded_rule": "excluded=1 dropped",
        "unit": "dish",
    }
    summary_df = pd.DataFrame([summary])

    eta = {k: summary[k] for k in (
        "eta2_vol1_container", "eta2_vol1_food", "eta2_vol1_food_x_container",
        "eta2_vol3_container", "eta2_vol3_food", "eta2_vol3_food_x_container",
    )}
    volume_rows = []

    def add_volume_row(kind: str, container: str, food: str, part: pd.DataFrame) -> None:
        v1 = _volume_stats(part["vol1_visual_ml"])
        v3 = _volume_stats(part["vol3_real_ml"])
        volume_rows.append({
            "group_kind": kind,
            "container": container,
            "food_class": food,
            "n_dishes": int(len(part)),
            "n_vol1": v1["n"], "vol1_mean_ml": v1["mean"], "vol1_std_ml": v1["std"],
            "vol1_min_ml": v1["min"], "vol1_max_ml": v1["max"],
            "n_vol3": v3["n"], "vol3_mean_ml": v3["mean"], "vol3_std_ml": v3["std"],
            "vol3_min_ml": v3["min"], "vol3_max_ml": v3["max"],
            **eta,
        })

    for (container, food), part in dishes.groupby(["container", "food_class"], sort=True):
        add_volume_row("container_food", str(container), str(food), part)
    for container, part in dishes.groupby("container", sort=True):
        add_volume_row("container", str(container), "", part)
    for food, part in dishes.groupby("food_class", sort=True):
        add_volume_row("food_class", "", str(food), part)
    add_volume_row("all", "", "", dishes)
    volume_df = pd.DataFrame(volume_rows)

    data = Path(out_dir) / "data"
    write_public_csv(data / "confound_food_x_container.csv", food_x_container, AUDIT_FOOD_X_CONTAINER_COLS)
    write_public_csv(data / "confound_summary.csv", summary_df, AUDIT_SUMMARY_COLS)
    write_public_csv(data / "confound_volume_by_container_food.csv", volume_df, AUDIT_VOLUME_COLS)
    return {
        "dishes": dishes,
        "food_x_container": food_x_container,
        "summary": summary_df,
        "volume": volume_df,
    }


# --------------------------------------------------------------------------- image probes
def _food_binary(food_mask: np.ndarray, threshold: int = MASK_THRESHOLD) -> np.ndarray:
    return binarize(food_mask, threshold) > 0


def apply_food_only(rgb: np.ndarray, food_mask: np.ndarray, fill: tuple[int, int, int],
                    threshold: int = MASK_THRESHOLD) -> np.ndarray:
    """Keep GT food pixels; fill plate + background with `fill`."""
    out = np.empty_like(rgb)
    out[:] = np.asarray(fill, dtype=rgb.dtype)
    keep = _food_binary(food_mask, threshold)
    out[keep] = rgb[keep]
    return out


def apply_plate_only_no_food(rgb: np.ndarray, food_mask: np.ndarray,
                             fill: tuple[int, int, int] = (NEUTRAL_GRAY, NEUTRAL_GRAY, NEUTRAL_GRAY),
                             threshold: int = MASK_THRESHOLD) -> np.ndarray:
    """Replace GT food pixels with `fill`; keep plate and background."""
    out = rgb.copy()
    out[_food_binary(food_mask, threshold)] = np.asarray(fill, dtype=rgb.dtype)
    return out


def apply_food_crop_tight_gray(rgb: np.ndarray, food_mask: np.ndarray,
                               pad: float = FOOD_CROP_PAD,
                               fill: tuple[int, int, int] = (NEUTRAL_GRAY, NEUTRAL_GRAY, NEUTRAL_GRAY),
                               threshold: int = MASK_THRESHOLD) -> np.ndarray:
    """Fill outside the food mask with gray, then crop to the food bbox plus `pad`."""
    filled = apply_food_only(rgb, food_mask, fill, threshold)
    keep = _food_binary(food_mask, threshold)
    if not np.any(keep):
        return filled
    ys, xs = np.where(keep)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    pad_x = int(round(bw * float(pad)))
    pad_y = int(round(bh * float(pad)))
    h, w = rgb.shape[:2]
    xa, xb = max(0, x0 - pad_x), min(w, x1 + pad_x)
    ya, yb = max(0, y0 - pad_y), min(h, y1 + pad_y)
    return filled[ya:yb, xa:xb].copy()


def apply_stage1_intervention(name: str, rgb: np.ndarray, food_mask: np.ndarray) -> np.ndarray:
    if name == "baseline":
        return rgb.copy()
    if name == "food_only_gray":
        return apply_food_only(rgb, food_mask, (NEUTRAL_GRAY, NEUTRAL_GRAY, NEUTRAL_GRAY))
    if name == "food_only_black":
        return apply_food_only(rgb, food_mask, (0, 0, 0))
    if name == "food_crop_tight_gray":
        return apply_food_crop_tight_gray(rgb, food_mask)
    if name == "plate_only_no_food_gray":
        return apply_plate_only_no_food(rgb, food_mask)
    raise ValueError(f"unknown Stage 1 intervention: {name}")


def mask_iou(pred: np.ndarray | None, gt: np.ndarray, threshold: int = MASK_THRESHOLD) -> float:
    if pred is None:
        return float("nan")
    a = binarize(pred, threshold) > 0
    b = binarize(gt, threshold) > 0
    if a.shape != b.shape:
        a = cv2.resize(a.astype(np.uint8), (b.shape[1], b.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    if union <= 0:
        return float("nan")
    return inter / union


def _resize_mask_to(mask: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    if mask.shape[:2] == rgb.shape[:2]:
        return mask
    return cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)


# --------------------------------------------------------------------------- tabular
def load_split_manifest(path: str | Path, classes: ClassSpace) -> pd.DataFrame:
    """Load the Stage 2 training manifest and keep every split. Paths stay in memory only."""
    raw = pd.read_csv(path)
    present_private = [c for c in raw.columns if str(c).strip().lower() in PRIVATE_COLUMNS]
    if present_private:
        raw = raw.drop(columns=present_private)
    missing = [c for c in ("dish_id", "food_class", "plate_type", "volume_ml") if c not in raw.columns]
    if missing:
        raise ValueError(f"manifest is missing columns: {missing}")
    df = raw.copy()
    if "image_id" not in df.columns:
        if "image_path" in df.columns:
            df["image_id"] = df["image_path"].map(lambda p: Path(str(p)).stem)
        else:
            df["image_id"] = df["dish_id"].astype(str)
    df["dish_id"] = df["dish_id"].astype(str)
    df["image_id"] = df["image_id"].astype(str)
    df["food_class"] = df["food_class"].map(classes.normalize_food)
    df["plate_type"] = df["plate_type"].astype(str).str.strip()
    df["volume_ml"] = pd.to_numeric(df["volume_ml"], errors="coerce")
    if "split" not in df.columns:
        raise ValueError("manifest is missing a split column")
    df["split"] = df["split"].astype(str).str.strip().str.lower()
    df = df[df["volume_ml"] > 0].copy()
    keep = [c for c in (
        "image_id", "dish_id", "image_path", "dish_mask_path", "food_mask_path",
        "food_class", "plate_type", "volume_ml", "split",
        *FEATURE_NAMES,
    ) if c in df.columns]
    return df.loc[:, keep].reset_index(drop=True)


def dish_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dish_id, part in df.groupby("dish_id", sort=True):
        first = part.iloc[0]
        rows.append({
            "dish_id": str(dish_id),
            "food_class": first["food_class"],
            "plate_type": first["plate_type"],
            "volume_ml": float(first["volume_ml"]),
            "n_images": int(len(part)),
            "split": first["split"],
        })
    return pd.DataFrame(rows)


def fit_mean_maps(train_dishes: pd.DataFrame) -> dict:
    """Fit dish-level means on the train split only."""
    global_mean = float(train_dishes["volume_ml"].mean())
    food_mean = train_dishes.groupby("food_class")["volume_ml"].mean().to_dict()
    container_mean = train_dishes.groupby("plate_type")["volume_ml"].mean().to_dict()
    pair_mean = train_dishes.groupby(["food_class", "plate_type"])["volume_ml"].mean().to_dict()
    return {
        "global_mean": global_mean,
        "food_mean": {str(k): float(v) for k, v in food_mean.items()},
        "container_mean": {str(k): float(v) for k, v in container_mean.items()},
        "pair_mean": {(str(a), str(b)): float(v) for (a, b), v in pair_mean.items()},
        "n_train_dishes": int(len(train_dishes)),
        "train_dish_ids": sorted(train_dishes["dish_id"].astype(str).tolist()),
    }


def predict_mean_model(name: str, food: str, plate: str, maps: dict) -> float:
    if name == "global_mean":
        return float(maps["global_mean"])
    if name == "food_mean_only":
        return float(maps["food_mean"].get(food, maps["global_mean"]))
    if name == "container_mean_only":
        return float(maps["container_mean"].get(plate, maps["global_mean"]))
    if name == "food_x_container_mean":
        key = (food, plate)
        if key in maps["pair_mean"]:
            return float(maps["pair_mean"][key])
        return float(maps["food_mean"].get(food, maps["global_mean"]))
    raise ValueError(name)


def extract_geometry_row(row: pd.Series, crop_pad: float, mask_threshold: int) -> np.ndarray | None:
    if all(name in row.index and pd.notna(row[name]) for name in FEATURE_NAMES):
        return np.asarray([float(row[name]) for name in FEATURE_NAMES], dtype=np.float32)
    dish_path = row.get("dish_mask_path")
    food_path = row.get("food_mask_path")
    if not dish_path or not food_path:
        return None
    dish = cv2.imread(str(dish_path), cv2.IMREAD_GRAYSCALE)
    food = cv2.imread(str(food_path), cv2.IMREAD_GRAYSCALE)
    if dish is None or food is None:
        return None
    geom = mask_features(dish, food, threshold=mask_threshold, crop_pad=crop_pad)
    if not geom.valid:
        return None
    return geom.features.astype(np.float32)


def _one_hot(name: str, vocab: tuple[str, ...]) -> np.ndarray:
    vec = np.zeros(len(vocab), dtype=np.float32)
    if name in vocab:
        vec[vocab.index(name)] = 1.0
    return vec


def fit_ridge(x_train: np.ndarray, y_train: np.ndarray, alpha: float = RIDGE_ALPHA):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    xs = scaler.fit_transform(x_train)
    model = Ridge(alpha=float(alpha))
    model.fit(xs, y_train)
    return scaler, model


def predict_ridge(scaler, model, x: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(scaler.transform(x)), dtype=np.float64)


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


def run_tabular(manifest_path: Path, classes: ClassSpace, cfg, out_dir: Path, seed: int) -> dict:
    status_path = Path(out_dir) / "logs" / "tabular_status.json"
    if not manifest_path.is_file():
        payload = {
            "status": "missing_manifest",
            "manifest": str(manifest_path),
            "note": "Tabular baselines need the laptop manifest_with_splits.csv with train/test splits.",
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
    maps = fit_mean_maps(train_dishes)

    crop_pad = float(cfg.preprocess.crop_pad)
    mask_threshold = int(cfg.preprocess.mask_threshold)
    geo_train, y_train, ids_train = [], [], []
    geo_ok = True
    for rec in train.to_dict("records"):
        feats = extract_geometry_row(pd.Series(rec), crop_pad, mask_threshold)
        if feats is None:
            geo_ok = False
            break
        geo_train.append(feats)
        y_train.append(float(rec["volume_ml"]))
        ids_train.append(rec)
    geo_models = {}
    if geo_ok and geo_train:
        x_geo = np.stack(geo_train)
        y = np.asarray(y_train, dtype=np.float64)
        geo_models["geom_ridge"] = fit_ridge(x_geo, y)
        x_ids = np.stack([
            np.concatenate([
                feats,
                _one_hot(rec["food_class"], FOODS),
                _one_hot(rec["plate_type"], PLATES),
            ])
            for feats, rec in zip(geo_train, ids_train)
        ])
        geo_models["geom_plus_ids_ridge"] = fit_ridge(x_ids, y)
    else:
        print("tabular: geometry features unavailable (mask files missing); mean baselines still run")

    plans = dish_view_plans(test, max_views=int(cfg.volume.max_views), seed=seed, n_random_subsets=0)
    primary = {p["dish_id"]: p for p in plans if p["view_mode"] == "primary_evenly_spaced"}
    test_by_image = {str(r["image_id"]): r for r in test.to_dict("records")}

    summary_rows = []
    per_dish_rows = []
    geo_cache: dict[str, np.ndarray | None] = {}

    def geo_for(image_id: str) -> np.ndarray | None:
        if image_id not in geo_cache:
            rec = test_by_image[image_id]
            geo_cache[image_id] = extract_geometry_row(pd.Series(rec), crop_pad, mask_threshold)
        return geo_cache[image_id]

    for model_name in TABULAR_MODELS:
        if model_name in {"geom_ridge", "geom_plus_ids_ridge"} and model_name not in geo_models:
            summary_rows.append(_regression_row(
                model_name, "dish", "primary_evenly_spaced", [], [], [],
                status="geometry_unavailable",
            ))
            continue
        k1_true, k1_pred, k1_ids = [], [], []
        dish_true, dish_pred, dish_ids = [], [], []
        for rec in test.to_dict("records"):
            food, plate = rec["food_class"], rec["plate_type"]
            if model_name in maps_models():
                pred = predict_mean_model(model_name, food, plate, maps)
            else:
                feats = geo_for(str(rec["image_id"]))
                if feats is None:
                    pred = float("nan")
                elif model_name == "geom_ridge":
                    pred = float(predict_ridge(*geo_models[model_name], feats.reshape(1, -1))[0])
                else:
                    vec = np.concatenate([feats, _one_hot(food, FOODS), _one_hot(plate, PLATES)])
                    pred = float(predict_ridge(*geo_models[model_name], vec.reshape(1, -1))[0])
            k1_true.append(float(rec["volume_ml"]))
            k1_pred.append(pred)
            k1_ids.append(rec["dish_id"])
        for dish_id, meta in test_dishes.set_index("dish_id").iterrows():
            plan = primary[str(dish_id)]
            preds = []
            for image_id in plan["image_ids"]:
                rec = test_by_image[image_id]
                food, plate = rec["food_class"], rec["plate_type"]
                if model_name in maps_models():
                    preds.append(predict_mean_model(model_name, food, plate, maps))
                else:
                    feats = geo_for(image_id)
                    if feats is None:
                        continue
                    if model_name == "geom_ridge":
                        preds.append(float(predict_ridge(*geo_models[model_name], feats.reshape(1, -1))[0]))
                    else:
                        vec = np.concatenate([feats, _one_hot(food, FOODS), _one_hot(plate, PLATES)])
                        preds.append(float(predict_ridge(*geo_models[model_name], vec.reshape(1, -1))[0]))
            pred = float(np.mean(preds)) if preds else float("nan")
            true = float(meta["volume_ml"])
            dish_true.append(true)
            dish_pred.append(pred)
            dish_ids.append(str(dish_id))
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

    summary = pd.DataFrame(summary_rows)
    per_dish = pd.DataFrame(per_dish_rows)
    write_public_csv(Path(out_dir) / "data" / "tabular_baselines_summary.csv", summary, TABULAR_SUMMARY_COLS)
    write_public_csv(Path(out_dir) / "data" / "tabular_baselines_per_dish.csv", per_dish, TABULAR_PER_DISH_COLS)
    payload = {
        "status": "ok",
        "n_train_images": int(len(train)),
        "n_test_images": int(len(test)),
        "n_train_dishes": int(train_dishes["dish_id"].nunique()),
        "n_test_dishes": int(test_dishes["dish_id"].nunique()),
        "geometry_models": sorted(geo_models),
        "train_dish_ids": maps["train_dish_ids"],
        "fit_split": "train",
        "eval_split": "test",
        "ridge_alpha": RIDGE_ALPHA,
        "volume_kind": VOLUME_KIND,
    }
    _write_json(status_path, payload)
    return payload


def maps_models() -> frozenset[str]:
    return frozenset({"global_mean", "food_mean_only", "container_mean_only", "food_x_container_mean"})


# --------------------------------------------------------------------------- stage 1
def resolve_stage1_assets(image_path: Path, cache_dir: Path) -> dict:
    image_id = image_path.stem
    dish_id = dish_id_from_image_id(image_id)
    food_mask = cache_dir / "masks_food" / f"{image_id}.png"
    dish_mask = cache_dir / "masks_container" / f"{image_id}.png"
    rgb_path = image_path
    if not rgb_path.is_file() and image_path.is_symlink():
        rgb_path = image_path.resolve()
    return {
        "image_id": image_id,
        "dish_id": dish_id,
        "image_path": rgb_path,
        "food_mask_path": food_mask,
        "dish_mask_path": dish_mask,
    }


def _gt_from_dishes(dishes_path: Path, classes: ClassSpace) -> dict[str, dict]:
    table = pd.read_csv(dishes_path)
    out = {}
    for rec in table.to_dict("records"):
        food = classes.normalize_food(rec.get("food_id") or rec.get("food_class"))
        out[str(rec["dish_id"])] = {
            "food_class": food,
            "plate_type": str(rec.get("container", "")),
        }
    return out


def _stage1_error_flags(true_food: str, pred_food: str | None) -> tuple[int, int]:
    if not pred_food or pred_food == true_food:
        return 0, 0
    try:
        same_group = food_group(true_food) == food_group(pred_food)
    except ValueError:
        return 0, 0
    return (1, 0) if same_group else (0, 1)


def summarize_stage1(per_image: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows, food_rows, conf_rows = [], [], []
    if per_image.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    for intervention, part in per_image.groupby("intervention", sort=True):
        summary_rows.append(_stage1_metrics_row(part, intervention=str(intervention)))
        for food, food_part in part.groupby("true_food_class", sort=True):
            row = _stage1_metrics_row(food_part, intervention=str(intervention))
            row["food_class"] = food
            food_rows.append(row)
        pred = part["pred_food_class"].fillna("none").astype(str)
        truth = part["true_food_class"].astype(str)
        for (t, p), n in pd.crosstab(truth, pred).stack().items():
            if int(n) == 0:
                continue
            conf_rows.append({
                "intervention": intervention,
                "true_food_class": t,
                "pred_food_class": p,
                "n": int(n),
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(food_rows), pd.DataFrame(conf_rows)


def _stage1_metrics_row(part: pd.DataFrame, **extra) -> dict:
    detected = part["food_detected"].astype(float)
    iou = pd.to_numeric(part["food_mask_iou"], errors="coerce")
    conf = pd.to_numeric(part["food_confidence"], errors="coerce")
    row = {
        "n_images": int(len(part)),
        "n_dishes": int(part["dish_id"].nunique()) if "dish_id" in part.columns else 0,
        "detection_rate": float(detected.mean()) if len(part) else float("nan"),
        "food_acc": float(part["food_correct"].mean()) if len(part) else float("nan"),
        "plate_acc": float(part["plate_correct"].mean()) if len(part) else float("nan"),
        "mean_food_confidence": float(conf.mean()) if conf.notna().any() else float("nan"),
        "mean_food_mask_iou": float(iou.mean()) if iou.notna().any() else float("nan"),
        "within_group_error_rate": float(part["within_group_error"].mean()) if len(part) else float("nan"),
        "cross_group_error_rate": float(part["cross_group_error"].mean()) if len(part) else float("nan"),
        "hallucinated_food_rate": float(part["hallucinated_food"].mean()) if len(part) else float("nan"),
        "volume_kind": VOLUME_KIND,
    }
    row.update(extra)
    return row


def run_stage1(args, classes: ClassSpace, cfg, out_dir: Path, device: torch.device) -> dict:
    status_path = Path(out_dir) / "logs" / "stage1_status.json"
    weights = Path(args.seg_weights)
    yolo_data = Path(args.yolo_data)
    cache_dir = Path(args.cache)
    missing = [str(p) for p in (weights, yolo_data) if not p.exists()]
    if missing or not cache_dir.is_dir():
        payload = {
            "status": "missing_laptop_files",
            "missing": missing + ([] if cache_dir.is_dir() else [str(cache_dir)]),
            "note": "Stage 1 shortcut probes need YOLO weights, the YOLO test split, and the v1_640 mask cache.",
        }
        _write_json(status_path, payload)
        print(f"stage1 skipped: {payload['missing']}")
        return payload

    images = list_yolo_split_images(yolo_data, args.split)
    if not images:
        payload = {"status": "empty_yolo_split", "yolo_data": str(yolo_data), "split": args.split}
        _write_json(status_path, payload)
        print("stage1 skipped: YOLO split has no images")
        return payload

    yolo_device = "cpu" if device.type == "cpu" else "cuda"
    segmenter = YoloSegmenter(weights, classes, device=yolo_device, imgsz=int(cfg.seg.imgsz))
    gt = _gt_from_dishes(Path(args.dishes), classes)
    rows = []
    for path in images:
        assets = resolve_stage1_assets(path, cache_dir)
        truth = gt.get(assets["dish_id"], {})
        try:
            rgb = read_rgb(assets["image_path"])
            food_mask = cv2.imread(str(assets["food_mask_path"]), cv2.IMREAD_GRAYSCALE)
            if food_mask is None:
                raise FileNotFoundError(assets["food_mask_path"])
            food_mask = _resize_mask_to(food_mask, rgb)
        except Exception as exc:
            for intervention in STAGE1_INTERVENTIONS:
                rows.append(_stage1_fail_row(assets, truth, intervention, f"load_failed:{type(exc).__name__}"))
            continue
        for intervention in STAGE1_INTERVENTIONS:
            probe = apply_stage1_intervention(intervention, rgb, food_mask)
            try:
                det = segmenter.segment(probe)
            except Exception as exc:
                rows.append(_stage1_fail_row(assets, truth, intervention, f"segment_failed:{type(exc).__name__}"))
                continue
            pred_food = det.get("food_class")
            pred_plate = det.get("plate_type")
            detected = int(pred_food is not None and det.get("food_mask") is not None
                           and int(cv2.countNonZero(det["food_mask"])) >= 16)
            iou = mask_iou(det.get("food_mask"), food_mask) if detected else float("nan")
            within, cross = _stage1_error_flags(truth.get("food_class", ""), pred_food)
            hallu = int(intervention == "plate_only_no_food_gray" and detected == 1)
            rows.append({
                "image_id": assets["image_id"],
                "dish_id": assets["dish_id"],
                "intervention": intervention,
                "true_food_class": truth.get("food_class"),
                "true_plate_type": truth.get("plate_type"),
                "pred_food_class": pred_food,
                "pred_plate_type": pred_plate,
                "food_detected": detected,
                "food_correct": int(pred_food == truth.get("food_class")) if truth.get("food_class") else 0,
                "plate_correct": int(pred_plate == truth.get("plate_type")) if truth.get("plate_type") else 0,
                "food_confidence": det.get("food_confidence"),
                "food_mask_iou": iou,
                "within_group_error": within,
                "cross_group_error": cross,
                "hallucinated_food": hallu,
                "failure_reason": "",
            })
    per_image = pd.DataFrame(rows)
    summary, per_food, confusion = summarize_stage1(per_image)
    data = Path(out_dir) / "data"
    write_public_csv(data / "stage1_shortcut_per_image.csv", per_image, STAGE1_PER_IMAGE_COLS)
    write_public_csv(data / "stage1_shortcut_summary.csv", summary, STAGE1_SUMMARY_COLS)
    write_public_csv(data / "stage1_shortcut_per_food.csv", per_food, STAGE1_PER_FOOD_COLS)
    write_public_csv(data / "stage1_shortcut_confusion.csv", confusion, STAGE1_CONFUSION_COLS)
    payload = {
        "status": "ok",
        "n_images": int(per_image["image_id"].nunique()) if not per_image.empty else 0,
        "n_dishes": int(per_image["dish_id"].nunique()) if not per_image.empty else 0,
        "interventions": list(STAGE1_INTERVENTIONS),
        "split": args.split,
    }
    _write_json(status_path, payload)
    return payload


def _stage1_fail_row(assets: dict, truth: dict, intervention: str, reason: str) -> dict:
    return {
        "image_id": assets["image_id"],
        "dish_id": assets["dish_id"],
        "intervention": intervention,
        "true_food_class": truth.get("food_class"),
        "true_plate_type": truth.get("plate_type"),
        "pred_food_class": None,
        "pred_plate_type": None,
        "food_detected": 0,
        "food_correct": 0,
        "plate_correct": 0,
        "food_confidence": None,
        "food_mask_iou": float("nan"),
        "within_group_error": 0,
        "cross_group_error": 0,
        "hallucinated_food": 0,
        "failure_reason": reason,
    }


# --------------------------------------------------------------------------- stage 2
def clone_batch(batch: dict) -> dict:
    out = {}
    for key, value in batch.items():
        if key == "overlays":
            continue
        out[key] = value.clone() if torch.is_tensor(value) else value
    return out


def apply_stage2_tensor_probe(batch: dict, probe: str, *, food_idx: int | None = None,
                              plate_idx: int | None = None) -> dict:
    out = clone_batch(batch)
    if probe == "baseline":
        return out
    if probe in {"plate_id_swap_within_type", "plate_id_swap_cross_type", "plate_id_unknown"}:
        if plate_idx is None:
            raise ValueError("plate_idx required")
        out["plate_idx"] = torch.full_like(out["plate_idx"], int(plate_idx))
        return out
    if probe in {"food_id_swap_within_group", "food_id_swap_cross_group", "food_id_unknown"}:
        if food_idx is None:
            raise ValueError("food_idx required")
        out["food_idx"] = torch.full_like(out["food_idx"], int(food_idx))
        return out
    if probe == "image_zeroed_gray":
        out["images"][:, :, :3] = NEUTRAL_GRAY
        return out
    if probe == "image_and_mask_zeroed":
        out["images"].zero_()
        return out
    if probe == "geom_zeroed":
        out["geo"].zero_()
        return out
    raise ValueError(probe)


def _shift_metrics(true, pred, base) -> dict:
    t = np.asarray(true, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    b = np.asarray(base, dtype=np.float64)
    mask = np.isfinite(t) & np.isfinite(p) & np.isfinite(b)
    t, p, b = t[mask], p[mask], b[mask]
    if t.size == 0:
        return {
            "n": 0, "mae_ml": float("nan"), "r2": float("nan"),
            "baseline_mae_ml": float("nan"), "delta_mae_ml": float("nan"),
            "mean_signed_shift_ml": float("nan"), "mean_abs_shift_ml": float("nan"),
        }
    mae_p = mae(t, p)
    mae_b = mae(t, b)
    return {
        "n": int(t.size),
        "mae_ml": mae_p,
        "r2": r2_score(t, p),
        "baseline_mae_ml": mae_b,
        "delta_mae_ml": mae_p - mae_b,
        "mean_signed_shift_ml": float(np.mean(p - b)),
        "mean_abs_shift_ml": float(np.mean(np.abs(p - b))),
    }


def compare_exp007_oracle(per_image: pd.DataFrame, exp007_dir: Path) -> dict:
    path = Path(exp007_dir) / "data" / "stage2_oracle_per_image.csv"
    if per_image.empty or not path.is_file():
        return {
            "status": "exp007_csv_missing" if not path.is_file() else "no_baseline_rows",
            "path": str(path),
        }
    ref = pd.read_csv(path)
    base = per_image[per_image["probe"] == "baseline"]
    if "view_mode" in base.columns:
        base = base[base["view_mode"] == "k1"]
    merged = base.merge(ref[["image_id", "pred_single_ml"]], on="image_id", how="inner")
    if merged.empty:
        return {"status": "no_overlap", "path": str(path)}
    diff = (merged["pred_ml"] - merged["pred_single_ml"]).abs()
    return {
        "status": "ok",
        "path": str(path),
        "n_compared": int(len(merged)),
        "max_abs_diff_ml": float(diff.max()),
        "mean_abs_diff_ml": float(diff.mean()),
        "note": "baseline k1 predictions vs EXP-007 stage2_oracle_per_image.csv pred_single_ml",
    }


def run_stage2(args, classes: ClassSpace, cfg, out_dir: Path, device: torch.device) -> dict:
    status_path = Path(out_dir) / "logs" / "stage2_status.json"
    weights = Path(args.volume_weights)
    manifest = Path(args.manifest)
    missing = [str(p) for p in (weights, manifest) if not p.is_file()]
    if missing:
        payload = {
            "status": "missing_laptop_files",
            "missing": missing,
            "note": "Stage 2 shortcut probes need the volume checkpoint and manifest_with_splits.csv.",
        }
        _write_json(status_path, payload)
        print(f"stage2 skipped: {missing}")
        return payload

    df = load_eval_manifest(manifest, classes, split=args.split)
    model, meta = load_volume_model(weights, device)
    img_size = int(meta["img_size"])
    crop_pad = float(meta["crop_pad"])
    mask_threshold = int(meta["mask_threshold"])
    max_views = int(meta["max_views"])
    use_plate_ruler = bool(meta.get("use_plate_ruler", False))
    unknown_food = int(classes.unknown_food)
    unknown_plate = int(classes.unknown_plate)
    if unknown_food != classes.n_foods or unknown_plate != classes.n_plates:
        raise RuntimeError("unknown embedding index is not n_foods / n_plates")

    views_by_id = {}
    packed_k1 = {}
    base_k1 = {}
    per_item = []
    for rec in df.to_dict("records"):
        row = pd.Series(rec)
        image_id = str(row["image_id"])
        try:
            view = load_oracle_view(row)
            views_by_id[image_id] = view
            batch, err = try_pack_views(
                [view], img_size, crop_pad, mask_threshold, max_views, use_plate_ruler=use_plate_ruler,
            )
            if batch is None:
                raise RuntimeError(err or "pack_failed")
            packed_k1[image_id] = batch
            pred = predict_volume_torch(model, batch, device)
            base_k1[image_id] = pred
        except Exception as exc:
            views_by_id[image_id] = None
            packed_k1[image_id] = None
            base_k1[image_id] = float("nan")
            per_item.append(_stage2_fail_item(row, "k1", "baseline", str(exc)))
            continue
        per_item.extend(_stage2_probe_rows(
            model, device, classes, row, batch, base_k1[image_id],
            view_mode="k1", image_id=image_id, k_views=1,
            unknown_food=unknown_food, unknown_plate=unknown_plate,
        ))

    plans = [
        p for p in dish_view_plans(df, max_views=max_views, seed=int(args.seed), n_random_subsets=0)
        if p["view_mode"] == "primary_evenly_spaced"
    ]
    dish_meta = df.groupby("dish_id", sort=True).first()
    for plan in plans:
        dish_id = plan["dish_id"]
        meta_row = dish_meta.loc[dish_id]
        views = []
        fail = ""
        for image_id in plan["image_ids"]:
            view = views_by_id.get(image_id)
            if view is None:
                fail = f"missing_view:{image_id}"
                break
            views.append(view)
        row = pd.Series({
            "dish_id": dish_id,
            "image_id": "",
            "food_class": meta_row["food_class"],
            "plate_type": meta_row["plate_type"],
            "food_idx": int(meta_row["food_idx"]),
            "plate_idx": int(meta_row["plate_idx"]),
            "volume_ml": float(meta_row["volume_ml"]),
        })
        if fail:
            per_item.append(_stage2_fail_item(row, "primary_evenly_spaced", "baseline", fail))
            continue
        batch, err = try_pack_views(
            views, img_size, crop_pad, mask_threshold, max_views, use_plate_ruler=use_plate_ruler,
        )
        if batch is None:
            per_item.append(_stage2_fail_item(row, "primary_evenly_spaced", "baseline", err or "pack_failed"))
            continue
        base_pred = predict_volume_torch(model, batch, device)
        per_item.extend(_stage2_probe_rows(
            model, device, classes, row, batch, base_pred,
            view_mode="primary_evenly_spaced", image_id="", k_views=int(plan["k_views"]),
            unknown_food=unknown_food, unknown_plate=unknown_plate,
        ))

    items = pd.DataFrame(per_item)
    summary, per_food, plate_swap = summarize_stage2(items)
    data = Path(out_dir) / "data"
    write_public_csv(data / "stage2_shortcut_per_item.csv", items, STAGE2_PER_ITEM_COLS)
    write_public_csv(data / "stage2_shortcut_summary.csv", summary, STAGE2_SUMMARY_COLS)
    write_public_csv(data / "stage2_shortcut_per_food.csv", per_food, STAGE2_PER_FOOD_COLS)
    write_public_csv(data / "stage2_shortcut_per_plate_swap.csv", plate_swap, STAGE2_PLATE_SWAP_COLS)
    repro = compare_exp007_oracle(items, Path(args.exp007_dir))
    _write_json(Path(out_dir) / "logs" / "stage2_exp007_repro.json", repro)
    payload = {
        "status": "ok",
        "n_images": int(df["image_id"].nunique()),
        "n_dishes": int(df["dish_id"].nunique()),
        "unknown_food_idx": unknown_food,
        "unknown_plate_idx": unknown_plate,
        "exp007_repro": repro,
        "volume_kind": VOLUME_KIND,
        "vol3_computed": False,
    }
    _write_json(status_path, payload)
    print(f"stage2 EXP-007 repro: {repro}")
    return payload


def _stage2_fail_item(row: pd.Series, view_mode: str, probe: str, reason: str) -> dict:
    return {
        "probe": probe,
        "view_mode": view_mode,
        "dish_id": row["dish_id"],
        "image_id": row.get("image_id", ""),
        "food_class": row["food_class"],
        "plate_type": row["plate_type"],
        "swapped_food_class": "",
        "swapped_plate_type": "",
        "true_vol1_ml": float(row["volume_ml"]),
        "pred_base_ml": float("nan"),
        "pred_ml": float("nan"),
        "signed_shift_ml": float("nan"),
        "abs_shift_ml": float("nan"),
        "abs_err_ml": float("nan"),
        "k_views": 1 if view_mode == "k1" else 0,
        "volume_kind": VOLUME_KIND,
        "failure_reason": reason,
    }


def _stage2_probe_rows(model, device, classes: ClassSpace, row: pd.Series, batch: dict,
                       base_pred: float, *, view_mode: str, image_id: str, k_views: int,
                       unknown_food: int, unknown_plate: int) -> list[dict]:
    food = str(row["food_class"])
    plate = str(row["plate_type"])
    true = float(row["volume_ml"])
    rows = []

    def add(probe: str, pred: float, swapped_food: str = "", swapped_plate: str = "") -> None:
        rows.append({
            "probe": probe,
            "view_mode": view_mode,
            "dish_id": row["dish_id"],
            "image_id": image_id,
            "food_class": food,
            "plate_type": plate,
            "swapped_food_class": swapped_food,
            "swapped_plate_type": swapped_plate,
            "true_vol1_ml": true,
            "pred_base_ml": base_pred,
            "pred_ml": pred,
            "signed_shift_ml": pred - base_pred if np.isfinite(pred) and np.isfinite(base_pred) else float("nan"),
            "abs_shift_ml": abs(pred - base_pred) if np.isfinite(pred) and np.isfinite(base_pred) else float("nan"),
            "abs_err_ml": abs(pred - true) if np.isfinite(pred) else float("nan"),
            "k_views": k_views,
            "volume_kind": VOLUME_KIND,
            "failure_reason": "",
        })

    add("baseline", base_pred)
    for target in plate_swap_targets(plate, "within_type"):
        probed = apply_stage2_tensor_probe(
            batch, "plate_id_swap_within_type", plate_idx=classes.plate_to_idx[target],
        )
        add("plate_id_swap_within_type", predict_volume_torch(model, probed, device), swapped_plate=target)
    for target in plate_swap_targets(plate, "cross_type"):
        probed = apply_stage2_tensor_probe(
            batch, "plate_id_swap_cross_type", plate_idx=classes.plate_to_idx[target],
        )
        add("plate_id_swap_cross_type", predict_volume_torch(model, probed, device), swapped_plate=target)
    for target in food_swap_targets(food, "within_group"):
        probed = apply_stage2_tensor_probe(
            batch, "food_id_swap_within_group", food_idx=classes.food_to_idx[target],
        )
        add("food_id_swap_within_group", predict_volume_torch(model, probed, device), swapped_food=target)
    for target in food_swap_targets(food, "cross_group"):
        probed = apply_stage2_tensor_probe(
            batch, "food_id_swap_cross_group", food_idx=classes.food_to_idx[target],
        )
        add("food_id_swap_cross_group", predict_volume_torch(model, probed, device), swapped_food=target)
    for probe in ("image_zeroed_gray", "image_and_mask_zeroed", "geom_zeroed"):
        probed = apply_stage2_tensor_probe(batch, probe)
        add(probe, predict_volume_torch(model, probed, device))
    probed = apply_stage2_tensor_probe(batch, "food_id_unknown", food_idx=unknown_food)
    add("food_id_unknown", predict_volume_torch(model, probed, device), swapped_food="unknown")
    probed = apply_stage2_tensor_probe(batch, "plate_id_unknown", plate_idx=unknown_plate)
    add("plate_id_unknown", predict_volume_torch(model, probed, device), swapped_plate="unknown")
    return rows


def summarize_stage2(items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if items.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    summary_rows, food_rows, swap_rows = [], [], []
    for (probe, view_mode), part in items.groupby(["probe", "view_mode"], sort=True):
        metrics = _shift_metrics(part["true_vol1_ml"], part["pred_ml"], part["pred_base_ml"])
        summary_rows.append({
            "probe": probe, "view_mode": view_mode,
            "n_dishes": int(part["dish_id"].nunique()),
            "volume_kind": VOLUME_KIND,
            **metrics,
        })
        for food, food_part in part.groupby("food_class", sort=True):
            food_metrics = _shift_metrics(
                food_part["true_vol1_ml"], food_part["pred_ml"], food_part["pred_base_ml"],
            )
            food_rows.append({
                "probe": probe, "view_mode": view_mode, "food_class": food, **food_metrics,
            })
    swap = items[items["probe"].isin(("plate_id_swap_within_type", "plate_id_swap_cross_type"))]
    if not swap.empty:
        keys = ["probe", "view_mode", "plate_type", "swapped_plate_type"]
        for key, part in swap.groupby(keys, sort=True):
            metrics = _shift_metrics(part["true_vol1_ml"], part["pred_ml"], part["pred_base_ml"])
            swap_rows.append({
                "probe": key[0],
                "view_mode": key[1],
                "true_plate_type": key[2],
                "swapped_plate_type": key[3],
                "n_dishes": int(part["dish_id"].nunique()),
                "volume_kind": VOLUME_KIND,
                **metrics,
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(food_rows), pd.DataFrame(swap_rows)


# --------------------------------------------------------------------------- privacy extras
def drop_path_and_private_columns(df: pd.DataFrame) -> pd.DataFrame:
    bad = [c for c in df.columns if str(c).strip().lower() in PRIVATE_COLUMNS or c in PATH_COLUMNS]
    return df.drop(columns=bad, errors="ignore")


def write_shortcut_csv(path: Path, df: pd.DataFrame, columns) -> Path:
    cleaned = drop_path_and_private_columns(df)
    return write_public_csv(path, cleaned, columns)


# --------------------------------------------------------------------------- metadata / CLI
def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def collect_meta(args, t0: float, device: torch.device, parts: dict) -> dict:
    now_utc = datetime.now(timezone.utc)
    tehran = now_utc.timestamp() + TEHRAN_OFFSET_HOURS * 3600
    tehran_dt = datetime.fromtimestamp(tehran, tz=timezone.utc)
    facts = read_host_facts()
    versions = {"python": sys.version.split()[0], "torch": torch.__version__}
    try:
        import ultralytics
        versions["ultralytics"] = ultralytics.__version__
    except Exception:
        versions["ultralytics"] = "unavailable"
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
        "unknown_embedding_note": (
            "FastMultiViewVolumeNet food_emb / plate_emb have n_classes+1 rows; "
            "index n_foods / n_plates is the trained unknown slot. Out-of-range ids are never passed."
        ),
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="audit", choices=("audit", "stage1", "stage2", "tabular", "all"))
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--dishes", default=str(DEFAULT_DISHES))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--seg-weights", default=str(DEFAULT_SEG_WEIGHTS))
    ap.add_argument("--volume-weights", default=str(DEFAULT_VOLUME_WEIGHTS))
    ap.add_argument("--yolo-data", default=str(DEFAULT_YOLO_DATA))
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--split", default="test")
    ap.add_argument("--exp007-dir", default=str(DEFAULT_EXP007_DIR))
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
    from exp008_figures import generate_figures  # noqa: WPS433
    return generate_figures(out_dir)


def run(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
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
    args.seg_weights = str(_resolve_cli_path(args.seg_weights))
    args.volume_weights = str(_resolve_cli_path(args.volume_weights))
    args.yolo_data = str(_resolve_cli_path(args.yolo_data))
    args.cache = str(_resolve_cli_path(args.cache))
    args.config = str(_resolve_cli_path(args.config) or args.config)
    args.exp007_dir = str(_resolve_cli_path(args.exp007_dir) or args.exp007_dir)

    print(VOLUME_NOTE)
    print(f"mode={args.mode} device={device} seed={args.seed} out_dir={out_dir}")

    parts: dict = {}
    modes = ("audit", "tabular", "stage1", "stage2") if args.mode == "all" else (args.mode,)
    if "audit" in modes:
        parts["audit"] = {"status": "ok", **{
            k: int(v) if isinstance(v, (np.integer,)) else v
            for k, v in run_audit(args.dishes, out_dir)["summary"].iloc[0].to_dict().items()
        }}
        print("audit: wrote confound CSVs from", args.dishes)
    if "tabular" in modes:
        parts["tabular"] = run_tabular(Path(args.manifest), classes, cfg, out_dir, int(args.seed))
    if "stage1" in modes:
        parts["stage1"] = run_stage1(args, classes, cfg, out_dir, device)
    if "stage2" in modes:
        parts["stage2"] = run_stage2(args, classes, cfg, out_dir, device)

    if args.charts:
        written = _maybe_charts(out_dir)
        parts["charts"] = [str(p) for p in written]

    meta = collect_meta(args, t0, device, parts)
    _write_json(out_dir / "logs" / "shortcut_meta.json", meta)
    print(f"wrote {out_dir} in {meta['wall_clock_s']:.1f} s")
    return out_dir


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
