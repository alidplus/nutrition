"""Plate-as-metric-ruler features from dish/food masks and verified container millimetres.

`geometry.py` stays the v1 contract: 14 scale-free ratios, `n_geo=14`. This module is
opt-in. It looks up the six verified container dimensions from `ml/data_manifest/dishes.csv`
(single source of truth), fits a plate-rim ellipse that ignores food covering the rim,
and converts pixel sizes into millimetres / millilitres.

Camera elevation uses `theta = arcsin(clip(minor/major, 0.05, 1.0))`. The lower clamp
keeps `1/sin(theta)` finite when a near-edge-on ellipse fit collapses; the upper clamp
covers numerical fits whose minor axis slightly exceeds the major axis.

`vol_proxy_fill_ml` and `vol_proxy_mound_ml` are geometric proxies, not ground-truth volume.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT
from .geometry import binarize, clean_masks

DEFAULT_DISHES = PROJECT_ROOT / "data_manifest" / "dishes.csv"

DIM_COLS: tuple[str, ...] = (
    "container_diameter_mm",
    "container_inner_depth_mm",
    "container_outer_height_mm",
    "container_hollow_arc_mm",
    "container_outer_bottom_diameter_mm",
    "container_rim_thickness_mm",
)

# Lower bound on minor/major before arcsin. Below ~2.9 deg, de-projection divides by a
# tiny sine and a one-pixel ellipse error becomes a huge metric error.
RATIO_CLAMP_MIN = 0.05
RATIO_CLAMP_MAX = 1.0
# Top-down views have cos(theta)~0; stick-out de-projection divides by cos(theta).
COS_CLAMP_MIN = 0.05
MIN_RIM_POINTS = 20
FOOD_DILATE_PX = 2
_EPS = 1e-6

ANGLE_FEATURE_NAMES: tuple[str, ...] = (
    "dish_ellipse_ratio_full",
    "camera_elevation_deg",
    "camera_elevation_sin",
    "camera_elevation_cos",
    "rim_ellipse_ratio",
    "rim_fit_fallback",
    "rim_vs_full_ratio_delta",
)
RULER_FEATURE_NAMES: tuple[str, ...] = (
    "px_per_mm",
    "dish_area_cm2_deproj",
    "food_area_cm2_deproj",
    "food_width_mm",
    "food_height_mm_deproj",
    "food_stickout_mm",
    "container_diameter_mm",
    "container_inner_depth_mm",
    "container_outer_height_mm",
    "container_hollow_arc_mm",
    "container_outer_bottom_diameter_mm",
    "frustum_capacity_ml",
    "vol_proxy_fill_ml",
    "vol_proxy_mound_ml",
)
METRIC_FEATURE_NAMES: tuple[str, ...] = ANGLE_FEATURE_NAMES + RULER_FEATURE_NAMES
N_METRIC = len(METRIC_FEATURE_NAMES)


@dataclass(frozen=True)
class ContainerDims:
    """Verified container geometry in millimetres. Missing rim thickness is stored as 0."""

    container_id: str
    diameter_mm: float
    inner_depth_mm: float
    outer_height_mm: float
    hollow_arc_mm: float
    outer_bottom_diameter_mm: float
    rim_thickness_mm: float
    rim_thickness_missing: bool

    def as_dict(self) -> dict[str, float | str | bool]:
        return {
            "container_id": self.container_id,
            "container_diameter_mm": self.diameter_mm,
            "container_inner_depth_mm": self.inner_depth_mm,
            "container_outer_height_mm": self.outer_height_mm,
            "container_hollow_arc_mm": self.hollow_arc_mm,
            "container_outer_bottom_diameter_mm": self.outer_bottom_diameter_mm,
            "container_rim_thickness_mm": self.rim_thickness_mm,
            "rim_thickness_missing": self.rim_thickness_missing,
        }


@dataclass(frozen=True)
class EllipseFit:
    cx: float
    cy: float
    major_px: float
    minor_px: float
    ratio: float
    angle_deg: float
    n_points: int
    ok: bool


def _finite(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if np.isfinite(out) else float(default)


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or abs(den) < _EPS:
        return float(default)
    out = float(num) / float(den)
    return out if np.isfinite(out) else float(default)


def frustum_capacity_ml(diameter_mm: float, outer_bottom_diameter_mm: float, inner_depth_mm: float) -> float:
    """Physical frustum volume proxy in mL: pi*h/3 * (R^2 + R*r + r^2) / 1000.

    R and r are millimetre radii, h is inner depth in millimetres. 1000 converts mm^3 to mL.
    This is the container's geometric capacity, not the food volume.
    """
    radius = max(_finite(diameter_mm), 0.0) / 2.0
    bottom = max(_finite(outer_bottom_diameter_mm), 0.0) / 2.0
    height = max(_finite(inner_depth_mm), 0.0)
    vol_mm3 = np.pi * height / 3.0 * (radius * radius + radius * bottom + bottom * bottom)
    return float(vol_mm3 / 1000.0) if np.isfinite(vol_mm3) else 0.0


def clamp_ellipse_ratio(ratio: float) -> float:
    """Clip minor/major into [0.05, 1.0] before arcsin / de-projection."""
    value = _finite(ratio, RATIO_CLAMP_MIN)
    return float(np.clip(value, RATIO_CLAMP_MIN, RATIO_CLAMP_MAX))


def camera_elevation_rad(minor_over_major: float) -> float:
    """Elevation from the table plane: arcsin(clip(minor/major)). Top-down -> pi/2."""
    return float(np.arcsin(clamp_ellipse_ratio(minor_over_major)))


def camera_elevation_deg(minor_over_major: float) -> float:
    return float(np.degrees(camera_elevation_rad(minor_over_major)))


def _nan_to_zero(value) -> tuple[float, bool]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0.0, True
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return 0.0, True
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return 0.0, True
    return float(number), False


def _dims_from_row(container_id: str, row: pd.Series | dict) -> ContainerDims:
    getter = row.get if isinstance(row, dict) else row.__getitem__
    rim, missing = _nan_to_zero(getter("container_rim_thickness_mm") if "container_rim_thickness_mm" in row else None)
    return ContainerDims(
        container_id=str(container_id),
        diameter_mm=_finite(getter("container_diameter_mm")),
        inner_depth_mm=_finite(getter("container_inner_depth_mm")),
        outer_height_mm=_finite(getter("container_outer_height_mm")),
        hollow_arc_mm=_finite(getter("container_hollow_arc_mm")),
        outer_bottom_diameter_mm=_finite(getter("container_outer_bottom_diameter_mm")),
        rim_thickness_mm=rim,
        rim_thickness_missing=missing,
    )


def load_container_tables(dishes_csv: str | Path | None = None) -> tuple[dict[str, ContainerDims], dict[str, ContainerDims]]:
    """Load verified millimetre columns from dishes.csv.

    Returns `(by_container_id, by_dish_id)`. Rim thickness NaN/blank becomes 0 with
    `rim_thickness_missing=True`. Rows with `excluded=1` are skipped.
    """
    path = Path(dishes_csv) if dishes_csv is not None else DEFAULT_DISHES
    table = pd.read_csv(path)
    if "container" not in table.columns:
        raise ValueError(f"{path} is missing a container column")
    missing = [c for c in DIM_COLS if c not in table.columns]
    if missing:
        raise ValueError(f"{path} is missing dimension columns: {missing}")
    by_container: dict[str, ContainerDims] = {}
    by_dish: dict[str, ContainerDims] = {}
    for rec in table.to_dict("records"):
        excluded = rec.get("excluded", 0)
        try:
            if int(excluded) == 1:
                continue
        except (TypeError, ValueError):
            pass
        container_id = str(rec["container"]).strip()
        dims = _dims_from_row(container_id, rec)
        by_container.setdefault(container_id, dims)
        dish_id = rec.get("dish_id")
        if dish_id is not None and str(dish_id).strip():
            by_dish[str(dish_id)] = dims
    return by_container, by_dish


def lookup_container(
    *,
    dish_id: str | None = None,
    plate_type: str | None = None,
    dishes_csv: str | Path | None = None,
    tables: tuple[dict[str, ContainerDims], dict[str, ContainerDims]] | None = None,
) -> ContainerDims:
    by_container, by_dish = tables if tables is not None else load_container_tables(dishes_csv)
    if dish_id and str(dish_id) in by_dish:
        return by_dish[str(dish_id)]
    if plate_type and str(plate_type) in by_container:
        return by_container[str(plate_type)]
    raise KeyError(f"no verified container dimensions for dish_id={dish_id!r} plate_type={plate_type!r}")


def container_from_mapping(container: ContainerDims | dict | str, *, dish_id: str | None = None,
                           tables=None) -> ContainerDims:
    if isinstance(container, ContainerDims):
        return container
    if isinstance(container, str):
        return lookup_container(dish_id=dish_id, plate_type=container, tables=tables)
    if isinstance(container, dict):
        cid = str(container.get("container_id") or container.get("container") or container.get("plate_type") or "")
        if all(col in container for col in DIM_COLS[:5]):
            return _dims_from_row(cid or "unknown", container)
        return lookup_container(dish_id=dish_id or container.get("dish_id"), plate_type=cid or None, tables=tables)
    raise TypeError(f"unsupported container value: {type(container)!r}")


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours = list(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def fit_ellipse_from_points(points: np.ndarray) -> EllipseFit:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] < 5:
        return EllipseFit(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(pts.shape[0]), False)
    try:
        (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(pts.reshape(-1, 1, 2))
    except cv2.error:
        return EllipseFit(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(pts.shape[0]), False)
    major = float(max(axis_a, axis_b))
    minor = float(min(axis_a, axis_b))
    if major < _EPS:
        return EllipseFit(float(cx), float(cy), 0.0, 0.0, 0.0, float(angle), int(pts.shape[0]), False)
    return EllipseFit(float(cx), float(cy), major, minor, minor / major, float(angle), int(pts.shape[0]), True)


def fit_ellipse_from_mask(mask: np.ndarray) -> EllipseFit:
    contour = _largest_contour(mask)
    if contour is None:
        return EllipseFit(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, False)
    return fit_ellipse_from_points(contour.reshape(-1, 2))


def dish_ellipse_ratio_full(dish_mask: np.ndarray, food_mask: np.ndarray) -> float:
    """Existing v1 cue: minor/major of the ellipse fitted to `dish | food`."""
    dish = binarize(dish_mask)
    food = binarize(food_mask)
    union = cv2.bitwise_or(dish, food)
    fit = fit_ellipse_from_mask(union)
    return float(fit.ratio) if fit.ok else 0.0


def _contour_points(mask: np.ndarray) -> np.ndarray:
    contour = _largest_contour(mask)
    if contour is None:
        return np.zeros((0, 2), np.float32)
    return contour.reshape(-1, 2).astype(np.float32)


def plate_rim_ellipse(dish_mask: np.ndarray, food_mask: np.ndarray, *,
                      min_points: int = MIN_RIM_POINTS) -> tuple[EllipseFit, bool]:
    """Fit the visible plate rim (`dish & ~food`), excluding food-touching boundary pixels.

    Food that sits above the rim at a low camera angle inflates the full `dish | food`
    silhouette. Using only rim pixels reduces that skew. If too few rim points remain
    (food covers the rim), fall back to the full dish ellipse and set `rim_fit_fallback`.
    """
    dish = binarize(dish_mask)
    food = binarize(food_mask)
    dish_clean, food_clean = clean_masks(dish, food)
    full = fit_ellipse_from_mask(cv2.bitwise_or(dish_clean, food_clean))
    rim = cv2.bitwise_and(dish_clean, cv2.bitwise_not(food_clean))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FOOD_DILATE_PX + 1, 2 * FOOD_DILATE_PX + 1))
    food_touch = cv2.dilate(food_clean, kernel)
    dish_pts = _contour_points(dish_clean)
    kept = []
    h, w = dish_clean.shape[:2]
    for x, y in dish_pts:
        ix, iy = int(round(float(x))), int(round(float(y)))
        if ix < 0 or iy < 0 or ix >= w or iy >= h:
            continue
        if food_touch[iy, ix] > 0:
            continue
        if rim[iy, ix] == 0 and dish_clean[iy, ix] == 0:
            continue
        kept.append((x, y))
    if len(kept) >= max(int(min_points), 5):
        fit = fit_ellipse_from_points(np.asarray(kept, dtype=np.float32))
        if fit.ok:
            return fit, False
    return full, True


def _bbox_wh(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return 0, 0, 0, 0
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def _min_y(mask: np.ndarray) -> float:
    ys, _ = np.where(mask > 0)
    return float(ys.min()) if ys.size else float("nan")


def extract_metric_features(
    dish_mask: np.ndarray,
    food_mask: np.ndarray,
    container: ContainerDims | dict | str,
    *,
    dish_id: str | None = None,
    threshold: int = 127,
    tables=None,
) -> tuple[np.ndarray, tuple[str, ...], dict]:
    """Metric-ruler features for one view.

    Returns `(features_float32, feature_names, debug_dict)`. `geometry.py` is not called
    for the 14 v1 ratios; callers that need both should extract them separately.
    """
    dims = container_from_mapping(container, dish_id=dish_id, tables=tables)
    dish = binarize(dish_mask, threshold)
    food = binarize(food_mask, threshold)
    dish_clean, food_clean = clean_masks(dish, food)
    union = cv2.bitwise_or(dish_clean, food_clean)
    full = fit_ellipse_from_mask(union)
    rim_fit, fallback = plate_rim_ellipse(dish_clean, food_clean)
    used = full if fallback or not rim_fit.ok else rim_fit

    ratio_full = float(full.ratio) if full.ok else 0.0
    ratio_rim = float(rim_fit.ratio) if rim_fit.ok else ratio_full
    theta = camera_elevation_rad(ratio_rim if rim_fit.ok else ratio_full)
    sin_t = float(np.sin(theta))
    cos_t = float(np.cos(theta))
    sin_safe = max(sin_t, float(np.sin(camera_elevation_rad(RATIO_CLAMP_MIN))))
    cos_safe = max(abs(cos_t), COS_CLAMP_MIN)

    dish_area_px = float(cv2.countNonZero(dish_clean))
    food_area_px = float(cv2.countNonZero(food_clean))
    _, _, food_w_px, food_h_px = _bbox_wh(food_clean)
    major_px = float(used.major_px) if used.ok else 0.0
    diameter_mm = max(dims.diameter_mm, 0.0)
    px_per_mm = _safe_div(major_px, diameter_mm)
    px_per_mm_sq = px_per_mm * px_per_mm

    dish_area_cm2 = _safe_div(_safe_div(dish_area_px, px_per_mm_sq), sin_safe) / 100.0
    food_area_cm2 = _safe_div(_safe_div(food_area_px, px_per_mm_sq), sin_safe) / 100.0
    food_width_mm = _safe_div(float(food_w_px), px_per_mm)
    food_height_mm = _safe_div(_safe_div(float(food_h_px), px_per_mm), sin_safe)

    food_y0 = _min_y(food_clean)
    if fallback or not rim_fit.ok:
        rim_top_y = _min_y(dish_clean)
    else:
        rim_top_y = float(rim_fit.cy - 0.5 * rim_fit.minor_px)
        dish_top = _min_y(dish_clean)
        if np.isfinite(dish_top):
            # Keep the rim top from jumping outside the visible dish silhouette.
            rim_top_y = max(rim_top_y, dish_top - 1.0)
    stick_px = 0.0
    if np.isfinite(food_y0) and np.isfinite(rim_top_y):
        stick_px = max(0.0, float(rim_top_y) - float(food_y0))
    food_stickout_mm = _safe_div(_safe_div(stick_px, px_per_mm), cos_safe)

    food_area_ratio = _safe_div(food_area_px, dish_area_px)
    capacity = frustum_capacity_ml(dims.diameter_mm, dims.outer_bottom_diameter_mm, dims.inner_depth_mm)
    vol_fill = food_area_ratio * capacity
    height_cm = max(dims.inner_depth_mm, 0.0) / 10.0 + max(food_stickout_mm, 0.0) / 10.0
    vol_mound = max(food_area_cm2, 0.0) * max(height_cm, 0.0)

    values = {
        "dish_ellipse_ratio_full": ratio_full,
        "camera_elevation_deg": float(np.degrees(theta)),
        "camera_elevation_sin": sin_t,
        "camera_elevation_cos": cos_t,
        "rim_ellipse_ratio": ratio_rim,
        "rim_fit_fallback": 1.0 if fallback else 0.0,
        "rim_vs_full_ratio_delta": ratio_rim - ratio_full,
        "px_per_mm": px_per_mm,
        "dish_area_cm2_deproj": dish_area_cm2,
        "food_area_cm2_deproj": food_area_cm2,
        "food_width_mm": food_width_mm,
        "food_height_mm_deproj": food_height_mm,
        "food_stickout_mm": food_stickout_mm,
        "container_diameter_mm": dims.diameter_mm,
        "container_inner_depth_mm": dims.inner_depth_mm,
        "container_outer_height_mm": dims.outer_height_mm,
        "container_hollow_arc_mm": dims.hollow_arc_mm,
        "container_outer_bottom_diameter_mm": dims.outer_bottom_diameter_mm,
        "frustum_capacity_ml": capacity,
        "vol_proxy_fill_ml": vol_fill,
        "vol_proxy_mound_ml": vol_mound,
    }
    feats = np.asarray([_finite(values[name]) for name in METRIC_FEATURE_NAMES], dtype=np.float32)
    debug = {
        **values,
        "theta_rad": theta,
        "full_major_px": full.major_px,
        "full_minor_px": full.minor_px,
        "rim_major_px": rim_fit.major_px,
        "rim_minor_px": rim_fit.minor_px,
        "used_major_px": major_px,
        "rim_fit_fallback": bool(fallback),
        "rim_n_points": int(rim_fit.n_points),
        "dish_area_px": dish_area_px,
        "food_area_px": food_area_px,
        "food_area_ratio": food_area_ratio,
        "food_w_px": float(food_w_px),
        "food_h_px": float(food_h_px),
        "food_y0": food_y0,
        "rim_top_y": rim_top_y,
        "container_id": dims.container_id,
        "rim_thickness_mm": dims.rim_thickness_mm,
        "rim_thickness_missing": dims.rim_thickness_missing,
        "proxy_note": "vol_proxy_fill_ml and vol_proxy_mound_ml are geometric proxies, not ground truth",
    }
    return feats, METRIC_FEATURE_NAMES, debug


def fit_train_scaler(train_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean/std from the train split only. Std is floored at 1e-3, matching the volume net."""
    x = np.asarray(train_features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("train_features must be a non-empty 2-D array")
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-3)
    return mean.astype(np.float32), std.astype(np.float32)


def container_geometry_table(dishes_csv: str | Path | None = None) -> pd.DataFrame:
    """One row per physical container, computed from dishes.csv. No photos required."""
    by_container, _ = load_container_tables(dishes_csv)
    rows = []
    for container_id in sorted(by_container):
        dims = by_container[container_id]
        capacity = frustum_capacity_ml(dims.diameter_mm, dims.outer_bottom_diameter_mm, dims.inner_depth_mm)
        rows.append({
            "container": container_id,
            "container_diameter_mm": dims.diameter_mm,
            "container_inner_depth_mm": dims.inner_depth_mm,
            "container_outer_height_mm": dims.outer_height_mm,
            "container_hollow_arc_mm": dims.hollow_arc_mm,
            "container_outer_bottom_diameter_mm": dims.outer_bottom_diameter_mm,
            "container_rim_thickness_mm": dims.rim_thickness_mm,
            "rim_thickness_missing": int(dims.rim_thickness_missing),
            "frustum_capacity_ml": capacity,
            "source_file": "ml/data_manifest/dishes.csv",
            "unit_length": "mm",
            "unit_capacity": "mL",
        })
    return pd.DataFrame(rows)
