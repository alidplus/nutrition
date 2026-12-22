"""Height-above-plate features from a relative monocular depth map and dish/food masks.

This module is pure NumPy/OpenCV. It does not import torch, transformers, or any
depth-network weights. Depth maps are cached as compact float16 `.npy` files under
`ml/cache/depth/<backend>/<image_id>.npy` (gitignored).

Sign convention
---------------
Two model families appear in EXP-010:

* ``disparity`` (Depth Anything V2, and AnyDepth disparity heads): **higher value =
  closer to the camera**. Food that rises toward the camera therefore has a *larger*
  map value than the empty plate rim.
* ``depth``: **higher value = farther from the camera**. Food that rises toward the
  camera has a *smaller* map value than the rim.

Both conventions are converted to the same signed height-above-plate field:

    disparity:  H(x, y) = D(x, y) - z_plane(x, y)
    depth:      H(x, y) = z_plane(x, y) - D(x, y)

Positive ``H`` means the food sits closer to the camera than the fitted rim plane
(a rice mound). Negative ``H`` means the food sits farther than the rim (a stew
recessed in a bowl).

Relative monocular maps have unknown shift and scale, so ``H`` is also divided by a
robust per-image scale (plate-plane residual IQR, dish-depth IQR, or plate major-axis
span) before the Ridge features are formed.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import PROJECT_ROOT
from .geometry import binarize, clean_masks

DEFAULT_DEPTH_CACHE = PROJECT_ROOT / "cache" / "depth"
MIN_RIM_PIXELS = 20
MIN_FALLBACK_PIXELS = 12
RANSAC_ITERS = 80
_EPS = 1e-6

DEPTH_FEATURE_NAMES: tuple[str, ...] = (
    "depth_h_mean",
    "depth_h_median",
    "depth_h_p90",
    "depth_h_max",
    "depth_h_std",
    "depth_h_sum_norm",
    "depth_h_neg_frac",
    "depth_h_rim_to_center",
    "depth_plane_rmse",
    "depth_h_vol_proxy_cm3",
    "depth_rim_plane_fallback",
    "depth_valid_frac",
    "depth_h_metric_proxy_mm",
)
N_DEPTH = len(DEPTH_FEATURE_NAMES)


def _finite_mask(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values)


def _iqr(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size < 4:
        return 0.0
    q75, q25 = np.percentile(finite, [75.0, 25.0])
    return float(max(q75 - q25, 0.0))


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or abs(den) < _EPS:
        return float(default)
    out = float(num) / float(den)
    return out if np.isfinite(out) else float(default)


def cache_path_for(backend: str, image_id: str, cache_root: str | Path | None = None) -> Path:
    """Return `ml/cache/depth/<backend>/<image_id>.npy` (or under `cache_root`)."""
    root = Path(cache_root) if cache_root is not None else DEFAULT_DEPTH_CACHE
    safe_backend = str(backend).strip().replace("/", "_")
    safe_id = str(image_id).strip().replace("/", "_")
    return root / safe_backend / f"{safe_id}.npy"


def _meta_path(npy_path: Path) -> Path:
    return npy_path.with_suffix(".json")


def save_depth_map(
    path: str | Path,
    depth_map: np.ndarray,
    *,
    output_kind: str,
    backend: str,
    skip_if_exists: bool = False,
) -> Path:
    """Write a float16 depth map plus a small JSON sidecar with the sign convention."""
    path = Path(path)
    if skip_if_exists and path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(depth_map, dtype=np.float32)
    np.save(path, arr.astype(np.float16))
    meta = {
        "backend": str(backend),
        "output_kind": str(output_kind),
        "dtype": "float16",
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "sign_convention": (
            "higher_is_closer" if output_kind == "disparity" else "higher_is_farther"
        ),
    }
    _meta_path(path).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return path


def load_depth_map(path: str | Path) -> tuple[np.ndarray, dict]:
    """Load a cached map as float32 HxW and its sidecar metadata (empty dict if missing)."""
    path = Path(path)
    arr = np.load(path)
    depth = np.asarray(arr, dtype=np.float32)
    if depth.ndim == 3:
        depth = np.squeeze(depth)
    if depth.ndim != 2:
        raise ValueError(f"depth map must be HxW, got shape {depth.shape} from {path}")
    meta: dict = {}
    sidecar = _meta_path(path)
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    return depth, meta


def _resize_depth(depth: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    if depth.shape[:2] == shape_hw:
        return depth.astype(np.float32, copy=False)
    return cv2.resize(depth.astype(np.float32), (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_LINEAR)


def _fit_plane_least_squares(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> tuple[float, float, float]:
    design = np.column_stack([xs, ys, np.ones(xs.shape[0], dtype=np.float64)])
    coef, *_ = np.linalg.lstsq(design, zs.astype(np.float64), rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


def fit_rim_plane(
    depth_map: np.ndarray,
    sample_mask: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float, float, int]:
    """Robust plane `z = a x + b y + c` on finite samples. Returns `(a, b, c, rmse, n)`."""
    valid = (sample_mask > 0) & _finite_mask(depth_map)
    ys, xs = np.where(valid)
    zs = depth_map[valid].astype(np.float64)
    n = int(zs.size)
    if n < 3:
        median = float(np.nanmedian(depth_map[_finite_mask(depth_map)])) if np.any(_finite_mask(depth_map)) else 0.0
        return 0.0, 0.0, median, 0.0, n

    rng = rng or np.random.default_rng(0)
    thresh = max(_iqr(zs) * 0.35, float(np.nanstd(zs)) * 0.25, 1e-3)
    best_inliers = None
    best_count = -1
    coords = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    for _ in range(RANSAC_ITERS):
        pick = rng.choice(n, size=3, replace=False)
        try:
            a, b, c = _fit_plane_least_squares(coords[pick, 0], coords[pick, 1], zs[pick])
        except np.linalg.LinAlgError:
            continue
        pred = a * coords[:, 0] + b * coords[:, 1] + c
        inliers = np.abs(zs - pred) <= thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers
    if best_inliers is None or int(best_inliers.sum()) < 3:
        a, b, c = _fit_plane_least_squares(coords[:, 0], coords[:, 1], zs)
        pred = a * coords[:, 0] + b * coords[:, 1] + c
        rmse = float(np.sqrt(np.mean((zs - pred) ** 2)))
        return a, b, c, rmse, n
    a, b, c = _fit_plane_least_squares(coords[best_inliers, 0], coords[best_inliers, 1], zs[best_inliers])
    pred = a * coords[:, 0] + b * coords[:, 1] + c
    rmse = float(np.sqrt(np.mean((zs[best_inliers] - pred[best_inliers]) ** 2)))
    return a, b, c, rmse, n


def _plane_map(shape: tuple[int, int], a: float, b: float, c: float) -> np.ndarray:
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    return (a * xs + b * ys + c).astype(np.float32)


def _outer_ring(dish: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    dilated = cv2.dilate(dish, kernel)
    return cv2.bitwise_and(dilated, cv2.bitwise_not(dish))


def _plate_major_span(dish: np.ndarray) -> float:
    contours = list(cv2.findContours(dish, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        x, y, w, h = cv2.boundingRect(contour)
        return float(max(w, h))
    (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
    return float(max(axis_a, axis_b))


def height_above_plate(
    depth_map: np.ndarray,
    plane: np.ndarray,
    output_kind: str,
) -> np.ndarray:
    """Signed height: positive = closer to the camera than the rim plane."""
    kind = str(output_kind).strip().lower()
    if kind == "disparity":
        height = depth_map.astype(np.float32) - plane.astype(np.float32)
    elif kind == "depth":
        height = plane.astype(np.float32) - depth_map.astype(np.float32)
    else:
        raise ValueError(f"output_kind must be 'disparity' or 'depth', got {output_kind!r}")
    height = height.astype(np.float32)
    height[~_finite_mask(depth_map)] = np.nan
    return height


def extract_depth_features(
    depth_map: np.ndarray,
    dish_mask: np.ndarray,
    food_mask: np.ndarray,
    *,
    output_kind: str = "disparity",
    threshold: int = 127,
    px_per_mm: float | None = None,
    food_area_cm2_deproj: float | None = None,
    container_inner_depth_mm: float | None = None,
    camera_elevation_sin: float | None = None,
    camera_elevation_cos: float | None = None,
    rng_seed: int = 0,
) -> tuple[np.ndarray, tuple[str, ...], dict]:
    """Height-above-plate features for one view.

    Returns `(features_float32, DEPTH_FEATURE_NAMES, debug_dict)`.
    `debug_dict["height_map"]` is the signed, un-normalised height field.
    """
    depth = np.asarray(depth_map, dtype=np.float32)
    if depth.ndim == 3:
        depth = np.squeeze(depth)
    dish = binarize(dish_mask, threshold)
    food = binarize(food_mask, threshold)
    dish, food = clean_masks(dish, food)
    depth = _resize_depth(depth, dish.shape[:2])

    finite = _finite_mask(depth)
    food_valid = (food > 0) & finite
    dish_valid = (dish > 0) & finite
    n_food = int(np.count_nonzero(food > 0))
    valid_frac = _safe_div(float(np.count_nonzero(food_valid)), float(max(n_food, 1)), 0.0)

    rim = cv2.bitwise_and(dish, cv2.bitwise_not(food))
    rim_valid = (rim > 0) & finite
    fallback = False
    sample = rim_valid.astype(np.uint8) * 255
    if int(np.count_nonzero(rim_valid)) < MIN_RIM_PIXELS:
        fallback = True
        ring = _outer_ring(dish)
        ring_valid = (ring > 0) & finite
        if int(np.count_nonzero(ring_valid)) >= MIN_FALLBACK_PIXELS:
            sample = ring_valid.astype(np.uint8) * 255
        elif int(np.count_nonzero(dish_valid)) >= MIN_FALLBACK_PIXELS:
            sample = dish_valid.astype(np.uint8) * 255
        else:
            sample = finite.astype(np.uint8) * 255

    a, b, c, plane_rmse, n_plane = fit_rim_plane(depth, sample, rng=np.random.default_rng(rng_seed))
    plane = _plane_map(depth.shape[:2], a, b, c)
    height = height_above_plate(depth, plane, output_kind)

    rim_resid = (depth - plane)[rim_valid] if np.any(rim_valid) else np.array([], dtype=np.float32)
    scale = _iqr(rim_resid)
    if scale < _EPS:
        scale = _iqr(depth[dish_valid]) if np.any(dish_valid) else 0.0
    if scale < _EPS:
        scale = _iqr(depth[finite]) if np.any(finite) else 0.0
    if scale < _EPS:
        span = _plate_major_span(dish)
        scale = span if span > _EPS else 1.0

    food_h = height[food_valid]
    if food_h.size == 0:
        food_h = np.array([0.0], dtype=np.float32)
    h_norm = food_h / float(scale)

    dish_area = float(max(np.count_nonzero(dish > 0), 1))
    pos = np.clip(height, 0.0, None)
    pos_sum = float(np.nansum(pos[food_valid])) if np.any(food_valid) else 0.0
    if px_per_mm is not None and np.isfinite(px_per_mm) and px_per_mm > _EPS:
        denom = float(px_per_mm) ** 2
        sin_t = float(camera_elevation_sin) if camera_elevation_sin is not None else 1.0
        sin_t = max(abs(sin_t), 0.05)
        sum_norm = _safe_div(pos_sum / float(scale), denom * sin_t)
    else:
        sum_norm = _safe_div(pos_sum / float(scale), dish_area)

    neg_frac = float(np.mean(food_h < 0.0)) if food_h.size else 0.0

    rim_to_center = 0.0
    if np.any(food_valid):
        dist = cv2.distanceTransform((food > 0).astype(np.uint8), cv2.DIST_L2, 5)
        food_dist = dist[food_valid]
        radius = float(np.max(food_dist)) if food_dist.size else 0.0
        if radius > 1.0:
            inner = food_valid & (dist >= 0.5 * radius)
            outer = food_valid & (dist < 0.5 * radius)
            if np.any(inner) and np.any(outer):
                rim_to_center = float(np.nanmean(height[inner]) - np.nanmean(height[outer])) / float(scale)

    food_area_cm2 = food_area_cm2_deproj
    if food_area_cm2 is None or not np.isfinite(food_area_cm2):
        if px_per_mm is not None and np.isfinite(px_per_mm) and px_per_mm > _EPS:
            sin_t = float(camera_elevation_sin) if camera_elevation_sin is not None else 1.0
            sin_t = max(abs(sin_t), 0.05)
            food_area_cm2 = _safe_div(float(np.count_nonzero(food > 0)), (float(px_per_mm) ** 2) * sin_t) / 100.0
        else:
            food_area_cm2 = float(np.count_nonzero(food > 0)) / 100.0
    mean_pos_norm = float(np.mean(np.clip(h_norm, 0.0, None)))
    vol_proxy = float(mean_pos_norm * max(float(food_area_cm2), 0.0))

    inner_depth = float(container_inner_depth_mm) if container_inner_depth_mm is not None else 0.0
    p90_norm = float(np.percentile(h_norm, 90))
    metric_proxy = p90_norm * max(inner_depth, 0.0)
    if camera_elevation_cos is not None and np.isfinite(camera_elevation_cos):
        # Stick-out along the camera ray is foreshortened by cos(theta) at low elevation.
        metric_proxy = _safe_div(metric_proxy, max(abs(float(camera_elevation_cos)), 0.05), metric_proxy)

    values = {
        "depth_h_mean": float(np.mean(h_norm)),
        "depth_h_median": float(np.median(h_norm)),
        "depth_h_p90": p90_norm,
        "depth_h_max": float(np.max(h_norm)),
        "depth_h_std": float(np.std(h_norm)),
        "depth_h_sum_norm": float(sum_norm),
        "depth_h_neg_frac": float(neg_frac),
        "depth_h_rim_to_center": float(rim_to_center),
        "depth_plane_rmse": float(plane_rmse / float(scale)),
        "depth_h_vol_proxy_cm3": float(vol_proxy),
        "depth_rim_plane_fallback": 1.0 if fallback else 0.0,
        "depth_valid_frac": float(valid_frac),
        "depth_h_metric_proxy_mm": float(metric_proxy),
    }
    feats = np.asarray([values[name] if np.isfinite(values[name]) else 0.0 for name in DEPTH_FEATURE_NAMES], dtype=np.float32)
    debug = {
        **values,
        "plane_a": float(a),
        "plane_b": float(b),
        "plane_c": float(c),
        "plane_rmse": float(plane_rmse),
        "plane_n": int(n_plane),
        "height_scale": float(scale),
        "rim_plane_fallback": bool(fallback),
        "output_kind": str(output_kind),
        "height_map": height,
        "plane_map": plane,
        "n_food_valid": int(np.count_nonzero(food_valid)),
        "n_rim_valid": int(np.count_nonzero(rim_valid)),
    }
    return feats, DEPTH_FEATURE_NAMES, debug
