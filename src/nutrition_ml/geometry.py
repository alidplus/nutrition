"""Fast geometric features + dish crop from binary dish/food masks (OpenCV + NumPy).

The dish mask is the full plate silhouette (food included); the food mask is the food only.
Masks may be JPEG-compressed, so they are thresholded at > `threshold` (default 127).
All features are scale-free ratios, so they work at any image resolution.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "food_area_ratio",     # food_area / dish_area
    "dish_aspect_ratio",   # dish_h / dish_w (bbox): ~1 top-down, small for oblique views
    "food_width_ratio",    # food_w / dish_w
    "food_height_ratio",   # food_h / dish_h
    "food_fill_ratio",     # food_area / food bbox area
    "food_cx_offset",      # (food_cx - dish_cx) / dish_w
    "food_cy_offset",      # (food_cy - dish_cy) / dish_h
    "dish_solidity",       # dish_area / convex hull area
    "dish_extent",         # dish_area / dish bbox area
    "food_solidity",       # food_area / convex hull area
    "dish_ellipse_ratio",  # minor / major axis of the fitted dish ellipse (camera elevation cue)
    "food_top_offset",     # (food_y0 - dish_y0) / dish_h  (food sticking above the rim -> small)
    "food_bottom_offset",  # (dish_y1 - food_y1) / dish_h
    "dish_image_frac",     # dish_area / image area (camera distance cue)
)
N_GEO = len(FEATURE_NAMES)
CX_OFFSET_INDEX = FEATURE_NAMES.index("food_cx_offset")
_EPS = 1e-6


@dataclass(frozen=True)
class MaskGeometry:
    features: np.ndarray                    # float32 (N_GEO,)
    dish_box: tuple[int, int, int, int]     # x, y, w, h of the dish bbox
    crop_box: tuple[int, int, int, int]     # square x0, y0, x1, y1 (may extend past the image)
    valid: bool                             # False if no dish was found

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in zip(FEATURE_NAMES, self.features)}


# ----------------------------------------------------------------------------- io
def binarize(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    _, out = cv2.threshold(mask, threshold, 255, cv2.THRESH_BINARY)
    return out


def read_mask(path: str | Path, threshold: int = 127) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return binarize(m, threshold)


def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------- cleanup + features
def _contours(mask: np.ndarray) -> list[np.ndarray]:
    return list(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])


def _clean_contours(dish: np.ndarray, food: np.ndarray):
    """Contour-based cleanup (no connected-components pass):
    food = external blobs >= 2% of the biggest one; dish = largest blob of (dish | food), holes filled."""
    fc = _contours(food)
    if fc:
        areas = [cv2.contourArea(c) for c in fc]
        amax = max(areas)
        fc = [c for c, a in zip(fc, areas) if a >= 0.02 * amax]
    dc = _contours(cv2.bitwise_or(dish, food))
    dc = max(dc, key=cv2.contourArea) if dc else None
    return dc, fc


def _fill(shape, contours) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    if contours:
        cv2.drawContours(m, contours, -1, 255, thickness=cv2.FILLED)
    return m


def clean_masks(dish: np.ndarray, food: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop JPEG specks; dish = largest filled silhouette containing the food; food clipped to dish."""
    dc, fc = _clean_contours(dish, food)
    d = _fill(dish.shape, [dc] if dc is not None else [])
    return d, cv2.bitwise_and(_fill(food.shape, fc), d)


def _features(shape, dc, fc, dish: np.ndarray, food: np.ndarray, crop_pad: float) -> MaskGeometry:
    H, W = shape[:2]
    feats = np.zeros(N_GEO, np.float32)
    dish_area = float(cv2.countNonZero(dish))
    if dc is None or dish_area < 16:
        return MaskGeometry(feats, (0, 0, W, H), square_box(0, 0, W, H, 0.0), False)
    dx, dy, dw, dh = cv2.boundingRect(dc)
    dm = cv2.moments(dc)
    dcx, dcy = dm["m10"] / (dm["m00"] + _EPS), dm["m01"] / (dm["m00"] + _EPS)
    hull_area = cv2.contourArea(cv2.convexHull(dc))
    ell = 0.0
    if len(dc) >= 5:
        (_, _), (a, b), _ = cv2.fitEllipse(dc)
        ell = min(a, b) / (max(a, b) + _EPS)
    feats[1] = dh / (dw + _EPS)
    feats[7] = min(dish_area / (hull_area + _EPS), 1.0)
    feats[8] = dish_area / (dw * dh + _EPS)
    feats[10] = ell
    feats[13] = dish_area / float(H * W)
    food_area = float(cv2.countNonZero(food))
    if food_area > 0 and fc:
        pts = np.vstack(fc)
        fx, fy, fw, fh = cv2.boundingRect(pts)
        mm = [cv2.moments(c) for c in fc]
        m00 = sum(m["m00"] for m in mm) + _EPS
        fcx, fcy = sum(m["m10"] for m in mm) / m00, sum(m["m01"] for m in mm) / m00
        fhull = cv2.contourArea(cv2.convexHull(pts))
        feats[0] = food_area / dish_area
        feats[2] = fw / (dw + _EPS)
        feats[3] = fh / (dh + _EPS)
        feats[4] = food_area / (fw * fh + _EPS)
        feats[5] = (fcx - dcx) / (dw + _EPS)
        feats[6] = (fcy - dcy) / (dh + _EPS)
        feats[9] = min(food_area / (fhull + _EPS), 1.0)
        feats[11] = (fy - dy) / (dh + _EPS)
        feats[12] = ((dy + dh) - (fy + fh)) / (dh + _EPS)
    return MaskGeometry(feats, (dx, dy, dw, dh), square_box(dx, dy, dw, dh, crop_pad), True)


def square_box(x: float, y: float, w: float, h: float, pad: float) -> tuple[int, int, int, int]:
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(int(round(max(w, h) * (1.0 + 2.0 * pad))), 2)
    x0, y0 = int(round(cx - side / 2.0)), int(round(cy - side / 2.0))
    return x0, y0, x0 + side, y0 + side


def extract_geometry(dish: np.ndarray, food: np.ndarray, crop_pad: float = 0.08) -> MaskGeometry:
    """Features from binary uint8 0/255 masks (cleans them first; idempotent on clean masks)."""
    dc, fc = _clean_contours(dish, food)
    d = _fill(dish.shape, [dc] if dc is not None else [])
    f = cv2.bitwise_and(_fill(food.shape, fc), d)
    return _features(dish.shape, dc, fc, d, f, crop_pad)


# --------------------------------------------------------------------------- crop
def crop_resize(arr: np.ndarray, box, size: int) -> np.ndarray:
    """Square crop `box`=(x0, y0, x1, y1) (float ok, may leave the image -> zero pad) -> size x size.

    One warpAffine to 2*size (bilinear) then an exact 2:1 INTER_AREA: fast and alias-free."""
    x0, y0, x1, y1 = (float(v) for v in box)
    side = max(x1 - x0, 1.0)
    os_ = 2 * size if side > 2 * size else size
    k = os_ / side
    M = np.float32([[k, 0, 0.5 * k - 0.5 - x0 * k], [0, k, 0.5 * k - 0.5 - y0 * k]])
    out = cv2.warpAffine(arr, M, (os_, os_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if os_ != size:
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    if out.ndim == 2:
        out = out[..., None]
    return out


def _analyze(dish_mask, food_mask, threshold, crop_pad, work_size, H, W):
    dish, food = binarize(dish_mask, threshold), binarize(food_mask, threshold)
    sc = min(1.0, work_size / max(H, W))
    if sc < 1.0:
        wh = (max(1, round(W * sc)), max(1, round(H * sc)))
        dish = cv2.resize(dish, wh, interpolation=cv2.INTER_NEAREST)
        food = cv2.resize(food, wh, interpolation=cv2.INTER_NEAREST)
        sx, sy = W / wh[0], H / wh[1]
    else:
        sx = sy = 1.0
    dc, fc = _clean_contours(dish, food)
    dish = _fill(dish.shape, [dc] if dc is not None else [])
    food = cv2.bitwise_and(_fill(food.shape, fc), dish)
    g = _features(dish.shape, dc, fc, dish, food, crop_pad)
    bx, by, bw, bh = g.dish_box
    x0, y0, x1, y1 = g.crop_box
    full_box = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
    geom = MaskGeometry(g.features, (round(bx * sx), round(by * sy), round(bw * sx), round(bh * sy)),
                        tuple(int(round(v)) for v in full_box), g.valid)
    return geom, full_box, dish, food, g.crop_box


def mask_features(dish_mask: np.ndarray, food_mask: np.ndarray, threshold: int = 127,
                  crop_pad: float = 0.08, work_size: int = 512) -> MaskGeometry:
    """Raw (JPEG) masks -> MaskGeometry with boxes in full-resolution pixels.

    Masks are thresholded (> threshold), analysed at <= work_size px (ratios are scale-free)."""
    H, W = dish_mask.shape[:2]
    return _analyze(dish_mask, food_mask, threshold, crop_pad, work_size, H, W)[0]


def prepare_view(
    rgb: np.ndarray,
    dish_mask: np.ndarray,
    food_mask: np.ndarray,
    img_size: int = 224,
    crop_pad: float = 0.08,
    threshold: int = 127,
    work_size: int = 512,
) -> tuple[np.ndarray, MaskGeometry]:
    """-> (uint8 [img_size, img_size, 5] = R,G,B,food_mask,dish_mask ; MaskGeometry in full-res pixels)."""
    H, W = rgb.shape[:2]
    geom, full_box, dish, food, small_box = _analyze(dish_mask, food_mask, threshold, crop_pad, work_size, H, W)
    out = np.empty((img_size, img_size, 5), np.uint8)
    out[..., :3] = crop_resize(rgb, full_box, img_size)
    out[..., 3] = crop_resize(food, small_box, img_size)[..., 0]
    out[..., 4] = crop_resize(dish, small_box, img_size)[..., 0]
    return out, geom


def load_view(
    image_path: str | Path,
    dish_mask_path: str | Path,
    food_mask_path: str | Path,
    img_size: int = 224,
    crop_pad: float = 0.08,
    threshold: int = 127,
) -> tuple[np.ndarray, MaskGeometry]:
    rgb = read_rgb(image_path)
    dish = cv2.imread(str(dish_mask_path), cv2.IMREAD_GRAYSCALE)
    food = cv2.imread(str(food_mask_path), cv2.IMREAD_GRAYSCALE)
    if dish is None or food is None:
        raise FileNotFoundError(f"mask missing for {image_path}")
    if dish.shape != rgb.shape[:2]:
        dish = cv2.resize(dish, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    if food.shape != rgb.shape[:2]:
        food = cv2.resize(food, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return prepare_view(rgb, dish, food, img_size, crop_pad, threshold)
