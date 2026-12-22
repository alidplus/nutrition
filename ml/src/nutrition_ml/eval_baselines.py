"""Reproducible v1 baseline test-set evaluation and inference-speed benchmark.

    python -m nutrition_ml.eval_baselines
    python -m nutrition_ml.eval_baselines --charts --device auto

Stage 1: YOLO11n-seg test metrics (Ultralytics val) plus optional ONNX val.
Stage 2 oracle: ground-truth masks and classes -> visual volume (vol1_visual_ml).
End-to-end: Stage 1 masks (same packer as the pilot) -> Stage 2 volume.
Benchmark: file sizes and forward latency. Charts are drawn only from the CSVs.

Real volume (vol3) is not computed: the repository has no vol3/vol1 converter.
Volume numbers in every CSV are visual volume in millilitres.

View selection (deterministic, documented in EXP-007):
  k1                      every test photo alone
  primary_evenly_spaced   one K=min(4, n) subset per dish, evenly spaced on sorted image_id
  chunked_k4              non-overlapping windows of 4 along sorted image_id, only if n > 4
  seeded_random_k4        seeded size-4 subsets, only if n > 4 (repeat count: --n-random-subsets)

Public CSVs keep an allowlist of columns. Private Excel fields (source, note, home,
cafeteria, provider names) are never written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from .config import PROJECT_ROOT, ClassSpace, class_space, load_config, resolve_path
from .export import dummy_inputs
from .geometry import N_GEO, read_rgb
from .models.volume_net import INPUT_NAMES, OUTPUT_NAMES, model_from_checkpoint
from .pilot.pipeline import PilotError, pack_stage2_batch
from .pilot.segment import YoloSegmenter
from .queue.provenance import read_host_facts

REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_OUT_DIR = REPO_ROOT / "report" / "experiments" / "EXP-007_baseline_test_eval"
DEFAULT_SEG_WEIGHTS = PROJECT_ROOT / "runs" / "seg" / "job_b6a84f99db-from-weights" / "weights" / "best.pt"
DEFAULT_SEG_ONNX = PROJECT_ROOT / "runs" / "seg" / "job_b6a84f99db-from-weights" / "weights" / "best.onnx"
DEFAULT_VOLUME_WEIGHTS = PROJECT_ROOT / "runs" / "queue" / "jobs" / "job_bdea80829d" / "best.pt"
DEFAULT_VOLUME_ONNX = PROJECT_ROOT / "runs" / "queue" / "jobs" / "job_bdea80829d" / "volume_net.onnx"
DEFAULT_MANIFEST = PROJECT_ROOT / "runs" / "queue" / "jobs" / "job_bdea80829d" / "manifest_with_splits.csv"
DEFAULT_YOLO_DATA = PROJECT_ROOT / "cache" / "yolo_seg_v1_640" / "data.yaml"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline_volume_v1.yaml"
TEHRAN_OFFSET_HOURS = 3.5

VOLUME_KIND = "vol1_visual_ml"
VOLUME_NOTE = (
    "Volume is visual volume (vol1_visual_ml). Real volume (vol3) is not computed: "
    "the repository does not implement the class-dependent vol3/vol1 conversion."
)

# Columns that may appear in the training manifest and are safe to keep in memory.
MANIFEST_ALLOWLIST = (
    "image_id", "dish_id", "batch_group", "image_path", "dish_mask_path", "food_mask_path",
    "food_class", "plate_type", "volume_ml", "split", "has_food_mask", "has_container_mask",
    "volume_target", "food_idx", "plate_idx",
)
PRIVATE_COLUMNS = frozenset({
    "source", "note", "home", "cafeteria", "myself", "provider", "provider_name",
    "cooked_by", "excel_source", "raw_source",
})

PER_IMAGE_ORACLE_COLS = (
    "image_id", "dish_id", "food_class", "plate_type", "n_images", "true_vol1_ml",
    "pred_single_ml", "err_single_ml", "abs_err_single_ml", "pct_err_single_ml",
    "volume_kind", "split",
)
PER_DISH_ORACLE_COLS = (
    "dish_id", "food_class", "plate_type", "n_images", "true_vol1_ml",
    "pred_single_mean_ml", "pred_single_mae_ml", "pred_mv_ml", "err_mv_ml",
    "abs_err_mv_ml", "pct_err_mv_ml", "view_mode", "k_views", "image_ids",
    "volume_kind",
)
E2E_PER_IMAGE_COLS = (
    "image_id", "dish_id", "food_class", "plate_type", "n_images", "true_vol1_ml",
    "pred_food_class", "pred_plate_type", "food_correct", "plate_correct",
    "failed", "failure_reason", "pred_single_ml", "err_single_ml", "abs_err_single_ml",
    "pct_err_single_ml", "volume_kind", "split",
)
E2E_PER_DISH_COLS = (
    "dish_id", "food_class", "plate_type", "n_images", "true_vol1_ml",
    "pred_food_class", "pred_plate_type", "food_correct", "plate_correct",
    "n_failed_views", "failed", "failure_reason",
    "pred_single_mean_ml", "pred_single_mae_ml", "pred_mv_ml", "err_mv_ml",
    "abs_err_mv_ml", "pct_err_mv_ml", "view_mode", "k_views", "image_ids",
    "volume_kind",
)

FOOD_COLORS = {
    "polo": "#1f77b4",
    "ghormeh": "#2ca02c",
    "gheymeh": "#ff7f0e",
    "estamboli": "#d62728",
}
SERIES_COLORS = {
    "oracle_single": "#1f77b4",
    "oracle_multi": "#2ca02c",
    "e2e_single": "#ff7f0e",
    "e2e_multi": "#d62728",
    "pytorch": "#1f77b4",
    "onnx": "#ff7f0e",
}


# --------------------------------------------------------------------------- metrics
def mae(y_true, y_pred) -> float:
    t, p = _as_float_arrays(y_true, y_pred)
    return float(np.mean(np.abs(p - t))) if t.size else float("nan")


def rmse(y_true, y_pred) -> float:
    t, p = _as_float_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((p - t) ** 2))) if t.size else float("nan")


def mape(y_true, y_pred) -> float:
    """Mean absolute percentage error, percent. Skips non-positive targets."""
    t, p = _as_float_arrays(y_true, y_pred)
    ok = t > 0
    if not np.any(ok):
        return float("nan")
    return float(100.0 * np.mean(np.abs(p[ok] - t[ok]) / t[ok]))


def pct_mae(y_true, y_pred) -> float:
    """Nutrition5k-style %MAE = 100 * MAE / mean(ground truth)."""
    t, p = _as_float_arrays(y_true, y_pred)
    if t.size == 0 or float(np.mean(t)) == 0.0:
        return float("nan")
    return float(100.0 * mae(t, p) / float(np.mean(t)))


def bias(y_true, y_pred) -> float:
    """Signed mean error: mean(pred - true). Positive = overestimate."""
    t, p = _as_float_arrays(y_true, y_pred)
    return float(np.mean(p - t)) if t.size else float("nan")


def median_ae(y_true, y_pred) -> float:
    t, p = _as_float_arrays(y_true, y_pred)
    return float(np.median(np.abs(p - t))) if t.size else float("nan")


def max_ae(y_true, y_pred) -> float:
    t, p = _as_float_arrays(y_true, y_pred)
    return float(np.max(np.abs(p - t))) if t.size else float("nan")


def r2_score(y_true, y_pred) -> float:
    t, p = _as_float_arrays(y_true, y_pred)
    if t.size < 2:
        return float("nan")
    ss_tot = float(np.sum((t - np.mean(t)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    ss_res = float(np.sum((t - p) ** 2))
    return float(1.0 - ss_res / ss_tot)


def bootstrap_ci_dishes(
    dish_ids: Iterable[str],
    y_true,
    y_pred,
    *,
    seed: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    metric: Callable = mae,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of `metric`, resampling dishes with replacement."""
    ids = np.asarray(list(dish_ids))
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if ids.size == 0:
        return float("nan"), float("nan")
    uniq = np.unique(ids)
    groups = {d: np.where(ids == d)[0] for d in uniq}
    rng = np.random.default_rng(int(seed))
    stats = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        draw = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([groups[d] for d in draw])
        stats[i] = metric(t[idx], p[idx])
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def regression_summary(y_true, y_pred, dish_ids=None, *, seed: int = 42, n_boot: int = 1000) -> dict:
    t, p = _as_float_arrays(y_true, y_pred)
    out = {
        "n": int(t.size),
        "mae_ml": mae(t, p),
        "rmse_ml": rmse(t, p),
        "mape_pct": mape(t, p),
        "pct_mae": pct_mae(t, p),
        "bias_ml": bias(t, p),
        "median_ae_ml": median_ae(t, p),
        "max_ae_ml": max_ae(t, p),
        "r2": r2_score(t, p),
        "volume_kind": VOLUME_KIND,
    }
    if dish_ids is not None and t.size:
        lo, hi = bootstrap_ci_dishes(dish_ids, t, p, seed=seed, n_boot=n_boot, metric=mae)
        out["mae_ml_ci95_lo"] = lo
        out["mae_ml_ci95_hi"] = hi
        out["bootstrap_n"] = int(n_boot)
        out["bootstrap_unit"] = "dish"
        out["bootstrap_seed"] = int(seed)
    return out


def _as_float_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if t.shape != p.shape:
        raise ValueError(f"shape mismatch: {t.shape} vs {p.shape}")
    mask = np.isfinite(t) & np.isfinite(p)
    return t[mask], p[mask]


# --------------------------------------------------------------------------- privacy / io
def public_frame(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Keep only allowlisted columns. Drop private names even if they were requested."""
    keep = [c for c in columns if c in df.columns and c not in PRIVATE_COLUMNS]
    leaked = [c for c in df.columns if c in PRIVATE_COLUMNS]
    if leaked:
        df = df.drop(columns=leaked, errors="ignore")
    return df.loc[:, keep].copy()


def assert_no_private_columns(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if str(c).strip().lower() in PRIVATE_COLUMNS]
    if bad:
        raise AssertionError(f"private columns leaked into a public table: {bad}")


def write_public_csv(path: Path, df: pd.DataFrame, columns: Iterable[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = public_frame(df, columns if columns is not None else list(df.columns))
    assert_no_private_columns(out)
    out.to_csv(path, index=False)
    return path


def load_eval_manifest(path: str | Path, classes: ClassSpace, split: str = "test") -> pd.DataFrame:
    """Load the Stage 2 training manifest and keep the requested split. Paths stay in memory only."""
    raw = pd.read_csv(path)
    present_private = [c for c in raw.columns if str(c).strip().lower() in PRIVATE_COLUMNS]
    if present_private:
        raw = raw.drop(columns=present_private)
    missing = [c for c in ("dish_id", "image_path", "dish_mask_path", "food_mask_path",
                           "food_class", "plate_type", "volume_ml") if c not in raw.columns]
    if missing:
        raise ValueError(f"manifest is missing columns: {missing}")
    df = raw.copy()
    if "image_id" not in df.columns:
        df["image_id"] = df["image_path"].map(lambda p: Path(str(p)).stem)
    df["dish_id"] = df["dish_id"].astype(str)
    df["image_id"] = df["image_id"].astype(str)
    df["food_class"] = df["food_class"].map(classes.normalize_food)
    df["plate_type"] = df["plate_type"].astype(str).str.strip()
    df["volume_ml"] = pd.to_numeric(df["volume_ml"], errors="coerce")
    if "split" in df.columns:
        df["split"] = df["split"].astype(str).str.strip().str.lower()
        df = df[df["split"] == str(split).strip().lower()].copy()
    df = df[df["volume_ml"] > 0].copy()
    df["food_idx"] = df["food_class"].map(classes.food_to_idx).astype(np.int64)
    df["plate_idx"] = df["plate_type"].map(classes.plate_to_idx).astype(np.int64)
    keep = [c for c in MANIFEST_ALLOWLIST if c in df.columns]
    return df.loc[:, keep].reset_index(drop=True)


def dish_id_from_image_id(image_id: str) -> str:
    """v1 image ids are `{dish_id}__{stem}` (see build_v1.image_id_for)."""
    text = str(image_id)
    return text.split("__", 1)[0] if "__" in text else text


# --------------------------------------------------------------------------- view selection
def evenly_spaced_indices(n: int, k: int) -> list[int]:
    """K indices in 0..n-1, evenly spaced, unique, sorted. Deterministic."""
    n, k = int(n), int(k)
    if n <= 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    raw = np.linspace(0, n - 1, k)
    idx = []
    for v in raw:
        i = int(round(float(v)))
        if i not in idx:
            idx.append(i)
    # Fill any collision gaps with the nearest unused index.
    unused = [i for i in range(n) if i not in idx]
    while len(idx) < k and unused:
        target = len(idx) * (n - 1) / max(k - 1, 1)
        unused.sort(key=lambda i: (abs(i - target), i))
        idx.append(unused.pop(0))
    return sorted(idx[:k])


def _sorted_image_ids(ids: Iterable[str]) -> list[str]:
    return sorted(str(x) for x in ids)


def dish_view_plans(
    df: pd.DataFrame,
    *,
    max_views: int = 4,
    seed: int = 42,
    n_random_subsets: int = 5,
) -> list[dict]:
    """Deterministic multi-view plans, one row per (dish, view_mode, subset)."""
    plans: list[dict] = []
    max_views = int(max_views)
    for dish_id, part in df.groupby("dish_id", sort=True):
        ids = _sorted_image_ids(part["image_id"].tolist())
        n = len(ids)
        k = min(max_views, n)
        primary_idx = evenly_spaced_indices(n, k)
        plans.append({
            "dish_id": str(dish_id),
            "view_mode": "primary_evenly_spaced",
            "subset_index": 0,
            "k_views": k,
            "image_ids": [ids[i] for i in primary_idx],
        })
        if n > max_views:
            for c, start in enumerate(range(0, n, max_views)):
                chunk = ids[start:start + max_views]
                if len(chunk) < 2:
                    continue
                plans.append({
                    "dish_id": str(dish_id),
                    "view_mode": "chunked_k4",
                    "subset_index": c,
                    "k_views": len(chunk),
                    "image_ids": chunk,
                })
            rng = np.random.default_rng(_dish_seed(seed, str(dish_id)))
            seen = {tuple(ids[i] for i in primary_idx)}
            made = 0
            attempts = 0
            while made < int(n_random_subsets) and attempts < 200:
                attempts += 1
                pick = tuple(sorted(rng.choice(ids, size=max_views, replace=False).tolist()))
                if pick in seen:
                    continue
                seen.add(pick)
                plans.append({
                    "dish_id": str(dish_id),
                    "view_mode": "seeded_random_k4",
                    "subset_index": made,
                    "k_views": max_views,
                    "image_ids": list(pick),
                })
                made += 1
    return plans


def _dish_seed(seed: int, dish_id: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{dish_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


# --------------------------------------------------------------------------- packing / inference
def load_oracle_view(row: pd.Series) -> dict:
    rgb = read_rgb(row["image_path"])
    dish = cv2.imread(str(row["dish_mask_path"]), cv2.IMREAD_GRAYSCALE)
    food = cv2.imread(str(row["food_mask_path"]), cv2.IMREAD_GRAYSCALE)
    if dish is None or food is None:
        raise FileNotFoundError(f"mask missing for {row['image_id']}")
    if dish.shape != rgb.shape[:2]:
        dish = cv2.resize(dish, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    if food.shape != rgb.shape[:2]:
        food = cv2.resize(food, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return {
        "rgb": rgb,
        "dish_mask": dish,
        "food_mask": food,
        "food_idx": int(row["food_idx"]),
        "plate_idx": int(row["plate_idx"]),
        "food_class": row["food_class"],
        "plate_type": row["plate_type"],
        "dish_id": row["dish_id"],
    }


def detection_failure_reason(det: dict) -> str | None:
    food_mask = det.get("food_mask")
    dish_mask = det.get("dish_mask")
    if det.get("food_class") is None or food_mask is None or int(cv2.countNonZero(food_mask)) < 16:
        if det.get("plate_type") is None or dish_mask is None or int(cv2.countNonZero(dish_mask)) < 16:
            return "missed_food_and_plate"
        return "missed_food"
    if det.get("plate_type") is None or dish_mask is None or int(cv2.countNonZero(dish_mask)) < 16:
        return "missed_plate"
    return None


def try_pack_views(views: list[dict], img_size: int, crop_pad: float, mask_threshold: int,
                   max_views: int, *, use_plate_ruler: bool = False) -> tuple[dict | None, str | None]:
    try:
        batch = pack_stage2_batch(
            views, img_size, crop_pad, mask_threshold, max_views, use_plate_ruler=use_plate_ruler,
        )
        return batch, None
    except PilotError as exc:
        return None, str(exc.message)
    except Exception as exc:  # geometry / IO problems must not abort the whole eval
        return None, f"pack_failed:{type(exc).__name__}:{exc}"


def _batch_to_device(batch: dict, device: torch.device) -> tuple:
    return (
        batch["images"].to(device),
        batch["geo"].to(device),
        batch["food_idx"].to(device),
        batch["plate_idx"].to(device),
        batch["view_mask"].to(device),
    )


@torch.no_grad()
def predict_volume_torch(model, batch: dict, device: torch.device) -> float:
    model.eval()
    volume, *_ = model(*_batch_to_device(batch, device))
    return float(volume.reshape(-1)[0].detach().cpu())


def predict_volume_onnx(session, batch: dict) -> float:
    feeds = {
        "images": batch["images"].numpy().astype(np.float32),
        "geo": batch["geo"].numpy().astype(np.float32),
        "food_idx": batch["food_idx"].numpy().astype(np.int64),
        "plate_idx": batch["plate_idx"].numpy().astype(np.int64),
        "view_mask": batch["view_mask"].numpy().astype(np.float32),
    }
    out = session.run(list(OUTPUT_NAMES), feeds)
    return float(np.asarray(out[0]).reshape(-1)[0])


def _onnx_shape_dim(value) -> int | None:
    """Parse one ONNX Runtime shape entry. Dynamic axes are strings such as 'batch'."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def onnx_geo_input_dim(session) -> int | None:
    """Return the last axis of the ONNX `geo` input, or None if it is missing/dynamic.

    Stage 2 ONNX inputs are named `images`, `geo`, `food_idx`, `plate_idx`, `view_mask`.
    `geo` is `[batch, views, n_geo]`. v1 graphs use `n_geo=14`; plate-ruler graphs use 35.
    """
    getter = getattr(session, "get_inputs", None)
    if getter is None:
        return None
    for inp in getter():
        if getattr(inp, "name", None) != "geo":
            continue
        shape = list(getattr(inp, "shape", None) or [])
        if not shape:
            return None
        return _onnx_shape_dim(shape[-1])
    return None


def onnx_implies_plate_ruler(n_geo: int | None) -> bool | None:
    """v1 Stage 2 uses n_geo=14. Any other known geo width is treated as plate-ruler."""
    if n_geo is None:
        return None
    return int(n_geo) != int(N_GEO)


def stage2_onnx_parity_skip_reason(session, *, n_geo: int, use_plate_ruler: bool) -> str | None:
    """Skip ONNX parity when the graph geo width disagrees with the PyTorch checkpoint.

    Feeding a 35-feature plate-ruler batch into a v1 ONNX graph (geo dim 14) raises
    ONNXRuntimeError. Inspect the graph first and skip with a warning instead.
    """
    onnx_n_geo = onnx_geo_input_dim(session)
    reasons: list[str] = []
    if onnx_n_geo is None:
        reasons.append("ONNX geo input dimension is missing or dynamic")
    elif int(onnx_n_geo) != int(n_geo):
        reasons.append(
            f"ONNX geo dim {int(onnx_n_geo)} does not match checkpoint n_geo {int(n_geo)}"
        )
    onnx_ruler = onnx_implies_plate_ruler(onnx_n_geo)
    if onnx_ruler is not None and bool(onnx_ruler) != bool(use_plate_ruler):
        reasons.append(
            f"ONNX use_plate_ruler inferred as {bool(onnx_ruler)} "
            f"but checkpoint use_plate_ruler is {bool(use_plate_ruler)}"
        )
    if not reasons:
        return None
    return (
        "Skipping Stage 2 ONNX parity: "
        + "; ".join(reasons)
        + ". Export ONNX from the same checkpoint before comparing PyTorch and ONNX Runtime."
    )


def resolve_device(name: str) -> torch.device:
    name = str(name or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available; use --device cpu")
        return torch.device("cuda")
    if name != "cpu":
        raise ValueError(f"device must be cpu, cuda or auto, got {name!r}")
    return torch.device("cpu")


def load_volume_model(weights: str | Path, device: torch.device):
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(ckpt)
    model.to(device)
    model.eval()
    meta = {
        "img_size": int(ckpt.get("img_size", 224)),
        "crop_pad": float(ckpt.get("crop_pad", 0.08)),
        "mask_threshold": int(ckpt.get("mask_threshold", 127)),
        "max_views": int(ckpt.get("max_views", 4)),
        "epoch": ckpt.get("epoch"),
        "use_plate_ruler": bool(ckpt.get("use_plate_ruler", False)),
        "feature_names": list(ckpt.get("feature_names") or []),
        "n_geo": int(model.geo_mean.numel()),
    }
    return model, meta


# --------------------------------------------------------------------------- summaries
def _pct_err(pred: float, true: float) -> float:
    if not np.isfinite(pred) or not np.isfinite(true) or true == 0:
        return float("nan")
    return float(100.0 * (pred - true) / true)


def summarize_groups(per_item: pd.DataFrame, key: str, pred_col: str, true_col: str = "true_vol1_ml") -> pd.DataFrame:
    rows = []
    if per_item.empty or pred_col not in per_item.columns:
        return pd.DataFrame()
    work = per_item.dropna(subset=[pred_col, true_col])
    for name, part in work.groupby(key, sort=True):
        stats = regression_summary(part[true_col], part[pred_col])
        stats[key] = name
        stats["n_items"] = int(len(part))
        rows.append(stats)
    return pd.DataFrame(rows)


def overall_summary_rows(label: str, view_mode: str, y_true, y_pred, dish_ids, seed: int,
                        n_boot: int = 1000) -> dict:
    row = regression_summary(y_true, y_pred, dish_ids, seed=seed, n_boot=n_boot)
    row["eval"] = label
    row["view_mode"] = view_mode
    return row


# --------------------------------------------------------------------------- stage 1
def _metric_attr(obj, *names, default=None):
    for name in names:
        if obj is None:
            break
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _as_list(value) -> list:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value).reshape(-1)
    return [float(x) if np.issubdtype(arr.dtype, np.floating) else (int(x) if np.issubdtype(arr.dtype, np.integer) else x)
            for x in arr.tolist()]


def extract_stage1_tables(metrics, names: dict[int, str] | None = None) -> tuple[dict, list[dict]]:
    """Turn an Ultralytics val result into a summary dict and a per-class table."""
    results_dict = dict(getattr(metrics, "results_dict", {}) or {})
    names = names or dict(getattr(metrics, "names", {}) or {})
    box = getattr(metrics, "box", None)
    seg = getattr(metrics, "seg", None)
    summary = {
        "precision_box": _first_number(results_dict, "metrics/precision(B)", _metric_attr(box, "mp")),
        "recall_box": _first_number(results_dict, "metrics/recall(B)", _metric_attr(box, "mr")),
        "map50_box": _first_number(results_dict, "metrics/mAP50(B)", _metric_attr(box, "map50")),
        "map50_95_box": _first_number(results_dict, "metrics/mAP50-95(B)", _metric_attr(box, "map")),
        "precision_mask": _first_number(results_dict, "metrics/precision(M)", _metric_attr(seg, "mp")),
        "recall_mask": _first_number(results_dict, "metrics/recall(M)", _metric_attr(seg, "mr")),
        "map50_mask": _first_number(results_dict, "metrics/mAP50(M)", _metric_attr(seg, "map50")),
        "map50_95_mask": _first_number(results_dict, "metrics/mAP50-95(M)", _metric_attr(seg, "map")),
        "fitness": _first_number(results_dict, "fitness", getattr(metrics, "fitness", None)),
    }
    class_index = _as_list(_metric_attr(metrics, "ap_class_index", default=_metric_attr(box, "ap_class_index")))
    if not class_index:
        class_index = list(range(len(names)))
    box_p = _as_list(_metric_attr(box, "p"))
    box_r = _as_list(_metric_attr(box, "r"))
    box_ap50 = _as_list(_metric_attr(box, "ap50"))
    box_ap = _as_list(_metric_attr(box, "ap"))
    mask_p = _as_list(_metric_attr(seg, "p"))
    mask_r = _as_list(_metric_attr(seg, "r"))
    mask_ap50 = _as_list(_metric_attr(seg, "ap50"))
    mask_ap = _as_list(_metric_attr(seg, "ap"))
    nt = _as_list(_metric_attr(metrics, "nt_per_class", default=_metric_attr(box, "nt_per_class")))
    per_class = []
    for i, cls_id in enumerate(class_index):
        cid = int(cls_id)
        per_class.append({
            "class_id": cid,
            "class_name": names.get(cid, names.get(str(cid), str(cid))),
            "precision_box": _nth(box_p, i),
            "recall_box": _nth(box_r, i),
            "map50_box": _nth(box_ap50, i),
            "map50_95_box": _nth(box_ap, i),
            "precision_mask": _nth(mask_p, i),
            "recall_mask": _nth(mask_r, i),
            "map50_mask": _nth(mask_ap50, i),
            "map50_95_mask": _nth(mask_ap, i),
            "instances": _nth(nt, cid) if nt else None,
        })
    return summary, per_class


def _first_number(results_dict: dict, key: str, fallback) -> float | None:
    if key in results_dict and results_dict[key] is not None:
        try:
            return float(results_dict[key])
        except (TypeError, ValueError):
            pass
    if fallback is None:
        return None
    try:
        return float(fallback)
    except (TypeError, ValueError):
        return None


def _nth(values: list, i: int):
    if i < 0 or i >= len(values):
        return None
    return values[i]


def run_stage1_val(weights: Path, data_yaml: Path, *, split: str, imgsz: int, device: str,
                   out_dir: Path, tag: str):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    project = out_dir / "logs" / "ultralytics"
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=int(imgsz),
        device=device,
        plots=False,
        save_json=False,
        project=str(project),
        name=tag,
        exist_ok=True,
        verbose=False,
    )
    names = {}
    raw_names = getattr(model, "names", None) or getattr(metrics, "names", None) or {}
    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    summary, per_class = extract_stage1_tables(metrics, names)
    payload = {
        "weights": str(weights),
        "data": str(data_yaml),
        "split": split,
        "imgsz": int(imgsz),
        "device": device,
        "summary": summary,
        "per_class": per_class,
        "results_dict": {str(k): _jsonable(v) for k, v in dict(getattr(metrics, "results_dict", {}) or {}).items()},
    }
    return payload


def eval_stage1(args, cfg, out_dir: Path, device: torch.device) -> dict:
    data_yaml = Path(args.yolo_data)
    weights = Path(args.seg_weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Stage 1 weights missing: {weights}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"YOLO data yaml missing: {data_yaml}")
    imgsz = int(cfg.seg.imgsz)
    yolo_device = "cpu" if device.type == "cpu" else "0"
    pt = run_stage1_val(weights, data_yaml, split=args.split, imgsz=imgsz, device=yolo_device,
                        out_dir=out_dir, tag="stage1_pt")
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "logs" / "stage1_eval.json", pt)
    summary_row = {"weights": str(weights), "runtime": "pytorch", "device": str(device), "split": args.split, **pt["summary"]}
    write_public_csv(out_dir / "data" / "stage1_test_summary.csv", pd.DataFrame([summary_row]))
    write_public_csv(out_dir / "data" / "stage1_test_per_class.csv", pd.DataFrame(pt["per_class"]))

    onnx_payload = None
    onnx_path = Path(args.seg_onnx) if args.seg_onnx else None
    if onnx_path and onnx_path.is_file():
        try:
            onnx_payload = run_stage1_val(
                onnx_path, data_yaml, split=args.split, imgsz=imgsz, device="cpu",
                out_dir=out_dir, tag="stage1_onnx",
            )
            _write_json(out_dir / "logs" / "stage1_eval_onnx.json", onnx_payload)
            onnx_row = {"weights": str(onnx_path), "runtime": "onnx", "device": "cpu",
                        "split": args.split, **onnx_payload["summary"]}
            write_public_csv(
                out_dir / "data" / "stage1_test_summary.csv",
                pd.DataFrame([summary_row, onnx_row]),
            )
        except Exception as exc:
            _write_json(out_dir / "logs" / "stage1_eval_onnx.json", {"error": str(exc), "weights": str(onnx_path)})
    return {"pytorch": pt, "onnx": onnx_payload}


def list_yolo_split_images(data_yaml: Path, split: str) -> list[Path]:
    """List images for a YOLO split. Includes symlinks (v1 exporter writes them)."""
    spec = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8")) or {}
    root = Path(spec.get("path") or Path(data_yaml).parent)
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    rel = spec.get(split) or spec.get("val")
    folder = Path(rel)
    if not folder.is_absolute():
        folder = root / folder
    if not folder.is_dir():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    out = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in exts and (p.is_file() or p.is_symlink()):
            out.append(p)
    return out


def eval_stage1_extra_dishes(
    segmenter,
    classes: ClassSpace,
    volume_df: pd.DataFrame,
    yolo_data: Path,
    split: str,
    out_dir: Path,
) -> pd.DataFrame:
    """Stage 1 food/plate accuracy on YOLO test dishes that have no vol1 label."""
    images = list_yolo_split_images(yolo_data, split)
    volume_dishes = set(volume_df["dish_id"].astype(str))
    dishes_csv = PROJECT_ROOT / "data_manifest" / "dishes.csv"
    gt = {}
    if dishes_csv.is_file():
        table = pd.read_csv(dishes_csv)
        for rec in table.to_dict("records"):
            food = classes.normalize_food(rec.get("food_id") or rec.get("food_class"))
            gt[str(rec["dish_id"])] = {"food_class": food, "plate_type": str(rec.get("container", ""))}
    rows = []
    extra_ids = set()
    for path in images:
        dish_id = dish_id_from_image_id(path.stem)
        if dish_id in volume_dishes:
            continue
        extra_ids.add(dish_id)
        try:
            rgb = read_rgb(path)
            det = segmenter.segment(rgb)
            reason = detection_failure_reason(det)
        except Exception as exc:
            det = {}
            reason = f"read_or_segment_failed:{type(exc).__name__}"
        truth = gt.get(dish_id, {})
        pred_food = det.get("food_class")
        pred_plate = det.get("plate_type")
        rows.append({
            "image_id": path.stem,
            "dish_id": dish_id,
            "true_food_class": truth.get("food_class"),
            "true_plate_type": truth.get("plate_type"),
            "pred_food_class": pred_food,
            "pred_plate_type": pred_plate,
            "food_correct": int(pred_food == truth.get("food_class")) if truth.get("food_class") else None,
            "plate_correct": int(pred_plate == truth.get("plate_type")) if truth.get("plate_type") else None,
            "failed": int(reason is not None),
            "failure_reason": reason or "",
            "has_vol1_label": 0,
        })
    df = pd.DataFrame(rows)
    write_public_csv(out_dir / "data" / "stage1_extra_test_dishes_no_vol1.csv", df)
    note = {
        "yolo_test_images": len(images),
        "volume_test_dishes": sorted(volume_dishes),
        "extra_test_dishes_without_vol1": sorted(extra_ids),
        "note": (
            "YOLO test split has 13 dishes. Volume evaluation uses the 11 dishes with a vol1 label. "
            "GHORMEH-9 and GHORMEH-10 are in the segmentation test split and have empty vol1 "
            "(use_for_volume_visual=0), so they are scored for Stage 1 class accuracy only."
        ),
    }
    _write_json(out_dir / "logs" / "stage1_extra_dishes.json", note)
    return df


# --------------------------------------------------------------------------- stage 2 oracle
def eval_stage2_oracle(
    model,
    df: pd.DataFrame,
    *,
    device: torch.device,
    img_size: int,
    crop_pad: float,
    mask_threshold: int,
    max_views: int,
    seed: int,
    n_random_subsets: int,
    onnx_session=None,
    n_boot: int = 1000,
    use_plate_ruler: bool = False,
) -> dict[str, pd.DataFrame]:
    views_by_id = {}
    per_image_rows = []
    onnx_rows = []
    for rec in df.to_dict("records"):
        row = pd.Series(rec)
        try:
            view = load_oracle_view(row)
            views_by_id[str(row["image_id"])] = view
            batch, err = try_pack_views(
                [view], img_size, crop_pad, mask_threshold, max_views, use_plate_ruler=use_plate_ruler,
            )
            if batch is None:
                pred = float("nan")
                fail = err
            else:
                pred = predict_volume_torch(model, batch, device)
                fail = ""
                if onnx_session is not None:
                    onnx_pred = predict_volume_onnx(onnx_session, batch)
                    onnx_rows.append({
                        "image_id": row["image_id"], "dish_id": row["dish_id"],
                        "view_mode": "k1", "k_views": 1,
                        "pred_pytorch_ml": pred, "pred_onnx_ml": onnx_pred,
                        "abs_diff_ml": abs(pred - onnx_pred),
                    })
        except Exception as exc:
            pred = float("nan")
            fail = f"load_failed:{type(exc).__name__}:{exc}"
        true = float(row["volume_ml"])
        per_image_rows.append({
            "image_id": row["image_id"],
            "dish_id": row["dish_id"],
            "food_class": row["food_class"],
            "plate_type": row["plate_type"],
            "n_images": int((df["dish_id"] == row["dish_id"]).sum()),
            "true_vol1_ml": true,
            "pred_single_ml": pred,
            "err_single_ml": pred - true if np.isfinite(pred) else float("nan"),
            "abs_err_single_ml": abs(pred - true) if np.isfinite(pred) else float("nan"),
            "pct_err_single_ml": _pct_err(pred, true),
            "volume_kind": VOLUME_KIND,
            "split": row.get("split", "test"),
            "failure_reason": fail,
        })
    per_image = pd.DataFrame(per_image_rows)
    plans = dish_view_plans(df, max_views=max_views, seed=seed, n_random_subsets=n_random_subsets)
    per_dish_rows = []
    dish_meta = df.groupby("dish_id", sort=True).first()
    single_by_dish = {
        d: part for d, part in per_image.groupby("dish_id", sort=True)
    }
    for plan in plans:
        dish_id = plan["dish_id"]
        meta = dish_meta.loc[dish_id]
        views = []
        fail = ""
        for image_id in plan["image_ids"]:
            view = views_by_id.get(image_id)
            if view is None:
                fail = f"missing_view:{image_id}"
                break
            views.append(view)
        pred_mv = float("nan")
        if not fail:
            batch, err = try_pack_views(
                views, img_size, crop_pad, mask_threshold, max_views, use_plate_ruler=use_plate_ruler,
            )
            if batch is None:
                fail = err or "pack_failed"
            else:
                pred_mv = predict_volume_torch(model, batch, device)
                if onnx_session is not None:
                    onnx_pred = predict_volume_onnx(onnx_session, batch)
                    onnx_rows.append({
                        "image_id": "",
                        "dish_id": dish_id,
                        "view_mode": plan["view_mode"],
                        "k_views": plan["k_views"],
                        "pred_pytorch_ml": pred_mv,
                        "pred_onnx_ml": onnx_pred,
                        "abs_diff_ml": abs(pred_mv - onnx_pred),
                    })
        singles = single_by_dish[dish_id]
        true = float(meta["volume_ml"])
        per_dish_rows.append({
            "dish_id": dish_id,
            "food_class": meta["food_class"],
            "plate_type": meta["plate_type"],
            "n_images": int(len(singles)),
            "true_vol1_ml": true,
            "pred_single_mean_ml": float(singles["pred_single_ml"].mean()),
            "pred_single_mae_ml": mae(singles["true_vol1_ml"], singles["pred_single_ml"]),
            "pred_mv_ml": pred_mv,
            "err_mv_ml": pred_mv - true if np.isfinite(pred_mv) else float("nan"),
            "abs_err_mv_ml": abs(pred_mv - true) if np.isfinite(pred_mv) else float("nan"),
            "pct_err_mv_ml": _pct_err(pred_mv, true),
            "view_mode": plan["view_mode"],
            "k_views": plan["k_views"],
            "image_ids": " ".join(plan["image_ids"]),
            "volume_kind": VOLUME_KIND,
            "failure_reason": fail,
        })
    per_dish = pd.DataFrame(per_dish_rows)
    primary = per_dish[per_dish["view_mode"] == "primary_evenly_spaced"] if not per_dish.empty else per_dish
    per_food = summarize_groups(primary, "food_class", "pred_mv_ml")
    if not per_food.empty:
        single_food = summarize_groups(per_image, "food_class", "pred_single_ml")
        per_food = per_food.merge(
            single_food[["food_class", "mae_ml"]].rename(columns={"mae_ml": "mae_single_ml"}),
            on="food_class", how="left",
        )
        per_food = per_food.rename(columns={"mae_ml": "mae_mv_ml"})
    per_plate = summarize_groups(primary, "plate_type", "pred_mv_ml")
    if not per_plate.empty:
        single_plate = summarize_groups(per_image, "plate_type", "pred_single_ml")
        per_plate = per_plate.merge(
            single_plate[["plate_type", "mae_ml"]].rename(columns={"mae_ml": "mae_single_ml"}),
            on="plate_type", how="left",
        )
        per_plate = per_plate.rename(columns={"mae_ml": "mae_mv_ml"})

    summary_rows = [
        overall_summary_rows("stage2_oracle", "k1", per_image["true_vol1_ml"], per_image["pred_single_ml"],
                             per_image["dish_id"], seed, n_boot=n_boot),
    ]
    for mode, part in per_dish.groupby("view_mode", sort=True):
        summary_rows.append(
            overall_summary_rows("stage2_oracle", str(mode), part["true_vol1_ml"], part["pred_mv_ml"],
                                 part["dish_id"], seed, n_boot=n_boot)
        )
    summary = pd.DataFrame(summary_rows)
    onnx_df = pd.DataFrame(onnx_rows)
    if not onnx_df.empty:
        parity = pd.DataFrame([{
            "n": int(len(onnx_df)),
            "max_abs_diff_ml": float(onnx_df["abs_diff_ml"].max()),
            "mean_abs_diff_ml": float(onnx_df["abs_diff_ml"].mean()),
            "runtime_pytorch": "fp32",
            "runtime_onnx": "CPUExecutionProvider",
            "volume_kind": VOLUME_KIND,
        }])
    else:
        parity = pd.DataFrame()
    return {
        "per_image": per_image,
        "per_dish": per_dish,
        "per_food": per_food,
        "per_plate": per_plate,
        "summary": summary,
        "onnx_parity_rows": onnx_df,
        "onnx_parity": parity,
        "plans": pd.DataFrame(plans),
    }


# --------------------------------------------------------------------------- end to end
def _vote_name(pairs: list[tuple[str, float]]) -> str | None:
    scores: dict[str, float] = {}
    for name, conf in pairs:
        if not name:
            continue
        scores[name] = scores.get(name, 0.0) + float(conf or 0.0)
    if not scores:
        return None
    return max(scores, key=scores.get)


def eval_e2e(
    segmenter,
    model,
    df: pd.DataFrame,
    classes: ClassSpace,
    *,
    device: torch.device,
    img_size: int,
    crop_pad: float,
    mask_threshold: int,
    max_views: int,
    seed: int,
    n_random_subsets: int,
    plans: list[dict] | None = None,
    n_boot: int = 1000,
    use_plate_ruler: bool = False,
) -> dict[str, pd.DataFrame]:
    detections: dict[str, dict] = {}
    per_image_rows = []
    for rec in df.to_dict("records"):
        row = pd.Series(rec)
        image_id = str(row["image_id"])
        true = float(row["volume_ml"])
        pred = float("nan")
        reason = ""
        pred_food = None
        pred_plate = None
        try:
            rgb = read_rgb(row["image_path"])
            det = segmenter.segment(rgb)
            detections[image_id] = {"rgb": rgb, **det}
            reason = detection_failure_reason(det) or ""
            pred_food = det.get("food_class")
            pred_plate = det.get("plate_type")
            if not reason:
                view = {
                    "rgb": rgb,
                    "dish_mask": det["dish_mask"],
                    "food_mask": det["food_mask"],
                    "food_idx": classes.food_to_idx[pred_food],
                    "plate_idx": classes.plate_to_idx[pred_plate],
                    "plate_type": pred_plate,
                    "dish_id": row["dish_id"],
                }
                batch, err = try_pack_views(
                    [view], img_size, crop_pad, mask_threshold, max_views, use_plate_ruler=use_plate_ruler,
                )
                if batch is None:
                    reason = err or "pack_failed"
                else:
                    pred = predict_volume_torch(model, batch, device)
        except Exception as exc:
            reason = f"e2e_failed:{type(exc).__name__}:{exc}"
        failed = int(bool(reason) or not np.isfinite(pred))
        per_image_rows.append({
            "image_id": image_id,
            "dish_id": row["dish_id"],
            "food_class": row["food_class"],
            "plate_type": row["plate_type"],
            "n_images": int((df["dish_id"] == row["dish_id"]).sum()),
            "true_vol1_ml": true,
            "pred_food_class": pred_food,
            "pred_plate_type": pred_plate,
            "food_correct": int(pred_food == row["food_class"]) if pred_food is not None else 0,
            "plate_correct": int(pred_plate == row["plate_type"]) if pred_plate is not None else 0,
            "failed": failed,
            "failure_reason": reason,
            "pred_single_ml": pred,
            "err_single_ml": pred - true if np.isfinite(pred) else float("nan"),
            "abs_err_single_ml": abs(pred - true) if np.isfinite(pred) else float("nan"),
            "pct_err_single_ml": _pct_err(pred, true),
            "volume_kind": VOLUME_KIND,
            "split": row.get("split", "test"),
        })
    per_image = pd.DataFrame(per_image_rows)
    if plans is None:
        plans = dish_view_plans(df, max_views=max_views, seed=seed, n_random_subsets=n_random_subsets)
    dish_meta = df.groupby("dish_id", sort=True).first()
    per_dish_rows = []
    for plan in plans:
        dish_id = plan["dish_id"]
        meta = dish_meta.loc[dish_id]
        true = float(meta["volume_ml"])
        views = []
        food_votes = []
        plate_votes = []
        n_failed_views = 0
        reasons = []
        for image_id in plan["image_ids"]:
            det = detections.get(image_id)
            if det is None:
                n_failed_views += 1
                reasons.append(f"missing_detection:{image_id}")
                continue
            reason = detection_failure_reason(det)
            if reason:
                n_failed_views += 1
                reasons.append(f"{image_id}:{reason}")
                continue
            food_votes.append((det.get("food_class"), float(det.get("food_confidence") or 0.0)))
            plate_votes.append((det.get("plate_type"), float(det.get("plate_confidence") or 0.0)))
            views.append(det)
        pred_food = _vote_name(food_votes)
        pred_plate = _vote_name(plate_votes)
        pred_mv = float("nan")
        fail = ""
        if n_failed_views:
            fail = ";".join(reasons) if reasons else "view_failed"
        elif pred_food is None or pred_plate is None:
            fail = "vote_failed"
        else:
            packed = []
            food_i = classes.food_to_idx[pred_food]
            plate_i = classes.plate_to_idx[pred_plate]
            for det in views:
                packed.append({
                    "rgb": det["rgb"],
                    "dish_mask": det["dish_mask"],
                    "food_mask": det["food_mask"],
                    "food_idx": food_i,
                    "plate_idx": plate_i,
                    "plate_type": pred_plate,
                    "dish_id": dish_id,
                })
            batch, err = try_pack_views(
                packed, img_size, crop_pad, mask_threshold, max_views, use_plate_ruler=use_plate_ruler,
            )
            if batch is None:
                fail = err or "pack_failed"
            else:
                pred_mv = predict_volume_torch(model, batch, device)
        singles = per_image[per_image["dish_id"] == dish_id]
        ok_singles = singles[singles["failed"] == 0]
        per_dish_rows.append({
            "dish_id": dish_id,
            "food_class": meta["food_class"],
            "plate_type": meta["plate_type"],
            "n_images": int(len(singles)),
            "true_vol1_ml": true,
            "pred_food_class": pred_food,
            "pred_plate_type": pred_plate,
            "food_correct": int(pred_food == meta["food_class"]) if pred_food else 0,
            "plate_correct": int(pred_plate == meta["plate_type"]) if pred_plate else 0,
            "n_failed_views": int(n_failed_views),
            "failed": int(bool(fail) or not np.isfinite(pred_mv)),
            "failure_reason": fail,
            "pred_single_mean_ml": float(ok_singles["pred_single_ml"].mean()) if len(ok_singles) else float("nan"),
            "pred_single_mae_ml": mae(ok_singles["true_vol1_ml"], ok_singles["pred_single_ml"]) if len(ok_singles) else float("nan"),
            "pred_mv_ml": pred_mv,
            "err_mv_ml": pred_mv - true if np.isfinite(pred_mv) else float("nan"),
            "abs_err_mv_ml": abs(pred_mv - true) if np.isfinite(pred_mv) else float("nan"),
            "pct_err_mv_ml": _pct_err(pred_mv, true),
            "view_mode": plan["view_mode"],
            "k_views": plan["k_views"],
            "image_ids": " ".join(plan["image_ids"]),
            "volume_kind": VOLUME_KIND,
        })
    per_dish = pd.DataFrame(per_dish_rows)
    primary = per_dish[per_dish["view_mode"] == "primary_evenly_spaced"] if not per_dish.empty else per_dish
    ok_primary = primary[primary["failed"] == 0] if not primary.empty else primary
    per_food = summarize_groups(ok_primary, "food_class", "pred_mv_ml") if not ok_primary.empty else pd.DataFrame()
    per_plate = summarize_groups(ok_primary, "plate_type", "pred_mv_ml") if not ok_primary.empty else pd.DataFrame()
    ok_images = per_image[per_image["failed"] == 0]
    summary_rows = []
    if not ok_images.empty:
        summary_rows.append(overall_summary_rows(
            "e2e", "k1", ok_images["true_vol1_ml"], ok_images["pred_single_ml"], ok_images["dish_id"], seed,
            n_boot=n_boot,
        ))
    for mode, part in per_dish.groupby("view_mode", sort=True):
        ok = part[part["failed"] == 0]
        if ok.empty:
            continue
        summary_rows.append(overall_summary_rows(
            "e2e", str(mode), ok["true_vol1_ml"], ok["pred_mv_ml"], ok["dish_id"], seed,
            n_boot=n_boot,
        ))
    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary["n_failed_images"] = int(per_image["failed"].sum())
        summary["n_images"] = int(len(per_image))
        summary["failure_rate"] = float(per_image["failed"].mean()) if len(per_image) else float("nan")
        summary["food_acc"] = float(per_image["food_correct"].mean()) if len(per_image) else float("nan")
        summary["plate_acc"] = float(per_image["plate_correct"].mean()) if len(per_image) else float("nan")
    return {
        "per_image": per_image,
        "per_dish": per_dish,
        "per_food": per_food,
        "per_plate": per_plate,
        "summary": summary,
        "plans": pd.DataFrame(plans),
    }


def oracle_vs_e2e_summary(oracle: dict[str, pd.DataFrame], e2e: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare oracle (GT masks/classes) with end-to-end. Delta MAE is the Stage 1 contribution."""
    rows = []
    o_sum = oracle.get("summary", pd.DataFrame())
    e_sum = e2e.get("summary", pd.DataFrame())
    modes = ["k1", "primary_evenly_spaced", "chunked_k4", "seeded_random_k4"]
    for mode in modes:
        o = o_sum[o_sum["view_mode"] == mode] if not o_sum.empty else pd.DataFrame()
        e = e_sum[e_sum["view_mode"] == mode] if not e_sum.empty else pd.DataFrame()
        if o.empty and e.empty:
            continue
        o_mae = float(o["mae_ml"].iloc[0]) if not o.empty else float("nan")
        e_mae = float(e["mae_ml"].iloc[0]) if not e.empty else float("nan")
        rows.append({
            "view_mode": mode,
            "oracle_mae_ml": o_mae,
            "e2e_mae_ml": e_mae,
            "delta_mae_ml_e2e_minus_oracle": (e_mae - o_mae) if np.isfinite(o_mae) and np.isfinite(e_mae) else float("nan"),
            "oracle_pct_mae": float(o["pct_mae"].iloc[0]) if not o.empty else float("nan"),
            "e2e_pct_mae": float(e["pct_mae"].iloc[0]) if not e.empty else float("nan"),
            "e2e_failure_rate": float(e["failure_rate"].iloc[0]) if (not e.empty and "failure_rate" in e.columns) else float("nan"),
            "e2e_food_acc": float(e["food_acc"].iloc[0]) if (not e.empty and "food_acc" in e.columns) else float("nan"),
            "e2e_plate_acc": float(e["plate_acc"].iloc[0]) if (not e.empty and "plate_acc" in e.columns) else float("nan"),
            "stage2_error_source": "oracle uses ground-truth masks and classes",
            "stage1_error_source": "delta MAE is end-to-end minus oracle (Stage 1 masks and classes)",
            "volume_kind": VOLUME_KIND,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- benchmark
def file_size_mb(path: Path) -> float | None:
    if not path.is_file():
        return None
    return float(path.stat().st_size) / (1024.0 * 1024.0)


def latency_stats(samples_ms: list[float]) -> dict:
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        return {k: float("nan") for k in ("mean_ms", "std_ms", "median_ms", "p95_ms", "min_ms", "max_ms")}
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.quantile(arr, 0.95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def time_iters(fn, *, warmup: int, iters: int, cuda: bool) -> list[float]:
    for _ in range(int(warmup)):
        fn()
    samples = []
    for _ in range(int(iters)):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


def _bench_devices(requested: str) -> list[str]:
    devices = ["cpu"]
    if requested != "cpu" and torch.cuda.is_available():
        devices.append("cuda")
    return devices


def run_benchmarks(args, cfg, volume_model, volume_meta, device_name: str, out_dir: Path) -> dict:
    sizes = []
    for stage, kind, path in (
        ("stage1", "pt", Path(args.seg_weights)),
        ("stage1", "onnx", Path(args.seg_onnx) if args.seg_onnx else Path()),
        ("stage2", "pt", Path(args.volume_weights)),
        ("stage2", "onnx", Path(args.volume_onnx) if args.volume_onnx else Path()),
    ):
        sizes.append({
            "stage": stage,
            "format": kind,
            "path": str(path) if path else "",
            "present": int(bool(path) and path.is_file()),
            "size_mb": file_size_mb(path) if path else None,
        })
    write_public_csv(out_dir / "data" / "model_sizes.csv", pd.DataFrame(sizes))

    raw_rows = []
    summary_rows = []
    warmup, iters = int(args.bench_warmup), int(args.bench_iters)
    imgsz = int(cfg.seg.imgsz)
    dummy_bgr = np.zeros((imgsz, imgsz, 3), np.uint8)

    def record(stage, runtime, device, k_views, samples):
        stats = latency_stats(samples)
        summary_rows.append({
            "stage": stage, "runtime": runtime, "device": device, "k_views": k_views,
            "imgsz_px": imgsz if stage == "stage1" else int(volume_meta.get("img_size", 224)),
            "n_warmup": warmup, "n_iters": iters, **stats,
        })
        for i, ms in enumerate(samples):
            raw_rows.append({
                "stage": stage, "runtime": runtime, "device": device, "k_views": k_views,
                "iter": i, "latency_ms": ms,
            })

    # Stage 1 PyTorch / ONNX
    try:
        from ultralytics import YOLO
        if Path(args.seg_weights).is_file():
            yolo = YOLO(str(args.seg_weights))
            for dev in _bench_devices(device_name):
                ydev = "cpu" if dev == "cpu" else "0"
                def _pred(model=yolo, d=ydev):
                    model.predict(dummy_bgr, imgsz=imgsz, device=d, verbose=False)
                samples = time_iters(_pred, warmup=warmup, iters=iters, cuda=(dev == "cuda"))
                record("stage1", "pytorch", dev, 1, samples)
        if args.seg_onnx and Path(args.seg_onnx).is_file():
            yolo_onnx = YOLO(str(args.seg_onnx))
            def _pred_onnx():
                yolo_onnx.predict(dummy_bgr, imgsz=imgsz, device="cpu", verbose=False)
            samples = time_iters(_pred_onnx, warmup=warmup, iters=iters, cuda=False)
            record("stage1", "onnx", "cpu", 1, samples)
    except Exception as exc:
        _write_json(out_dir / "logs" / "bench_stage1_error.json", {"error": str(exc)})

    # Stage 2 PyTorch / ONNX
    img_size = int(volume_meta.get("img_size", cfg.preprocess.img_size))
    if volume_model is not None:
        for k in (1, 4):
            inputs_cpu = dummy_inputs(volume_model, 1, k, img_size, seed=int(args.seed) + k)
            for dev in _bench_devices(device_name):
                model = volume_model.to(dev)
                tensors = tuple(t.to(dev) for t in inputs_cpu)
                def _fwd(m=model, xs=tensors):
                    with torch.no_grad():
                        m(*xs)
                samples = time_iters(_fwd, warmup=warmup, iters=iters, cuda=(dev == "cuda"))
                record("stage2", "pytorch", dev, k, samples)
            volume_model.to("cpu")
    if args.volume_onnx and Path(args.volume_onnx).is_file() and volume_model is not None:
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(args.volume_onnx), providers=providers)
        skip_reason = stage2_onnx_parity_skip_reason(
            sess,
            n_geo=int(volume_meta.get("n_geo") or volume_model.geo_mean.numel()),
            use_plate_ruler=bool(volume_meta.get("use_plate_ruler", False)),
        )
        if skip_reason:
            print(f"warning: {skip_reason}")
            _write_json(out_dir / "logs" / "bench_stage2_onnx_skipped.json", {
                "skipped": True,
                "reason": skip_reason,
                "checkpoint_n_geo": int(volume_meta.get("n_geo") or volume_model.geo_mean.numel()),
                "checkpoint_use_plate_ruler": bool(volume_meta.get("use_plate_ruler", False)),
                "onnx_geo_dim": onnx_geo_input_dim(sess),
            })
        else:
            for k in (1, 4):
                inputs = dummy_inputs(volume_model.cpu(), 1, k, img_size, seed=int(args.seed) + 10 + k)
                feeds = {n: t.numpy() for n, t in zip(INPUT_NAMES, inputs)}
                def _ort(s=sess, f=feeds):
                    s.run(list(OUTPUT_NAMES), f)
                samples = time_iters(_ort, warmup=warmup, iters=iters, cuda=False)
                record("stage2", "onnx", "cpu", k, samples)
            available = set(ort.get_available_providers())
            if "CUDAExecutionProvider" in available and device_name != "cpu":
                try:
                    sess_cuda = ort.InferenceSession(
                        str(args.volume_onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                    for k in (1, 4):
                        inputs = dummy_inputs(volume_model.cpu(), 1, k, img_size, seed=int(args.seed) + 20 + k)
                        feeds = {n: t.numpy() for n, t in zip(INPUT_NAMES, inputs)}
                        def _ort_cuda(s=sess_cuda, f=feeds):
                            s.run(list(OUTPUT_NAMES), f)
                        samples = time_iters(_ort_cuda, warmup=warmup, iters=iters, cuda=True)
                        record("stage2", "onnx", "cuda", k, samples)
                except Exception as exc:
                    _write_json(out_dir / "logs" / "bench_stage2_onnx_cuda_error.json", {"error": str(exc)})

    write_public_csv(out_dir / "data" / "latency_summary.csv", pd.DataFrame(summary_rows))
    write_public_csv(out_dir / "data" / "latency_raw.csv", pd.DataFrame(raw_rows))
    return {"sizes": sizes, "summary": summary_rows}


# --------------------------------------------------------------------------- charts
def _csv_ready(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    return df


def generate_charts(out_dir: str | Path) -> list[Path]:
    """Read generated CSVs and write PNG 300 dpi + SVG. Skip a chart if its CSV is missing/empty."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    data, fig_dir = out_dir / "data", out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 9, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
    })
    written: list[Path] = []

    def save(fig, name: str) -> None:
        for ext in ("png", "svg"):
            p = fig_dir / f"{name}.{ext}"
            fig.savefig(p, dpi=300, bbox_inches="tight")
            written.append(p)
        plt.close(fig)

    stage1 = _csv_ready(data / "stage1_test_per_class.csv")
    if stage1 is not None and "map50_mask" in stage1.columns:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        labels = stage1["class_name"].astype(str).tolist()
        vals = pd.to_numeric(stage1["map50_mask"], errors="coerce").fillna(0.0)
        colors = []
        for name in labels:
            food = name.replace("food_", "")
            colors.append(FOOD_COLORS.get(food, "#7f7f7f"))
        ax.bar(range(len(labels)), vals, color=colors)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel("mask mAP50")
        ax.set_ylim(0, 1.05)
        ax.set_title("Stage 1 test mask mAP50 by class")
        save(fig, "stage1_mask_map_per_class")

    oracle_dish = _csv_ready(data / "stage2_oracle_per_dish.csv")
    e2e_dish = _csv_ready(data / "e2e_per_dish.csv")
    if oracle_dish is not None:
        o = oracle_dish[oracle_dish["view_mode"] == "primary_evenly_spaced"] if "view_mode" in oracle_dish.columns else oracle_dish
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        for food, part in o.groupby("food_class"):
            ax.scatter(part["true_vol1_ml"], part["pred_mv_ml"], c=FOOD_COLORS.get(str(food), "#7f7f7f"),
                       label=f"oracle {food}", s=36)
        if e2e_dish is not None:
            e = e2e_dish[e2e_dish["view_mode"] == "primary_evenly_spaced"] if "view_mode" in e2e_dish.columns else e2e_dish
            if "failed" in e.columns:
                e = e[e["failed"] == 0]
            for food, part in e.groupby("food_class"):
                ax.scatter(part["true_vol1_ml"], part["pred_mv_ml"], facecolors="none",
                           edgecolors=FOOD_COLORS.get(str(food), "#7f7f7f"),
                           label=f"e2e {food}", s=46, marker="s")
        lo = float(np.nanmin(o["true_vol1_ml"]))
        hi = float(np.nanmax(o["true_vol1_ml"]))
        ax.plot([lo, hi], [lo, hi], color="#444444", linewidth=1, linestyle="--", label="y = x")
        ax.set_xlabel("true visual volume vol1 (mL)")
        ax.set_ylabel("predicted visual volume vol1 (mL)")
        ax.set_title("Per-dish true vs predicted vol1 (primary multi-view)")
        ax.legend(fontsize=7, ncol=2)
        save(fig, "per_dish_true_vs_pred_vol1")

        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        mean = 0.5 * (o["true_vol1_ml"] + o["pred_mv_ml"])
        ax.scatter(o["true_vol1_ml"], o["pred_mv_ml"] - o["true_vol1_ml"], c="#1f77b4", label="oracle", s=36)
        if e2e_dish is not None:
            e = e2e_dish[e2e_dish["view_mode"] == "primary_evenly_spaced"] if "view_mode" in e2e_dish.columns else e2e_dish
            if "failed" in e.columns:
                e = e[e["failed"] == 0]
            ax.scatter(e["true_vol1_ml"], e["pred_mv_ml"] - e["true_vol1_ml"], c="#d62728",
                       marker="s", label="end-to-end", s=36)
        ax.axhline(0.0, color="#444444", linewidth=1)
        ax.set_xlabel("true visual volume vol1 (mL)")
        ax.set_ylabel("signed error pred - true (mL)")
        ax.set_title("Bland-Altman style error vs true vol1")
        ax.legend()
        save(fig, "bland_altman_vol1")
        del mean

    oracle_food = _csv_ready(data / "stage2_oracle_per_food.csv")
    e2e_food = _csv_ready(data / "e2e_per_food.csv")
    oracle_img = _csv_ready(data / "stage2_oracle_per_image.csv")
    e2e_img = _csv_ready(data / "e2e_per_image.csv")
    if oracle_food is not None or oracle_img is not None:
        foods = ["polo", "ghormeh", "gheymeh", "estamboli"]
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        x = np.arange(len(foods))
        width = 0.18
        series = []
        if oracle_img is not None:
            series.append(("oracle K=1", SERIES_COLORS["oracle_single"],
                           [mae(oracle_img.loc[oracle_img["food_class"] == f, "true_vol1_ml"],
                                oracle_img.loc[oracle_img["food_class"] == f, "pred_single_ml"])
                            if (oracle_img["food_class"] == f).any() else np.nan for f in foods]))
        if oracle_food is not None and "mae_mv_ml" in oracle_food.columns:
            m = oracle_food.set_index("food_class")["mae_mv_ml"]
            series.append(("oracle multi-view", SERIES_COLORS["oracle_multi"],
                           [float(m[f]) if f in m.index else np.nan for f in foods]))
        elif oracle_dish is not None:
            o = oracle_dish[oracle_dish["view_mode"] == "primary_evenly_spaced"]
            series.append(("oracle multi-view", SERIES_COLORS["oracle_multi"],
                           [mae(o.loc[o["food_class"] == f, "true_vol1_ml"],
                                o.loc[o["food_class"] == f, "pred_mv_ml"])
                            if (o["food_class"] == f).any() else np.nan for f in foods]))
        if e2e_img is not None:
            ok = e2e_img[e2e_img["failed"] == 0] if "failed" in e2e_img.columns else e2e_img
            series.append(("e2e K=1", SERIES_COLORS["e2e_single"],
                           [mae(ok.loc[ok["food_class"] == f, "true_vol1_ml"],
                                ok.loc[ok["food_class"] == f, "pred_single_ml"])
                            if (ok["food_class"] == f).any() else np.nan for f in foods]))
        if e2e_food is not None and "mae_ml" in e2e_food.columns:
            m = e2e_food.set_index("food_class")["mae_ml"]
            series.append(("e2e multi-view", SERIES_COLORS["e2e_multi"],
                           [float(m[f]) if f in m.index else np.nan for f in foods]))
        for i, (label, color, vals) in enumerate(series):
            ax.bar(x + (i - (len(series) - 1) / 2) * width, vals, width=width, color=color, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(foods)
        ax.set_ylabel("MAE (mL)")
        ax.set_title("Per-food visual-volume MAE")
        ax.legend()
        save(fig, "per_food_mae_comparison")

    latency = _csv_ready(data / "latency_summary.csv")
    if latency is not None and "median_ms" in latency.columns:
        fig, ax = plt.subplots(figsize=(8.0, 4.4))
        labels = [
            f"{r.stage} {r.runtime} {r.device} K={int(r.k_views)}"
            for r in latency.itertuples()
        ]
        x = np.arange(len(labels))
        colors = [SERIES_COLORS["onnx"] if r.runtime == "onnx" else SERIES_COLORS["pytorch"]
                  for r in latency.itertuples()]
        ax.bar(x, latency["median_ms"], color=colors)
        if "p95_ms" in latency.columns:
            ax.scatter(x, latency["p95_ms"], color="#444444", marker="_", s=80, label="p95")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel("latency (ms)")
        ax.set_title("Inference latency: median bars, p95 markers")
        ax.legend()
        save(fig, "latency_comparison")
    return written


# --------------------------------------------------------------------------- metadata / CLI
def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def collect_meta(args, cfg, t0: float, device: torch.device) -> dict:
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
        import onnxruntime as ort
        versions["onnxruntime"] = ort.__version__
    except Exception:
        versions["onnxruntime"] = "unavailable"
    gpu = None
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
        }
    paths = {
        "seg_weights": Path(args.seg_weights),
        "seg_onnx": Path(args.seg_onnx) if args.seg_onnx else None,
        "volume_weights": Path(args.volume_weights),
        "volume_onnx": Path(args.volume_onnx) if args.volume_onnx else None,
        "manifest": Path(args.manifest),
        "yolo_data": Path(args.yolo_data),
        "config": Path(args.config) if args.config else DEFAULT_CONFIG,
    }
    checksums = {k: sha256_file(v) if v is not None else None for k, v in paths.items()}
    governors = facts.get("cpu_governor")
    official = governors == "performance"
    return {
        "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "generated_at_asia_tehran": tehran_dt.strftime("%Y-%m-%d %H:%M:%S") + " (Asia/Tehran, UTC+3:30)",
        "git_commit": facts.get("git_commit"),
        "hostname": facts.get("hostname") or platform.node(),
        "cpu_governor": facts.get("cpu_governor"),
        "power_mode": facts.get("power_mode"),
        "loadavg": facts.get("loadavg"),
        "official_benchmark": official,
        "official_benchmark_note": (
            "Latency numbers are official only when every CPU governor is performance "
            "(AGENTS.md rule 10 / D-017). This run records the governor either way."
        ),
        "device": str(device),
        "gpu": gpu,
        "versions": versions,
        "paths": {k: str(v) if v is not None else None for k, v in paths.items()},
        "sha256": checksums,
        "seed": int(args.seed),
        "split": args.split,
        "volume_kind": VOLUME_KIND,
        "volume_note": VOLUME_NOTE,
        "config_snapshot": json.loads(json.dumps(cfg, default=str)),
        "wall_clock_s": float(time.perf_counter() - t0),
        "cli": vars(args),
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--device", default="auto", choices=("cpu", "cuda", "auto"))
    ap.add_argument("--seg-weights", default=str(DEFAULT_SEG_WEIGHTS))
    ap.add_argument("--seg-onnx", default=str(DEFAULT_SEG_ONNX))
    ap.add_argument("--volume-weights", default=str(DEFAULT_VOLUME_WEIGHTS))
    ap.add_argument("--volume-onnx", default=str(DEFAULT_VOLUME_ONNX))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--yolo-data", default=str(DEFAULT_YOLO_DATA))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--split", default="test")
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--bench-warmup", type=int, default=5)
    ap.add_argument("--bench-iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-random-subsets", type=int, default=5)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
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

    args.seg_weights = str(_resolve_cli_path(args.seg_weights))
    args.seg_onnx = str(_resolve_cli_path(args.seg_onnx) or "")
    args.volume_weights = str(_resolve_cli_path(args.volume_weights))
    args.volume_onnx = str(_resolve_cli_path(args.volume_onnx) or "")
    args.manifest = str(_resolve_cli_path(args.manifest))
    args.yolo_data = str(_resolve_cli_path(args.yolo_data))
    args.config = str(_resolve_cli_path(args.config) or args.config)

    print(VOLUME_NOTE)
    print(f"device={device} split={args.split} out_dir={out_dir}")

    volume_model = None
    volume_meta = {
        "img_size": int(cfg.preprocess.img_size),
        "crop_pad": float(cfg.preprocess.crop_pad),
        "mask_threshold": int(cfg.preprocess.mask_threshold),
        "max_views": int(cfg.volume.max_views),
    }
    df = None
    oracle = None
    e2e = None
    plans = None

    need_manifest = (not args.skip_stage2) or (not args.skip_e2e)
    if need_manifest:
        df = load_eval_manifest(args.manifest, classes, split=args.split)
        print(f"manifest split={args.split}: {len(df)} images, {df['dish_id'].nunique()} dishes")

    if not args.skip_stage1:
        eval_stage1(args, cfg, out_dir, device)

    onnx_session = None
    if (not args.skip_stage2) or (not args.skip_e2e) or (not args.skip_bench):
        if not Path(args.volume_weights).is_file():
            raise FileNotFoundError(f"Stage 2 weights missing: {args.volume_weights}")
        volume_model, volume_meta = load_volume_model(args.volume_weights, device)

    if not args.skip_stage2:
        if args.volume_onnx and Path(args.volume_onnx).is_file():
            import onnxruntime as ort
            onnx_session = ort.InferenceSession(str(args.volume_onnx), providers=["CPUExecutionProvider"])
            skip_reason = stage2_onnx_parity_skip_reason(
                onnx_session,
                n_geo=int(volume_meta["n_geo"]),
                use_plate_ruler=bool(volume_meta.get("use_plate_ruler", False)),
            )
            if skip_reason:
                print(f"warning: {skip_reason}")
                _write_json(out_dir / "logs" / "stage2_onnx_parity_skipped.json", {
                    "skipped": True,
                    "reason": skip_reason,
                    "checkpoint_n_geo": int(volume_meta["n_geo"]),
                    "checkpoint_use_plate_ruler": bool(volume_meta.get("use_plate_ruler", False)),
                    "onnx_geo_dim": onnx_geo_input_dim(onnx_session),
                })
                onnx_session = None
        oracle = eval_stage2_oracle(
            volume_model, df, device=device,
            img_size=volume_meta["img_size"], crop_pad=volume_meta["crop_pad"],
            mask_threshold=volume_meta["mask_threshold"], max_views=volume_meta["max_views"],
            seed=int(args.seed), n_random_subsets=int(args.n_random_subsets),
            onnx_session=onnx_session, n_boot=int(args.n_bootstrap),
            use_plate_ruler=bool(volume_meta.get("use_plate_ruler", False)),
        )
        write_public_csv(out_dir / "data" / "stage2_oracle_per_image.csv", oracle["per_image"], PER_IMAGE_ORACLE_COLS)
        write_public_csv(out_dir / "data" / "stage2_oracle_per_dish.csv", oracle["per_dish"], PER_DISH_ORACLE_COLS)
        write_public_csv(out_dir / "data" / "stage2_oracle_per_food.csv", oracle["per_food"])
        write_public_csv(out_dir / "data" / "stage2_oracle_per_plate.csv", oracle["per_plate"])
        write_public_csv(out_dir / "data" / "stage2_oracle_summary.csv", oracle["summary"])
        if not oracle["onnx_parity"].empty:
            write_public_csv(out_dir / "data" / "stage2_onnx_parity_real.csv", oracle["onnx_parity"])
            write_public_csv(out_dir / "data" / "stage2_onnx_parity_real_rows.csv", oracle["onnx_parity_rows"])
        plans = oracle["plans"].to_dict("records")
        for plan in plans:
            if isinstance(plan.get("image_ids"), str):
                plan["image_ids"] = plan["image_ids"].split()

    if not args.skip_e2e:
        if not Path(args.seg_weights).is_file():
            raise FileNotFoundError(f"Stage 1 weights missing: {args.seg_weights}")
        yolo_device = "cpu" if device.type == "cpu" else "cuda"
        segmenter = YoloSegmenter(args.seg_weights, classes, device=yolo_device, imgsz=int(cfg.seg.imgsz))
        e2e = eval_e2e(
            segmenter, volume_model, df, classes, device=device,
            img_size=volume_meta["img_size"], crop_pad=volume_meta["crop_pad"],
            mask_threshold=volume_meta["mask_threshold"], max_views=volume_meta["max_views"],
            seed=int(args.seed), n_random_subsets=int(args.n_random_subsets),
            plans=plans, n_boot=int(args.n_bootstrap),
            use_plate_ruler=bool(volume_meta.get("use_plate_ruler", False)),
        )
        write_public_csv(out_dir / "data" / "e2e_per_image.csv", e2e["per_image"], E2E_PER_IMAGE_COLS)
        write_public_csv(out_dir / "data" / "e2e_per_dish.csv", e2e["per_dish"], E2E_PER_DISH_COLS)
        write_public_csv(out_dir / "data" / "e2e_per_food.csv", e2e["per_food"])
        write_public_csv(out_dir / "data" / "e2e_per_plate.csv", e2e["per_plate"])
        write_public_csv(out_dir / "data" / "e2e_summary.csv", e2e["summary"])
        if oracle is not None:
            write_public_csv(out_dir / "data" / "oracle_vs_e2e_summary.csv", oracle_vs_e2e_summary(oracle, e2e))
        try:
            eval_stage1_extra_dishes(segmenter, classes, df, Path(args.yolo_data), args.split, out_dir)
        except Exception as exc:
            _write_json(out_dir / "logs" / "stage1_extra_dishes.json", {"error": str(exc)})

    if not args.skip_bench:
        run_benchmarks(args, cfg, volume_model, volume_meta, args.device if args.device != "auto" else str(device), out_dir)

    if args.charts:
        generate_charts(out_dir)

    meta = collect_meta(args, cfg, t0, device)
    _write_json(out_dir / "logs" / "eval_meta.json", meta)
    print(f"wrote {out_dir} in {meta['wall_clock_s']:.1f} s")
    if not meta["official_benchmark"]:
        print(f"note: cpu_governor={meta['cpu_governor']}; latency is not an official benchmark unless the governor is performance")
    return out_dir


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
