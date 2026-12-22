"""Manifest schema, dish-grouped splits and the multi-view volume dataset.

Manifest = CSV with ONE ROW PER PHOTO:
    dish_id, image_path, dish_mask_path, food_mask_path, food_class, plate_type, volume_ml
Photos of the same physical dish share `dish_id` (and its food_class / plate_type / volume_ml).
Optional column `split` (train/val/test); otherwise `split_by_dish` creates it.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm

from ..config import PROJECT_ROOT, ClassSpace
from ..depth_features import (
    DEPTH_FEATURE_NAMES,
    cache_path_for,
    extract_depth_features,
    load_depth_map,
)
from ..geometry import CX_OFFSET_INDEX, N_GEO, load_view
from ..plate_ruler import METRIC_FEATURE_NAMES, extract_metric_features, load_container_tables

MANIFEST_COLUMNS = ("dish_id", "image_path", "dish_mask_path", "food_mask_path",
                    "food_class", "plate_type", "volume_ml")
PATH_COLUMNS = ("image_path", "dish_mask_path", "food_mask_path")
DISH_LEVEL_COLUMNS = ("food_class", "plate_type", "volume_ml")
SPLITS = ("train", "val", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


# ------------------------------------------------------------------- manifest
def load_manifest(source: str | Path | pd.DataFrame, classes: ClassSpace, check_files: bool = False) -> pd.DataFrame:
    """Read + validate a manifest; adds integer `food_idx` / `plate_idx` columns."""
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest is missing columns: {missing}")
    df["dish_id"] = df["dish_id"].astype(str)
    df["food_class"] = df["food_class"].map(classes.normalize_food)
    df["plate_type"] = df["plate_type"].astype(str).str.strip()
    df["volume_ml"] = pd.to_numeric(df["volume_ml"], errors="coerce")

    problems: list[str] = []
    bad_food = sorted(set(df["food_class"]) - set(classes.foods))
    if bad_food:
        problems.append(f"unknown food_class values: {bad_food}")
    bad_plate = sorted(set(df["plate_type"]) - set(classes.plates))
    if bad_plate:
        problems.append(f"unknown plate_type values: {bad_plate}")
    n_bad_vol = int((~(df["volume_ml"] > 0)).sum())
    if n_bad_vol:
        problems.append(f"{n_bad_vol} rows with missing / non-positive volume_ml")
    nun = df.groupby("dish_id")[list(DISH_LEVEL_COLUMNS)].nunique(dropna=False)
    incons = nun[(nun > 1).any(axis=1)]
    if len(incons):
        problems.append(f"{len(incons)} dishes with inconsistent labels across views, e.g. {incons.index[:5].tolist()}")
    n_dup = int(df["image_path"].duplicated().sum())
    if n_dup:
        problems.append(f"{n_dup} duplicated image_path rows")
    if check_files:
        for col in PATH_COLUMNS:
            miss = [p for p in df[col] if not Path(p).is_file()]
            if miss:
                problems.append(f"{len(miss)} missing files in {col}, e.g. {miss[:3]}")
    if problems:
        raise ValueError("invalid manifest:\n - " + "\n - ".join(problems))

    df["food_idx"] = df["food_class"].map(classes.food_to_idx).astype(np.int64)
    df["plate_idx"] = df["plate_type"].map(classes.plate_to_idx).astype(np.int64)
    if "split" in df.columns:
        df["split"] = df["split"].astype(str).str.strip().str.lower().replace({"nan": np.nan})
    return df.reset_index(drop=True)


def _find_sibling(img: Path, suffix: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p = img.with_name(f"{img.stem}{suffix}{ext}")
        if p.is_file():
            return p
    return None


def scan_triplets(folder: str | Path) -> pd.DataFrame:
    """Find `<name>.jpg` + `<name>-dish-mask.jpg` + `<name>-food-mask.jpg` triplets.

    Labels (dish_id grouping, food_class, plate_type, volume_ml) must be merged in afterwards;
    dish_id defaults to the photo name.
    """
    rows = []
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS or p.stem.endswith(("-dish-mask", "-food-mask")):
            continue
        dm, fm = _find_sibling(p, "-dish-mask"), _find_sibling(p, "-food-mask")
        if dm and fm:
            rows.append({"dish_id": p.stem, "image_path": str(p), "dish_mask_path": str(dm),
                         "food_mask_path": str(fm), "food_class": None, "plate_type": None,
                         "volume_ml": np.nan})
    return pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))


# --------------------------------------------------------------------- splits
def _stratify_labels(dishes: pd.DataFrame, cols: tuple[str, ...], test_size: float) -> pd.Series | None:
    n = len(dishes)
    n_test = math.ceil(test_size * n)
    for c in (tuple(cols), tuple(cols[:1])):
        if not c:
            continue
        lab = dishes[list(c)].astype(str).agg("|".join, axis=1)
        counts = lab.value_counts()
        if counts.min() >= 2 and n_test >= counts.size and n - n_test >= counts.size:
            return lab
    return None


def split_by_dish(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42,
                  stratify: tuple[str, ...] = ("food_class", "plate_type")) -> pd.DataFrame:
    """Assign train/val/test per DISH, so views of one dish never leak across splits."""
    dishes = df.groupby("dish_id", sort=True)[list(DISH_LEVEL_COLUMNS)].first().reset_index()
    split_of: dict[str, str] = {}
    trval = dishes
    if test_frac > 0:
        strat = _stratify_labels(dishes, stratify, test_frac)
        trval, test = train_test_split(dishes, test_size=test_frac, random_state=seed, stratify=strat)
        split_of.update({d: "test" for d in test["dish_id"]})
    if val_frac > 0:
        rel = val_frac / (1.0 - test_frac)
        strat = _stratify_labels(trval, stratify, rel)
        train, val = train_test_split(trval, test_size=rel, random_state=seed, stratify=strat)
        split_of.update({d: "val" for d in val["dish_id"]})
    else:
        train = trval
    split_of.update({d: "train" for d in train["dish_id"]})
    out = df.copy()
    out["split"] = out["dish_id"].map(split_of)
    assert_no_leakage(out)
    return out


def assert_no_leakage(df: pd.DataFrame) -> None:
    per_dish = df.groupby("dish_id")["split"].nunique()
    leaked = per_dish[per_dish > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} dishes appear in more than one split: {leaked.index[:5].tolist()}")
    if df["split"].isna().any():
        raise AssertionError("some rows have no split")


# --------------------------------------------------------------------- caching
_VIEW_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def get_view(row: pd.Series, img_size: int, crop_pad: float, threshold: int, use_cache: bool = True):
    """-> (uint8 [S,S,5] crop, float32 [N_GEO] features); cached in RAM per process."""
    key = (row["image_path"], img_size, crop_pad, threshold)
    hit = _VIEW_CACHE.get(key)
    if hit is not None:
        return hit
    crop, geom = load_view(row["image_path"], row["dish_mask_path"], row["food_mask_path"],
                           img_size, crop_pad, threshold)
    out = (crop, geom.features)
    if use_cache:
        _VIEW_CACHE[key] = out
    return out


# --------------------------------------------------------------------- dataset
class MultiViewVolumeDataset(Dataset):
    """One item = one dish with K views, padded to `max_views`.

    mode="random": K ~ 1 with prob `p_single`, else uniform in [2, min(max_views, n_views)]  (training)
    mode="all":    all views of the dish (first max_views)                                 (multi-view eval)
    mode="single": every photo is its own item, K=1                                        (single-view eval)

    Item dict:
        images     uint8  [V, 5, S, S]  channels = R, G, B, food_mask, dish_mask (0..255)
        geo        float32 [V, N_GEO]
        food_idx   int64  [V]   plate_idx int64 [V]
        view_mask  float32 [V]  1 = real view, 0 = padding
        volume_ml  float32 []   food_target / plate_target int64 []   n_views int64 []   dish_index int64 []
    """

    def __init__(self, df: pd.DataFrame, img_size: int = 224, max_views: int = 4, mode: str = "random",
                 p_single: float = 0.5, augment: bool = False, crop_pad: float = 0.08,
                 mask_threshold: int = 127, min_views: int = 1, use_cache: bool = True,
                 use_plate_ruler: bool = False, dishes_csv: str | Path | None = None,
                 use_depth_features: bool = False, depth_cache: str | Path | None = None,
                 depth_backend: str = "dav2_small"):
        if mode not in ("random", "all", "single"):
            raise ValueError(mode)
        self.df = df.reset_index(drop=True)
        self.img_size, self.max_views, self.mode = img_size, max_views, mode
        self.p_single, self.augment = p_single, augment
        self.crop_pad, self.mask_threshold, self.use_cache = crop_pad, mask_threshold, use_cache
        self.use_depth_features = bool(use_depth_features)
        # Depth height features reuse the metric-ruler millimetre cues, so n_geo=48 implies the ruler.
        self.use_plate_ruler = bool(use_plate_ruler) or self.use_depth_features
        self.n_geo = N_GEO + (len(METRIC_FEATURE_NAMES) if self.use_plate_ruler else 0)
        if self.use_depth_features:
            self.n_geo += len(DEPTH_FEATURE_NAMES)
        self._container_tables = load_container_tables(dishes_csv) if self.use_plate_ruler else None
        self._ruler_cache: dict[tuple, np.ndarray] = {}
        self._ruler_debug_cache: dict[tuple, dict] = {}
        self._depth_feat_cache: dict[tuple, np.ndarray] = {}
        self.depth_backend = str(depth_backend or "dav2_small")
        self.depth_cache = Path(depth_cache) if depth_cache is not None else (PROJECT_ROOT / "cache" / "depth")
        groups = {str(d): sorted(int(i) for i in idx) for d, idx in self.df.groupby("dish_id", sort=True).indices.items()}
        self.groups = {d: v for d, v in groups.items() if len(v) >= min_views}
        self.dish_ids = sorted(self.groups)
        self.dish_index = {d: i for i, d in enumerate(self.dish_ids)}
        if mode == "single":
            self.items = [(d, [i]) for d in self.dish_ids for i in self.groups[d]]
        elif mode == "all":
            self.items = [(d, self.groups[d][:max_views]) for d in self.dish_ids]
        else:
            self.items = [(d, None) for d in self.dish_ids]
        self._color = None
        if augment:
            import albumentations as A
            self._color = A.Compose([
                A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03, p=0.8),
                A.ImageCompression(quality_range=(55, 100), p=0.3),
                A.GaussianBlur(blur_limit=(3, 5), p=0.1),
            ])

    def __len__(self) -> int:
        return len(self.items)

    def _ruler_key(self, row: pd.Series) -> tuple:
        return (str(row.get("dish_mask_path", "")), str(row.get("food_mask_path", "")),
                str(row.get("dish_id", "")), str(row.get("plate_type", "")))

    def _ruler_features(self, row: pd.Series) -> np.ndarray:
        feats, _ = self._ruler_features_and_debug(row)
        return feats

    def _ruler_features_and_debug(self, row: pd.Series) -> tuple[np.ndarray, dict]:
        key = self._ruler_key(row)
        hit = self._ruler_cache.get(key)
        if hit is not None:
            return hit, self._ruler_debug_cache.get(key, {})
        dish = cv2.imread(str(row["dish_mask_path"]), cv2.IMREAD_GRAYSCALE)
        food = cv2.imread(str(row["food_mask_path"]), cv2.IMREAD_GRAYSCALE)
        debug: dict = {}
        if dish is None or food is None:
            feats = np.zeros(len(METRIC_FEATURE_NAMES), np.float32)
        else:
            feats, _, debug = extract_metric_features(
                dish, food, str(row["plate_type"]), dish_id=str(row["dish_id"]),
                threshold=self.mask_threshold, tables=self._container_tables,
            )
        if self.use_cache:
            self._ruler_cache[key] = feats
            self._ruler_debug_cache[key] = debug
        return feats, debug

    def _image_id(self, row: pd.Series) -> str:
        raw = row.get("image_id")
        if raw is not None and str(raw).strip() and str(raw).strip().lower() != "nan":
            return str(raw).strip()
        return Path(str(row.get("image_path", ""))).stem

    def _depth_features(self, row: pd.Series, metric_debug: dict) -> np.ndarray:
        image_id = self._image_id(row)
        key = (image_id, self.depth_backend, str(self.depth_cache))
        hit = self._depth_feat_cache.get(key)
        if hit is not None:
            return hit
        path = cache_path_for(self.depth_backend, image_id, cache_root=self.depth_cache)
        if not path.is_file():
            raise FileNotFoundError(
                f"depth cache missing for {image_id}: {path}. "
                "Run EXP-010 extract into ml/cache/depth/dav2_small/ before EXP-011 training."
            )
        depth_map, meta = load_depth_map(path)
        dish = cv2.imread(str(row["dish_mask_path"]), cv2.IMREAD_GRAYSCALE)
        food = cv2.imread(str(row["food_mask_path"]), cv2.IMREAD_GRAYSCALE)
        if dish is None or food is None:
            feats = np.zeros(len(DEPTH_FEATURE_NAMES), np.float32)
        else:
            kind = str(meta.get("output_kind") or "disparity")
            feats, _, _ = extract_depth_features(
                depth_map, dish, food,
                output_kind=kind,
                threshold=self.mask_threshold,
                px_per_mm=metric_debug.get("px_per_mm"),
                food_area_cm2_deproj=metric_debug.get("food_area_cm2_deproj"),
                container_inner_depth_mm=metric_debug.get("container_inner_depth_mm"),
                camera_elevation_sin=metric_debug.get("camera_elevation_sin"),
                camera_elevation_cos=metric_debug.get("camera_elevation_cos"),
            )
        if self.use_cache:
            self._depth_feat_cache[key] = feats
        return feats

    def view(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        crop, feats = get_view(self.df.iloc[i], self.img_size, self.crop_pad, self.mask_threshold, self.use_cache)
        if not self.use_plate_ruler:
            return crop, feats
        row = self.df.iloc[i]
        ruler, debug = self._ruler_features_and_debug(row)
        parts = [feats, ruler]
        if self.use_depth_features:
            parts.append(self._depth_features(row, debug))
        return crop, np.concatenate(parts).astype(np.float32)

    def precompute(self, desc: str = "caching views") -> None:
        """Decode + crop every photo once in the main process (shared with forked workers)."""
        for i in tqdm(range(len(self.df)), desc=desc, leave=False):
            self.view(i)

    def all_features(self) -> np.ndarray:
        return np.stack([self.view(i)[1] for i in range(len(self.df))]) if len(self.df) else np.zeros((0, self.n_geo), np.float32)

    def _augment(self, img: np.ndarray, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        feats = feats.copy()
        if random.random() < 0.5:
            img = img[:, ::-1]
            feats[CX_OFFSET_INDEX] *= -1.0
        img = np.ascontiguousarray(img)
        if random.random() < 0.4:  # small roll / zoom, same warp for image and masks
            s = self.img_size
            M = cv2.getRotationMatrix2D((s / 2, s / 2), random.uniform(-8, 8), random.uniform(0.92, 1.08))
            rgb = cv2.warpAffine(img[..., :3], M, (s, s), flags=cv2.INTER_LINEAR, borderValue=0)
            msk = cv2.warpAffine(img[..., 3:], M, (s, s), flags=cv2.INTER_LINEAR, borderValue=0)
            img = np.concatenate([rgb, msk.reshape(s, s, 2)], axis=2)
        rgb = self._color(image=np.ascontiguousarray(img[..., :3]))["image"]
        img = np.concatenate([rgb, img[..., 3:]], axis=2)
        return img, feats

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        dish, views = self.items[idx]
        if views is None:
            pool = self.groups[dish]
            n = len(pool)
            k = 1 if (n == 1 or random.random() < self.p_single) else random.randint(2, min(self.max_views, n))
            views = random.sample(pool, k)
        V, S = self.max_views, self.img_size
        images = np.zeros((V, 5, S, S), np.uint8)
        geo = np.zeros((V, self.n_geo), np.float32)
        view_mask = np.zeros(V, np.float32)
        food_idx = np.zeros(V, np.int64)
        plate_idx = np.zeros(V, np.int64)
        for j, i in enumerate(views[:V]):
            img, f = self.view(i)
            if self.augment:
                img, f = self._augment(img, f)
            images[j] = img.transpose(2, 0, 1)
            geo[j] = f
            view_mask[j] = 1.0
            row = self.df.iloc[i]
            food_idx[j], plate_idx[j] = int(row["food_idx"]), int(row["plate_idx"])
        row = self.df.iloc[views[0]]
        return {
            "images": torch.from_numpy(images),
            "geo": torch.from_numpy(geo),
            "food_idx": torch.from_numpy(food_idx),
            "plate_idx": torch.from_numpy(plate_idx),
            "view_mask": torch.from_numpy(view_mask),
            "volume_ml": torch.tensor(float(row["volume_ml"]), dtype=torch.float32),
            "food_target": torch.tensor(int(row["food_idx"])),
            "plate_target": torch.tensor(int(row["plate_idx"])),
            "n_views": torch.tensor(min(len(views), V)),
            "dish_index": torch.tensor(self.dish_index[dish]),
        }
