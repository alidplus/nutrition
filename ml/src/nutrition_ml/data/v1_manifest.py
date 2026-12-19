"""Load the organised v1 manifest (EXP-005 / D-044) into the training table.

The older training schema is one CSV row per photo (`data.dataset.load_manifest`).
The v1 files are split across `dishes.csv`, `images.csv.gz`, `splits.csv` and
`containers.csv`, with resized photos and masks in `ml/cache/v1_<size>/`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, ClassSpace
from .dataset import assert_no_leakage

V1_CONTAINERS = (
    "stew_gray_plate",
    "stew_pink_plate",
    "stew_black_bowl",
    "rice_gray_plate",
    "rice_pink_plate",
    "rice_black_plate",
)
VOLUME_TARGETS = ("vol1_visual_ml", "vol3_real_ml")
VOLUME_USE_COL = {"vol1_visual_ml": "use_for_volume_visual", "vol3_real_ml": "use_for_volume_real"}
DIM_COLS = (
    "container_diameter_mm",
    "container_inner_depth_mm",
    "container_outer_height_mm",
    "container_hollow_arc_mm",
    "container_outer_bottom_diameter_mm",
    "container_rim_thickness_mm",
)
DEFAULT_MANIFEST_DIR = PROJECT_ROOT / "data_manifest"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "cache" / "v1_640"


def is_v1_source(source: str | Path | None) -> bool:
    """True when `source` is the v1 manifest directory or one of its table files."""
    if source is None:
        return False
    path = Path(source)
    if not path.is_absolute():
        cand = PROJECT_ROOT / path
        if cand.exists():
            path = cand
    if path.is_dir() and (path / "dishes.csv").is_file() and (path / "splits.csv").is_file():
        return True
    if path.name in {"dishes.csv", "splits.csv", "images.csv", "images.csv.gz", "containers.csv"}:
        return (path.parent / "dishes.csv").is_file()
    return False


def _abs(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def resolve_manifest_dir(source: str | Path | None = None) -> Path:
    if source is None:
        return DEFAULT_MANIFEST_DIR
    path = _abs(source)
    if path.is_dir():
        return path
    if is_v1_source(path):
        return path.parent
    raise ValueError(f"not a v1 manifest path: {source}")


def resolve_cache_dir(cache_dir: str | Path | None = None, size: int = 640) -> Path:
    if cache_dir is None:
        return PROJECT_ROOT / "cache" / f"v1_{int(size)}"
    return _abs(cache_dir)


def read_images(manifest_dir: Path) -> pd.DataFrame:
    plain = manifest_dir / "images.csv"
    gz = manifest_dir / "images.csv.gz"
    if plain.is_file():
        return pd.read_csv(plain, dtype=str, keep_default_na=False)
    if gz.is_file():
        return pd.read_csv(gz, dtype=str, keep_default_na=False)
    raise FileNotFoundError(f"neither {plain} nor {gz} exists")


def read_v1_tables(manifest_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    root = resolve_manifest_dir(manifest_dir)
    dishes = pd.read_csv(root / "dishes.csv")
    splits = pd.read_csv(root / "splits.csv")
    containers = pd.read_csv(root / "containers.csv")
    images = read_images(root)
    return {"dishes": dishes, "splits": splits, "containers": containers, "images": images, "root": root}


def cache_paths(cache_dir: Path, image_id: str) -> dict[str, Path]:
    return {
        "image_path": cache_dir / "images" / f"{image_id}.jpg",
        "food_mask_path": cache_dir / "masks_food" / f"{image_id}.png",
        "dish_mask_path": cache_dir / "masks_container" / f"{image_id}.png",
    }


def _as_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)


def _assert_batch_group_split(df: pd.DataFrame) -> None:
    if "batch_group" not in df.columns or df.empty:
        return
    leaked = df.groupby("batch_group")["split"].nunique()
    bad = leaked[leaked > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} batch groups appear in more than one split: {bad.index[:5].tolist()}")


def load_v1_training_frame(
    manifest_dir: str | Path | None,
    classes: ClassSpace,
    *,
    cache_dir: str | Path | None = None,
    volume_target: str = "vol1_visual_ml",
    purpose: str = "volume",
    check_files: bool = False,
    require_both_masks: bool | None = None,
) -> pd.DataFrame:
    """Join v1 tables + SSD cache into one row per usable annotated photo.

    `purpose="volume"` keeps dishes with a positive `volume_target` and both masks.
    `purpose="segmentation"` keeps `use_for_segmentation == 1` photos (container mask optional).
    Missing `vol1_visual_ml` rows (`use_for_volume_visual == 0`) are dropped so the loss never sees NaN.
    """
    if purpose not in {"volume", "segmentation"}:
        raise ValueError(purpose)
    if volume_target not in VOLUME_TARGETS:
        raise ValueError(f"volume_target must be one of {VOLUME_TARGETS}, got {volume_target!r}")
    if require_both_masks is None:
        require_both_masks = purpose == "volume"

    tables = read_v1_tables(manifest_dir)
    dishes, splits, containers, images = tables["dishes"], tables["splits"], tables["containers"], tables["images"]
    cache = resolve_cache_dir(cache_dir)

    unknown_containers = sorted(set(dishes["container"].astype(str)) - set(V1_CONTAINERS))
    if unknown_containers:
        raise ValueError(f"unknown container ids: {unknown_containers}")
    catalog_ids = set(containers["container_id"].astype(str))
    if catalog_ids != set(V1_CONTAINERS):
        raise ValueError(f"containers.csv ids {sorted(catalog_ids)} != expected {list(V1_CONTAINERS)}")
    missing_plates = [p for p in V1_CONTAINERS if p not in classes.plates]
    if missing_plates:
        raise ValueError(f"config classes.plates is missing {missing_plates}")

    dishes = dishes.copy()
    dishes["dish_id"] = dishes["dish_id"].astype(str)
    dishes["food_class"] = dishes["food_id"].map(classes.normalize_food)
    dishes["plate_type"] = dishes["container"].astype(str).str.strip()
    dishes["excluded"] = _as_int(dishes["excluded"])
    dishes["use_for_segmentation"] = _as_int(dishes["use_for_segmentation"])
    dishes["use_for_volume_visual"] = _as_int(dishes["use_for_volume_visual"])
    dishes["use_for_volume_real"] = _as_int(dishes["use_for_volume_real"])
    dishes["volume_ml"] = pd.to_numeric(dishes[volume_target], errors="coerce")

    splits = splits.copy()
    splits["dish_id"] = splits["dish_id"].astype(str)
    splits["fixed_split"] = splits["fixed_split"].astype(str).str.strip().str.lower()
    split_map = splits.set_index("dish_id")["fixed_split"]

    images = images.copy()
    images["dish_id"] = images["dish_id"].astype(str)
    images["annotated"] = _as_int(images["annotated"])
    images["excluded"] = _as_int(images["excluded"])
    images["has_food_mask"] = _as_int(images["has_food_mask"])
    images["has_container_mask"] = _as_int(images["has_container_mask"])

    keep_img = (images["annotated"] == 1) & (images["excluded"] == 0) & (images["has_food_mask"] == 1)
    if require_both_masks:
        keep_img &= images["has_container_mask"] == 1
    photos = images.loc[keep_img].drop(columns=["food_class", "batch_group"], errors="ignore").copy()

    dish_keep = (dishes["excluded"] == 0) & (dishes["use_for_segmentation"] == 1)
    if purpose == "volume":
        use_col = VOLUME_USE_COL[volume_target]
        dish_keep &= dishes[use_col] == 1
        dish_keep &= dishes["volume_ml"] > 0
    dishes_ok = dishes.loc[dish_keep].copy()

    merged = photos.merge(
        dishes_ok[
            ["dish_id", "food_class", "plate_type", "batch_group", "volume_ml",
             "use_for_segmentation", "use_for_volume_visual", "use_for_volume_real",
             "container_dimensions_status", *DIM_COLS]
        ],
        on="dish_id",
        how="inner",
        suffixes=("", "_dish"),
    )
    if "batch_group_dish" in merged.columns:
        merged["batch_group"] = merged["batch_group_dish"]
    merged["split"] = merged["dish_id"].map(split_map)
    merged = merged[merged["split"].isin(("train", "val", "test"))].copy()

    rows = []
    missing_files: list[str] = []
    for rec in merged.to_dict("records"):
        paths = cache_paths(cache, rec["image_id"])
        if rec["has_container_mask"] != 1:
            paths["dish_mask_path"] = Path("")
        if check_files:
            needed = [paths["image_path"], paths["food_mask_path"]]
            if rec["has_container_mask"] == 1:
                needed.append(paths["dish_mask_path"])
            for p in needed:
                if not p.is_file():
                    missing_files.append(str(p))
        rows.append({
            "image_id": rec["image_id"],
            "dish_id": rec["dish_id"],
            "batch_group": rec["batch_group"],
            "image_path": str(paths["image_path"]),
            "dish_mask_path": str(paths["dish_mask_path"]) if rec["has_container_mask"] == 1 else "",
            "food_mask_path": str(paths["food_mask_path"]),
            "food_class": rec["food_class"],
            "plate_type": rec["plate_type"],
            "volume_ml": rec["volume_ml"] if purpose == "volume" else rec.get("volume_ml"),
            "split": rec["split"],
            "has_food_mask": rec["has_food_mask"],
            "has_container_mask": rec["has_container_mask"],
            "volume_target": volume_target,
            "container_dimensions_status": rec.get("container_dimensions_status", ""),
            **{col: rec.get(col) for col in DIM_COLS},
        })
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} cache files missing under {cache}, e.g. {missing_files[:3]}. "
            "Rebuild with: python -m nutrition_ml.data.build_v1 cache --sizes 1024 640"
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"v1 {purpose} table is empty after filters (target={volume_target})")

    bad_food = sorted(set(df["food_class"]) - set(classes.foods))
    if bad_food:
        raise ValueError(f"unknown food_class values: {bad_food}")
    bad_plate = sorted(set(df["plate_type"]) - set(classes.plates))
    if bad_plate:
        raise ValueError(f"unknown plate_type values: {bad_plate}")
    if purpose == "volume":
        n_bad = int((~(df["volume_ml"] > 0)).sum())
        if n_bad:
            raise ValueError(f"{n_bad} rows with missing / non-positive {volume_target}")
        nun = df.groupby("dish_id")[["food_class", "plate_type", "volume_ml"]].nunique(dropna=False)
        incons = nun[(nun > 1).any(axis=1)]
        if len(incons):
            raise ValueError(f"{len(incons)} dishes with inconsistent labels, e.g. {incons.index[:5].tolist()}")

    df["food_idx"] = df["food_class"].map(classes.food_to_idx).astype(np.int64)
    df["plate_idx"] = df["plate_type"].map(classes.plate_to_idx).astype(np.int64)
    df = df.reset_index(drop=True)
    assert_no_leakage(df)
    _assert_batch_group_split(df)
    return df


def load_training_manifest(
    source: str | Path | pd.DataFrame,
    classes: ClassSpace,
    *,
    check_files: bool = False,
    cache_dir: str | Path | None = None,
    volume_target: str = "vol1_visual_ml",
    purpose: str = "volume",
) -> pd.DataFrame:
    """Load either the older photo-level CSV or the organised v1 manifest."""
    from .dataset import load_manifest

    if isinstance(source, pd.DataFrame):
        return load_manifest(source, classes, check_files=check_files)
    if is_v1_source(source):
        return load_v1_training_frame(
            source, classes, cache_dir=cache_dir, volume_target=volume_target,
            purpose=purpose, check_files=check_files,
        )
    return load_manifest(source, classes, check_files=check_files)
