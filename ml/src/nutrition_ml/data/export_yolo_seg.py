"""Export the v1 SSD cache to a YOLO-seg dataset (symlinks, resumable).

    python -m nutrition_ml.data.export_yolo_seg
    python -m nutrition_ml.data.export_yolo_seg --cache cache/v1_1024 --out cache/yolo_seg_v1_1024

Class ids follow `train_seg.py` / `ClassSpace.yolo_names()`:
0..3 = food_polo / food_ghormeh / food_gheymeh / food_estamboli,
4..9 = plate_<container_id> for the 6 physical containers.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import yaml

from ..config import PROJECT_ROOT, class_space, load_config
from ..train_seg import yolo_label_lines
from .v1_manifest import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MANIFEST_DIR,
    load_v1_training_frame,
    resolve_cache_dir,
    resolve_manifest_dir,
)

DEFAULT_OUT = PROJECT_ROOT / "cache" / "yolo_seg_v1_640"
STAMP_NAME = "export_stamp.json"


def _link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        try:
            if dst.is_symlink() and dst.resolve() == src.resolve():
                return "symlink"
            if dst.is_file() and not dst.is_symlink() and dst.stat().st_size == src.stat().st_size:
                return "copy"
        except OSError:
            pass
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
        return "symlink"
    except OSError:
        shutil.copyfile(src, dst)
        return "copy"


def _stamp_payload(manifest_dir: Path, cache_dir: Path, names: dict, n_rows: int) -> dict:
    return {
        "manifest_dir": str(manifest_dir.resolve()),
        "cache_dir": str(cache_dir.resolve()),
        "n_rows": int(n_rows),
        "names": {str(k): v for k, v in names.items()},
        "splits_mtime": (manifest_dir / "splits.csv").stat().st_mtime,
        "dishes_mtime": (manifest_dir / "dishes.csv").stat().st_mtime,
    }


def export_yolo_seg(
    *,
    manifest_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Write images/{split}, labels/{split} and data.yaml. Safe to re-run."""
    cfg = load_config(config_path)
    classes = class_space(cfg)
    manifest = resolve_manifest_dir(manifest_dir or DEFAULT_MANIFEST_DIR)
    cache = resolve_cache_dir(cache_dir or DEFAULT_CACHE_DIR)
    out = Path(out_dir) if out_dir else (PROJECT_ROOT / "cache" / f"yolo_seg_{cache.name}")
    df = load_v1_training_frame(
        manifest, classes, cache_dir=cache, purpose="segmentation",
        check_files=True, require_both_masks=False,
    )
    names = classes.yolo_names()
    stamp = _stamp_payload(manifest, cache, names, len(df))
    stamp_path = out / STAMP_NAME
    data_yaml = out / "data.yaml"
    prev = {}
    if stamp_path.is_file():
        try:
            prev = json.loads(stamp_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev = {}
    if not force and prev == stamp and data_yaml.is_file() and _export_complete(out, df):
        print(f"YOLO-seg export already up to date -> {data_yaml}")
        return data_yaml
    rewrite_all = force or (bool(prev) and prev != stamp)

    stats = {"images": 0, "polygons": 0, "empty": 0, "skipped": 0, "symlink": 0, "copy": 0}
    eps = float(cfg.seg.polygon_epsilon)
    min_area = float(cfg.seg.min_polygon_area)
    threshold = int(cfg.preprocess.mask_threshold)

    for rec in df.to_dict("records"):
        split = rec["split"]
        stem = rec["image_id"]
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        src = Path(rec["image_path"])
        dst_img = img_dir / f"{stem}{src.suffix.lower() or '.jpg'}"
        dst_lbl = lbl_dir / f"{stem}.txt"
        if not rewrite_all and (dst_img.exists() or dst_img.is_symlink()) and dst_lbl.is_file():
            stats["skipped"] += 1
            stats["images"] += 1
            continue
        food = cv2.imread(rec["food_mask_path"], cv2.IMREAD_GRAYSCALE)
        if food is None:
            raise FileNotFoundError(rec["food_mask_path"])
        if rec["has_container_mask"] == 1 and rec["dish_mask_path"]:
            dish = cv2.imread(rec["dish_mask_path"], cv2.IMREAD_GRAYSCALE)
            if dish is None:
                raise FileNotFoundError(rec["dish_mask_path"])
        else:
            dish = (food * 0)
        lines = yolo_label_lines(
            dish, food, int(rec["food_idx"]), int(rec["plate_idx"]), classes,
            threshold, eps, min_area,
        )
        how = _link_or_copy(src, dst_img)
        stats[how] += 1
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats["images"] += 1
        stats["polygons"] += len(lines)
        stats["empty"] += int(not lines)

    splits = sorted(set(df["split"]))
    data = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val" if "val" in splits else "images/train",
        "names": names,
    }
    if "test" in splits:
        data["test"] = "images/test"
    out.mkdir(parents=True, exist_ok=True)
    with open(data_yaml, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    stamp_path.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"exported {stats} -> {data_yaml}")
    return data_yaml


def _export_complete(out: Path, df) -> bool:
    for rec in df.to_dict("records"):
        stem = rec["image_id"]
        split = rec["split"]
        img = out / "images" / split / f"{stem}.jpg"
        lbl = out / "labels" / split / f"{stem}.txt"
        if not ((img.exists() or img.is_symlink()) and lbl.is_file()):
            return False
    return True


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Export v1 cache masks to a YOLO-seg dataset")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST_DIR), help="v1 manifest directory")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE_DIR), help="SSD cache (default cache/v1_640)")
    ap.add_argument("--out", default=None, help="output directory (default cache/yolo_seg_<cache name>)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="rewrite labels and image links")
    args = ap.parse_args(argv)
    export_yolo_seg(
        manifest_dir=args.manifest, cache_dir=args.cache, out_dir=args.out,
        config_path=args.config, force=args.force,
    )


if __name__ == "__main__":
    main()
