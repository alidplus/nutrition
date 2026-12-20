"""Stage 1: food (4 classes) + plate (6 classes) instance segmentation with YOLO11-seg.

    # 1) binary masks -> YOLO polygon labels (uses the same dish-grouped split as stage 2)
    uv run python -m nutrition_ml.train_seg convert --manifest /path/manifest.csv
    # 2) train (GTX 1050 defaults from configs/v1.yaml -> seg:)
    uv run python -m nutrition_ml.train_seg train
    # 3) export the best weights to ONNX for fast CPU/GPU inference
    uv run python -m nutrition_ml.train_seg export --weights runs/seg/v1/weights/best.pt

YOLO class ids: 0..3 = food_<class>, 4..9 = plate_<type> (see ClassSpace.yolo_names()).
At inference the predicted food + plate masks feed geometry.prepare_view -> volume net.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from .config import ClassSpace, class_space, load_config, resolve_amp, resolve_path
from .data.dataset import assert_no_leakage, load_manifest, split_by_dish
from .geometry import binarize, clean_masks
from .seg_checkpoint import (
    SegCheckpointError,
    assert_project_dataset,
    assert_resumable_checkpoint,
    inspect_seg_checkpoint,
)


def mask_to_polygons(mask: np.ndarray, epsilon_frac: float = 0.002, min_area_frac: float = 0.0005) -> list[np.ndarray]:
    """Binary uint8 mask -> list of normalised (x, y) polygons, one per external contour."""
    H, W = mask.shape[:2]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < min_area_frac * H * W:
            continue
        c = cv2.approxPolyDP(c, epsilon_frac * cv2.arcLength(c, True), True).reshape(-1, 2).astype(np.float32)
        if len(c) < 3:
            continue
        c[:, 0] /= W
        c[:, 1] /= H
        polys.append(np.clip(c, 0.0, 1.0))
    return polys


def yolo_label_lines(dish_mask: np.ndarray, food_mask: np.ndarray, food_idx: int, plate_idx: int,
                     classes: ClassSpace, threshold: int = 127, epsilon_frac: float = 0.002,
                     min_area_frac: float = 0.0005) -> list[str]:
    dish, food = clean_masks(binarize(dish_mask, threshold), binarize(food_mask, threshold))
    lines = []
    for cls, m in ((food_idx, food), (classes.n_foods + plate_idx, dish)):
        for poly in mask_to_polygons(m, epsilon_frac, min_area_frac):
            lines.append(f"{cls} " + " ".join(f"{v:.5f}" for v in poly.reshape(-1)))
    return lines


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def convert(df: pd.DataFrame, classes: ClassSpace, out_dir: str | Path, threshold: int = 127,
            epsilon_frac: float = 0.002, min_area_frac: float = 0.0005) -> Path:
    """Write <out>/images/<split>/*, <out>/labels/<split>/*.txt and <out>/data.yaml.

    Images are copied (the HDD is vfat: no symlinks)."""
    out = Path(out_dir)
    stats = {"images": 0, "polygons": 0, "empty": 0}
    for _, r in tqdm(df.iterrows(), total=len(df), desc="masks -> yolo"):
        split = r["split"]
        src = Path(r["image_path"])
        name = _safe(f"{r['dish_id']}__{src.stem}")
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        dish = cv2.imread(str(r["dish_mask_path"]), cv2.IMREAD_GRAYSCALE)
        food = cv2.imread(str(r["food_mask_path"]), cv2.IMREAD_GRAYSCALE)
        lines = yolo_label_lines(dish, food, int(r["food_idx"]), int(r["plate_idx"]), classes,
                                 threshold, epsilon_frac, min_area_frac)
        dst = img_dir / f"{name}{src.suffix.lower()}"
        if not dst.exists():
            shutil.copyfile(src, dst)
        (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        stats["images"] += 1
        stats["polygons"] += len(lines)
        stats["empty"] += int(not lines)
    splits = sorted(set(df["split"]))
    data = {"path": str(out.resolve()), "train": "images/train",
            "val": "images/val" if "val" in splits else "images/train",
            "names": classes.yolo_names()}
    if "test" in splits:
        data["test"] = "images/test"
    with open(out / "data.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    print(f"converted {stats} -> {out / 'data.yaml'}")
    return out / "data.yaml"


def train(cfg, data_yaml: str | Path, name: str = "v1", callbacks: dict | None = None,
          resume_from: str | Path | None = None, continue_from_weights: str | Path | None = None,
          continue_epochs: int | None = None, **overrides):
    """Train YOLO11-seg. `resume_from` is an Ultralytics `last.pt` (epoch granularity).

    `callbacks` maps an Ultralytics event name (`on_train_batch_end`, `on_train_epoch_end`,
    `on_model_save`, …) to a function of the trainer. Mid-epoch bitwise resume is not available:
    Ultralytics continues at `checkpoint epoch + 1`.

    Resume always passes the project `data_yaml`. A checkpoint that Ultralytics cannot resume
    is refused; this function never lets YOLO fall back to `coco8-seg.yaml` or start over.

    `continue_from_weights` loads saved weights and trains `continue_epochs` more epochs with a
    new optimizer. That is not an exact resume.
    """
    from ultralytics import YOLO
    s = cfg.seg
    overrides = dict(overrides)
    data_yaml = assert_project_dataset(data_yaml)
    if resume_from and continue_from_weights:
        raise SegCheckpointError("Pass either resume_from or continue_from_weights, not both.")
    weights_path = resume_from or continue_from_weights
    if weights_path:
        model = YOLO(str(weights_path))
    else:
        model = YOLO(str(overrides.pop("model", None) or s.model))
    if callbacks:
        for event, fn in callbacks.items():
            model.add_callback(event, fn)
    if resume_from:
        info = assert_resumable_checkpoint(resume_from)
        # Pass data so a stripped checkpoint cannot fall through to coco8-seg.yaml.
        # assert_resumable_checkpoint already refused that case; this is a second guard.
        print(
            f"Resuming Stage-1 from {resume_from} at epoch {info['epoch'] + 1} "
            f"on dataset {data_yaml} (Ultralytics resume, optimizer state kept)."
        )
        return model.train(resume=True, data=str(data_yaml))
    args = dict(data=str(data_yaml), imgsz=s.imgsz, epochs=s.epochs, batch=s.batch,
                amp=resolve_amp(s.amp, "cuda" if cfg.train.device == "cuda" else "cpu"),
                workers=s.workers, cache=s.cache, overlap_mask=s.overlap_mask, patience=s.patience,
                deterministic=bool(s.get("deterministic", True)),
                device=0 if cfg.train.device == "cuda" else "cpu", seed=cfg.seed,
                project=str(resolve_path(cfg.paths.runs_dir) / "seg"), name=name, exist_ok=True,
                fliplr=0.5, degrees=8.0, scale=0.3, hsv_h=0.015, hsv_s=0.5, hsv_v=0.35, mosaic=0.5)
    if continue_from_weights:
        info = inspect_seg_checkpoint(continue_from_weights)
        if not info["has_model"]:
            raise SegCheckpointError(
                f"Checkpoint {continue_from_weights} has no model weights to continue from."
            )
        if continue_epochs is None:
            raise SegCheckpointError("continue_from_weights needs continue_epochs (remaining epochs).")
        args["epochs"] = int(continue_epochs)
        args["resume"] = False
        print(
            f"Continuation from weights only: {continue_from_weights} "
            f"(checkpoint epoch={info['epoch']}, optimizer="
            f"{'present' if info['optimizer_present'] else 'missing'}). "
            f"Training {int(continue_epochs)} remaining epochs on {data_yaml} with a new optimizer. "
            "This is not identical to uninterrupted training and is not an exact resume."
        )
    args.update(overrides)
    if "coco8-seg" in str(args.get("data", "")).lower():
        raise SegCheckpointError("Refusing to train Stage-1 on coco8-seg.yaml.")
    return model.train(**args)


def export(weights: str | Path, imgsz: int = 640, half: bool = False):
    from ultralytics import YOLO
    return YOLO(str(weights)).export(format="onnx", imgsz=imgsz, dynamic=True, simplify=False, half=half)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Stage 1 YOLO11-seg: convert / train / export")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--manifest", default=None)
    c.add_argument("--out", default=None)
    t = sub.add_parser("train")
    t.add_argument("--data", default=None, help="data.yaml (default <paths.yolo_dir>/data.yaml)")
    t.add_argument("--name", default="v1")
    t.add_argument("--resume", default=None, help="Ultralytics last.pt with epoch and optimizer state")
    t.add_argument("--continue-from-weights", default=None,
                   help="stripped last.pt/best.pt: train remaining epochs from weights only")
    t.add_argument("--continue-epochs", type=int, default=None,
                   help="remaining epochs when using --continue-from-weights")
    e = sub.add_parser("export")
    e.add_argument("--weights", required=True)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    classes = class_space(cfg)
    if args.cmd == "convert":
        from .data.export_yolo_seg import export_yolo_seg
        from .data.v1_manifest import is_v1_source
        source = args.manifest or cfg.paths.manifest
        if is_v1_source(source):
            export_yolo_seg(manifest_dir=source, cache_dir=cfg.paths.get("cache_dir"),
                            out_dir=args.out or cfg.paths.yolo_dir, config_path=args.config)
        else:
            df = load_manifest(args.manifest or cfg.paths.manifest, classes, check_files=True)
            if "split" not in df.columns or df["split"].isna().any():
                df = split_by_dish(df, cfg.split.val_frac, cfg.split.test_frac, cfg.seed, tuple(cfg.split.stratify_by))
            assert_no_leakage(df)
            convert(df, classes, args.out or cfg.paths.yolo_dir, cfg.preprocess.mask_threshold,
                    cfg.seg.polygon_epsilon, cfg.seg.min_polygon_area)
    elif args.cmd == "train":
        data_yaml = args.data or Path(cfg.paths.yolo_dir) / "data.yaml"
        train(cfg, data_yaml, args.name, resume_from=args.resume,
              continue_from_weights=args.continue_from_weights,
              continue_epochs=args.continue_epochs)
    else:
        print(export(args.weights, cfg.seg.imgsz))


if __name__ == "__main__":
    main()
