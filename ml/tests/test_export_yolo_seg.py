"""YOLO-seg exporter on a tiny synthetic v1 cache."""
from __future__ import annotations

from pathlib import Path

import yaml

from nutrition_ml.config import class_space, load_config
from nutrition_ml.data.export_yolo_seg import export_yolo_seg
from nutrition_ml.data.v1_manifest import load_v1_training_frame
from tests.v1_fixtures import write_tiny_v1


def test_export_writes_polygons_symlinks_and_six_plate_classes(tmp_path):
    fx = write_tiny_v1(tmp_path, missing_vol1=False)
    out = tmp_path / "yolo"
    data_yaml = export_yolo_seg(manifest_dir=fx["manifest"], cache_dir=fx["cache"], out_dir=out,
                                config_path=Path(__file__).resolve().parents[1] / "configs" / "baseline_seg_v1.yaml")
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = {int(k): v for k, v in data["names"].items()}
    assert names[0] == "food_polo"
    assert names[3] == "food_estamboli"
    assert names[4] == "plate_stew_gray_plate"
    assert names[9] == "plate_rice_black_plate"
    assert data["train"] == "images/train"
    labels = list((out / "labels").rglob("*.txt"))
    images = list((out / "images").rglob("*.jpg"))
    assert len(labels) == 6
    assert len(images) == 6
    assert all(p.is_symlink() or p.is_file() for p in images)
    text = labels[0].read_text(encoding="utf-8").strip().splitlines()
    assert text, "expected at least one polygon"
    cls_ids = {int(line.split()[0]) for line in text}
    assert cls_ids <= set(range(10))
    assert any(i < 4 for i in cls_ids)
    assert any(i >= 4 for i in cls_ids)


def test_export_is_idempotent_and_resumable(tmp_path):
    fx = write_tiny_v1(tmp_path, missing_vol1=False)
    out = tmp_path / "yolo"
    cfg = Path(__file__).resolve().parents[1] / "configs" / "baseline_seg_v1.yaml"
    first = export_yolo_seg(manifest_dir=fx["manifest"], cache_dir=fx["cache"], out_dir=out, config_path=cfg)
    stamp = (out / "export_stamp.json").read_text(encoding="utf-8")
    # delete one label to simulate an interrupted run, then resume
    victim = next((out / "labels" / "train").glob("*.txt"))
    victim.unlink()
    export_yolo_seg(manifest_dir=fx["manifest"], cache_dir=fx["cache"], out_dir=out, config_path=cfg)
    assert victim.is_file()
    export_yolo_seg(manifest_dir=fx["manifest"], cache_dir=fx["cache"], out_dir=out, config_path=cfg)
    assert (out / "export_stamp.json").read_text(encoding="utf-8") == stamp
    assert first == out / "data.yaml"


def test_segmentation_frame_has_no_batch_group_leakage(tmp_path):
    fx = write_tiny_v1(tmp_path, missing_vol1=False)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "baseline_seg_v1.yaml")
    df = load_v1_training_frame(fx["manifest"], class_space(cfg), cache_dir=fx["cache"],
                                purpose="segmentation", check_files=True)
    assert set(df["plate_type"]) <= {
        "stew_gray_plate", "stew_pink_plate", "stew_black_bowl",
        "rice_gray_plate", "rice_pink_plate", "rice_black_plate",
    }
    assert (df.groupby("batch_group")["split"].nunique() == 1).all()
    assert (df.groupby("dish_id")["split"].nunique() == 1).all()
