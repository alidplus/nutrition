"""v1 manifest loader, 6 containers, and volume-target masking."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nutrition_ml.config import class_space, load_config
from nutrition_ml.data.v1_manifest import V1_CONTAINERS, load_training_manifest, load_v1_training_frame
from nutrition_ml.queue.volume_job import _real_preview
from nutrition_ml.queue.store import Store
from nutrition_ml.train_volume import EvalSuite, prepare_run
from tests.v1_fixtures import write_tiny_v1

CFG = Path(__file__).resolve().parents[1] / "configs" / "baseline_volume_v1.yaml"
REAL_MANIFEST = Path(__file__).resolve().parents[1] / "data_manifest"


def test_real_v1_manifest_maps_six_containers_and_masks_missing_vol1():
    cfg = load_config(CFG)
    classes = class_space(cfg)
    vol1 = load_v1_training_frame(REAL_MANIFEST, classes, volume_target="vol1_visual_ml",
                                  purpose="volume", check_files=False)
    vol3 = load_v1_training_frame(REAL_MANIFEST, classes, volume_target="vol3_real_ml",
                                  purpose="volume", check_files=False)
    assert set(vol1["plate_type"]) == set(V1_CONTAINERS)
    assert set(vol3["plate_type"]) == set(V1_CONTAINERS)
    assert vol1["dish_id"].nunique() == 77
    # 95 dishes have vol3; GHORMEH-4 keeps raw vol3=115 but use_for_volume_real=0 (D-055).
    assert vol3["dish_id"].nunique() == 94
    assert "GHORMEH-4" in set(vol1["dish_id"])
    assert "GHORMEH-4" not in set(vol3["dish_id"])
    seg = load_v1_training_frame(REAL_MANIFEST, classes, purpose="segmentation", check_files=False)
    assert "GHORMEH-4" in set(seg["dish_id"])
    assert vol1["volume_ml"].notna().all()
    assert (vol1["volume_ml"] > 0).all()
    assert "GHORMEH-17b" not in set(vol3["dish_id"])
    assert set(vol1["split"]) == {"train", "val", "test"}
    assert (vol1.groupby("batch_group")["split"].nunique() == 1).all()
    assert vol1["container_diameter_mm"].notna().all()
    # old photo-level loader path still rejects the v1 dishes table if asked as a CSV schema
    via = load_training_manifest(REAL_MANIFEST, classes, check_files=False, volume_target="vol1_visual_ml")
    assert len(via) == len(vol1)


def test_tiny_cache_prepare_run_and_real_preview(tmp_path):
    fx = write_tiny_v1(tmp_path, missing_vol1=True)
    cfg = load_config(CFG, overrides=[
        "train.device=cpu", "train.num_workers=0", "train.cache_in_ram=false",
        "train.batch_size=2", "volume.pretrained=false",
        f"paths.cache_dir={fx['cache']}", f"paths.manifest={fx['manifest']}",
    ])
    df = load_v1_training_frame(fx["manifest"], class_space(cfg), cache_dir=fx["cache"],
                                volume_target="vol1_visual_ml", purpose="volume", check_files=True)
    assert "DISH-7" not in set(df["dish_id"])
    assert set(df["plate_type"]) == set(V1_CONTAINERS)
    ctx = prepare_run(cfg, str(fx["manifest"]), tmp_path / "run", no_pretrained=True)
    assert set(ctx["df"]["plate_type"]) == set(V1_CONTAINERS)
    assert ctx["df"]["volume_ml"].notna().all()
    item = ctx["train_ds"][0]
    assert torch.isfinite(item["volume_ml"])
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(name="preview", model="volume", job_type="from_scratch", seed=1,
                          dataset_label="synthetic", config={})
    job = store.get(job_id)
    _real_preview(ctx["model"], ctx["val_suite"], ctx["device"], tmp_path / "run", store, job, 3, ctx["classes"])
    preds = store.predictions(job_id)
    assert preds
    assert preds[0]["gt_volume_ml"] > 0
    preview = tmp_path / "run" / "previews" / preds[0]["image_name"]
    assert preview.is_file()


def test_vol3_keeps_dishes_that_lack_vol1(tmp_path):
    fx = write_tiny_v1(tmp_path, missing_vol1=True)
    cfg = load_config(CFG)
    df = load_v1_training_frame(fx["manifest"], class_space(cfg), cache_dir=fx["cache"],
                                volume_target="vol3_real_ml", purpose="volume", check_files=True)
    assert "DISH-7" in set(df["dish_id"])
    assert np.isfinite(df["volume_ml"]).all()
