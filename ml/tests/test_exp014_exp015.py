"""EXP-014 / EXP-015: depth registry, 5-channel stems, crops, grad accum, paired tests."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from nutrition_ml.config import class_space, load_config
from nutrition_ml.data.dataset import MultiViewVolumeDataset
from nutrition_ml.depth_backends import (
    DAV2_LARGE_ID,
    build_backend,
    cache_backend_name,
    list_registered_backends,
    resolve_hf_model_id,
)
from nutrition_ml.exp014_stronger_depth import depth_cache_key, run as run_exp014
from nutrition_ml.exp015_stronger_stage2 import (
    optimizer_steps_for_epoch,
    remap_manifest_to_cache,
    run as run_exp015,
    train_one_epoch_accum,
)
from nutrition_ml.geometry import load_view
from nutrition_ml.grouped_cv import assert_batch_groups_unsplit, fold_dish_ids, load_splits
from nutrition_ml.models.backbone_adapt import (
    create_5ch_backbone,
    find_input_conv,
    stem_channel_stats,
)
from nutrition_ml.models.volume_net import FastMultiViewVolumeNet
from nutrition_ml.paired_stats import (
    paired_dish_comparison,
    sign_test_two_sided,
    wilcoxon_signed_rank_p,
)
from nutrition_ml.train_volume import save_ckpt

ML_ROOT = Path(__file__).resolve().parents[1]
V4_CONFIG = ML_ROOT / "configs" / "volume_v4_accuracy.yaml"
SPLITS = ML_ROOT / "data_manifest" / "splits.csv"
DISHES = ML_ROOT / "data_manifest" / "dishes.csv"


def _write_1024_cache(root: Path, image_id: str = "DISH-1__view") -> dict[str, Path]:
    cache = root / "v1_1024"
    (cache / "images").mkdir(parents=True)
    (cache / "masks_food").mkdir(parents=True)
    (cache / "masks_container").mkdir(parents=True)
    rgb = np.full((1024, 1024, 3), 90, np.uint8)
    dish = np.zeros((1024, 1024), np.uint8)
    food = np.zeros((1024, 1024), np.uint8)
    cv2.circle(dish, (512, 512), 280, 255, thickness=-1)
    cv2.circle(food, (512, 512), 140, 255, thickness=-1)
    image_path = cache / "images" / f"{image_id}.jpg"
    dish_path = cache / "masks_container" / f"{image_id}.png"
    food_path = cache / "masks_food" / f"{image_id}.png"
    cv2.imwrite(str(image_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(dish_path), dish)
    cv2.imwrite(str(food_path), food)
    (cache / "index.csv").write_text("image_id\n" + image_id + "\n", encoding="utf-8")
    return {
        "cache": cache,
        "image_path": image_path,
        "dish_mask_path": dish_path,
        "food_mask_path": food_path,
        "image_id": image_id,
    }


@pytest.mark.parametrize("backbone", (
    "convnext_tiny",
    "efficientnet_b3",
    "mobilenetv3_large_100",
))
def test_five_channel_backbone_keeps_rgb_and_zeros_mask_channels(backbone):
    model = create_5ch_backbone(backbone, pretrained=False, in_chans=5)
    conv = find_input_conv(model)
    assert conv.weight.shape[1] == 5
    stats = stem_channel_stats(model)
    assert stats["in_chans"] == 5
    assert stats["extra_is_zero"] is True
    x = torch.zeros(1, 5, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert y.ndim == 2


def test_five_channel_adapter_copies_known_rgb_weights(monkeypatch):
    import timm
    from nutrition_ml.models import backbone_adapt

    name = "efficientnet_b0"
    rgb = timm.create_model(name, pretrained=False, in_chans=3, num_classes=0)
    with torch.no_grad():
        find_input_conv(rgb).weight.fill_(0.25)
        if find_input_conv(rgb).bias is not None:
            find_input_conv(rgb).bias.fill_(0.1)

    real_create = backbone_adapt._create_timm

    def fake_create(model_name, *, pretrained, in_chans, img_size):
        if in_chans == 3:
            return rgb
        return real_create(model_name, pretrained=False, in_chans=in_chans, img_size=img_size)

    monkeypatch.setattr(backbone_adapt, "_create_timm", fake_create)
    adapted = create_5ch_backbone(name, pretrained=True, in_chans=5)
    conv = find_input_conv(adapted)
    assert conv.weight.shape[1] == 5
    assert torch.allclose(conv.weight[:, :3], torch.full_like(conv.weight[:, :3], 0.25))
    assert torch.count_nonzero(conv.weight[:, 3:]) == 0
    if conv.bias is not None:
        assert torch.allclose(conv.bias, torch.full_like(conv.bias, 0.1))


def test_crop_384_and_512_from_1024_cache(tmp_path):
    files = _write_1024_cache(tmp_path)
    for size in (384, 512):
        crop, geom = load_view(
            files["image_path"], files["dish_mask_path"], files["food_mask_path"],
            img_size=size, crop_pad=0.08, threshold=127,
        )
        assert crop.shape == (size, size, 5)
        assert crop.dtype == np.uint8
        assert geom.features.shape[0] == 14
        df = pd.DataFrame([{
            "image_id": files["image_id"],
            "dish_id": "DISH-1",
            "image_path": str(files["image_path"]),
            "dish_mask_path": str(files["dish_mask_path"]),
            "food_mask_path": str(files["food_mask_path"]),
            "food_class": "polo",
            "plate_type": "rice_gray_plate",
            "volume_ml": 300.0,
            "food_idx": 0,
            "plate_idx": 3,
            "split": "test",
        }])
        remapped = remap_manifest_to_cache(df, files["cache"])
        ds = MultiViewVolumeDataset(remapped, img_size=size, max_views=1, mode="single", use_cache=False)
        item = ds[0]
        assert tuple(item["images"].shape) == (1, 5, size, size)


def test_depth_backend_registry_and_custom_hf_id():
    names = list_registered_backends()
    assert names == ("dav2_small", "dav2_base", "dav2_large", "anydepth", "hf")
    assert resolve_hf_model_id("dav2_large") == DAV2_LARGE_ID
    assert resolve_hf_model_id("hf", model_id="org/custom-depth") == "org/custom-depth"
    assert cache_backend_name("depth-anything/Depth-Anything-V2-Large-hf") == (
        "depth-anything_Depth-Anything-V2-Large-hf"
    )
    small = build_backend("dav2_small", device="cpu")
    assert small.name == "dav2_small"
    large = build_backend("dav2_large", device="cpu", safe=True)
    assert large.name == "dav2_large"
    assert large.model_id == DAV2_LARGE_ID
    custom = build_backend("hf", device="cpu", model_id="org/custom-depth", safe=True)
    assert custom.model_id == "org/custom-depth"
    assert depth_cache_key("dav2_small", 640) == "dav2_small"
    assert depth_cache_key("dav2_base", 1024) == "dav2_base_1024"
    with pytest.raises(ValueError, match="unknown depth backend"):
        build_backend("not-a-backend", device="cpu")


def test_gradient_accumulation_steps_optimizer_every_n_batches():
    cfg = load_config(V4_CONFIG)
    classes = class_space(cfg)
    model = FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=48, pretrained=False,
        embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0,
        class_dropout=0.0, backbone="mobilenetv3_small_100",
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    batches = []
    for _ in range(4):
        batches.append({
            "images": torch.randint(0, 255, (2, 1, 5, 32, 32)).float(),
            "geo": torch.zeros(2, 1, 48),
            "food_idx": torch.zeros(2, 1, dtype=torch.int64),
            "plate_idx": torch.zeros(2, 1, dtype=torch.int64),
            "view_mask": torch.ones(2, 1),
            "volume_ml": torch.tensor([200.0, 180.0]),
            "food_target": torch.zeros(2, dtype=torch.int64),
            "plate_target": torch.zeros(2, dtype=torch.int64),
        })
    before = [p.detach().clone() for p in model.parameters()]
    result = train_one_epoch_accum(
        model, batches, optimizer=opt, scaler=scaler, device=torch.device("cpu"),
        amp=False, grad_accum=2, volume_scale=250.0, tcfg=cfg.train,
    )
    assert result["n_batches"] == 4
    assert result["optimizer_steps"] == 2
    assert optimizer_steps_for_epoch(4, 2) == 2
    assert optimizer_steps_for_epoch(5, 2) == 3
    changed = any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert changed


def test_paired_sign_wilcoxon_and_bootstrap_are_deterministic():
    # Candidate abs errors are strictly smaller on 8 of 10 dishes.
    baseline = pd.DataFrame({
        "dish_id": [f"D{i}" for i in range(10)],
        "true_vol1_ml": [100.0] * 10,
        "pred_ml": [130.0, 128.0, 126.0, 124.0, 122.0, 90.0, 88.0, 140.0, 110.0, 105.0],
    })
    candidate = pd.DataFrame({
        "dish_id": [f"D{i}" for i in range(10)],
        "true_vol1_ml": [100.0] * 10,
        "pred_ml": [110.0, 109.0, 108.0, 107.0, 106.0, 95.0, 94.0, 120.0, 108.0, 130.0],
    })
    stats = paired_dish_comparison(baseline, candidate, seed=42, n_boot=500)
    assert stats["n_dishes"] == 10
    assert stats["n_candidate_better"] == 9
    assert stats["n_candidate_worse"] == 1
    assert stats["mean_abs_err_diff_ml"] < 0
    assert stats["boot95_lo_ml"] <= stats["boot95_hi_ml"]
    assert 0.0 <= stats["sign_test_p_two_sided"] <= 1.0
    assert 0.0 <= stats["wilcoxon_p_two_sided"] <= 1.0
    again = paired_dish_comparison(baseline, candidate, seed=42, n_boot=500)
    assert again["boot95_lo_ml"] == pytest.approx(stats["boot95_lo_ml"])
    assert again["boot95_hi_ml"] == pytest.approx(stats["boot95_hi_ml"])

    diffs = [-3.0, -2.0, -1.0, -4.0, 0.5]
    signs = sign_test_two_sided(diffs)
    assert signs["n_candidate_better"] == 4
    assert signs["n_candidate_worse"] == 1
    # Two-sided binomial: 4 better / 1 worse.
    assert signs["sign_test_p_two_sided"] == pytest.approx(0.375)
    p = wilcoxon_signed_rank_p(diffs)
    assert np.isfinite(p)


def test_grouped_cv_keeps_ab_batch_pairs_together():
    splits = load_splits(SPLITS)
    assert_batch_groups_unsplit(splits)
    pairs = splits[splits["dish_id"].str.contains(r"[ab]$", regex=True)]
    if not pairs.empty:
        for group, part in pairs.groupby("batch_group"):
            assert part["cv_fold"].nunique() == 1, group
    train_ids, held_ids = fold_dish_ids(splits, 0)
    assert train_ids and held_ids
    assert set(train_ids).isdisjoint(held_ids)


def test_exp014_and_exp015_smoke_cli(tmp_path):
    out14 = tmp_path / "exp014"
    run_exp014(["--mode", "smoke", "--device", "cpu", "--seed", "42", "--out-dir", str(out14)])
    status = (out14 / "logs" / "smoke_status.json").read_text(encoding="utf-8")
    assert "dav2_large" in status
    out15 = tmp_path / "exp015"
    run_dir = tmp_path / "run15"
    run_exp015([
        "--mode", "smoke", "--device", "cpu", "--seed", "42",
        "--out-dir", str(out15), "--run-dir", str(run_dir),
        "--config", str(V4_CONFIG), "--crop-size", "64",
        "--backbone", "mobilenetv3_large_100",
    ])
    smoke = (out15 / "logs" / "smoke_status.json").read_text(encoding="utf-8")
    assert "n_geo" in smoke
    assert (run_dir / "smoke_best.pt").is_file()
    ckpt = torch.load(run_dir / "smoke_best.pt", map_location="cpu", weights_only=False)
    assert ckpt["img_size"] == 64
    assert ckpt["model_kwargs"]["n_geo"] == 48


def test_v1_and_exp011_checkpoint_contract_still_loads(tmp_path):
    cfg = load_config(ML_ROOT / "configs" / "volume_v3_ruler_depth.yaml")
    classes = class_space(cfg)
    model = FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=48, pretrained=False,
        embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0,
        class_dropout=0.0, backbone="mobilenetv3_small_100",
    )
    path = tmp_path / "exp011_compat.pt"
    save_ckpt(path, model, cfg, classes, epoch=0, metrics={})
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["img_size"] == 224
    loaded = FastMultiViewVolumeNet(pretrained=False, **ckpt["model_kwargs"])
    loaded.load_state_dict(ckpt["model"])
    loaded.eval()
    images = torch.zeros(1, 1, 5, 32, 32)
    geo = torch.zeros(1, 1, 48)
    food_idx = torch.zeros(1, 1, dtype=torch.int64)
    plate_idx = torch.zeros(1, 1, dtype=torch.int64)
    view_mask = torch.ones(1, 1)
    with torch.no_grad():
        volume, *_ = loaded(images, geo, food_idx, plate_idx, view_mask)
    assert torch.isfinite(volume).all()
