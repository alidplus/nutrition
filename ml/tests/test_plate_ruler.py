"""EXP-009 plate-ruler geometry, backward compatibility, scaler leakage, privacy."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from nutrition_ml.config import class_space, load_config
from nutrition_ml.eval_baselines import PRIVATE_COLUMNS, assert_no_private_columns
from nutrition_ml.exp009_plate_ruler import write_exp009_csv
from nutrition_ml.geometry import FEATURE_NAMES, N_GEO, extract_geometry
from nutrition_ml.models.volume_net import FastMultiViewVolumeNet
from nutrition_ml.plate_ruler import (
    METRIC_FEATURE_NAMES,
    camera_elevation_deg,
    container_geometry_table,
    extract_metric_features,
    fit_train_scaler,
    frustum_capacity_ml,
    load_container_tables,
    plate_rim_ellipse,
)
from nutrition_ml.train_volume import geo_feature_names, n_geo_for, save_ckpt, use_plate_ruler

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "report"
sys.path.insert(0, str(SCRIPTS))
from exp009_figures import generate_figures  # noqa: E402

DISHES = Path(__file__).resolve().parents[1] / "data_manifest" / "dishes.csv"


def _circle_masks(size=256, dish_r=80, food_r=40, cy=None, food_dy=0):
    img = np.zeros((size, size), np.uint8)
    dish = img.copy()
    food = img.copy()
    c = size // 2 if cy is None else cy
    cv2.circle(dish, (size // 2, c), dish_r, 255, thickness=-1)
    cv2.circle(food, (size // 2, c + food_dy), food_r, 255, thickness=-1)
    return dish, food


def _ellipse_masks(size=320, major=200, ratio=1.0, food_scale=0.45):
    dish = np.zeros((size, size), np.uint8)
    food = np.zeros((size, size), np.uint8)
    center = (size // 2, size // 2)
    minor = max(int(round(major * ratio)), 4)
    cv2.ellipse(dish, center, (major // 2, minor // 2), 0, 0, 360, 255, thickness=-1)
    cv2.ellipse(food, center, (int(major * food_scale / 2), int(minor * food_scale / 2)), 0, 0, 360, 255, thickness=-1)
    return dish, food


def test_frustum_capacity_matches_formula():
    diameter, bottom, depth = 239.0, 141.0, 13.0
    radius, r = diameter / 2.0, bottom / 2.0
    expected = math.pi * depth / 3.0 * (radius ** 2 + radius * r + r ** 2) / 1000.0
    got = frustum_capacity_ml(diameter, bottom, depth)
    assert abs(got - expected) < 1e-9
    assert frustum_capacity_ml(0.0, 0.0, 0.0) == 0.0
    nan_safe = frustum_capacity_ml(float("nan"), 10.0, 10.0)
    assert np.isfinite(nan_safe) and nan_safe >= 0.0


def test_container_table_from_dishes_csv():
    by_container, by_dish = load_container_tables(DISHES)
    assert set(by_container) == {
        "stew_gray_plate", "stew_pink_plate", "stew_black_bowl",
        "rice_gray_plate", "rice_pink_plate", "rice_black_plate",
    }
    assert by_container["rice_gray_plate"].diameter_mm == 239.0
    assert by_container["rice_gray_plate"].rim_thickness_missing is True
    assert by_container["rice_gray_plate"].rim_thickness_mm == 0.0
    assert by_container["rice_black_plate"].rim_thickness_missing is False
    assert by_container["rice_black_plate"].rim_thickness_mm == 5.0
    assert "ESTAMBOLI-1" in by_dish
    table = container_geometry_table(DISHES)
    assert len(table) == 6
    assert (table["frustum_capacity_ml"] > 0).all()


def test_px_per_mm_recovery_on_circle():
    dish, food = _circle_masks(dish_r=100, food_r=40)
    container = {
        "container_id": "synth",
        "container_diameter_mm": 100.0,
        "container_inner_depth_mm": 20.0,
        "container_outer_height_mm": 24.0,
        "container_hollow_arc_mm": 110.0,
        "container_outer_bottom_diameter_mm": 60.0,
        "container_rim_thickness_mm": None,
    }
    feats, names, debug = extract_metric_features(dish, food, container)
    assert names == METRIC_FEATURE_NAMES
    assert feats.shape == (len(METRIC_FEATURE_NAMES),)
    # Circle diameter is ~200 px; 100 mm -> ~2 px/mm.
    assert abs(debug["px_per_mm"] - 2.0) < 0.15
    assert debug["rim_fit_fallback"] is False
    assert debug["camera_elevation_deg"] > 80.0


def test_arcsin_tilt_recovery_on_synthetic_ellipses():
    for angle in (20.0, 43.0, 63.0):
        ratio = math.sin(math.radians(angle))
        dish, food = _ellipse_masks(major=220, ratio=ratio)
        recovered = camera_elevation_deg(extract_geometry(dish, food).features[FEATURE_NAMES.index("dish_ellipse_ratio")])
        # Raster ellipses are a few degrees off; require the ranking and a modest absolute error.
        assert abs(recovered - angle) < 8.0
        container = {
            "container_id": "synth",
            "container_diameter_mm": 110.0,
            "container_inner_depth_mm": 15.0,
            "container_outer_height_mm": 20.0,
            "container_hollow_arc_mm": 120.0,
            "container_outer_bottom_diameter_mm": 70.0,
            "container_rim_thickness_mm": 0,
        }
        _, _, debug = extract_metric_features(dish, food, container)
        assert abs(debug["camera_elevation_deg"] - angle) < 8.0


def test_rim_fit_fallback_when_food_covers_rim():
    dish, _ = _circle_masks(dish_r=70, food_r=70)
    food = dish.copy()
    fit, fallback = plate_rim_ellipse(dish, food)
    assert fallback is True
    assert fit.ok
    container = {
        "container_id": "synth",
        "container_diameter_mm": 80.0,
        "container_inner_depth_mm": 12.0,
        "container_outer_height_mm": 16.0,
        "container_hollow_arc_mm": 90.0,
        "container_outer_bottom_diameter_mm": 50.0,
        "container_rim_thickness_mm": "",
    }
    _, _, debug = extract_metric_features(dish, food, container)
    assert debug["rim_fit_fallback"] is True


def test_food_stickout_positive_when_mound_rises_above_rim():
    dish = np.zeros((256, 256), np.uint8)
    food = np.zeros((256, 256), np.uint8)
    cv2.ellipse(dish, (128, 150), (90, 40), 0, 0, 360, 255, thickness=-1)
    cv2.ellipse(food, (128, 120), (50, 45), 0, 0, 360, 255, thickness=-1)
    container = {
        "container_id": "synth",
        "container_diameter_mm": 90.0,
        "container_inner_depth_mm": 13.0,
        "container_outer_height_mm": 20.0,
        "container_hollow_arc_mm": 100.0,
        "container_outer_bottom_diameter_mm": 55.0,
        "container_rim_thickness_mm": 0,
    }
    _, _, debug = extract_metric_features(dish, food, container)
    assert debug["food_stickout_mm"] > 0.0
    assert debug["vol_proxy_mound_ml"] > 0.0


def test_empty_and_zero_masks_are_safe():
    empty = np.zeros((64, 64), np.uint8)
    container = {
        "container_id": "synth",
        "container_diameter_mm": 0.0,
        "container_inner_depth_mm": 0.0,
        "container_outer_height_mm": 0.0,
        "container_hollow_arc_mm": 0.0,
        "container_outer_bottom_diameter_mm": 0.0,
        "container_rim_thickness_mm": None,
    }
    feats, _, debug = extract_metric_features(empty, empty, container)
    assert np.isfinite(feats).all()
    assert debug["px_per_mm"] == 0.0


def test_geometry_14_features_unchanged_and_v1_forward():
    dish, food = _circle_masks()
    geom = extract_geometry(dish, food)
    assert geom.features.shape == (N_GEO,)
    assert N_GEO == 14
    assert len(FEATURE_NAMES) == 14
    cfg = load_config()
    classes = class_space(cfg)
    assert use_plate_ruler(cfg) is False
    assert n_geo_for(cfg) == 14
    assert geo_feature_names(cfg) == list(FEATURE_NAMES)
    model = FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=N_GEO, pretrained=False,
        embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0, class_dropout=0.0,
    )
    model.eval()
    images = torch.zeros(1, 1, 5, 32, 32)
    geo = torch.from_numpy(geom.features).view(1, 1, N_GEO)
    food_idx = torch.zeros(1, 1, dtype=torch.int64)
    plate_idx = torch.zeros(1, 1, dtype=torch.int64)
    view_mask = torch.ones(1, 1)
    with torch.no_grad():
        volume, attn, food_logits, plate_logits = model(images, geo, food_idx, plate_idx, view_mask)
    assert volume.shape == (1,)
    assert torch.isfinite(volume).all()


def test_opt_in_checkpoint_records_plate_ruler(tmp_path):
    cfg = load_config(overrides=["volume.use_plate_ruler=true"])
    classes = class_space(cfg)
    n_geo = n_geo_for(cfg)
    assert n_geo == 14 + len(METRIC_FEATURE_NAMES)
    model = FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=n_geo, pretrained=False,
        embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0, class_dropout=0.0,
    )
    path = tmp_path / "best.pt"
    save_ckpt(path, model, cfg, classes, epoch=0, metrics={})
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["use_plate_ruler"] is True
    assert ckpt["feature_names"][:14] == list(FEATURE_NAMES)
    assert ckpt["feature_names"][14:] == list(METRIC_FEATURE_NAMES)
    assert len(ckpt["geo_mean"]) == n_geo
    assert ckpt["model_kwargs"]["n_geo"] == n_geo


def test_train_only_scaler_does_not_use_test_rows():
    rng = np.random.default_rng(0)
    train = rng.normal(loc=0.0, scale=1.0, size=(20, 4))
    test = rng.normal(loc=50.0, scale=1.0, size=(8, 4))
    mean, std = fit_train_scaler(train)
    leaked_mean, _ = fit_train_scaler(np.concatenate([train, test], axis=0))
    assert np.allclose(mean, train.mean(0), atol=1e-5)
    assert not np.allclose(mean, leaked_mean, atol=1e-3)
    z = (test - mean) / std
    assert np.isfinite(z).all()


def test_privacy_allowlist(tmp_path):
    df = pd.DataFrame([{
        "container": "rice_gray_plate",
        "container_diameter_mm": 239.0,
        "container_inner_depth_mm": 13.0,
        "container_outer_height_mm": 20.0,
        "container_hollow_arc_mm": 245.0,
        "container_outer_bottom_diameter_mm": 141.0,
        "container_rim_thickness_mm": 0.0,
        "rim_thickness_missing": 1,
        "frustum_capacity_ml": 376.76,
        "source_file": "ml/data_manifest/dishes.csv",
        "unit_length": "mm",
        "unit_capacity": "mL",
        "source": "home",
        "note": "secret",
        "image_path": "/private/photo.jpg",
    }])
    path = tmp_path / "container_dimensions_summary.csv"
    write_exp009_csv(path, df, [
        "container", "container_diameter_mm", "container_inner_depth_mm",
        "container_outer_height_mm", "container_hollow_arc_mm",
        "container_outer_bottom_diameter_mm", "container_rim_thickness_mm",
        "rim_thickness_missing", "frustum_capacity_ml", "source_file",
        "unit_length", "unit_capacity",
    ])
    out = pd.read_csv(path)
    assert_no_private_columns(out)
    assert "source" not in out.columns
    assert "note" not in out.columns
    assert "image_path" not in out.columns
    assert set(PRIVATE_COLUMNS) & set(out.columns) == set()


def test_audit_figures_from_container_csv(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    table = container_geometry_table(DISHES)
    table.to_csv(data / "container_dimensions_summary.csv", index=False)
    written = generate_figures(tmp_path)
    names = {p.name for p in written}
    assert "container_frustum_capacity.png" in names
    assert "container_frustum_capacity.svg" in names
    assert "plate_ruler_ablation_mae.png" not in names
