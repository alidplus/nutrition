"""EXP-011 ruler+depth Stage 2: 48-d features, n_geo compatibility, ONNX guard, diagnostics."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from nutrition_ml.config import class_space, load_config
from nutrition_ml.depth_features import DEPTH_FEATURE_NAMES, extract_depth_features, save_depth_map
from nutrition_ml.eval_baselines import PRIVATE_COLUMNS, assert_no_private_columns, stage2_onnx_parity_skip_reason
from nutrition_ml.exp010_depth import _model_vector as exp010_model_vector
from nutrition_ml.geometry import FEATURE_NAMES, N_GEO
from nutrition_ml.models.volume_net import FastMultiViewVolumeNet
from nutrition_ml.plate_ruler import METRIC_FEATURE_NAMES, extract_metric_features
from nutrition_ml.train_volume import geo_feature_names, n_geo_for, save_ckpt, use_plate_ruler

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
DISHES = ML_ROOT / "data_manifest" / "dishes.csv"
SPLITS = ML_ROOT / "data_manifest" / "splits.csv"
V3_CONFIG = ML_ROOT / "configs" / "volume_v3_ruler_depth.yaml"
DIAG_SCRIPT = ML_ROOT / "scripts" / "experiments" / "diagnose_ghormeh_and_vol3.py"
EXP009_PER_DISH = REPO_ROOT / "report" / "experiments" / "EXP-009_plate_metric_ruler" / "data" / "tabular_ablation_per_dish.csv"
EXP010_PER_DISH = REPO_ROOT / "report" / "experiments" / "EXP-010_depth_height_features" / "data" / "depth_ablation_per_dish.csv"


def _load_diag():
    spec = importlib.util.spec_from_file_location("diagnose_ghormeh_and_vol3", DIAG_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["diagnose_ghormeh_and_vol3"] = mod
    spec.loader.exec_module(mod)
    return mod


def _circle_masks(size=128, dish_r=48, food_r=22):
    dish = np.zeros((size, size), np.uint8)
    food = np.zeros((size, size), np.uint8)
    cv2.circle(dish, (size // 2, size // 2), dish_r, 255, thickness=-1)
    cv2.circle(food, (size // 2, size // 2), food_r, 255, thickness=-1)
    return dish, food


def _tilted_plane(size=128, a=0.04, b=-0.02, c=10.0):
    ys, xs = np.mgrid[0:size, 0:size]
    return (a * xs + b * ys + c).astype(np.float32)


def _container():
    return {
        "container_id": "stew_black_bowl",
        "container_diameter_mm": 149.0,
        "container_inner_depth_mm": 47.0,
        "container_outer_height_mm": 55.0,
        "container_hollow_arc_mm": 190.0,
        "container_outer_bottom_diameter_mm": 65.0,
        "container_rim_thickness_mm": 2.0,
    }


class _FakeOnnxInput:
    def __init__(self, name: str, shape):
        self.name = name
        self.shape = shape


class _FakeOnnxSession:
    def __init__(self, geo_dim):
        self._geo_dim = geo_dim

    def get_inputs(self):
        return [
            _FakeOnnxInput("images", ["batch", "views", 5, 224, 224]),
            _FakeOnnxInput("geo", ["batch", "views", self._geo_dim]),
            _FakeOnnxInput("food_idx", ["batch", "views"]),
            _FakeOnnxInput("plate_idx", ["batch", "views"]),
            _FakeOnnxInput("view_mask", ["batch", "views"]),
        ]


def test_ruler_depth_feature_vector_is_48_and_matches_exp010_order():
    from nutrition_ml.exp011_neural_ruler_depth import (
        N_GEO_RULER_DEPTH,
        RULER_DEPTH_FEATURE_NAMES,
        concat_geo_ruler_depth,
    )
    from nutrition_ml.geometry import extract_geometry

    dish, food = _circle_masks()
    geo = extract_geometry(dish, food).features.astype(np.float32)
    metric, _, metric_debug = extract_metric_features(dish, food, _container())
    depth_map = _tilted_plane()
    depth_map[food > 0] = depth_map[food > 0] + 1.5
    depth, names, _ = extract_depth_features(
        depth_map, dish, food, output_kind="depth",
        px_per_mm=metric_debug.get("px_per_mm"),
        food_area_cm2_deproj=metric_debug.get("food_area_cm2_deproj"),
        container_inner_depth_mm=metric_debug.get("container_inner_depth_mm"),
        camera_elevation_sin=metric_debug.get("camera_elevation_sin"),
        camera_elevation_cos=metric_debug.get("camera_elevation_cos"),
    )
    vec = concat_geo_ruler_depth(geo, metric, depth)
    exp010 = exp010_model_vector(
        "geo14_plus_ruler_plus_depth_ridge", geo, metric, depth, "ghormeh", "stew_black_bowl",
    )
    assert N_GEO == 14
    assert len(METRIC_FEATURE_NAMES) == 21
    assert len(DEPTH_FEATURE_NAMES) == 13
    assert N_GEO_RULER_DEPTH == 48
    assert vec.shape == (48,)
    assert list(RULER_DEPTH_FEATURE_NAMES) == list(FEATURE_NAMES) + list(METRIC_FEATURE_NAMES) + list(DEPTH_FEATURE_NAMES)
    assert names == DEPTH_FEATURE_NAMES
    np.testing.assert_allclose(vec, exp010, rtol=0, atol=0)
    np.testing.assert_allclose(vec[:14], geo)
    np.testing.assert_allclose(vec[14:35], metric)
    np.testing.assert_allclose(vec[35:], depth)


def test_n_geo_backward_compatible_for_14_35_and_48(tmp_path):
    from nutrition_ml.train_volume import use_depth_features

    cfg14 = load_config()
    cfg35 = load_config(overrides=["volume.use_plate_ruler=true"])
    cfg48 = load_config(V3_CONFIG)
    classes = class_space(cfg48)

    assert use_plate_ruler(cfg14) is False
    assert use_depth_features(cfg14) is False
    assert n_geo_for(cfg14) == 14
    assert geo_feature_names(cfg14) == list(FEATURE_NAMES)

    assert use_plate_ruler(cfg35) is True
    assert use_depth_features(cfg35) is False
    assert n_geo_for(cfg35) == 35
    assert geo_feature_names(cfg35) == list(FEATURE_NAMES) + list(METRIC_FEATURE_NAMES)

    assert use_plate_ruler(cfg48) is True
    assert use_depth_features(cfg48) is True
    assert n_geo_for(cfg48) == 48
    assert geo_feature_names(cfg48) == list(FEATURE_NAMES) + list(METRIC_FEATURE_NAMES) + list(DEPTH_FEATURE_NAMES)
    assert str(cfg48.volume.target) == "vol1_visual_ml"
    assert int(cfg48.seed) == 42

    for n_geo, cfg in ((14, cfg14), (35, cfg35), (48, cfg48)):
        model = FastMultiViewVolumeNet(
            n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=n_geo, pretrained=False,
            embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0, class_dropout=0.0,
        )
        path = tmp_path / f"n{n_geo}.pt"
        save_ckpt(path, model, cfg, classes, epoch=0, metrics={})
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        assert ckpt["model_kwargs"]["n_geo"] == n_geo
        assert len(ckpt["feature_names"]) == n_geo
        assert len(ckpt["geo_mean"]) == n_geo
        model.eval()
        images = torch.zeros(1, 1, 5, 32, 32)
        geo = torch.zeros(1, 1, n_geo)
        food_idx = torch.zeros(1, 1, dtype=torch.int64)
        plate_idx = torch.zeros(1, 1, dtype=torch.int64)
        view_mask = torch.ones(1, 1)
        with torch.no_grad():
            volume, *_ = model(images, geo, food_idx, plate_idx, view_mask)
        assert volume.shape == (1,)
        assert torch.isfinite(volume).all()


def test_dataset_appends_depth_features_only_when_enabled(tmp_path):
    from nutrition_ml.data.dataset import MultiViewVolumeDataset
    from nutrition_ml.geometry import extract_geometry

    dish, food = _circle_masks(size=64, dish_r=24, food_r=10)
    rgb = np.full((64, 64, 3), 80, np.uint8)
    image_path = tmp_path / "img.jpg"
    dish_path = tmp_path / "dish.png"
    food_path = tmp_path / "food.png"
    cv2.imwrite(str(image_path), rgb)
    cv2.imwrite(str(dish_path), dish)
    cv2.imwrite(str(food_path), food)
    image_id = "GHORMEH-3__synth"
    depth_root = tmp_path / "depth"
    depth_map = _tilted_plane(size=64)
    save_depth_map(depth_root / "dav2_small" / f"{image_id}.npy", depth_map, output_kind="depth", backend="dav2_small")

    df = pd.DataFrame([{
        "image_id": image_id,
        "dish_id": "GHORMEH-3",
        "image_path": str(image_path),
        "dish_mask_path": str(dish_path),
        "food_mask_path": str(food_path),
        "food_class": "ghormeh",
        "plate_type": "stew_black_bowl",
        "volume_ml": 140.0,
        "food_idx": 1,
        "plate_idx": 2,
        "split": "test",
    }])
    ds14 = MultiViewVolumeDataset(df, img_size=32, max_views=1, mode="single", use_cache=False)
    ds35 = MultiViewVolumeDataset(
        df, img_size=32, max_views=1, mode="single", use_cache=False,
        use_plate_ruler=True, dishes_csv=DISHES,
    )
    ds48 = MultiViewVolumeDataset(
        df, img_size=32, max_views=1, mode="single", use_cache=False,
        use_plate_ruler=True, dishes_csv=DISHES,
        use_depth_features=True, depth_cache=depth_root, depth_backend="dav2_small",
    )
    assert ds14.n_geo == 14
    assert ds35.n_geo == 35
    assert ds48.n_geo == 48
    _, f14 = ds14.view(0)
    _, f35 = ds35.view(0)
    _, f48 = ds48.view(0)
    geo = extract_geometry(dish, food).features.astype(np.float32)
    # Crop path uses load_view; compare only the concatenated widths and the geo prefix length.
    assert f14.shape == (14,)
    assert f35.shape == (35,)
    assert f48.shape == (48,)
    np.testing.assert_allclose(f35[:14], f14)
    np.testing.assert_allclose(f48[:35], f35)
    assert np.isfinite(f48).all()
    assert geo.shape == (14,)


def test_onnx_parity_guard_catches_n_geo_48_width_mismatch(tmp_path):
    from nutrition_ml.exp011_neural_ruler_depth import (
        N_GEO_RULER_DEPTH,
        onnx_n_geo_mismatch_reason,
        run_onnx_parity_guard,
    )
    from nutrition_ml.export import check_parity, export_onnx

    assert N_GEO_RULER_DEPTH == 48
    mismatch = onnx_n_geo_mismatch_reason(_FakeOnnxSession(35), expected_n_geo=48)
    assert mismatch is not None
    assert "48" in mismatch
    assert "35" in mismatch
    assert onnx_n_geo_mismatch_reason(_FakeOnnxSession(48), expected_n_geo=48) is None
    assert onnx_n_geo_mismatch_reason(_FakeOnnxSession(14), expected_n_geo=14) is None

    # Existing EXP-009 guard still treats 14 vs 35 as a skip, and 48 vs 35 as a dim mismatch.
    skip_35_vs_14 = stage2_onnx_parity_skip_reason(_FakeOnnxSession(14), n_geo=35, use_plate_ruler=True)
    assert skip_35_vs_14 is not None
    skip_48_vs_35 = stage2_onnx_parity_skip_reason(_FakeOnnxSession(35), n_geo=48, use_plate_ruler=True)
    assert skip_48_vs_35 is not None
    assert "ONNX geo dim 35" in skip_48_vs_35
    assert "checkpoint n_geo 48" in skip_48_vs_35

    cfg = load_config(V3_CONFIG)
    classes = class_space(cfg)
    model = FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=48, pretrained=False,
        embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0, class_dropout=0.0,
        backbone="mobilenetv3_small_100",
    )
    onnx_path = tmp_path / "volume_n48.onnx"
    export_onnx(model, onnx_path, img_size=32, opset=17)
    report = run_onnx_parity_guard(model, onnx_path, expected_n_geo=48, img_size=32)
    assert report["n_geo"] == 48
    assert report["onnx_geo_dim"] == 48
    assert report["max_abs_diff"] < 1e-3
    parity = check_parity(model, onnx_path, img_size=32, shapes=((1, 1),))
    assert parity[0]["max_abs_diff"]["volume_ml"] < 1e-3

    with pytest.raises(ValueError, match="n_geo"):
        run_onnx_parity_guard(model, onnx_path, expected_n_geo=35, img_size=32)


def test_smoke_mode_runs_on_cpu_without_laptop_cache(tmp_path):
    from nutrition_ml.exp011_neural_ruler_depth import run

    out = tmp_path / "exp011"
    run_dir = tmp_path / "runs"
    args = [
        "--mode", "smoke",
        "--device", "cpu",
        "--seed", "42",
        "--out-dir", str(out),
        "--run-dir", str(run_dir),
        "--config", str(V3_CONFIG),
    ]
    written = run(args)
    assert Path(written).is_dir()
    status = (out / "logs" / "smoke_status.json").read_text(encoding="utf-8")
    assert "n_geo" in status
    assert "48" in status
    assert (run_dir / "smoke_best.pt").is_file() or any(run_dir.glob("*.pt"))


def _synthetic_dishes() -> pd.DataFrame:
    rows = []
    # Train ghormeh cluster around 220 mL visual / 180 g; test dishes are the small overpredicted ones.
    specs = [
        ("GHORMEH-1", "ghormeh", "stew_gray_plate", 150, 220, 180, "train", "self_cooked"),
        ("GHORMEH-2", "ghormeh", "stew_pink_plate", 150, 230, 185, "train", "self_cooked"),
        ("GHORMEH-6", "ghormeh", "stew_black_bowl", 175, 250, 190, "train", "other_person"),
        ("GHORMEH-3", "ghormeh", "stew_black_bowl", 150, 140, 140, "test", "self_cooked"),
        ("GHORMEH-5", "ghormeh", "stew_pink_plate", 175, 160, 160, "test", "self_cooked"),
        ("POLO-1", "polo", "rice_gray_plate", 200, 300, 180, "train", "self_cooked"),
        ("POLO-2", "polo", "rice_pink_plate", 210, 320, 190, "train", "self_cooked"),
        ("POLO-3", "polo", "rice_black_plate", 150, 270, 110, "test", "self_cooked"),
        ("GHEIMEH-4a", "gheymeh", "stew_gray_plate", 175, 110, 115, "train", "self_cooked"),
        ("GHEIMEH-1", "gheymeh", "stew_pink_plate", 200, 240, 200, "train", "self_cooked"),
        ("GHEIMEH-2", "gheymeh", "stew_black_bowl", 210, 250, 205, "val", "self_cooked"),
        ("GHORMEH-4", "ghormeh", "stew_gray_plate", 175, 170, 115, "train", "self_cooked"),
        ("ESTAMBOLI-19", "estamboli", "rice_gray_plate", 300, 420, 220, "train", "self_cooked"),
        ("ESTAMBOLI-1", "estamboli", "rice_gray_plate", 150, 220, 130, "train", "self_cooked"),
        ("ESTAMBOLI-2", "estamboli", "rice_pink_plate", 160, 240, 140, "val", "self_cooked"),
    ]
    for dish_id, food, plate, weight, vol1, vol3, split, source in specs:
        rows.append({
            "dish_id": dish_id,
            "food_id": food,
            "food_class": food,
            "container": plate,
            "plate_type": plate,
            "weight_g": weight,
            "vol1_visual_ml": vol1,
            "vol3_real_ml": vol3,
            "ratio_vol3_over_vol1": vol3 / vol1,
            "source": source,
            "note": "private-note",
            "image_path": "/secret/photo.jpg",
            "fixed_split": split,
            "split": split,
        })
    return pd.DataFrame(rows)


def test_privacy_columns_are_stripped_and_cooker_is_mapped():
    diag = _load_diag()
    raw = _synthetic_dishes()
    cleaned = diag.strip_private_columns(raw)
    assert_no_private_columns(cleaned)
    assert "source" not in cleaned.columns
    assert "note" not in cleaned.columns
    assert "image_path" not in cleaned.columns
    mapped = diag.map_cooker_label("self_cooked")
    assert mapped == "self-cooked"
    assert diag.map_cooker_label("other_person") == "other person"
    assert diag.map_cooker_label("myself") == "self-cooked"
    public = diag.public_diagnostic_frame(raw)
    assert "source" not in public.columns
    if "cooker" in public.columns:
        assert set(public["cooker"].dropna().unique()) <= {"self-cooked", "other person"}
    leaked = set(c.lower() for c in public.columns) & set(PRIVATE_COLUMNS)
    assert leaked == set()


def test_ghormeh_bias_breakdown_uses_dish_plate_volume_weight_and_depth():
    diag = _load_diag()
    dishes = _synthetic_dishes()
    per_dish = pd.DataFrame([
        {"model": "geo14_plus_ruler_plus_depth_ridge", "dish_id": "GHORMEH-3", "food_class": "ghormeh",
         "plate_type": "stew_black_bowl", "true_vol1_ml": 140.0, "pred_ml": 183.9, "err_ml": 43.9,
         "eval_unit": "dish", "view_mode": "primary_evenly_spaced", "volume_kind": "vol1_visual_ml"},
        {"model": "geo14_plus_ruler_plus_depth_ridge", "dish_id": "GHORMEH-5", "food_class": "ghormeh",
         "plate_type": "stew_pink_plate", "true_vol1_ml": 160.0, "pred_ml": 191.4, "err_ml": 31.4,
         "eval_unit": "dish", "view_mode": "primary_evenly_spaced", "volume_kind": "vol1_visual_ml"},
        {"model": "geo14_plus_ruler_ridge", "dish_id": "GHORMEH-3", "food_class": "ghormeh",
         "plate_type": "stew_black_bowl", "true_vol1_ml": 140.0, "pred_ml": 185.5, "err_ml": 45.5,
         "eval_unit": "dish", "view_mode": "primary_evenly_spaced", "volume_kind": "vol1_visual_ml"},
    ])
    depth_stats = pd.DataFrame([
        {"dish_id": "GHORMEH-1", "depth_h_neg_frac": 0.96, "depth_h_median": -0.90, "depth_h_rim_to_center": 0.12},
        {"dish_id": "GHORMEH-3", "depth_h_neg_frac": 0.99, "depth_h_median": -1.10, "depth_h_rim_to_center": 0.05},
        {"dish_id": "GHORMEH-5", "depth_h_neg_frac": 0.97, "depth_h_median": -0.95, "depth_h_rim_to_center": 0.08},
    ])
    breakdown = diag.ghormeh_bias_breakdown(dishes, per_dish, depth_stats=depth_stats)
    assert set(breakdown["dish_id"]) >= {"GHORMEH-3", "GHORMEH-5"}
    row3 = breakdown[breakdown["dish_id"] == "GHORMEH-3"].iloc[0]
    assert row3["true_vol1_ml"] == 140.0
    assert row3["weight_g"] == 150
    assert row3["plate_type"] == "stew_black_bowl"
    assert row3["depth_h_neg_frac"] == pytest.approx(0.99)
    assert "source" not in breakdown.columns
    dist = diag.ghormeh_train_test_distribution(dishes)
    assert set(dist["split"]) >= {"train", "test"}
    train_mean = float(dist.loc[dist["split"] == "train", "vol1_visual_ml"].mean())
    test_mean = float(dist.loc[dist["split"] == "test", "vol1_visual_ml"].mean())
    assert test_mean < train_mean


def test_vol3_ratio_fit_is_train_only_and_compares_three_estimators():
    diag = _load_diag()
    dishes = _synthetic_dishes()
    fitted = diag.fit_vol3_ratios_train_only(dishes, split_col="split")
    # Poison the test ratios; a leaked fit would move.
    leaked = dishes.copy()
    leaked.loc[leaked["split"] == "test", "vol3_real_ml"] = 999.0
    leaked.loc[leaked["split"] == "test", "ratio_vol3_over_vol1"] = 999.0 / leaked.loc[leaked["split"] == "test", "vol1_visual_ml"]
    fitted_leaky_input = diag.fit_vol3_ratios_train_only(leaked, split_col="split")
    foods = set(fitted["food_class"])
    assert "ghormeh" in foods
    for food in foods:
        a = fitted[fitted["food_class"] == food].iloc[0]
        b = fitted_leaky_input[fitted_leaky_input["food_class"] == food].iloc[0]
        assert a["median_ratio"] == pytest.approx(b["median_ratio"])
        assert a["ratio_of_means"] == pytest.approx(b["ratio_of_means"])
        assert a["ols_zero_intercept_slope"] == pytest.approx(b["ols_zero_intercept_slope"])
        assert a["fit_split"] == "train"
        assert {"median_ratio", "ratio_of_means", "ols_zero_intercept_slope"} <= set(fitted.columns)

    ghormeh_train = dishes[(dishes["food_class"] == "ghormeh") & (dishes["split"] == "train")]
    expected_median = float((ghormeh_train["vol3_real_ml"] / ghormeh_train["vol1_visual_ml"]).median())
    got = float(fitted.loc[fitted["food_class"] == "ghormeh", "median_ratio"].iloc[0])
    assert got == pytest.approx(expected_median)

    eval_rows = diag.evaluate_vol3_conversion(
        dishes, fitted, splits=("val", "test"), estimator="median_ratio", vol1_source="oracle",
    )
    assert set(eval_rows["eval_split"]) <= {"val", "test"}
    assert (eval_rows["volume_kind"] == "vol3_real_ml").all()
    assert eval_rows["mae_ml"].notna().all()

    preds = pd.DataFrame([
        {"dish_id": "POLO-3", "food_class": "polo", "pred_ml": 250.0, "true_vol1_ml": 270.0,
         "model": "geo14_plus_ruler_plus_depth_ridge"},
        {"dish_id": "GHORMEH-3", "food_class": "ghormeh", "pred_ml": 184.0, "true_vol1_ml": 140.0,
         "model": "geo14_plus_ruler_plus_depth_ridge"},
        {"dish_id": "GHORMEH-5", "food_class": "ghormeh", "pred_ml": 191.0, "true_vol1_ml": 160.0,
         "model": "geo14_plus_ruler_plus_depth_ridge"},
    ])
    from_pred = diag.evaluate_vol3_conversion(
        dishes, fitted, splits=("test",), estimator="ols_zero_intercept_slope",
        vol1_source="exp010_ridge", predictions=preds,
    )
    assert (from_pred["vol1_source"] == "exp010_ridge").all()
    assert from_pred["n"].min() >= 1


def test_outlier_zscores_flag_named_dishes_without_removing_them():
    diag = _load_diag()
    dishes = _synthetic_dishes()
    flagged = diag.flag_manifest_outliers(
        dishes, dish_ids=("GHEIMEH-4a", "GHORMEH-4", "ESTAMBOLI-19", "POLO-3"),
    )
    assert set(flagged["dish_id"]) == {"GHEIMEH-4a", "GHORMEH-4", "ESTAMBOLI-19", "POLO-3"}
    assert (flagged["removed"] == 0).all()
    assert "z_vol1_over_weight" in flagged.columns or "z_vol_over_weight" in flagged.columns
    assert flagged["z_vol1"].notna().all() or flagged.filter(like="z_").notna().any().any()
    # Original table still contains every dish.
    assert set(dishes["dish_id"]) >= set(flagged["dish_id"])


def test_missing_vol3_column_is_handled_and_cli_manifest_override(tmp_path):
    diag = _load_diag()
    stripped = _synthetic_dishes().drop(columns=["vol3_real_ml", "ratio_vol3_over_vol1"])
    path = tmp_path / "dishes_no_vol3.csv"
    stripped.to_csv(path, index=False)
    loaded = diag.load_dishes_table(path)
    assert "vol1_visual_ml" in loaded.columns
    status = diag.vol3_availability(loaded)
    assert status["vol3_present"] is False
    fitted = diag.fit_vol3_ratios_train_only(loaded, split_col="split")
    assert fitted.empty or fitted["status"].eq("missing_vol3").all()

    out = tmp_path / "diag_out"
    rc = diag.main([
        "--manifest", str(path),
        "--splits", str(SPLITS),
        "--out-dir", str(out),
        "--exp009-per-dish", str(EXP009_PER_DISH),
        "--exp010-per-dish", str(EXP010_PER_DISH),
    ])
    assert rc == 0
    written = list(out.rglob("*.csv")) + list(out.rglob("*.json"))
    assert written
    for csv_path in out.rglob("*.csv"):
        frame = pd.read_csv(csv_path)
        assert_no_private_columns(frame)
        assert "source" not in frame.columns
        assert "note" not in frame.columns


def test_ghormeh4_excluded_from_vol3_fit_but_kept_for_vol1_and_segmentation():
    """GHORMEH-4 use_for_volume_real=0.

    Reason (Ali, 2026-12-22; D-055): vol3/vol1 ratio 0.6765 vs 0.93-1.03 for all
    other ghormeh dishes; raw vol3=115 kept intact. exclude_reason stays empty
    because loaders in ml/src and ml/scripts do not drop dishes from a non-empty
    exclude_reason. Segmentation and vol1 flags stay on.
    """
    diag = _load_diag()
    dishes = diag.attach_splits(diag.load_dishes_table(DISHES), pd.read_csv(SPLITS))
    row = dishes[dishes["dish_id"] == "GHORMEH-4"].iloc[0]
    assert float(row["vol1_visual_ml"]) == 170.0
    assert float(row["vol3_real_ml"]) == 115.0
    assert float(row["ratio_vol3_over_vol1"]) == pytest.approx(0.6765)
    assert int(row["excluded"]) == 0
    assert str(row.get("exclude_reason", "")).strip() in {"", "nan"}
    assert int(row["use_for_segmentation"]) == 1
    assert int(row["use_for_volume_visual"]) == 1
    assert int(row["use_for_volume_real"]) == 0

    fitted = diag.fit_vol3_ratios_train_only(dishes, split_col="split")
    ghormeh = fitted[fitted["food_class"] == "ghormeh"].iloc[0]
    train_real = dishes[
        (dishes["food_class"] == "ghormeh")
        & (dishes["split"] == "train")
        & (pd.to_numeric(dishes["use_for_volume_real"], errors="coerce") == 1)
        & (dishes["vol1_visual_ml"] > 0)
        & dishes["vol3_real_ml"].notna()
    ]
    assert "GHORMEH-4" not in set(train_real["dish_id"])
    assert int(ghormeh["n_train"]) == int(len(train_real))
    expected_median = float((train_real["vol3_real_ml"] / train_real["vol1_visual_ml"]).median())
    assert float(ghormeh["median_ratio"]) == pytest.approx(expected_median)

    leaked = dishes.copy()
    leaked.loc[leaked["dish_id"] == "GHORMEH-4", "vol3_real_ml"] = 999.0
    fitted_poisoned = diag.fit_vol3_ratios_train_only(leaked, split_col="split")
    poisoned = fitted_poisoned[fitted_poisoned["food_class"] == "ghormeh"].iloc[0]
    assert float(poisoned["median_ratio"]) == pytest.approx(float(ghormeh["median_ratio"]))
    assert int(poisoned["n_train"]) == int(ghormeh["n_train"])

    eval_rows = diag.evaluate_vol3_conversion(
        dishes, fitted, splits=("val", "test"), estimator="median_ratio", vol1_source="oracle",
    )
    assert eval_rows["n"].min() >= 1
    # GHORMEH-4 is a train dish, so val/test n is unchanged by the vol3 flag; the
    # filter still drops any val/test row whose use_for_volume_real is 0.
    flagged = dishes.copy()
    flagged.loc[flagged["dish_id"] == "GHORMEH-3", "use_for_volume_real"] = 0
    dropped = diag.evaluate_vol3_conversion(
        flagged, fitted, splits=("test",), estimator="median_ratio", vol1_source="oracle",
    )
    kept = diag.evaluate_vol3_conversion(
        dishes, fitted, splits=("test",), estimator="median_ratio", vol1_source="oracle",
    )
    assert int(dropped["n"].iloc[0]) == int(kept["n"].iloc[0]) - 1


def test_repo_dishes_csv_contains_vol3_and_committed_prediction_tables():
    diag = _load_diag()
    dishes = diag.load_dishes_table(DISHES)
    status = diag.vol3_availability(dishes)
    assert status["vol3_present"] is True
    assert EXP009_PER_DISH.is_file()
    assert EXP010_PER_DISH.is_file()
    exp010 = pd.read_csv(EXP010_PER_DISH)
    ghormeh = exp010[
        (exp010["model"] == "geo14_plus_ruler_plus_depth_ridge")
        & (exp010["food_class"] == "ghormeh")
    ]
    assert set(ghormeh["dish_id"]) >= {"GHORMEH-3", "GHORMEH-5"}
