"""EXP-010 depth height features: synthetic geometry, sign convention, cache, privacy."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from nutrition_ml.depth_features import (
    DEPTH_FEATURE_NAMES,
    cache_path_for,
    extract_depth_features,
    load_depth_map,
    save_depth_map,
)
from nutrition_ml.eval_baselines import PRIVATE_COLUMNS, assert_no_private_columns
from nutrition_ml.exp010_depth import (
    TABULAR_MODELS,
    fit_ridge_train_only,
    run_tabular,
    write_exp010_csv,
)
from nutrition_ml.shortcut_test import fit_ridge

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "report"
sys.path.insert(0, str(SCRIPTS))
from exp010_figures import generate_figures  # noqa: E402


def _circle_masks(size=128, dish_r=48, food_r=22, cy=None):
    dish = np.zeros((size, size), np.uint8)
    food = np.zeros((size, size), np.uint8)
    c = size // 2 if cy is None else cy
    cv2.circle(dish, (size // 2, c), dish_r, 255, thickness=-1)
    cv2.circle(food, (size // 2, c), food_r, 255, thickness=-1)
    return dish, food


def _tilted_plane(size=128, a=0.04, b=-0.02, c=10.0):
    ys, xs = np.mgrid[0:size, 0:size]
    return (a * xs + b * ys + c).astype(np.float32)


def _mound_depth(size=128, height=3.0, radius=22, a=0.04, b=-0.02, c=10.0, output_kind="depth"):
    """Tilted plate plus a hemispherical mound that rises toward the camera."""
    plane = _tilted_plane(size, a=a, b=b, c=c)
    cy = cx = size // 2
    ys, xs = np.mgrid[0:size, 0:size]
    rr = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    mound = np.zeros((size, size), np.float32)
    inside = rr <= radius
    mound[inside] = height * np.sqrt(np.clip(1.0 - (rr[inside] / radius) ** 2, 0.0, 1.0))
    if output_kind == "depth":
        # Distance: food closer to the camera has smaller z.
        return (plane - mound).astype(np.float32)
    if output_kind == "disparity":
        # Inverse depth / disparity: food closer to the camera has larger values.
        return (plane + mound).astype(np.float32)
    raise ValueError(output_kind)


def _recessed_stew(size=128, recess=2.0, food_r=22, a=0.03, b=0.01, c=8.0, output_kind="depth"):
    """Flat food sitting below the rim plane, as in a bowl of stew."""
    plane = _tilted_plane(size, a=a, b=b, c=c)
    dish, food = _circle_masks(size=size, dish_r=48, food_r=food_r)
    depth = plane.copy()
    if output_kind == "depth":
        depth[food > 0] = plane[food > 0] + recess
    else:
        depth[food > 0] = plane[food > 0] - recess
    return depth.astype(np.float32), dish, food


def _feats(depth, dish, food, output_kind="depth", **kwargs):
    vec, names, debug = extract_depth_features(
        depth, dish, food, output_kind=output_kind, **kwargs,
    )
    assert names == DEPTH_FEATURE_NAMES
    assert vec.shape == (len(DEPTH_FEATURE_NAMES),)
    assert np.isfinite(vec).all()
    return {name: float(vec[i]) for i, name in enumerate(DEPTH_FEATURE_NAMES)}, debug


def test_feature_names_are_compact_and_stable():
    assert 10 <= len(DEPTH_FEATURE_NAMES) <= 14
    assert len(set(DEPTH_FEATURE_NAMES)) == len(DEPTH_FEATURE_NAMES)
    for name in (
        "depth_h_mean", "depth_h_median", "depth_h_p90", "depth_h_max", "depth_h_std",
        "depth_h_sum_norm", "depth_h_neg_frac", "depth_h_rim_to_center", "depth_plane_rmse",
        "depth_h_vol_proxy_cm3", "depth_rim_plane_fallback", "depth_valid_frac",
    ):
        assert name in DEPTH_FEATURE_NAMES


def test_tilted_plane_and_rice_mound_recovers_positive_height():
    dish, food = _circle_masks()
    depth = _mound_depth(height=3.0, output_kind="depth")
    feats, debug = _feats(depth, dish, food, output_kind="depth")
    assert debug["rim_plane_fallback"] is False
    assert feats["depth_rim_plane_fallback"] == 0.0
    assert abs(debug["plane_a"] - 0.04) < 0.01
    assert abs(debug["plane_b"] - (-0.02)) < 0.01
    food_h = debug["height_map"][food > 0]
    assert float(np.nanmean(food_h)) > 0.5
    assert feats["depth_h_mean"] > 0.0
    assert feats["depth_h_rim_to_center"] > 0.0
    assert feats["depth_h_neg_frac"] < 0.15
    assert feats["depth_plane_rmse"] < 0.2
    assert feats["depth_valid_frac"] > 0.99


def test_mound_volume_proxy_grows_when_height_doubles():
    dish, food = _circle_masks()
    low, _ = _feats(_mound_depth(height=2.0), dish, food)
    high, _ = _feats(_mound_depth(height=4.0), dish, food)
    assert high["depth_h_vol_proxy_cm3"] > low["depth_h_vol_proxy_cm3"]
    assert high["depth_h_sum_norm"] > low["depth_h_sum_norm"]
    assert high["depth_h_p90"] > low["depth_h_p90"]


def test_recessed_flat_stew_has_high_neg_frac_and_flat_profile():
    depth, dish, food = _recessed_stew(recess=2.5)
    feats, debug = _feats(depth, dish, food, output_kind="depth")
    assert feats["depth_h_neg_frac"] > 0.8
    assert abs(feats["depth_h_rim_to_center"]) < 0.15
    food_h = debug["height_map"][food > 0]
    assert float(np.nanmean(food_h)) < 0.0


@pytest.mark.parametrize("kind", ("disparity", "depth"))
def test_sign_convention_gives_positive_food_height(kind):
    dish, food = _circle_masks()
    depth = _mound_depth(height=3.0, output_kind=kind)
    feats, debug = _feats(depth, dish, food, output_kind=kind)
    food_h = debug["height_map"][food > 0]
    assert float(np.nanmean(food_h)) > 0.5
    assert feats["depth_h_mean"] > 0.0
    assert feats["depth_h_rim_to_center"] > 0.0


def test_disparity_and_depth_agree_on_the_same_mound():
    dish, food = _circle_masks()
    d_feats, d_debug = _feats(_mound_depth(output_kind="depth"), dish, food, output_kind="depth")
    p_feats, p_debug = _feats(_mound_depth(output_kind="disparity"), dish, food, output_kind="disparity")
    d_h = d_debug["height_map"][food > 0]
    p_h = p_debug["height_map"][food > 0]
    assert np.allclose(np.nanmean(d_h), np.nanmean(p_h), atol=0.15)
    assert d_feats["depth_h_rim_to_center"] > 0.0
    assert p_feats["depth_h_rim_to_center"] > 0.0


def test_all_food_no_rim_sets_fallback_flag():
    dish, _ = _circle_masks(food_r=48)
    food = dish.copy()
    depth = _mound_depth(height=2.0)
    feats, debug = _feats(depth, dish, food)
    assert debug["rim_plane_fallback"] is True
    assert feats["depth_rim_plane_fallback"] == 1.0
    assert np.isfinite(feats["depth_h_mean"])


def test_nan_and_inf_pixels_are_ignored():
    dish, food = _circle_masks()
    depth = _mound_depth(height=3.0)
    depth[10:18, 10:18] = np.nan
    depth[20:24, 90:96] = np.inf
    ys, xs = np.where(food > 0)
    depth[ys[::17], xs[::17]] = np.nan
    feats, debug = _feats(depth, dish, food)
    assert feats["depth_valid_frac"] < 1.0
    assert feats["depth_valid_frac"] > 0.5
    assert np.isfinite(feats["depth_h_mean"])
    assert np.isfinite(debug["plane_rmse"])


def test_cache_round_trip_float16_and_skip_if_exists(tmp_path):
    depth = _mound_depth().astype(np.float32)
    path = cache_path_for("dav2_small", "DISH__view_A", cache_root=tmp_path)
    assert path == tmp_path / "dav2_small" / "DISH__view_A.npy"
    save_depth_map(path, depth, output_kind="disparity", backend="dav2_small")
    loaded, meta = load_depth_map(path)
    assert loaded.dtype == np.float32
    assert loaded.shape == depth.shape
    assert np.allclose(loaded, depth.astype(np.float16).astype(np.float32), atol=1e-3)
    assert meta["output_kind"] == "disparity"
    mtime = path.stat().st_mtime_ns
    again = save_depth_map(path, depth + 1.0, output_kind="disparity", backend="dav2_small", skip_if_exists=True)
    assert again == path
    assert path.stat().st_mtime_ns == mtime
    reloaded, _ = load_depth_map(path)
    assert np.allclose(reloaded, loaded)


def test_privacy_allowlist_drops_paths_and_private_columns(tmp_path):
    df = pd.DataFrame([{
        "model": "geo14_plus_ruler_ridge",
        "eval_unit": "dish",
        "view_mode": "primary_evenly_spaced",
        "n": 11,
        "n_dishes": 11,
        "mae_ml": 28.02,
        "rmse_ml": 32.1,
        "pct_mae": 9.6,
        "bias_ml": 7.8,
        "r2": 0.89,
        "fit_split": "train",
        "eval_split": "test",
        "volume_kind": "vol1_visual_ml",
        "status": "ok",
        "source": "home",
        "note": "secret",
        "image_path": "/private/photo.jpg",
    }])
    path = tmp_path / "depth_ablation_summary.csv"
    write_exp010_csv(path, df, [
        "model", "eval_unit", "view_mode", "n", "n_dishes",
        "mae_ml", "rmse_ml", "pct_mae", "bias_ml", "r2",
        "fit_split", "eval_split", "volume_kind", "status",
    ])
    out = pd.read_csv(path)
    assert_no_private_columns(out)
    assert "source" not in out.columns
    assert "note" not in out.columns
    assert "image_path" not in out.columns
    assert set(PRIVATE_COLUMNS) & set(out.columns) == set()


def test_tabular_missing_manifest_is_graceful(tmp_path):
    payload = run_tabular(
        tmp_path / "missing.csv",
        tmp_path / "dishes.csv",
        classes=None,
        cfg=None,
        out_dir=tmp_path,
        seed=42,
        backend="dav2_small",
        cache_root=tmp_path / "depth",
    )
    assert payload["status"] == "missing_manifest"
    assert (tmp_path / "logs" / "tabular_status.json").is_file()


def test_ridge_scaler_fits_on_train_split_only():
    rng = np.random.default_rng(0)
    train = rng.normal(loc=0.0, scale=1.0, size=(24, 5))
    test = rng.normal(loc=40.0, scale=1.0, size=(8, 5))
    y_train = rng.normal(size=24)
    scaler, _ = fit_ridge_train_only(train, y_train, alpha=1.0)
    leaked, _ = fit_ridge(np.concatenate([train, test], axis=0), np.concatenate([y_train, rng.normal(size=8)]))
    assert np.allclose(scaler.mean_, train.mean(0), atol=1e-6)
    assert not np.allclose(scaler.mean_, leaked.mean_, atol=1e-2)
    assert "geo14_plus_ruler_ridge" in TABULAR_MODELS
    assert "geo14_plus_ruler_plus_depth_ridge" in TABULAR_MODELS
    assert "depth_only_ridge" in TABULAR_MODELS


def test_figures_skip_missing_laptop_csvs(tmp_path):
    written = generate_figures(tmp_path)
    assert written == []


def test_depth_backends_import_does_not_load_transformers():
    before = "transformers" in sys.modules
    import nutrition_ml.depth_backends as backends  # noqa: F401
    if not before:
        assert "transformers" not in sys.modules
    err = None
    try:
        backends.AnyDepthBackend(repo_dir="/no/such/anydepth", checkpoint_path="/no/such/weights.pth")
    except FileNotFoundError as exc:
        err = str(exc)
    assert err is not None
    assert "AnyDepth" in err
    assert "github.com/AIGeeksGroup/AnyDepth" in err
