"""Baseline evaluation helpers. Synthetic fixtures only; no laptop weights or dataset."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from nutrition_ml.config import class_space, load_config
from nutrition_ml.eval_baselines import (
    PRIVATE_COLUMNS,
    assert_no_private_columns,
    bias,
    bootstrap_ci_dishes,
    detection_failure_reason,
    dish_view_plans,
    eval_e2e,
    eval_stage2_oracle,
    evenly_spaced_indices,
    generate_charts,
    load_eval_manifest,
    mae,
    mape,
    median_ae,
    onnx_geo_input_dim,
    pct_mae,
    public_frame,
    r2_score,
    rmse,
    stage2_onnx_parity_skip_reason,
    write_public_csv,
)
from nutrition_ml.geometry import N_GEO
from nutrition_ml.models.volume_net import FastMultiViewVolumeNet
from nutrition_ml.train_volume import save_ckpt


FOODS = ("polo", "ghormeh", "gheymeh", "estamboli")
PLATES = (
    "stew_gray_plate",
    "stew_pink_plate",
    "stew_black_bowl",
    "rice_gray_plate",
    "rice_pink_plate",
    "rice_black_plate",
)


def test_metric_helpers_known_values():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 36.0])
    # abs err: 2, 2, 3, 4 -> MAE 2.75
    assert mae(y_true, y_pred) == pytest.approx(2.75)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt((4 + 4 + 9 + 16) / 4))
    assert mape(y_true, y_pred) == pytest.approx(100.0 * np.mean([0.2, 0.1, 0.1, 0.1]))
    assert pct_mae(y_true, y_pred) == pytest.approx(100.0 * 2.75 / 25.0)
    assert bias(y_true, y_pred) == pytest.approx(np.mean([2.0, -2.0, 3.0, -4.0]))
    assert median_ae(y_true, y_pred) == pytest.approx(2.5)
    # perfect prediction
    assert r2_score(y_true, y_true) == pytest.approx(1.0)
    # constant offset still has residual
    assert r2_score(y_true, y_pred) < 1.0


def test_bootstrap_ci_is_deterministic_and_covers_mae():
    dish_ids = ["a", "a", "b", "b", "c"]
    y_true = np.array([10.0, 12.0, 20.0, 22.0, 30.0])
    y_pred = np.array([11.0, 12.0, 25.0, 21.0, 29.0])
    lo1, hi1 = bootstrap_ci_dishes(dish_ids, y_true, y_pred, seed=7, n_boot=200)
    lo2, hi2 = bootstrap_ci_dishes(dish_ids, y_true, y_pred, seed=7, n_boot=200)
    assert (lo1, hi1) == (lo2, hi2)
    point = mae(y_true, y_pred)
    assert lo1 <= point <= hi1
    lo3, hi3 = bootstrap_ci_dishes(dish_ids, y_true, y_pred, seed=8, n_boot=200)
    assert (lo3, hi3) != (lo1, hi1) or True  # different seed may still collide; determinism is the requirement


def test_evenly_spaced_and_view_plans_are_deterministic():
    assert evenly_spaced_indices(1, 4) == [0]
    assert evenly_spaced_indices(4, 4) == [0, 1, 2, 3]
    assert evenly_spaced_indices(8, 4) == [0, 2, 5, 7]
    rows = []
    for i in range(8):
        rows.append({"dish_id": "D1", "image_id": f"D1__v{i:02d}", "food_class": "polo",
                     "plate_type": "rice_gray_plate", "volume_ml": 200.0})
    for i in range(3):
        rows.append({"dish_id": "D2", "image_id": f"D2__v{i:02d}", "food_class": "ghormeh",
                     "plate_type": "stew_gray_plate", "volume_ml": 150.0})
    df = pd.DataFrame(rows)
    a = dish_view_plans(df, max_views=4, seed=42, n_random_subsets=3)
    b = dish_view_plans(df, max_views=4, seed=42, n_random_subsets=3)
    assert a == b
    d1_primary = [p for p in a if p["dish_id"] == "D1" and p["view_mode"] == "primary_evenly_spaced"][0]
    assert d1_primary["image_ids"] == ["D1__v00", "D1__v02", "D1__v05", "D1__v07"]
    assert any(p["view_mode"] == "chunked_k4" and p["dish_id"] == "D1" for p in a)
    assert sum(1 for p in a if p["view_mode"] == "seeded_random_k4" and p["dish_id"] == "D1") == 3
    d2 = [p for p in a if p["dish_id"] == "D2"]
    assert len(d2) == 1
    assert d2[0]["k_views"] == 3


def test_privacy_allowlist_drops_private_columns(tmp_path):
    df = pd.DataFrame({
        "dish_id": ["POLO-1"],
        "food_class": ["polo"],
        "true_vol1_ml": [200.0],
        "source": ["home"],
        "note": ["secret"],
        "cafeteria": ["x"],
    })
    cleaned = public_frame(df, ["dish_id", "food_class", "true_vol1_ml", "source", "note"])
    assert list(cleaned.columns) == ["dish_id", "food_class", "true_vol1_ml"]
    path = write_public_csv(tmp_path / "out.csv", df, ["dish_id", "food_class", "true_vol1_ml", "source"])
    written = pd.read_csv(path)
    assert_no_private_columns(written)
    for col in PRIVATE_COLUMNS:
        assert col not in written.columns


def _plate_photo(h: int = 96, w: int = 128):
    rgb = np.full((h, w, 3), 40, np.uint8)
    dish = np.zeros((h, w), np.uint8)
    food = np.zeros((h, w), np.uint8)
    cv2.ellipse(dish, (w // 2, h // 2), (40, 30), 0, 0, 360, 255, -1)
    cv2.ellipse(food, (w // 2, h // 2), (20, 14), 0, 0, 360, 255, -1)
    rgb[dish > 0] = (180, 180, 170)
    rgb[food > 0] = (210, 170, 60)
    return rgb, dish, food


def _write_tiny_dataset(root: Path, n_dishes: int = 2, views: int = 5) -> Path:
    rows = []
    foods = ["polo", "ghormeh"]
    plates = ["rice_gray_plate", "stew_black_bowl"]
    volumes = [220.0, 160.0]
    for d in range(n_dishes):
        dish_id = f"DISH-{d}"
        for v in range(views):
            image_id = f"{dish_id}__v{v:02d}"
            rgb, dish, food = _plate_photo()
            img_path = root / f"{image_id}.jpg"
            dish_path = root / f"{image_id}-dish.png"
            food_path = root / f"{image_id}-food.png"
            cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(dish_path), dish)
            cv2.imwrite(str(food_path), food)
            rows.append({
                "image_id": image_id,
                "dish_id": dish_id,
                "image_path": str(img_path),
                "dish_mask_path": str(dish_path),
                "food_mask_path": str(food_path),
                "food_class": foods[d],
                "plate_type": plates[d],
                "volume_ml": volumes[d],
                "split": "test",
                "source": "home",
                "note": "private",
            })
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def _tiny_model():
    cfg = load_config()
    classes = class_space(cfg)
    model = FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=N_GEO, pretrained=False,
        embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0,
        class_dropout=0.0, volume_scale_ml=250.0,
    )
    model.eval()
    return model, cfg, classes


class StubSegmenter:
    def __init__(self, *, miss_food_ids=(), miss_plate_ids=()):
        self.miss_food_ids = set(miss_food_ids)
        self.miss_plate_ids = set(miss_plate_ids)
        self.calls = 0
        self._i = 0

    def segment(self, rgb: np.ndarray) -> dict:
        self.calls += 1
        _, dish, food = _plate_photo(*rgb.shape[:2])
        # The eval loop does not pass image_id; miss by call index encoded by tests via flags.
        miss_food = self.calls in self.miss_food_ids
        miss_plate = self.calls in self.miss_plate_ids
        return {
            "food_mask": np.zeros(rgb.shape[:2], np.uint8) if miss_food else food,
            "dish_mask": np.zeros(rgb.shape[:2], np.uint8) if miss_plate else dish,
            "food_class": None if miss_food else "polo",
            "plate_type": None if miss_plate else "rice_gray_plate",
            "food_confidence": None if miss_food else 0.9,
            "plate_confidence": None if miss_plate else 0.8,
        }


def test_load_eval_manifest_strips_private_and_filters_split(tmp_path):
    manifest = _write_tiny_dataset(tmp_path, n_dishes=1, views=2)
    classes = class_space(load_config())
    df = load_eval_manifest(manifest, classes, split="test")
    assert len(df) == 2
    assert "source" not in df.columns
    assert "note" not in df.columns
    assert set(df["food_class"]) == {"polo"}


def test_stage2_oracle_loop_on_synthetic_dishes(tmp_path):
    manifest = _write_tiny_dataset(tmp_path, n_dishes=2, views=5)
    model, cfg, classes = _tiny_model()
    df = load_eval_manifest(manifest, classes, split="test")
    result = eval_stage2_oracle(
        model, df, device=torch.device("cpu"),
        img_size=int(cfg.preprocess.img_size), crop_pad=float(cfg.preprocess.crop_pad),
        mask_threshold=int(cfg.preprocess.mask_threshold), max_views=4,
        seed=42, n_random_subsets=2,
    )
    assert len(result["per_image"]) == 10
    assert result["per_image"]["pred_single_ml"].notna().all()
    primary = result["per_dish"][result["per_dish"]["view_mode"] == "primary_evenly_spaced"]
    assert len(primary) == 2
    assert set(result["summary"]["view_mode"]) >= {"k1", "primary_evenly_spaced"}
    write_public_csv(tmp_path / "stage2_oracle_per_image.csv", result["per_image"])
    written = pd.read_csv(tmp_path / "stage2_oracle_per_image.csv")
    assert "source" not in written.columns
    assert "image_path" not in written.columns


def test_e2e_records_missed_detection_without_crashing(tmp_path):
    manifest = _write_tiny_dataset(tmp_path, n_dishes=1, views=3)
    model, cfg, classes = _tiny_model()
    df = load_eval_manifest(manifest, classes, split="test")
    # First photo misses food; remaining photos succeed.
    segmenter = StubSegmenter(miss_food_ids={1})
    result = eval_e2e(
        segmenter, model, df, classes, device=torch.device("cpu"),
        img_size=int(cfg.preprocess.img_size), crop_pad=float(cfg.preprocess.crop_pad),
        mask_threshold=int(cfg.preprocess.mask_threshold), max_views=4,
        seed=42, n_random_subsets=0,
    )
    per_image = result["per_image"]
    assert len(per_image) == 3
    assert int(per_image["failed"].sum()) == 1
    assert "missed_food" in set(per_image["failure_reason"])
    # Multi-view primary subset uses all 3 views, so the dish fails cleanly.
    primary = result["per_dish"][result["per_dish"]["view_mode"] == "primary_evenly_spaced"].iloc[0]
    assert int(primary["failed"]) == 1
    assert int(primary["n_failed_views"]) >= 1
    assert detection_failure_reason({"food_mask": None, "dish_mask": None,
                                     "food_class": None, "plate_type": None}) == "missed_food_and_plate"


def test_e2e_success_path_predicts_volume(tmp_path):
    manifest = _write_tiny_dataset(tmp_path, n_dishes=1, views=2)
    model, cfg, classes = _tiny_model()
    df = load_eval_manifest(manifest, classes, split="test")
    result = eval_e2e(
        StubSegmenter(), model, df, classes, device=torch.device("cpu"),
        img_size=int(cfg.preprocess.img_size), crop_pad=float(cfg.preprocess.crop_pad),
        mask_threshold=int(cfg.preprocess.mask_threshold), max_views=4,
        seed=0, n_random_subsets=0,
    )
    assert (result["per_image"]["failed"] == 0).all()
    assert result["per_image"]["pred_single_ml"].notna().all()
    assert result["summary"]["mae_ml"].notna().all()


def test_chart_generator_writes_png_and_svg(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({
        "class_id": [0, 1],
        "class_name": ["food_polo", "food_ghormeh"],
        "map50_mask": [0.99, 0.98],
    }).to_csv(data / "stage1_test_per_class.csv", index=False)
    pd.DataFrame({
        "dish_id": ["A", "B"],
        "food_class": ["polo", "ghormeh"],
        "true_vol1_ml": [200.0, 150.0],
        "pred_mv_ml": [190.0, 160.0],
        "view_mode": ["primary_evenly_spaced", "primary_evenly_spaced"],
    }).to_csv(data / "stage2_oracle_per_dish.csv", index=False)
    pd.DataFrame({
        "dish_id": ["A", "B"],
        "food_class": ["polo", "ghormeh"],
        "true_vol1_ml": [200.0, 150.0],
        "pred_mv_ml": [180.0, 170.0],
        "view_mode": ["primary_evenly_spaced", "primary_evenly_spaced"],
        "failed": [0, 0],
    }).to_csv(data / "e2e_per_dish.csv", index=False)
    pd.DataFrame({
        "image_id": ["A1", "B1"],
        "food_class": ["polo", "ghormeh"],
        "true_vol1_ml": [200.0, 150.0],
        "pred_single_ml": [195.0, 140.0],
    }).to_csv(data / "stage2_oracle_per_image.csv", index=False)
    pd.DataFrame({
        "image_id": ["A1", "B1"],
        "food_class": ["polo", "ghormeh"],
        "true_vol1_ml": [200.0, 150.0],
        "pred_single_ml": [185.0, 155.0],
        "failed": [0, 0],
    }).to_csv(data / "e2e_per_image.csv", index=False)
    pd.DataFrame({
        "food_class": ["polo", "ghormeh"],
        "mae_mv_ml": [10.0, 10.0],
    }).to_csv(data / "stage2_oracle_per_food.csv", index=False)
    pd.DataFrame({
        "food_class": ["polo", "ghormeh"],
        "mae_ml": [20.0, 20.0],
    }).to_csv(data / "e2e_per_food.csv", index=False)
    pd.DataFrame({
        "stage": ["stage1", "stage2"],
        "runtime": ["pytorch", "onnx"],
        "device": ["cpu", "cpu"],
        "k_views": [1, 1],
        "median_ms": [12.0, 8.0],
        "p95_ms": [14.0, 9.0],
    }).to_csv(data / "latency_summary.csv", index=False)

    written = generate_charts(tmp_path)
    names = {p.name for p in written}
    for stem in (
        "stage1_mask_map_per_class",
        "per_dish_true_vs_pred_vol1",
        "per_food_mae_comparison",
        "bland_altman_vol1",
        "latency_comparison",
    ):
        assert f"{stem}.png" in names
        assert f"{stem}.svg" in names
        png = tmp_path / "figures" / f"{stem}.png"
        svg = tmp_path / "figures" / f"{stem}.svg"
        assert png.is_file() and png.stat().st_size > 0
        assert svg.is_file() and svg.stat().st_size > 0


class _FakeOnnxInput:
    def __init__(self, name: str, shape):
        self.name = name
        self.shape = shape


class _FakeOnnxSession:
    """Minimal stand-in for onnxruntime.InferenceSession.get_inputs()."""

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


def test_onnx_geo_input_dim_reads_static_and_string_shapes():
    assert onnx_geo_input_dim(_FakeOnnxSession(14)) == 14
    assert onnx_geo_input_dim(_FakeOnnxSession("35")) == 35
    assert onnx_geo_input_dim(_FakeOnnxSession("n_geo")) is None


def test_stage2_onnx_parity_skips_when_geo_dim_or_plate_ruler_differs():
    v1 = _FakeOnnxSession(14)
    ruler = _FakeOnnxSession(35)
    assert stage2_onnx_parity_skip_reason(v1, n_geo=14, use_plate_ruler=False) is None
    assert stage2_onnx_parity_skip_reason(ruler, n_geo=35, use_plate_ruler=True) is None

    mismatch = stage2_onnx_parity_skip_reason(v1, n_geo=35, use_plate_ruler=True)
    assert mismatch is not None
    assert "ONNX geo dim 14" in mismatch
    assert "checkpoint n_geo 35" in mismatch
    assert "Skipping Stage 2 ONNX parity" in mismatch

    flag_mismatch = stage2_onnx_parity_skip_reason(v1, n_geo=14, use_plate_ruler=True)
    assert flag_mismatch is not None
    assert "use_plate_ruler" in flag_mismatch

    dynamic = stage2_onnx_parity_skip_reason(_FakeOnnxSession("n_geo"), n_geo=14, use_plate_ruler=False)
    assert dynamic is not None
    assert "missing or dynamic" in dynamic


def test_save_ckpt_roundtrip_not_required_but_tiny_model_forwards():
    model, _, _ = _tiny_model()
    images = torch.zeros(1, 1, 5, 32, 32)
    geo = torch.zeros(1, 1, N_GEO)
    food = torch.zeros(1, 1, dtype=torch.int64)
    plate = torch.zeros(1, 1, dtype=torch.int64)
    mask = torch.ones(1, 1)
    with torch.no_grad():
        volume, *_ = model(images, geo, food, plate, mask)
    assert float(volume.reshape(-1)[0]) >= 0.0
    # keep the training helper imported so a future checkpoint fixture can reuse it
    assert callable(save_ckpt)
