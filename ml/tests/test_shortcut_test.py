"""EXP-008 shortcut-test helpers. Synthetic fixtures only; no laptop weights or photos."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from nutrition_ml.config import class_space, load_config
from nutrition_ml.eval_baselines import PRIVATE_COLUMNS, assert_no_private_columns
from nutrition_ml.geometry import N_GEO
from nutrition_ml.models.volume_net import FastMultiViewVolumeNet
from nutrition_ml.shortcut_test import (
    FOODS,
    NEUTRAL_GRAY,
    PLATES,
    apply_food_crop_tight_gray,
    apply_food_only,
    apply_plate_only_no_food,
    apply_stage1_intervention,
    apply_stage2_tensor_probe,
    conditional_entropy_bits,
    cramers_v,
    drop_path_and_private_columns,
    eta_squared,
    fit_mean_maps,
    food_group_from_container_accuracy,
    food_swap_targets,
    load_audit_dishes,
    mutual_information_bits,
    plate_swap_targets,
    predict_mean_model,
    run_audit,
    run_tabular,
    write_shortcut_csv,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "report"
sys.path.insert(0, str(SCRIPTS))
from exp008_figures import generate_figures  # noqa: E402


def _perfect_confound_dishes() -> pd.DataFrame:
    rows = []
    mapping = {
        "polo": "rice_gray_plate",
        "estamboli": "rice_pink_plate",
        "ghormeh": "stew_gray_plate",
        "gheymeh": "stew_black_bowl",
    }
    volumes = {"polo": 400.0, "estamboli": 300.0, "ghormeh": 180.0, "gheymeh": 160.0}
    for i, (food, container) in enumerate(mapping.items()):
        for k in range(3):
            rows.append({
                "dish_id": f"{food}-{k}",
                "food_id": food,
                "food_class": food.upper(),
                "container": container,
                "n_annotated_photos": 10,
                "excluded": 0,
                "vol1_visual_ml": volumes[food] + k,
                "vol3_real_ml": volumes[food] * 0.6 + k,
                "source": "home",
                "note": "secret",
            })
    rows.append({
        "dish_id": "EXCL-1",
        "food_id": "polo",
        "food_class": "POLO",
        "container": "stew_gray_plate",
        "n_annotated_photos": 4,
        "excluded": 1,
        "vol1_visual_ml": 999.0,
        "vol3_real_ml": 999.0,
        "source": "home",
        "note": "secret",
    })
    return pd.DataFrame(rows)


def test_perfect_confound_cramers_v_and_group_accuracy():
    food = ["polo", "polo", "ghormeh", "ghormeh"]
    container = ["rice_gray_plate", "rice_gray_plate", "stew_black_bowl", "stew_black_bowl"]
    assert cramers_v(food, container) == pytest.approx(1.0)
    assert food_group_from_container_accuracy(food, container) == pytest.approx(1.0)
    # Independent labels: two foods crossed with two containers, equal counts.
    food_i = ["polo", "polo", "ghormeh", "ghormeh"]
    cont_i = ["rice_gray_plate", "stew_black_bowl", "rice_gray_plate", "stew_black_bowl"]
    assert cramers_v(food_i, cont_i) == pytest.approx(0.0)
    assert mutual_information_bits(food, container) == pytest.approx(1.0)
    assert conditional_entropy_bits(food, container) == pytest.approx(0.0)


def test_eta_squared_known_groups():
    # Two groups, means 0 and 10, each with two identical values: all variance is between groups.
    values = [0.0, 0.0, 10.0, 10.0]
    groups = ["a", "a", "b", "b"]
    assert eta_squared(values, groups) == pytest.approx(1.0)
    # Same value in every group: no variance to explain.
    assert np.isnan(eta_squared([5.0, 5.0, 5.0], ["a", "b", "a"]))
    # Half the variance between groups: values 0,2 vs 4,6; grand mean 3.
    mixed = [0.0, 2.0, 4.0, 6.0]
    mixed_g = ["a", "a", "b", "b"]
    y = np.asarray(mixed)
    grand = y.mean()
    ss_tot = np.sum((y - grand) ** 2)
    ss_between = 2 * (1.0 - grand) ** 2 + 2 * (5.0 - grand) ** 2
    assert eta_squared(mixed, mixed_g) == pytest.approx(ss_between / ss_tot)


def test_audit_drops_excluded_and_private_columns(tmp_path):
    dishes_path = tmp_path / "dishes.csv"
    _perfect_confound_dishes().to_csv(dishes_path, index=False)
    dishes = load_audit_dishes(dishes_path)
    assert "EXCL-1" not in set(dishes["dish_id"])
    assert "source" not in dishes.columns
    result = run_audit(dishes_path, tmp_path)
    summary = result["summary"].iloc[0]
    assert summary["food_group_from_container_accuracy"] == pytest.approx(1.0)
    assert summary["n_dishes"] == 12
    written = pd.read_csv(tmp_path / "data" / "confound_summary.csv")
    assert_no_private_columns(written)
    assert "source" not in written.columns
    counts = pd.read_csv(tmp_path / "data" / "confound_food_x_container.csv")
    assert int(counts["n_dishes"].sum()) == 12


def test_masking_helpers_preserve_shape_and_fill_values():
    rgb = np.zeros((20, 24, 3), np.uint8)
    rgb[:] = (10, 20, 30)
    food = np.zeros((20, 24), np.uint8)
    food[6:14, 8:16] = 255
    rgb[food > 0] = (200, 150, 40)

    gray = apply_food_only(rgb, food, (NEUTRAL_GRAY, NEUTRAL_GRAY, NEUTRAL_GRAY))
    assert gray.shape == rgb.shape
    assert np.all(gray[food == 0] == NEUTRAL_GRAY)
    assert np.all(gray[food > 0] == rgb[food > 0])

    black = apply_stage1_intervention("food_only_black", rgb, food)
    assert black.shape == rgb.shape
    assert np.all(black[food == 0] == 0)

    plate_only = apply_plate_only_no_food(rgb, food)
    assert plate_only.shape == rgb.shape
    assert np.all(plate_only[food > 0] == NEUTRAL_GRAY)
    assert np.all(plate_only[food == 0] == rgb[food == 0])

    crop = apply_food_crop_tight_gray(rgb, food, pad=0.25)
    assert crop.ndim == 3 and crop.shape[2] == 3
    assert crop.shape[0] < rgb.shape[0] or crop.shape[1] < rgb.shape[1]
    # Outside the original food mask the crop is gray; food pixels keep their colour.
    assert np.any(np.all(crop == NEUTRAL_GRAY, axis=2))
    assert np.any(np.all(crop == (200, 150, 40), axis=2))
    tight = apply_food_crop_tight_gray(rgb, food, pad=0.05)
    assert tight.ndim == 3 and tight.shape[2] == 3
    assert tight.size > 0


def test_swap_pairs_never_self_or_invalid():
    for plate in PLATES:
        within = plate_swap_targets(plate, "within_type")
        cross = plate_swap_targets(plate, "cross_type")
        assert plate not in within
        assert plate not in cross
        assert set(within).isdisjoint(cross)
        assert all(p in PLATES for p in within + cross)
        rice = plate.startswith("rice_")
        assert all(p.startswith("rice_") == rice for p in within)
        assert all(p.startswith("rice_") != rice for p in cross)
        assert len(within) == 2
        assert len(cross) == 3
    for food in FOODS:
        within = food_swap_targets(food, "within_group")
        cross = food_swap_targets(food, "cross_group")
        assert food not in within + cross
        assert all(f in FOODS for f in within + cross)
        assert len(within) == 1
        assert len(cross) == 2


def test_privacy_allowlist_drops_source_note_and_paths(tmp_path):
    df = pd.DataFrame({
        "dish_id": ["POLO-1"],
        "food_class": ["polo"],
        "true_vol1_ml": [200.0],
        "source": ["home"],
        "note": ["secret"],
        "image_path": ["/private/photo.jpg"],
        "food_mask_path": ["/private/mask.png"],
    })
    cleaned = drop_path_and_private_columns(df)
    assert "source" not in cleaned.columns
    assert "note" not in cleaned.columns
    assert "image_path" not in cleaned.columns
    path = write_shortcut_csv(
        tmp_path / "out.csv", df, ["dish_id", "food_class", "true_vol1_ml", "source", "image_path"],
    )
    written = pd.read_csv(path)
    assert list(written.columns) == ["dish_id", "food_class", "true_vol1_ml"]
    for col in PRIVATE_COLUMNS:
        assert col not in written.columns


def _write_tabular_manifest(root: Path) -> Path:
    rows = []
    specs = [
        ("TR-POLO", "polo", "rice_gray_plate", 400.0, "train"),
        ("TR-EST", "estamboli", "rice_pink_plate", 300.0, "train"),
        ("TR-GHO", "ghormeh", "stew_gray_plate", 180.0, "train"),
        ("TR-GHE", "gheymeh", "stew_black_bowl", 160.0, "train"),
        ("TE-POLO", "polo", "rice_black_plate", 410.0, "test"),
        ("TE-GHO", "ghormeh", "stew_pink_plate", 190.0, "test"),
    ]
    for dish_id, food, plate, volume, split in specs:
        for v in range(3):
            image_id = f"{dish_id}__v{v}"
            rgb = np.full((48, 64, 3), 40, np.uint8)
            dish = np.zeros((48, 64), np.uint8)
            food_m = np.zeros((48, 64), np.uint8)
            cv2.ellipse(dish, (32, 24), (20, 16), 0, 0, 360, 255, -1)
            cv2.ellipse(food_m, (32, 24), (10, 8), 0, 0, 360, 255, -1)
            img_path = root / f"{image_id}.jpg"
            dish_path = root / f"{image_id}-dish.png"
            food_path = root / f"{image_id}-food.png"
            cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(dish_path), dish)
            cv2.imwrite(str(food_path), food_m)
            rows.append({
                "image_id": image_id,
                "dish_id": dish_id,
                "image_path": str(img_path),
                "dish_mask_path": str(dish_path),
                "food_mask_path": str(food_path),
                "food_class": food,
                "plate_type": plate,
                "volume_ml": volume,
                "split": split,
                "source": "home",
                "note": "private",
            })
    # A test-only volume that must not affect train means.
    manifest = root / "manifest_with_splits.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def test_tabular_baselines_fit_only_on_train(tmp_path):
    manifest = _write_tabular_manifest(tmp_path)
    classes = class_space(load_config())
    cfg = load_config()
    payload = run_tabular(manifest, classes, cfg, tmp_path, seed=42)
    assert payload["status"] == "ok"
    assert payload["fit_split"] == "train"
    assert "TE-POLO" not in payload["train_dish_ids"]
    summary = pd.read_csv(tmp_path / "data" / "tabular_baselines_summary.csv")
    assert set(summary["fit_split"]) == {"train"}
    # Train polo mean is 400; test polo is 410. A leaked fit would move the prediction.
    dishes = pd.read_csv(tmp_path / "data" / "tabular_baselines_per_dish.csv")
    polo = dishes[(dishes["model"] == "food_mean_only") & (dishes["dish_id"] == "TE-POLO")].iloc[0]
    assert polo["pred_ml"] == pytest.approx(400.0)
    # food_x_container: TE-POLO is rice_black_plate, unseen with polo in train -> fallback to food mean.
    pair = dishes[(dishes["model"] == "food_x_container_mean") & (dishes["dish_id"] == "TE-POLO")].iloc[0]
    assert pair["pred_ml"] == pytest.approx(400.0)
    geom = summary[summary["model"] == "geom_ridge"]
    assert not geom.empty
    assert (geom["status"] == "ok").all()
    written = pd.read_csv(tmp_path / "data" / "tabular_baselines_per_dish.csv")
    assert "source" not in written.columns
    assert "image_path" not in written.columns


def test_tabular_missing_manifest_is_graceful(tmp_path):
    classes = class_space(load_config())
    payload = run_tabular(tmp_path / "missing.csv", classes, load_config(), tmp_path, seed=42)
    assert payload["status"] == "missing_manifest"
    assert (tmp_path / "logs" / "tabular_status.json").is_file()


def test_mean_maps_ignore_test_rows():
    train = pd.DataFrame({
        "dish_id": ["A", "B"],
        "food_class": ["polo", "ghormeh"],
        "plate_type": ["rice_gray_plate", "stew_gray_plate"],
        "volume_ml": [100.0, 200.0],
    })
    maps = fit_mean_maps(train)
    assert maps["global_mean"] == pytest.approx(150.0)
    assert predict_mean_model("food_mean_only", "polo", "rice_pink_plate", maps) == pytest.approx(100.0)
    assert predict_mean_model("food_x_container_mean", "polo", "rice_pink_plate", maps) == pytest.approx(100.0)


def test_stage2_unknown_index_is_in_range():
    classes = class_space(load_config())
    model = FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=N_GEO, pretrained=False,
        embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0,
        class_dropout=0.0,
    )
    model.eval()
    assert model.food_emb.num_embeddings == classes.n_foods + 1
    assert model.plate_emb.num_embeddings == classes.n_plates + 1
    images = torch.zeros(1, 1, 5, 32, 32)
    geo = torch.zeros(1, 1, N_GEO)
    food = torch.full((1, 1), classes.unknown_food, dtype=torch.int64)
    plate = torch.full((1, 1), classes.unknown_plate, dtype=torch.int64)
    mask = torch.ones(1, 1)
    with torch.no_grad():
        volume, *_ = model(images, geo, food, plate, mask)
    assert float(volume.reshape(-1)[0]) >= 0.0
    batch = {
        "images": torch.full((1, 1, 5, 8, 8), 50, dtype=torch.uint8),
        "geo": torch.ones(1, 1, N_GEO),
        "food_idx": torch.zeros(1, 1, dtype=torch.int64),
        "plate_idx": torch.zeros(1, 1, dtype=torch.int64),
        "view_mask": torch.ones(1, 1),
    }
    gray = apply_stage2_tensor_probe(batch, "image_zeroed_gray")
    assert int(gray["images"][0, 0, 0, 0, 0]) == NEUTRAL_GRAY
    assert int(gray["images"][0, 0, 3, 0, 0]) == 50
    zeroed = apply_stage2_tensor_probe(batch, "image_and_mask_zeroed")
    assert int(zeroed["images"].sum()) == 0
    geom = apply_stage2_tensor_probe(batch, "geom_zeroed")
    assert float(geom["geo"].sum()) == 0.0
    swapped = apply_stage2_tensor_probe(batch, "plate_id_unknown", plate_idx=classes.unknown_plate)
    assert int(swapped["plate_idx"][0, 0]) == classes.n_plates


def test_figure_script_skips_missing_laptop_csvs_and_draws_audit(tmp_path):
    dishes_path = tmp_path / "dishes.csv"
    _perfect_confound_dishes().to_csv(dishes_path, index=False)
    run_audit(dishes_path, tmp_path)
    written = generate_figures(tmp_path)
    names = {p.name for p in written}
    assert "confound_food_x_container_heatmap.png" in names
    assert "confound_food_x_container_heatmap.svg" in names
    assert "confound_volume_by_container.png" in names
    assert "confound_volume_by_container.svg" in names
    assert "stage1_shortcut_accuracy.png" not in names
    assert "stage2_shortcut_mae_and_shift.png" not in names
    assert "tabular_vs_neural_mae.png" not in names
    for stem in ("confound_food_x_container_heatmap", "confound_volume_by_container"):
        png = tmp_path / "figures" / f"{stem}.png"
        svg = tmp_path / "figures" / f"{stem}.svg"
        assert png.is_file() and png.stat().st_size > 0
        assert svg.is_file() and svg.stat().st_size > 0


def test_real_dishes_csv_food_group_is_determined_by_container():
    dishes = Path(__file__).resolve().parents[1] / "data_manifest" / "dishes.csv"
    table = load_audit_dishes(dishes)
    acc = food_group_from_container_accuracy(table["food_class"], table["container"])
    assert acc == pytest.approx(1.0)
    # Four foods share three containers inside each group, so food x container V is
    # high but not 1. Food group {rice, stew} is determined by the container.
    assert cramers_v(table["food_class"], table["container"]) > 0.5
    assert cramers_v(table["food_group"], table["container"]) == pytest.approx(1.0)
