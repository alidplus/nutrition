"""v1 container catalog, dish mapping, and leave-one-container-out integrity."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MANIFEST = Path(__file__).resolve().parents[1] / "data_manifest"

EXPECTED_CONTAINERS = {
    "stew_gray_plate": {
        "dish_group": "stew", "container_type": "plate", "color": "gray",
        "diameter_mm": 180.0, "inner_depth_mm": 26.0, "outer_height_mm": 31.0,
        "hollow_arc_mm": 196.0, "outer_bottom_diameter_mm": 88.0, "rim_thickness_mm": None,
    },
    "stew_pink_plate": {
        "dish_group": "stew", "container_type": "plate", "color": "pink",
        "diameter_mm": 228.0, "inner_depth_mm": 26.0, "outer_height_mm": 34.0,
        "hollow_arc_mm": 244.0, "outer_bottom_diameter_mm": 110.0, "rim_thickness_mm": None,
    },
    "stew_black_bowl": {
        "dish_group": "stew", "container_type": "bowl", "color": "black",
        "diameter_mm": 149.0, "inner_depth_mm": 47.0, "outer_height_mm": 55.0,
        "hollow_arc_mm": 190.0, "outer_bottom_diameter_mm": 65.0, "rim_thickness_mm": 2.0,
    },
    "rice_gray_plate": {
        "dish_group": "rice", "container_type": "plate", "color": "gray",
        "diameter_mm": 239.0, "inner_depth_mm": 13.0, "outer_height_mm": 20.0,
        "hollow_arc_mm": 245.0, "outer_bottom_diameter_mm": 141.0, "rim_thickness_mm": None,
    },
    "rice_pink_plate": {
        "dish_group": "rice", "container_type": "plate", "color": "pink",
        "diameter_mm": 255.0, "inner_depth_mm": 15.0, "outer_height_mm": 21.5,
        "hollow_arc_mm": 263.0, "outer_bottom_diameter_mm": 147.0, "rim_thickness_mm": None,
    },
    "rice_black_plate": {
        "dish_group": "rice", "container_type": "plate", "color": "black",
        "diameter_mm": 245.0, "inner_depth_mm": 19.0, "outer_height_mm": 26.0,
        "hollow_arc_mm": 257.0, "outer_bottom_diameter_mm": 170.0, "rim_thickness_mm": 5.0,
    },
}

STEW_FOODS = {"GHORMEH", "GHEIMEH"}
RICE_FOODS = {"POLO", "ESTAMBOLI"}
UNIFIED_DIMS = [
    "container_diameter_mm", "container_inner_depth_mm", "container_outer_height_mm",
    "container_hollow_arc_mm", "container_outer_bottom_diameter_mm",
]
OLD_FOUR = {"gray_plate", "pink_plate", "black_plate", "black_bowl"}


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(MANIFEST / name, dtype=str, keep_default_na=False)


def _num(value: str):
    return None if value == "" else float(value)


def test_containers_csv_has_six_verified_physical_containers():
    df = _read("containers.csv")
    assert list(df.columns) == [
        "container_id", "dish_group", "container_type", "color", "diameter_mm", "inner_depth_mm",
        "outer_height_mm", "hollow_arc_mm", "outer_bottom_diameter_mm", "rim_thickness_mm",
    ]
    assert list(df.container_id) == list(EXPECTED_CONTAINERS)
    assert set(df.container_id) == set(EXPECTED_CONTAINERS)
    for rec in df.to_dict("records"):
        exp = EXPECTED_CONTAINERS[rec["container_id"]]
        assert rec["dish_group"] == exp["dish_group"]
        assert rec["container_type"] == exp["container_type"]
        assert rec["color"] == exp["color"]
        for col in ("diameter_mm", "inner_depth_mm", "outer_height_mm", "hollow_arc_mm",
                    "outer_bottom_diameter_mm"):
            assert float(rec[col]) == exp[col]
        assert _num(rec["rim_thickness_mm"]) == exp["rim_thickness_mm"]


def test_all_96_dishes_map_to_six_containers_with_exact_dimensions():
    dishes = _read("dishes.csv")
    catalog = {r["container_id"]: r for r in _read("containers.csv").to_dict("records")}
    assert len(dishes) == 96
    assert set(dishes.container) == set(EXPECTED_CONTAINERS)
    assert not (set(dishes.container) & OLD_FOUR)
    missing = []
    for rec in dishes.to_dict("records"):
        spec = EXPECTED_CONTAINERS[rec["container"]]
        cat = catalog[rec["container"]]
        group = "stew" if rec["food_class"] in STEW_FOODS else "rice"
        assert rec["food_class"] in STEW_FOODS | RICE_FOODS
        assert cat["dish_group"] == group
        assert rec["container_type"] == spec["container_type"]
        assert rec["container_color"] == spec["color"]
        assert rec["container_dimensions_status"] == "verified"
        for col in UNIFIED_DIMS:
            if rec[col] == "":
                missing.append((rec["dish_id"], col))
        if spec["rim_thickness_mm"] is None:
            assert rec["container_rim_thickness_mm"] == ""
        else:
            assert float(rec["container_rim_thickness_mm"]) == spec["rim_thickness_mm"]
        assert float(rec["container_diameter_mm"]) == spec["diameter_mm"]
        assert float(rec["container_inner_depth_mm"]) == spec["inner_depth_mm"]
        assert float(rec["container_outer_height_mm"]) == spec["outer_height_mm"]
        assert float(rec["container_hollow_arc_mm"]) == spec["hollow_arc_mm"]
        assert float(rec["container_outer_bottom_diameter_mm"]) == spec["outer_bottom_diameter_mm"]
        if spec["container_type"] == "plate":
            assert float(rec["plate_diameter_mm"]) == spec["diameter_mm"]
            assert float(rec["plate_height_mm"]) == spec["outer_height_mm"]
            assert rec["bowl_diameter_mm"] == ""
            assert rec["bowl_height_mm"] == ""
        else:
            assert float(rec["bowl_diameter_mm"]) == spec["diameter_mm"]
            assert float(rec["bowl_height_mm"]) == spec["outer_height_mm"]
            assert rec["plate_diameter_mm"] == ""
            assert rec["plate_height_mm"] == ""
    assert missing == []
    ghormeh_17b = dishes[dishes.dish_id == "GHORMEH-17b"].iloc[0]
    assert ghormeh_17b.excluded == "1"
    assert ghormeh_17b.container == "stew_pink_plate"


def test_splits_keep_assignments_and_use_six_container_ids():
    dishes = _read("dishes.csv")
    splits = _read("splits.csv")
    merged = splits.merge(dishes[["dish_id", "container"]], on="dish_id", suffixes=("_split", "_dish"))
    assert len(merged) == 96
    assert (merged.container_split == merged.container_dish).all()
    assert set(splits.container) == set(EXPECTED_CONTAINERS)
    used = splits[splits.excluded == "0"]
    assert set(used.fixed_split) == {"train", "val", "test"}
    for col in ("cv_fold", "fixed_split"):
        nunique = used.groupby("batch_group")[col].nunique()
        assert (nunique == 1).all()


def test_leave_one_container_out_has_six_folds_and_no_batch_group_leakage():
    dishes = _read("dishes.csv")
    loco = _read("leave_one_container_out.csv")
    held = sorted(loco.held_out_container.unique())
    assert held == sorted(EXPECTED_CONTAINERS)
    assert len(loco) == 96 * 6
    dish_container = dict(zip(dishes.dish_id, dishes.container))
    for cont, sub in loco.groupby("held_out_container"):
        assert set(sub.dish_id) == set(dishes.dish_id)
        assert (sub.container == sub.dish_id.map(dish_container)).all()
        excluded = sub[sub.dish_id == "GHORMEH-17b"]
        assert list(excluded.role) == ["excluded"]
        active = sub[sub.role != "excluded"]
        leak = active.groupby("batch_group").role.nunique()
        assert (leak == 1).all(), f"batch-group leakage in {cont}: {list(leak[leak > 1].index)}"
        test = active[active.role == "test"]
        rest = active[active.role != "test"]
        assert set(test.container) == {cont}
        assert cont not in set(rest.container)
        assert set(rest.role) <= {"train", "val"}
        assert (active.loc[active.container == cont, "role"] == "test").all()
