"""Tiny v1 manifest + cache fixtures. No real photos."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CONTAINERS = [
    ("stew_gray_plate", "stew", "plate", "gray", 180, 26, 31, 196, 88, ""),
    ("stew_pink_plate", "stew", "plate", "pink", 228, 26, 34, 244, 110, ""),
    ("stew_black_bowl", "stew", "bowl", "black", 149, 47, 55, 190, 65, 2),
    ("rice_gray_plate", "rice", "plate", "gray", 239, 13, 20, 245, 141, ""),
    ("rice_pink_plate", "rice", "plate", "pink", 255, 15, 21.5, 263, 147, ""),
    ("rice_black_plate", "rice", "plate", "black", 245, 19, 26, 257, 170, 5),
]
FOODS = ["ghormeh", "gheymeh", "ghormeh", "polo", "estamboli", "polo"]
SPLITS = ["train", "train", "train", "train", "val", "test"]


def _circle_mask(path: Path, box, size=64) -> None:
    img = Image.new("L", (size, size), 0)
    ImageDraw.Draw(img).ellipse(box, fill=255)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def write_tiny_v1(root: Path, *, missing_vol1: bool = True) -> dict[str, Path]:
    manifest = root / "manifest"
    cache = root / "cache" / "v1_640"
    manifest.mkdir(parents=True)
    (cache / "images").mkdir(parents=True)
    (cache / "masks_food").mkdir(parents=True)
    (cache / "masks_container").mkdir(parents=True)

    (manifest / "containers.csv").write_text(
        "container_id,dish_group,container_type,color,diameter_mm,inner_depth_mm,"
        "outer_height_mm,hollow_arc_mm,outer_bottom_diameter_mm,rim_thickness_mm\n"
        + "\n".join(",".join(str(x) for x in row) for row in CONTAINERS)
        + "\n",
        encoding="utf-8",
    )

    dish_header = (
        "dish_id,food_class,food_id,batch_group,replicate,container,container_type,container_color,"
        "weight_g,weight_g_excel,vol1_visual_ml,vol1_format,vol3_real_ml,vol3_format,ratio_vol3_over_vol1,"
        "source,excel_labeled_pictures,n_raw_photos,n_annotated_photos,n_annotated_both_masks,n_broken_files,"
        "excluded,exclude_reason,use_for_segmentation,use_for_volume_visual,use_for_volume_real,"
        "plate_diameter_mm,plate_height_mm,bowl_diameter_mm,bowl_height_mm,container_diameter_mm,"
        "container_inner_depth_mm,container_outer_height_mm,container_hollow_arc_mm,"
        "container_outer_bottom_diameter_mm,container_rim_thickness_mm,container_dimensions_status\n"
    )
    split_header = "dish_id,batch_group,food_class,container,weight_g,excluded,cv_fold,fixed_split\n"
    image_header = (
        "image_id,dish_id,batch_group,food_class,rel_path,folder_role,raw_counterpart_rel_path,photo_kind,"
        "view,height,approx_elevation_deg,shot_idx,annotated,has_food_mask,has_container_mask,food_mask_path,"
        "container_mask_path,food_mask_source,container_mask_source,food_mask_tag,container_mask_tag,broken,"
        "broken_reason,excluded,exclude_reason,sha1,size_bytes,exif_orientation,width_px,height_px,flags\n"
    )
    dishes, splits, images = [dish_header], [split_header], [image_header]
    n = 7 if missing_vol1 else 6
    for i in range(n):
        cid, group, ctype, color, diam, depth, height, arc, bottom, rim = CONTAINERS[i % 6]
        food = FOODS[i % 6]
        dish_id = f"DISH-{i+1}"
        split = SPLITS[i % 6] if i < 6 else "train"
        vol1 = "" if (missing_vol1 and i == 6) else str(180 + 10 * i)
        use_vol1 = "0" if vol1 == "" else "1"
        food_class = food.upper() if food != "gheymeh" else "GHEIMEH"
        dishes.append(
            f"{dish_id},{food_class},{food},{dish_id},,{cid},{ctype},{color},150,150,{vol1},plusminus_10,"
            f"{120 + i},approx_tilde,0.6,self_cooked,1,1,1,1,0,0,,1,{use_vol1},1,"
            f"{diam if ctype == 'plate' else ''},{height if ctype == 'plate' else ''},"
            f"{diam if ctype == 'bowl' else ''},{height if ctype == 'bowl' else ''},"
            f"{diam},{depth},{height},{arc},{bottom},{rim},verified\n"
        )
        splits.append(f"{dish_id},{dish_id},{food_class},{cid},150,0,0,{split}\n")
        image_id = f"{dish_id}__view__ann"
        images.append(
            f"{image_id},{dish_id},{dish_id},{food_class},rel.jpg,annotated,,dish_view,top,,,"
            f"1,1,1,1,food.png,cont.png,annotated_folder_png,annotated_folder_png,{food_class},PLATE,"
            f"0,,0,,abc,1,0,64,64,\n"
        )
        rgb = Image.new("RGB", (64, 64), (40 + 20 * i, 80, 60))
        rgb.save(cache / "images" / f"{image_id}.jpg", quality=90)
        _circle_mask(cache / "masks_container" / f"{image_id}.png", (6, 6, 58, 58))
        _circle_mask(cache / "masks_food" / f"{image_id}.png", (18, 18, 46, 46))

    (manifest / "dishes.csv").write_text("".join(dishes), encoding="utf-8")
    (manifest / "splits.csv").write_text("".join(splits), encoding="utf-8")
    raw = "".join(images).encode("utf-8")
    (manifest / "images.csv").write_bytes(raw)
    with gzip.open(manifest / "images.csv.gz", "wb") as fh:
        fh.write(raw)
    return {"manifest": manifest, "cache": cache}
