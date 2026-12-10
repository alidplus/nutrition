"""EXP-003 PRIVATE previews (contain Ali's photos): small resized copies + overlay figure.
Writes only to report/private/EXP-003_v1_dataset_audit/figures and ~/.cache/n5k_preview (never to labeled/).
Image choice is deterministic: first annotated 'back-B' photo (sorted) of the first sample of each food that has both masks,
plus one example each from Polo_Seg, Polo_Seg_Renamed_1a and the POLO-1a old version.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from _common import EXPERIMENTS, REPORT, save_fig, style

ROOT = Path("/run/media/ali/STORAGE/nutrition/labeled")
DATA = EXPERIMENTS / "EXP-003_v1_dataset_audit" / "data"
PRIV = REPORT / "private" / "EXP-003_v1_dataset_audit" / "figures"
CACHE = Path.home() / ".cache" / "n5k_preview"
W = 900


def small(p: Path, mask: bool = False, transpose: bool = False) -> np.ndarray:
    im = Image.open(p)
    if transpose:
        im = ImageOps.exif_transpose(im)
    im = im.convert("L" if mask else "RGB")
    im.thumbnail((W, W), Image.NEAREST if mask else Image.LANCZOS)
    return np.array(im)


def main() -> None:
    style(); CACHE.mkdir(parents=True, exist_ok=True)
    ms = pd.read_csv(DATA / "mask_stats.csv")
    ms["tag_u"] = ms.tag.fillna("").str.upper().str.replace(r"[-\s]*\d*$", "", regex=True).str.strip("- ")
    picks = []
    for food in ["POLO", "GHORMEH", "GHEIMEH", "ESTAMBOLI"]:
        m = ms[ms.image_path.fillna("").str.startswith(f"{food}/") & ms.image_path.fillna("").str.contains("annonated/") & ms.image_path.str.contains("back-B")]
        g = m.groupby("image_path").tag_u.apply(set)
        img = sorted(i for i, t in g.items() if food in t and any("PLATE" in x or "BOWL" in x for x in t))[0]
        mm = m[m.image_path == img]
        picks.append((food, img, mm[mm.tag_u == food].mask_path.iloc[0], mm[mm.tag_u != food].mask_path.iloc[0], mm[mm.tag_u != food].tag_u.iloc[0]))
    fig, axes = plt.subplots(4, 4, figsize=(16, 13))
    for row, (food, img, fm, cm, ctag) in zip(axes, picks):
        rgb = small(ROOT / img); f = small(ROOT / fm, True); c = small(ROOT / cm, True)
        ov = rgb.astype(float).copy()
        ov[c > 127] = .6 * ov[c > 127] + .4 * np.array([40, 120, 255]); ov[f > 127] = .5 * ov[f > 127] + .5 * np.array([255, 40, 40])
        for a, im, title in zip(row, [rgb, c, f, ov.astype(np.uint8)], [f"{food}: {Path(img).name}", f"container mask '{ctag}' (white=255)", f"food mask '{food}'", "overlay (blue=container, red=food)"]):
            a.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255); a.set_title(title, fontsize=8); a.axis("off")
        Image.fromarray(rgb).save(CACHE / f"{food}_image.jpg", quality=85)
        Image.fromarray(f).save(CACHE / f"{food}_food_mask.png"); Image.fromarray(c).save(CACHE / f"{food}_container_mask.png")
        Image.fromarray(ov.astype(np.uint8)).save(CACHE / f"{food}_overlay.jpg", quality=85)
    fig.suptitle("PRIVATE - Ali's v1 photos. Masks are single-channel 8-bit, 0 = background, 255 = object (one PNG per tag)")
    fig.tight_layout(); save_fig(fig, PRIV, "mask_encoding_examples_PRIVATE")
    # extras
    ex = [("Polo_Seg", "Polo_Seg/polo-150-back-A (1).jpg", "Polo_Seg/polo-150-back-A (1)-tag-PINK PLATE.png"),
          ("Polo_Seg_Renamed_1a", "Polo_Seg_Renamed_1a/images/1.jpg", "Polo_Seg_Renamed_1a/masks/1.png"),
          ("POLO-1a old version", "POLO/POLO-1a-annonated-old version/Polo-150-back-A1.jpg", "POLO/POLO-1a-annonated-old version/Polo-150-back-A1.png")]
    fig, axes = plt.subplots(len(ex), 2, figsize=(9, 10))
    for row, (name, img, m) in zip(axes, ex):
        row[0].imshow(small(ROOT / img)); row[0].set_title(f"{name}: {Path(img).name}", fontsize=8)
        row[1].imshow(small(ROOT / m, True), cmap="gray", vmin=0, vmax=255); row[1].set_title(Path(m).name, fontsize=8)
        for a in row:
            a.axis("off")
    fig.suptitle("PRIVATE - extra POLO folders (single untagged / plate-only masks)"); fig.tight_layout(); save_fig(fig, PRIV, "extra_folders_examples_PRIVATE")
    # EXIF-rotated example
    img = "GHEIMEH/GHEIMEH-13-annonated/gheimeh-250-top (1).jpg"; m = "GHEIMEH/GHEIMEH-13-annonated/gheimeh-250-top (1)-tag-GHEIMEH.png"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for a, im, t in zip(axes, [small(ROOT / img), small(ROOT / img, transpose=True), small(ROOT / m, True)],
                        ["stored pixels (portrait, EXIF orientation 8)", "after EXIF transpose", "mask as stored (landscape)"]):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None); a.set_title(t, fontsize=9); a.axis("off")
    fig.suptitle("PRIVATE - mask/image size mismatch is an EXIF-orientation effect"); save_fig(fig, PRIV, "exif_rotation_example_PRIVATE")


if __name__ == "__main__":
    main()
