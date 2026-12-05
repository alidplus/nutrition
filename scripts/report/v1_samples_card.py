"""Dataset card data for Ali's own v1 samples (2 triplets so far).

Public outputs: inventory CSV, mask grey-value histogram CSV + figure, manifest schema CSV (aggregates only, no pixels).
Private output (gitignored): gallery with the photos themselves -> report/private/.
"""
from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import DATASETS, REPORT, SAMPLES, provenance, save_fig, style, write_csv, write_json

OUT = DATASETS / "v1_samples"
DATA, FIG = OUT / "data", OUT / "figures"
PRIVATE = REPORT / "private" / "datasets_v1_samples" / "figures"
files = [(n, k, SAMPLES / f"{n}{s}.jpg") for n in ("sample1", "sample2") for k, s in (("rgb", ""), ("dish_mask", "-dish-mask"), ("food_mask", "-food-mask"))]

inv, hist = [], []
for n, k, p in files:
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    chans = 1 if a.ndim == 2 else a.shape[2]
    if k != 'rgb' and a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)  # masks may be stored as 3-channel JPEG
    row = {"image": n, "kind": k, "file_bytes": p.stat().st_size, "width_px": a.shape[1], "height_px": a.shape[0], "channels_in_file": chans}
    if k != "rgb":
        c = np.bincount(a.reshape(-1), minlength=256)
        for v in range(256):
            hist.append({"image": n, "kind": k, "gray_value": v, "pixel_count": int(c[v])})
        b = a > 127
        row.update({"n_unique_gray_values": int((c > 0).sum()), "pixels_value_0_to_20": int(c[:21].sum()), "pixels_value_21_to_234": int(c[21:235].sum()),
                    "pixels_value_235_to_255": int(c[235:].sum()), "foreground_pixels_gt127": int(b.sum()), "foreground_fraction": float(b.mean()),
                    "n_connected_components_gt127": int(cv2.connectedComponentsWithStats(b.astype(np.uint8))[0] - 1)})
    inv.append(row)
write_csv(DATA / "samples_inventory.csv", inv, list({k: 0 for r in inv for k in r}))
write_csv(DATA / "mask_gray_histogram.csv", hist)
d, f = pd.DataFrame(inv), pd.read_csv(DATA / "mask_gray_histogram.csv")
# relation between masks (food inside dish?)
rel = []
for n in ("sample1", "sample2"):
    D = cv2.imread(str(SAMPLES / f"{n}-dish-mask.jpg"), 0) > 127; F = cv2.imread(str(SAMPLES / f"{n}-food-mask.jpg"), 0) > 127
    rel.append({"image": n, "dish_px": int(D.sum()), "food_px": int(F.sum()), "food_inside_dish_px": int((F & D).sum()), "food_outside_dish_px": int((F & ~D).sum())})
write_csv(DATA / "mask_relation.csv", rel)
schema = [("dish_id", "str", "one physical plate; photos of the same plate share it (split unit)"), ("image_path", "path", "RGB photo (JPEG)"),
          ("dish_mask_path", "path", "binary mask of the whole plate silhouette (food included)"), ("food_mask_path", "path", "binary mask of the food only"),
          ("food_class", "str", "polo | ghormeh | gheymeh | estamboli (Persian names also accepted)"), ("plate_type", "str", "one of 6 ids (3 colours x 2 types)"),
          ("volume_ml", "float", "measured food volume in millilitres (> 0); constant across photos of a dish")]
write_csv(DATA / "expected_manifest_schema.csv", [{"column": a, "type": b, "meaning": c} for a, b, c in schema])
write_json(DATA / "provenance.json", provenance("ml/scripts/report/v1_samples_card.py"))

style()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a, n in zip(ax, ("sample1", "sample2")):
    for k, c in (("dish_mask", "#1f77b4"), ("food_mask", "#d62728")):
        q = f[(f.image == n) & (f.kind == k)]
        a.bar(q.gray_value, q.pixel_count, width=1, color=c, alpha=.6, label=k)
    a.set_yscale("log"); a.set(xlabel="grey value (0-255)", title=f"{n}: mask pixel values"); a.legend()
ax[0].set_ylabel("pixels (count, log scale)")
fig.suptitle("Masks are JPEG-compressed: values are not only 0/255 -> threshold at > 127")
save_fig(fig, FIG, "mask_gray_histogram")
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for i, n in enumerate(("sample1", "sample2")):
    for j, (s, t) in enumerate((("", "photo"), ("-dish-mask", "dish mask"), ("-food-mask", "food mask"))):
        im = cv2.imread(str(SAMPLES / f"{n}{s}.jpg")); axes[i, j].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); axes[i, j].axis("off"); axes[i, j].set_title(f"{n} {t}")
fig.suptitle("PRIVATE gallery of Ali's samples (not committed)")
save_fig(fig, PRIVATE, "samples_gallery_PRIVATE")
