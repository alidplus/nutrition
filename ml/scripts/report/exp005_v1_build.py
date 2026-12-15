"""EXP-005: records for the v1 dataset build (overlay checks, split charts, summary tables).

Reads ml/data_manifest/*.csv and the SSD cache; writes
  report/experiments/EXP-005_v1_dataset_build/{data,figures}/...
  report/private/EXP-005_v1_dataset_build/*.jpg   (overlays that show Ali's photos; gitignored)
No training.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import PROJECT_ROOT, REPORT, save_fig, style, write_csv  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ML = PROJECT_ROOT / "ml"
MAN = ML / "data_manifest"
CACHE = ML / "cache"
EXP = REPORT / "experiments" / "EXP-005_v1_dataset_build"
DATA, FIGS = EXP / "data", EXP / "figures"
PRIV = REPORT / "private" / "EXP-005_v1_dataset_build"
FOODS = ["ESTAMBOLI", "GHEIMEH", "GHORMEH", "POLO"]
FOOD_COLORS = {"ESTAMBOLI": "#ff7f0e", "GHEIMEH": "#d62728", "GHORMEH": "#2ca02c", "POLO": "#1f77b4"}


def load():
    d = pd.read_csv(MAN / "dishes.csv", dtype=str, keep_default_na=False)
    i = pd.read_csv(MAN / "images.csv", dtype=str, keep_default_na=False)
    s = pd.read_csv(MAN / "splits.csv", dtype=str, keep_default_na=False)
    return d, i, s


# ------------------------------------------------------------------ overlays
def overlay_panel(size: int, image_id: str, label: str) -> Image.Image:
    root = CACHE / f"v1_{size}"
    im = Image.open(root / "images" / f"{image_id}.jpg").convert("RGB")
    a = np.asarray(im).astype(np.float32)
    fp, cp = root / "masks_food" / f"{image_id}.png", root / "masks_container" / f"{image_id}.png"
    if cp.exists():
        c = np.asarray(Image.open(cp)) > 127
        edge = c ^ np.roll(c, 2, axis=0) | (c ^ np.roll(c, 2, axis=1))
        a[edge] = [0, 255, 255]
    if fp.exists():
        f = np.asarray(Image.open(fp)) > 127
        a[f] = a[f] * 0.55 + np.array([255, 0, 0]) * 0.45
    out = Image.fromarray(a.astype(np.uint8))
    out.thumbnail((360, 360))
    canvas = Image.new("RGB", (out.width, out.height + 34), "white")
    canvas.paste(out, (0, 34))
    dr = ImageDraw.Draw(canvas)
    dr.text((3, 2), label[:60], fill="black")
    dr.text((3, 17), image_id[:60], fill="black")
    return canvas


def grid(panels, cols, path):
    w = max(p.width for p in panels)
    h = max(p.height for p in panels)
    rows = (len(panels) + cols - 1) // cols
    g = Image.new("RGB", (cols * (w + 6), rows * (h + 6)), "white")
    for k, p in enumerate(panels):
        g.paste(p, ((k % cols) * (w + 6) + 3, (k // cols) * (h + 6) + 3))
    path.parent.mkdir(parents=True, exist_ok=True)
    g.save(path, quality=88)
    print("saved", path)


def overlays(i: pd.DataFrame, seed=42):
    ann = i[(i.annotated == "1") & (i.excluded == "0")].copy()
    special = {
        "zip-only POLO-14": ann.dish_id == "POLO-14",
        "zip-only GHEIMEH-12b": ann.dish_id == "GHEIMEH-12b",
        "task-named masks GHORMEH-18": (ann.dish_id == "GHORMEH-18") & (ann.food_mask_source == "annotated_folder_png_task_named"),
        "POLO-5 left-A (7) food mask from zip": ann.image_id.str.startswith("POLO-5__polo_175_left_A_7"),
        "GHORMEH-7 untagged container mask": ann.image_id.str.startswith("GHORMEH-7__ghormeh_200_right_C_5"),
        "GHEIMEH-4a tag GHORMEH": ann.dish_id == "GHEIMEH-4a",
        "GHEIMEH-1 ghormeh-named": ann["flags"].str.contains("filename_food_differs_from_folder"),
        "top- typo": ann["flags"].str.contains("filename_typo_top_dash"),
        "EXIF rotated": ann.exif_orientation.isin(["3", "6", "8"]),
        "GHEIMEH-2 disk vs zip diff": ann.image_id.str.startswith("GHEIMEH-2__gheimeh_150_right_A_6"),
        "GHORMEH-3 newest zip": ann.dish_id == "GHORMEH-3",
        "GHEIMEH-21 BLACK BOW typo": ann.image_id.str.startswith("GHEIMEH-21__gheimeh_300_left_A_33"),
    }
    rng = np.random.default_rng(seed)
    panels, rows = [], []
    for label, m in special.items():
        sub = ann[m]
        if len(sub) == 0:
            continue
        take = sub.iloc[sorted(rng.choice(len(sub), size=min(2, len(sub)), replace=False))]
        for _, r in take.iterrows():
            panels.append(overlay_panel(1024, r.image_id, label))
            rows.append({"panel": label, "image_id": r.image_id, "dish_id": r.dish_id, "view": r.view, "height": r.height,
                         "food_mask_source": r.food_mask_source, "container_mask_source": r.container_mask_source})
    grid(panels, 6, PRIV / "overlay_special_cases_1024.jpg")
    # random sample across foods and views, 1024 and 640
    rnd = []
    for f in FOODS:
        sub = ann[ann.food_class == f]
        rnd += [sub.iloc[k] for k in sorted(rng.choice(len(sub), size=4, replace=False))]
    for size in (1024, 640):
        if not (CACHE / f"v1_{size}" / "index.csv").exists():
            continue
        ps = [overlay_panel(size, r.image_id, f"{r.food_class} {r.view}-{r.height or 'top'} ({size})") for r in rnd]
        grid(ps, 8, PRIV / f"overlay_random_sample_{size}.jpg")
    for r in rnd:
        rows.append({"panel": "random sample", "image_id": r.image_id, "dish_id": r.dish_id, "view": r.view, "height": r.height,
                     "food_mask_source": r.food_mask_source, "container_mask_source": r.container_mask_source})
    write_csv(DATA / "overlay_check_panels.csv", rows, list(rows[0].keys()))


# ------------------------------------------------------------------ split charts
def split_charts(d, i, s):
    style()
    s = s[s.excluded == "0"].copy()
    n_img = i[(i.annotated == "1") & (i.excluded == "0")].groupby("dish_id").size()
    s["n_annotated_images"] = s.dish_id.map(n_img).fillna(0).astype(int)
    rows = []
    protocols = [("fixed", s.fixed_split)] + [(f"cv_fold{k}_as_val", np.where(s.cv_fold == str(k), "val", "train")) for k in range(5)]
    for pname, part in protocols:
        tmp = s.assign(part=list(part))
        for keys in (["food_class"], ["container"], ["weight_g"]):
            for (kv, p), sub in tmp.groupby([keys[0], "part"]):
                rows.append({"protocol": pname, "part": p, "breakdown": keys[0], "value": kv, "n_dishes": len(sub),
                             "n_batch_groups": sub.batch_group.nunique(), "n_annotated_images": int(sub.n_annotated_images.sum())})
        for p, sub in tmp.groupby("part"):
            rows.append({"protocol": pname, "part": p, "breakdown": "all", "value": "all", "n_dishes": len(sub),
                         "n_batch_groups": sub.batch_group.nunique(), "n_annotated_images": int(sub.n_annotated_images.sum())})
    loco = pd.read_csv(MAN / "leave_one_container_out.csv", dtype=str, keep_default_na=False)
    loco = loco[loco.role != "excluded"]
    for (c, role), sub in loco.groupby(["held_out_container", "role"]):
        rows.append({"protocol": f"loco_{c}", "part": role, "breakdown": "all", "value": "all", "n_dishes": len(sub),
                     "n_batch_groups": sub.batch_group.nunique(), "n_annotated_images": int(sub.dish_id.map(n_img).fillna(0).sum())})
        for f, ss in sub.groupby("food_class"):
            rows.append({"protocol": f"loco_{c}", "part": role, "breakdown": "food_class", "value": f, "n_dishes": len(ss),
                         "n_batch_groups": ss.batch_group.nunique(), "n_annotated_images": int(ss.dish_id.map(n_img).fillna(0).sum())})
    cols = ["protocol", "part", "breakdown", "value", "n_dishes", "n_batch_groups", "n_annotated_images"]
    write_csv(DATA / "split_counts.csv", rows, cols)
    df = pd.DataFrame(rows)

    # figure 1: fixed split by food / container / weight
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    parts = ["train", "val", "test"]
    pcol = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#d62728"}
    for ax, bd, title in zip(axes, ["food_class", "container", "weight_g"], ["food class", "container", "weight (g)"]):
        sub = df[(df.protocol == "fixed") & (df.breakdown == bd)]
        vals = sorted(sub.value.unique(), key=lambda v: (len(v), v)) if bd == "weight_g" else sorted(sub.value.unique())
        x = np.arange(len(vals))
        wdt = 0.27
        for j, p in enumerate(parts):
            y = [int(sub[(sub.value == v) & (sub.part == p)].n_dishes.sum()) for v in vals]
            ax.bar(x + (j - 1) * wdt, y, wdt, label=p, color=pcol[p])
        ax.set_xticks(x, vals, rotation=0 if bd != "container" else 20)
        ax.set_xlabel(title)
        ax.set_ylabel("dishes")
        ax.set_title(f"Fixed split by {title}")
    axes[0].legend()
    fig.suptitle("v1 fixed train/val/test split (grouped by batch_group, seed 42)")
    fig.tight_layout()
    sub = df[(df.protocol == "fixed") & (df.breakdown != "all")]
    sub.to_csv(FIGS / "fixed_split_counts.csv", index=False)
    save_fig(fig, FIGS, "fixed_split_counts")

    # figure 2: CV folds by food and container
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, bd, title in zip(axes, ["food_class", "container"], ["food class", "container"]):
        bottom = np.zeros(5)
        vals = sorted(s[bd].unique())
        for v in vals:
            y = [int(((s.cv_fold == str(k)) & (s[bd] == v)).sum()) for k in range(5)]
            ax.bar(range(5), y, bottom=bottom, label=v)
            bottom += np.array(y)
        ax.set_xticks(range(5), [f"fold {k}" for k in range(5)])
        ax.set_ylabel("dishes in fold (validation part)")
        ax.set_title(f"5-fold CV by {title}")
        ax.legend(fontsize=8)
    fig.suptitle("v1 5-fold grouped CV: composition of each fold (seed 42)")
    fig.tight_layout()
    cvrows = []
    for k in range(5):
        for bd in ("food_class", "container", "weight_g"):
            for v, n in s[s.cv_fold == str(k)].groupby(bd).size().items():
                cvrows.append({"cv_fold": k, "breakdown": bd, "value": v, "n_dishes": int(n)})
    pd.DataFrame(cvrows).to_csv(FIGS / "cv_fold_counts.csv", index=False)
    save_fig(fig, FIGS, "cv_fold_counts")


def summary(d, i, s):
    ann = i[i.annotated == "1"]
    rows = [
        {"item": "dishes", "value": len(d)},
        {"item": "dishes excluded (GHORMEH-17b)", "value": int((d.excluded == "1").sum())},
        {"item": "batch groups (a/b merged)", "value": d.batch_group.nunique()},
        {"item": "image rows (photos, annotated copies merged with raw)", "value": len(i)},
        {"item": "annotated image rows", "value": len(ann)},
        {"item": "annotated images used (not excluded)", "value": int(((ann.excluded == "0")).sum())},
        {"item": "annotated images with food and container mask", "value": int(((ann.has_food_mask == "1") & (ann.has_container_mask == "1")).sum())},
        {"item": "annotated images with food and container mask, used", "value": int(((ann.has_food_mask == "1") & (ann.has_container_mask == "1") & (ann.excluded == "0")).sum())},
        {"item": "raw (unannotated) image rows", "value": int((i.annotated == "0").sum())},
        {"item": "broken files", "value": int((i.broken == "1").sum())},
        {"item": "excluded image rows (all reasons)", "value": int((i.excluded == "1").sum())},
        {"item": "excluded image rows in GHORMEH-17b", "value": int(((i.excluded == "1") & (i.dish_id == "GHORMEH-17b")).sum())},
    ]
    for f in FOODS:
        rows.append({"item": f"dishes {f}", "value": int((d.food_class == f).sum())})
    write_csv(DATA / "dataset_counts.csv", rows, ["item", "value"])
    for r in rows:
        print(r)


if __name__ == "__main__":
    d, i, s = load()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "summary"):
        summary(d, i, s)
    if what in ("all", "splits"):
        split_charts(d, i, s)
    if what in ("all", "overlays"):
        overlays(i)
