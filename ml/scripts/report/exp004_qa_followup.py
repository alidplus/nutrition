"""EXP-004: read-only QA follow-up on the v1 labeled dataset (after Ali's answers of 2026-12-14).

Stages: q6 (mislabeled names/tags), q8 (broken photos), q5 (container-ellipse elevation), ratio (vol3/vol1), figures, previews (private).
Nothing under labeled/ is written. Zips are only read with zipfile.
"""
import csv, hashlib, io, json, os, re, subprocess, sys, zipfile
from collections import Counter, defaultdict
from datetime import datetime

ROOT = "/run/media/ali/STORAGE/nutrition/labeled"
REPO = "/home/ali/www/nutrition-ai"
EXP = f"{REPO}/report/experiments/EXP-004_dataset_qa_followup"
E3 = f"{REPO}/report/experiments/EXP-003_v1_dataset_audit/data"
PRIV = f"{REPO}/report/private/EXP-004_dataset_qa_followup"
DATA = f"{EXP}/data"


def sha1(b):
    return hashlib.sha1(b).hexdigest()


def wcsv(name, rows, fields=None):
    os.makedirs(DATA, exist_ok=True)
    if not rows:
        rows = []
    fields = fields or (list(rows[0].keys()) if rows else [])
    with open(f"{DATA}/{name}", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", name, len(rows))


def rel(p):
    return os.path.relpath(p, ROOT)


def exif_dt(path_or_bytes):
    from PIL import Image
    try:
        src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
        ex = Image.open(src).getexif()
        return ex.get_ifd(0x8769).get(36867) or ex.get(306) or ""
    except Exception as e:
        return f"ERR:{type(e).__name__}"


def all_files():
    for dp, dn, fn in os.walk(ROOT):
        for f in fn:
            yield os.path.join(dp, f)


def zip_files():
    return [p for p in all_files() if p.lower().endswith(".zip")]


# ---------------------------------------------------------------- Q6
def stage_q6():
    from PIL import Image
    import numpy as np
    foods = ("POLO", "GHORMEH", "GHEIMEH", "ESTAMBOLI")
    rows = []
    # (a) every file under GHEIMEH whose name contains 'ghormeh' (case-insensitive)
    # plus every mask/tag anywhere whose food tag disagrees with the top-level folder
    tag_re = re.compile(r"-tag-([A-Za-z ]+?)(?:-0)?\.png$", re.I)
    for p in all_files():
        r = rel(p)
        top = r.split(os.sep)[0]
        base = os.path.basename(p)
        reasons = []
        if "ghormeh" in base.lower() and top == "GHEIMEH":
            reasons.append("name contains 'ghormeh' under GHEIMEH/")
        m = tag_re.search(base)
        if m and top in foods:
            lab = m.group(1).strip().upper()
            if lab in foods and lab != top:
                reasons.append(f"food tag '{m.group(1)}' != folder '{top}'")
        if reasons:
            st = os.stat(p)
            rows.append(dict(kind="disk", rel_path=r, size_bytes=st.st_size,
                             mtime=datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                             reason="; ".join(reasons),
                             label_string=(m.group(1) if m else ""), sha1=sha1(open(p, "rb").read())))
    # zips: entries named ghormeh under GHEIMEH, JSON entries, entries with a food tag != folder
    for z in zip_files():
        r = rel(z)
        top = r.split(os.sep)[0]
        with zipfile.ZipFile(z) as zf:
            for i in zf.infolist():
                n = i.filename
                reasons = []
                if "ghormeh" in n.lower() and top == "GHEIMEH":
                    reasons.append("zip entry name contains 'ghormeh' under GHEIMEH/")
                if n.lower().endswith(".json"):
                    reasons.append("JSON entry")
                m = tag_re.search(os.path.basename(n))
                if m and top in foods:
                    lab = m.group(1).strip().upper()
                    if lab in foods and lab != top:
                        reasons.append(f"zip entry food tag '{m.group(1)}' != folder '{top}'")
                if reasons:
                    rows.append(dict(kind="zip_entry", rel_path=f"{r}!{n}", size_bytes=i.file_size,
                                     mtime="-".join(f"{x:02d}" for x in i.date_time[:3]) + " " + ":".join(f"{x:02d}" for x in i.date_time[3:]),
                                     reason="; ".join(reasons), label_string=(m.group(1) if m else ""), sha1=""))
    for x in rows:
        x["folder"] = x["rel_path"].split(os.sep)[1]
    wcsv("q6_ghormeh_named_or_tagged_in_gheimeh.csv", sorted(rows, key=lambda x: x["rel_path"]))

    # (b) identity of the ghormeh-* photos in GHEIMEH-1-annonated: full SHA-1 against every jpg in the tree
    A = f"{ROOT}/GHEIMEH/GHEIMEH-1-annonated"
    targets = {f: sha1(open(os.path.join(A, f), "rb").read()) for f in sorted(os.listdir(A)) if f.lower().startswith("ghormeh") and f.endswith(".jpg")}
    ev = []
    jpgs = [p for p in all_files() if p.lower().endswith((".jpg", ".jpeg"))]
    sizes = {os.path.getsize(os.path.join(A, f)) for f in targets}
    for p in jpgs:
        if os.path.getsize(p) in sizes:
            h = sha1(open(p, "rb").read())
            for f, th in targets.items():
                if h == th and rel(p) != f"GHEIMEH/GHEIMEH-1-annonated/{f}":
                    ev.append(dict(annotated_file=f"GHEIMEH/GHEIMEH-1-annonated/{f}", identical_file=rel(p),
                                   size_bytes=os.path.getsize(p), sha1=h, exif_datetime=exif_dt(p),
                                   match_type="identical bytes (full SHA-1)"))
    # neighbouring numbering in raw GHEIMEH-1 front-A
    R = f"{ROOT}/GHEIMEH/GHEIMEH-1"
    nb = []
    for f in sorted(os.listdir(R)):
        m = re.match(r"(.+)-150-front-A \((\d+)\)\.jpg$", f)
        if m:
            nb.append((int(m.group(2)), f, exif_dt(os.path.join(R, f))))
    for k, f, dt in sorted(nb):
        ev.append(dict(annotated_file="", identical_file=f"GHEIMEH/GHEIMEH-1/{f}", size_bytes=os.path.getsize(os.path.join(R, f)),
                       sha1="", exif_datetime=dt, match_type=f"neighbourhood: raw GHEIMEH-1 front-A shot {k}, name prefix '{f.split('-')[0]}'"))
    wcsv("q6_gheimeh1_identity_evidence.csv", ev)

    # GHEIMEH-4a food masks: do they cover the food? compare foreground with GHEIMEH-4b (same weight/plate replicate) masks? -> overlay previews instead
    return rows


# ---------------------------------------------------------------- Q8
def jpeg_check(b):
    from PIL import Image
    out = {}
    out["starts_with_ffd8"] = b[:2] == b"\xff\xd8"
    out["has_ffd9_eoi"] = b"\xff\xd9" in b
    if len(b) == 0:
        out["pil_verify"] = "empty file"
        out["pil_load"] = "empty file"
        return out
    try:
        Image.open(io.BytesIO(b)).verify()
        out["pil_verify"] = "ok"
    except Exception as e:
        out["pil_verify"] = f"{type(e).__name__}: {e}"[:200]
    try:
        im = Image.open(io.BytesIO(b)); im.load()
        out["pil_load"] = f"ok {im.size[0]}x{im.size[1]}"
    except Exception as e:
        out["pil_load"] = f"{type(e).__name__}: {e}"[:200]
    return out


def stage_q8():
    bad = [
        "GHORMEH/GHORMEH-11b/IMG_20260130_140704.jpg", "GHORMEH/GHORMEH-11b/IMG_20260130_140706.jpg",
        "GHORMEH/GHORMEH-11b/IMG_20260130_140707.jpg", "GHORMEH/GHORMEH-11b/IMG_20260130_140709.jpg",
        "GHORMEH/GHORMEH-11b/IMG_20260130_140712.jpg", "GHORMEH/GHORMEH-11b/IMG_20260130_140713.jpg",
        "GHORMEH/GHORMEH-11b/IMG_20260130_140715.jpg", "GHORMEH/GHORMEH-11b/IMG_20260130_140716.jpg",
        "GHORMEH/GHORMEH-11b/IMG_20260130_140717.jpg", "POLO/POLO-13/polo-250-back-C (6).jpg",
        "GHORMEH/GHORMEH-15b/IMG_20260324_181949.jpg",
    ]
    rows = []
    disk = list(all_files())
    zips = zip_files()
    zip_index = []  # (zip, entry, size)
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for i in zf.infolist():
                zip_index.append((z, i.filename, i.file_size))
    for r in bad:
        p = os.path.join(ROOT, r)
        b = open(p, "rb").read()
        st = os.stat(p)
        chk = jpeg_check(b)
        try:
            ftype = subprocess.run(["file", "-b", p], capture_output=True, text=True).stdout.strip()
        except Exception as e:
            ftype = str(e)
        base = os.path.basename(r)
        stem = os.path.splitext(base)[0]
        same_name = [rel(q) for q in disk if os.path.basename(q) == base and rel(q) != r]
        # same photo number / id: IMG timestamp id, or the stem for polo
        key = stem
        same_key = [rel(q) for q in disk if key in os.path.basename(q) and rel(q) != r and os.path.basename(q) != base]
        zname = [f"{rel(z)}!{n}" for z, n, s in zip_index if os.path.basename(n) == base or key in n]
        # content-based: for the polo file, search zips for images? zips only hold masks. 
        row = dict(rel_path=r, full_path=p, size_bytes=st.st_size,
                   mtime=datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                   file_cmd=ftype, first16_hex=b[:16].hex(), last16_hex=b[-16:].hex(), **chk,
                   same_name_elsewhere_on_disk="; ".join(same_name), same_stem_other_files_on_disk="; ".join(same_key),
                   zip_entries_matching_name_or_stem="; ".join(zname))
        rows.append(row)
    # context: capture-time ordering of the folders holding the broken files
    ctx = []
    for d in ["GHORMEH/GHORMEH-11b", "POLO/POLO-13", "GHORMEH/GHORMEH-15b"]:
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            p = os.path.join(ROOT, d, f)
            if not os.path.isfile(p) or not f.lower().endswith(".jpg"):
                continue
            ctx.append(dict(folder=d, file=f, size_bytes=os.path.getsize(p),
                            mtime=datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M:%S"),
                            exif_datetime_original=exif_dt(p)))
    wcsv("q8_folder_context_exif_times.csv", ctx)
    # also: all jpg files in the tree that fail to load, to be sure the list is complete
    from PIL import Image
    fail = []
    for p in disk:
        if p.lower().endswith((".jpg", ".jpeg")):
            try:
                if os.path.getsize(p) == 0:
                    raise OSError("zero bytes")
                im = Image.open(p); im.load()
            except Exception as e:
                fail.append(dict(rel_path=rel(p), size_bytes=os.path.getsize(p), error=f"{type(e).__name__}: {e}"[:200]))
    wcsv("q8_all_unloadable_jpegs.csv", fail, ["rel_path", "size_bytes", "error"])
    wcsv("q8_broken_photos.csv", rows)
    return rows


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("q6", "all"):
        stage_q6()
    if stage in ("q8", "all"):
        stage_q8()


# ---------------------------------------------------------------- Q5: container ellipse -> elevation
FOODS = ("POLO", "GHORMEH", "GHEIMEH", "ESTAMBOLI")
CONTAINER_TAGS = ("GRAY PLATE", "PINK PLATE", "BLACK PLATE", "BLACK BOWL")
SIDE_VIEWS = ("front", "back", "left", "right")


def fit_container_ellipse(mask_path, image_path):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    m = np.asarray(Image.open(mask_path).convert("L"))
    with Image.open(image_path) as im:
        orient = im.getexif().get(274, 1)
        iw, ih = im.size
    rotated = False
    if m.shape == (iw, ih) and m.shape != (ih, iw) and orient in (5, 6, 7, 8):
        # mask is stored in the EXIF-rotated frame; nothing to do (ratio is rotation invariant anyway)
        rotated = True
    b = (m > 127).astype(np.uint8)
    cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 5:
        return None
    (cx, cy), (ax1, ax2), ang = cv2.fitEllipse(c)
    major, minor = max(ax1, ax2), min(ax1, ax2)
    hull = cv2.convexHull(c)
    area = float(cv2.contourArea(c))
    hull_area = float(cv2.contourArea(hull))
    ell_area = np.pi * major * minor / 4
    h, w = b.shape
    x, y, bw, bh = cv2.boundingRect(c)
    touches = int(x <= 1) + int(y <= 1) + int(x + bw >= w - 2) + int(y + bh >= h - 2)
    return dict(major_px=round(major, 1), minor_px=round(minor, 1), axis_ratio_minor_over_major=minor / major if major else np.nan,
                ellipse_angle_deg=round(ang, 1), contour_area_px=area, solidity=area / hull_area if hull_area else np.nan,
                contour_area_over_ellipse_area=area / ell_area if ell_area else np.nan, n_external_contours=len(cnts),
                touches_border=touches, mask_h=h, mask_w=w, exif_orientation=orient, mask_in_rotated_frame=rotated)


def stage_q5(n_dishes_per_cell=2, max_shots_per_view=2):
    import numpy as np
    import pandas as pd
    inv = pd.read_csv(f"{E3}/file_inventory.csv.gz")
    ms = pd.read_csv(f"{E3}/mask_stats.csv")
    ct = inv[(inv.folder_role == "annotated") & (inv.ext == "png") & inv.fn_tag.notna()].copy()
    ct["tag_u"] = ct.fn_tag.astype(str).str.upper().str.strip()
    cont = ct[ct.tag_u.isin(CONTAINER_TAGS)]
    rows = []
    dish_container = cont.groupby("sample_id").tag_u.agg(lambda s: s.value_counts().index[0]).to_dict()
    for food in FOODS:
        dishes = sorted(d for d in dish_container if d.startswith(food + "-"))
        for ctag in sorted({dish_container[d] for d in dishes}):
            cell = [d for d in dishes if dish_container[d] == ctag]
            # spread the choice across the weight range: first and last dish of the cell
            pick = [cell[0]] if len(cell) == 1 else [cell[0], cell[-1]]
            pick = pick[:n_dishes_per_cell]
            for d in pick:
                sub = cont[(cont.sample_id == d) & cont.fn_view.isin(SIDE_VIEWS)]
                for (view, elev), g in sub.groupby(["fn_view", "fn_elev"]):
                    g = g.sort_values("fn_idx").head(max_shots_per_view)
                    for _, r in g.iterrows():
                        food_mask = None
                        rows.append(dict(food=food, container_tag=ctag, sample_id=d, view=view, height_letter=elev,
                                         shot_idx=int(r.fn_idx), mask_path=r.rel_path,
                                         image_path=r.paired_image if isinstance(r.paired_image, str) else ""))
    out = []
    for r in rows:
        img = r["image_path"]
        if not img:
            stem = os.path.basename(r["mask_path"]).split("-tag-")[0]
            cand = os.path.join(os.path.dirname(r["mask_path"]), stem + ".jpg")
            img = cand if os.path.exists(os.path.join(ROOT, cand)) else ""
        r["image_path"] = img
        fit = fit_container_ellipse(os.path.join(ROOT, r["mask_path"]), os.path.join(ROOT, img)) if img else None
        if fit is None:
            r["fit_ok"] = False
        else:
            r.update(fit)
            r["fit_ok"] = True
            q = min(1.0, max(0.0, fit["axis_ratio_minor_over_major"]))
            r["elevation_deg_arcsin"] = float(np.degrees(np.arcsin(q)))
        # food coverage of container: fraction of container pixels also in food mask
        out.append(r)
        print(r["sample_id"], r["view"], r["height_letter"], r.get("axis_ratio_minor_over_major"), flush=True)
    df = pd.DataFrame(out)
    # food-inside / coverage from EXP-003 mask stats
    m2 = ms[["mask_path", "food_inside_container_frac", "food_to_container_area_ratio"]].drop_duplicates("mask_path")
    df.to_csv(f"{DATA}/q5_ellipse_fits.csv", index=False)
    print("wrote q5_ellipse_fits.csv", len(df))


def stage_q5_post():
    """Add food-coverage info and per-height summaries to q5_ellipse_fits.csv."""
    import numpy as np
    import pandas as pd
    df = pd.read_csv(f"{DATA}/q5_ellipse_fits.csv")
    ms = pd.read_csv(f"{E3}/mask_stats.csv")
    food_masks = ms[~ms.tag.astype(str).str.upper().str.contains("PLATE|BOWL")][["image_path", "food_inside_container_frac", "food_to_container_area_ratio"]].drop_duplicates("image_path")
    df = df.drop(columns=[c for c in ("food_inside_container_frac", "food_to_container_area_ratio") if c in df.columns])
    df = df.merge(food_masks, on="image_path", how="left")
    df["container_kind"] = np.where(df.container_tag.str.contains("BOWL"), "bowl", "plate")
    df.to_csv(f"{DATA}/q5_ellipse_fits.csv", index=False)
    ok = df[df.fit_ok == True]
    def summ(g, label):
        return dict(group=label, n=len(g),
                    ratio_median=g.axis_ratio_minor_over_major.median(), ratio_q25=g.axis_ratio_minor_over_major.quantile(.25),
                    ratio_q75=g.axis_ratio_minor_over_major.quantile(.75), ratio_min=g.axis_ratio_minor_over_major.min(),
                    ratio_max=g.axis_ratio_minor_over_major.max(),
                    elevation_deg_median=g.elevation_deg_arcsin.median(), elevation_deg_q25=g.elevation_deg_arcsin.quantile(.25),
                    elevation_deg_q75=g.elevation_deg_arcsin.quantile(.75),
                    solidity_median=g.solidity.median(), n_touching_border=int((g.touches_border > 0).sum()))
    rows = []
    for h, g in ok.groupby("height_letter"):
        rows.append(summ(g, f"all side views, height {h}"))
    for (h, k), g in ok.groupby(["height_letter", "container_kind"]):
        rows.append(summ(g, f"{k}, height {h}"))
    for (h, f), g in ok.groupby(["height_letter", "food"]):
        rows.append(summ(g, f"{f}, height {h}"))
    s = pd.DataFrame(rows).round(4)
    s.to_csv(f"{DATA}/q5_ellipse_summary_by_height.csv", index=False)
    # per photo: does the ordering A<B<C hold within each dish x view?
    piv = ok.groupby(["sample_id", "view", "height_letter"]).elevation_deg_arcsin.median().unstack()
    piv = piv.dropna()
    piv["order_A_lt_B_lt_C"] = (piv["A"] < piv["B"]) & (piv["B"] < piv["C"])
    piv["A_lowest"] = (piv["A"] < piv["B"]) & (piv["A"] < piv["C"])
    piv["C_highest"] = (piv["C"] > piv["A"]) & (piv["C"] > piv["B"])
    piv.reset_index().round(2).to_csv(f"{DATA}/q5_height_order_within_dish_view.csv", index=False)
    print(s.to_string())
    print("dish-view groups", len(piv), "A<B<C", int(piv.order_A_lt_B_lt_C.sum()), "A lowest", int(piv.A_lowest.sum()), "C highest", int(piv.C_highest.sum()))


# ---------------------------------------------------------------- vol3 / vol1 ratio
def stage_ratio():
    import numpy as np
    import pandas as pd
    e = pd.read_csv(f"{E3}/excel_samples_public.csv")
    e = e[e.sample_id.notna()].copy()
    e["excluded"] = e.sample_id.eq("GHORMEH-17b")
    e["ratio_vol3_over_vol1"] = e.volume3_ml / e.volume1_ml
    e["ratio_vol1_over_vol3"] = e.volume1_ml / e.volume3_ml
    keep = ["sample_id", "food", "weight_g", "volume1_ml", "volume1_format", "volume3_ml", "volume3_format", "ratio_vol3_over_vol1", "ratio_vol1_over_vol3", "excluded"]
    per = e[keep].sort_values(["food", "sample_id"])
    per.round(4).to_csv(f"{DATA}/ratio_vol3_over_vol1_per_dish.csv", index=False)
    use = per[(~per.excluded) & per.ratio_vol3_over_vol1.notna()]
    rows = []
    for food, g in list(use.groupby("food")) + [("ALL", use)]:
        r = g.ratio_vol3_over_vol1
        n = len(r)
        sd = r.std(ddof=1)
        # log-scale spread -> multiplicative CV; bootstrap CI of the mean ratio
        rng = np.random.default_rng(0)
        boots = [rng.choice(r.values, n, replace=True).mean() for _ in range(10000)]
        rows.append(dict(food=food, n_dishes=n, n_excluded=int(per.excluded.sum()) if food == "ALL" else int(per[(per.food == food)].excluded.sum()),
                         n_missing_vol1_or_vol3=int((per[(per.food == food)] if food != "ALL" else per)[["volume1_ml", "volume3_ml"]].isna().any(axis=1).sum()),
                         ratio_mean=r.mean(), ratio_median=r.median(), ratio_std=sd, ratio_cv=sd / r.mean(),
                         ratio_min=r.min(), ratio_max=r.max(), ratio_mean_ci95_lo=np.percentile(boots, 2.5), ratio_mean_ci95_hi=np.percentile(boots, 97.5),
                         inverse_ratio_vol1_over_vol3_mean=(1 / r).mean(), inverse_ratio_vol1_over_vol3_cv=(1 / r).std(ddof=1) / (1 / r).mean(),
                         log_ratio_std=np.log(r).std(ddof=1)))
    s = pd.DataFrame(rows).round(4)
    s.to_csv(f"{DATA}/ratio_vol3_over_vol1_by_class.csv", index=False)
    # within-class spread explained by weight? correlation of ratio with weight
    cw = []
    for food, g in use.groupby("food"):
        cw.append(dict(food=food, pearson_r_ratio_vs_weight=np.corrcoef(g.weight_g, g.ratio_vol3_over_vol1)[0, 1],
                       spearman_r_ratio_vs_weight=g.weight_g.rank().corr(g.ratio_vol3_over_vol1.rank())))
    pd.DataFrame(cw).round(4).to_csv(f"{DATA}/ratio_vs_weight_correlation.csv", index=False)
    # leave-one-dish-out prediction error of real volume using class-mean ratio x visual volume (within-sample, optimistic)
    loo = []
    for food, g in use.groupby("food"):
        errs = []
        for i in g.index:
            tr = g.drop(i)
            pred = tr.ratio_vol3_over_vol1.mean() * g.loc[i, "volume1_ml"]
            errs.append(abs(pred - g.loc[i, "volume3_ml"]))
        base = []
        for i in g.index:
            tr = g.drop(i)
            base.append(abs(tr.volume3_ml.mean() - g.loc[i, "volume3_ml"]))
        loo.append(dict(food=food, n_dishes=len(g), loo_mae_ml_class_ratio_x_true_vol1=np.mean(errs),
                        loo_mae_pct_class_ratio_x_true_vol1=100 * np.mean(np.array(errs) / g.volume3_ml.values),
                        loo_mae_ml_class_mean_vol3_baseline=np.mean(base),
                        loo_mae_pct_class_mean_vol3_baseline=100 * np.mean(np.array(base) / g.volume3_ml.values)))
    pd.DataFrame(loo).round(3).to_csv(f"{DATA}/ratio_loo_conversion_error.csv", index=False)
    print(s.to_string()); print(pd.DataFrame(cw)); print(pd.DataFrame(loo))


# ---------------------------------------------------------------- previews (PRIVATE: contain Ali's photos)
def _load_img(p, size=640):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(os.path.join(ROOT, p))).convert("RGB")
    im.thumbnail((size, size))
    return im


def _overlay(img_rel, masks, size=640):
    import numpy as np
    from PIL import Image, ImageOps
    im = _load_img(img_rel, size)
    a = np.asarray(im).astype(float)
    colors = [(255, 40, 40), (40, 120, 255), (40, 220, 40)]
    for (mrel, ci) in masks:
        m = Image.open(os.path.join(ROOT, mrel)).convert("L")
        if m.size[0] != ImageOps.exif_transpose(Image.open(os.path.join(ROOT, img_rel))).size[0]:
            pass
        m = m.resize(im.size, Image.NEAREST)
        mm = np.asarray(m) > 127
        col = np.array(colors[ci % 3], float)
        a[mm] = 0.55 * a[mm] + 0.45 * col
        # contour
        import cv2
        cnts, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        edge = np.zeros(mm.shape, np.uint8)
        cv2.drawContours(edge, cnts, -1, 1, 2)
        a[edge > 0] = col
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def stage_previews():
    import matplotlib.pyplot as plt
    from PIL import Image, ImageFile, ImageOps
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    out = f"{PRIV}/previews"
    os.makedirs(out, exist_ok=True)
    made = []

    def save(fig, name):
        for ext in ("png",):
            fig.savefig(f"{out}/{name}.{ext}", dpi=110, bbox_inches="tight")
        plt.close(fig)
        made.append(f"{out}/{name}.png")

    # Q6a: GHEIMEH-4a food masks tagged GHORMEH, with GHEIMEH-4b (same 175 g, gray) and a GHORMEH dish for comparison
    panels = []
    for dish, stem in [("GHEIMEH-4a", "gheimeh-175-top (5)"), ("GHEIMEH-4a", "gheimeh-175-front-B (4)"),
                       ("GHEIMEH-4b", "gheimeh-175-top (5)"), ("GHORMEH-4", None), ("GHEIMEH-1", "gheimeh-150-top (12)")]:
        d = f"GHEIMEH/{dish}-annonated" if dish.startswith("GHEIMEH") else f"GHORMEH/{dish}-annonated"
        if stem is None:
            js = sorted(f for f in os.listdir(os.path.join(ROOT, d)) if "-top" in f and f.endswith(".jpg"))
            stem = js[0][:-4]
        img = f"{d}/{stem}.jpg"
        if not os.path.exists(os.path.join(ROOT, img)):
            js = sorted(f for f in os.listdir(os.path.join(ROOT, d)) if stem.split("-top")[0] in f and "-top" in f and f.endswith(".jpg"))
            img = f"{d}/{js[0]}"
        ms = sorted(f for f in os.listdir(os.path.join(ROOT, d)) if f.startswith(os.path.basename(img)[:-4] + "-tag-") and "PLATE" not in f and "BOWL" not in f)
        panels.append((f"{img}\nfood mask: {ms[0].split('-tag-')[-1] if ms else 'none'}", img, [(f"{d}/{m}", 0) for m in ms]))
    fig, axs = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
    for ax, (t, img, ms) in zip(axs, panels):
        ax.imshow(_overlay(img, ms)); ax.set_title(t, fontsize=7); ax.axis("off")
    fig.suptitle("PRIVATE - Q6a: GHEIMEH-4a food masks are tagged 'GHORMEH' (red = food mask)", fontsize=10)
    save(fig, "q6a_gheimeh4a_food_mask_tag_PRIVATE")

    # Q6b: ghormeh-* photos in GHEIMEH-1-annonated vs identical raw gheimeh-* photos and neighbours
    A = "GHEIMEH/GHEIMEH-1-annonated"; R = "GHEIMEH/GHEIMEH-1"
    items = [(f"{A}/ghormeh-150-front-A (13).jpg", "annotated copy\n'ghormeh-150-front-A (13).jpg'"),
             (f"{R}/gheimeh-150-front-A (13).jpg", "raw, identical bytes\n'gheimeh-150-front-A (13).jpg'"),
             (f"{A}/ghormeh-150-front-A (15).jpg", "annotated copy\n'ghormeh-150-front-A (15).jpg'"),
             (f"{R}/gheimeh-150-front-A (15).jpg", "raw, identical bytes\n'gheimeh-150-front-A (15).jpg'"),
             (f"{A}/ghormeh-150-front-A (17).jpg", "annotated copy\n'ghormeh-150-front-A (17).jpg'"),
             (f"{A}/gheimeh-150-front-A (16).jpg" if os.path.exists(f"{ROOT}/{A}/gheimeh-150-front-A (16).jpg") else f"{R}/gheimeh-150-front-A (16).jpg", "neighbour\n'...front-A (16)'"),
             ]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (p, t) in zip(axs.ravel(), items):
        ax.imshow(_load_img(p)); ax.set_title(t, fontsize=8); ax.axis("off")
    fig.suptitle("PRIVATE - Q6b: 'ghormeh-*' files in GHEIMEH-1-annonated are byte-identical copies of raw GHEIMEH-1 photos", fontsize=10)
    save(fig, "q6b_gheimeh1_ghormeh_named_PRIVATE")
    for n in (13, 15, 17):
        _load_img(f"{A}/ghormeh-150-front-A ({n}).jpg", 1024).save(f"{out}/q6b_gheimeh1_annotated_ghormeh-150-front-A_({n})_PRIVATE.jpg", quality=88)
        made.append(f"{out}/q6b_gheimeh1_annotated_ghormeh-150-front-A_({n})_PRIVATE.jpg")

    # Q6a single overlays
    for stem in ("gheimeh-175-top (5)", "gheimeh-175-front-B (4)"):
        d = "GHEIMEH/GHEIMEH-4a-annonated"
        ms = [(f"{d}/{m}", 0) for m in os.listdir(os.path.join(ROOT, d)) if m.startswith(stem + "-tag-GHORMEH")]
        _overlay(f"{d}/{stem}.jpg", ms, 1024).save(f"{out}/q6a_gheimeh4a_{stem.replace(' ', '')}_overlay_PRIVATE.jpg", quality=88)
        made.append(f"{out}/q6a_gheimeh4a_{stem.replace(' ', '')}_overlay_PRIVATE.jpg")

    # Q8: truncated POLO-12 photo and its neighbours; embedded JPEGs inside GHORMEH-15b file
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, f in zip(axs, ["polo-225-right-B (6).jpg", "polo-225-right-B (7).jpg", "polo-225-right-B (8).jpg"]):
        ax.imshow(_load_img(f"POLO/POLO-12/{f}")); ax.set_title(f"POLO/POLO-12/{f}" + ("\nTRUNCATED (no EOI)" if "(7)" in f else ""), fontsize=8); ax.axis("off")
    fig.suptitle("PRIVATE - Q8: truncated JPEG found by full decode", fontsize=10)
    save(fig, "q8_polo12_truncated_PRIVATE")
    b = open(f"{ROOT}/GHORMEH/GHORMEH-15b/IMG_20260324_181949.jpg", "rb").read()
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, k in zip(axs, (458752, 4358144)):
        im = Image.open(io.BytesIO(b[k:])); im = ImageOps.exif_transpose(im).convert("RGB"); im.thumbnail((640, 640))
        ax.imshow(im); ax.set_title(f"JPEG embedded at byte offset 0x{k:x}\nEXIF {im.getexif().get(306) or ''}", fontsize=8); ax.axis("off")
    axs[2].imshow(_load_img("GHORMEH/GHORMEH-15b/ghormeh-250-left-C (19).jpg")); axs[2].set_title("GHORMEH-15b last good photo\nghormeh-250-left-C (19).jpg (for comparison)", fontsize=8); axs[2].axis("off")
    fig.suptitle("PRIVATE - Q8: GHORMEH-15b/IMG_20260324_181949.jpg is not a JPEG; it contains embedded JPEGs of another dish (gheymeh, 2026-03-18)", fontsize=9)
    save(fig, "q8_ghormeh15b_embedded_PRIVATE")
    for m in made:
        print(m)


# ---------------------------------------------------------------- figures
def stage_figures():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _common import style, save_fig
    from pathlib import Path
    style()
    FIG = Path(f"{EXP}/figures")
    d = pd.read_csv(f"{DATA}/q5_ellipse_fits.csv")
    d = d[d.fit_ok == True]
    foods = ["POLO", "GHORMEH", "GHEIMEH", "ESTAMBOLI"]
    fcol = {"POLO": "#9467bd", "GHORMEH": "#2ca02c", "GHEIMEH": "#ff7f0e", "ESTAMBOLI": "#1f77b4"}
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, ycol, ylab in [(axs[0], "axis_ratio_minor_over_major", "container ellipse axis ratio (minor / major)"),
                           (axs[1], "elevation_deg_arcsin", "estimated camera elevation (degrees) = arcsin(minor/major)")]:
        data = [d[d.height_letter == h][ycol].values for h in "ABC"]
        bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="black"))
        for b in bp["boxes"]:
            b.set_facecolor("#dddddd")
        for f in foods:
            for j, h in enumerate("ABC"):
                g = d[(d.height_letter == h) & (d.food == f)]
                bowl = g.container_kind == "bowl"
                x = j + 1 + rng.uniform(-0.22, 0.22, len(g))
                ax.scatter(x[~bowl.values], g[ycol][~bowl.values], s=12, color=fcol[f], alpha=0.75, label=f if (j == 0 and ycol.startswith("axis")) else None)
                ax.scatter(x[bowl.values], g[ycol][bowl.values], s=26, facecolors="none", edgecolors=fcol[f], linewidths=1.2,
                           label=f"{f} (black bowl)" if (j == 0 and ycol.startswith("axis")) else None)
        for j, h in enumerate("ABC"):
            med = np.median(data[j])
            ax.text(j + 1.3, med, f"median {med:.2f}" if ycol.startswith("axis") else f"median {med:.1f}°", fontsize=8, va="center")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["A", "B", "C"])
        ax.set_xlabel("height letter in file name (side views only)")
        ax.set_ylabel(ylab)
    axs[1].set_ylim(0, 90)
    axs[0].legend(fontsize=7, loc="upper left", ncol=2)
    fig.suptitle("EXP-004: container-ellipse estimate of camera elevation by height letter (576 side-view photos, 24 dishes)")
    fig.tight_layout()
    save_fig(fig, FIG, "ellipse_elevation_by_height")
    cols = ["food", "container_tag", "container_kind", "sample_id", "view", "height_letter", "shot_idx", "mask_path",
            "axis_ratio_minor_over_major", "elevation_deg_arcsin", "solidity", "touches_border"]
    d[cols].round(4).to_csv(FIG / "ellipse_elevation_by_height.csv", index=False)

    p = pd.read_csv(f"{DATA}/ratio_vol3_over_vol1_per_dish.csv")
    p = p[(~p.excluded) & p.ratio_vol3_over_vol1.notna()]
    s = pd.read_csv(f"{DATA}/ratio_vol3_over_vol1_by_class.csv").set_index("food")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for j, f in enumerate(foods):
        g = p[p.food == f]
        x = j + 1 + rng.uniform(-0.15, 0.15, len(g))
        axs[0].scatter(x, g.ratio_vol3_over_vol1, s=28, color=fcol[f], alpha=0.8)
        axs[0].hlines(s.loc[f, "ratio_mean"], j + 0.7, j + 1.3, color="black", lw=2)
        axs[0].text(j + 1, 1.08, f"mean {s.loc[f,'ratio_mean']:.3f}\nCV {100*s.loc[f,'ratio_cv']:.1f}%  n={int(s.loc[f,'n_dishes'])}", ha="center", fontsize=8)
        axs[1].scatter(g.weight_g + rng.uniform(-3, 3, len(g)), g.ratio_vol3_over_vol1, s=28, color=fcol[f], alpha=0.8, label=f)
    axs[0].set_xticks(range(1, 5)); axs[0].set_xticklabels(foods)
    axs[0].set_ylabel("ratio real / visual volume (vol3 / vol1)")
    axs[0].set_ylim(0.35, 1.2)
    axs[0].set_title("Per dish, by food class (black line = class mean)")
    axs[1].set_xlabel("dish weight (g)"); axs[1].set_ylabel("ratio real / visual volume (vol3 / vol1)")
    axs[1].set_title("Ratio vs dish weight"); axs[1].legend(fontsize=8)
    fig.suptitle("EXP-004: is the real/visual volume ratio constant within each food class?")
    fig.tight_layout()
    save_fig(fig, FIG, "vol3_over_vol1_ratio_by_class")
    p.to_csv(FIG / "vol3_over_vol1_ratio_by_class.csv", index=False)
    print("figures written")


if __name__ == "__main__" and len(sys.argv) > 1:
    if sys.argv[1] == "q5":
        stage_q5(); stage_q5_post()
    elif sys.argv[1] == "q5post":
        stage_q5_post()
    elif sys.argv[1] == "ratio":
        stage_ratio()
    elif sys.argv[1] == "previews":
        stage_previews()
    elif sys.argv[1] == "figures":
        stage_figures()
