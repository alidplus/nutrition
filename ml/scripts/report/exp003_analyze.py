"""EXP-003 analysis: consistency checks, per-sample / per-food tables and figures, ONLY from the CSVs written by
`exp003_v1_audit.py scan` (no HDD access).   python exp003_analyze.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import EXPERIMENTS, now_tehran, save_fig, style, write_csv

OUT = EXPERIMENTS / "EXP-003_v1_dataset_audit"
DATA, FIG = OUT / "data", OUT / "figures"
FOODS = ["POLO", "GHORMEH", "GHEIMEH", "ESTAMBOLI"]
FCOL = {"POLO": "#e6ab02", "GHORMEH": "#1b9e77", "GHEIMEH": "#d95f02", "ESTAMBOLI": "#7570b3"}
CONTAINER_WORDS = ("PLATE", "BOWL")


def main() -> None:
    style()
    # file_inventory is stored gzip-compressed in git (plain CSV > 5 MB); pandas reads both
    src = DATA / "file_inventory.csv.gz" if (DATA / "file_inventory.csv.gz").exists() else DATA / "file_inventory.csv"
    inv = pd.read_csv(src, low_memory=False)
    ms = pd.read_csv(DATA / "mask_stats.csv")
    zs = pd.read_csv(DATA / "zip_contents_summary.csv")
    vids = pd.read_csv(DATA / "videos.csv")
    xl = pd.read_csv(DATA / "excel_samples_public.csv")
    issues = []

    def issue(kind, severity, where, detail, sample_id=""):
        issues.append({"issue_type": kind, "severity": severity, "sample_id": sample_id, "location": where, "detail": detail})

    # ---------------- file-type counts
    ft = inv.groupby(["top", "folder_role", "ext"]).agg(n_files=("rel_path", "size"), total_bytes=("size_bytes", "sum")).reset_index()
    ft["total_gb"] = ft.total_bytes / 1e9
    write_csv(DATA / "file_type_counts.csv", ft.round(4).to_dict("records"))

    # ---------------- masks: container/food tags
    # Label Studio leftovers such as "BLACK PLATE-0" / "BLACK BOWL-" are normalised to the plain tag
    ms["tag_raw"] = ms.tag
    ms["tag_u"] = ms.tag.fillna("").str.upper().str.strip().str.replace(r"[-\s]*\d*$", "", regex=True).str.strip("- ")
    ms["tag_normalised"] = (ms.tag_u != ms.tag.fillna("").str.upper().str.strip()).astype(int)
    # Polo_Seg_Renamed_*: masks/N.png pairs with images/N.jpg (different sub-folder)
    numeric = ms.mask_path.str.match(r"^Polo_Seg_Renamed_1[ab]/masks/\d+\.png$")
    cand = ms.loc[numeric, "mask_path"].str.replace("/masks/", "/images/").str.replace(".png", ".jpg")
    have_img = set(inv.rel_path)
    ms.loc[numeric, "image_path"] = [c if c in have_img else np.nan for c in cand]
    ms["tag_kind"] = np.where(ms.tag_u.isin(FOODS), "food", np.where(ms.tag_u.str.contains("PLATE|BOWL"), "container", "other"))
    inv_m = inv[inv.ext == "png"][["rel_path", "folder_role", "sample_id", "food", "name_scheme"]].rename(columns={"rel_path": "mask_path"})
    ms = ms.merge(inv_m, on="mask_path", how="left")
    jp = inv[inv.ext == "jpg"].copy()
    jp["image_key"] = jp.rel_path
    ms = ms.merge(jp[["rel_path", "width_px", "height_px", "exif_orientation"]].rename(columns={"rel_path": "image_path", "width_px": "img_w", "height_px": "img_h"}),
                  on="image_path", how="left")

    # ---------------- per sample
    rows = []
    sids = sorted(set(inv.sample_id.dropna()) | set(xl.sample_id), key=lambda s: (s.split("-")[0], int(re.sub(r"\D", "", s.split("-")[1])), s))
    for sid in sids:
        food = sid.split("-")[0]
        s = inv[inv.sample_id == sid]
        raw = s[(s.folder_role == "raw") & (s.ext == "jpg")]
        ann = s[(s.folder_role == "annotated") & (s.ext == "jpg")]
        annp = s[(s.folder_role == "annotated") & (s.ext == "png")]
        sm = ms[(ms.sample_id == sid) & (ms.folder_role == "annotated")]
        ctags = sorted(set(sm[sm.tag_kind == "container"].tag_u))
        ftags = sorted(set(sm[sm.tag_kind == "food"].tag_u))
        weights = sorted(set(pd.concat([raw.fn_weight_g, ann.fn_weight_g]).dropna().astype(int)))
        x = xl[xl.sample_id == sid]
        n_img_2masks = 0
        if len(ann):
            per_img = sm[sm.image_path.notna()].groupby("image_path").tag_kind.agg(lambda t: set(t))
            n_img_2masks = int(sum(1 for v in per_img if {"food", "container"} <= v))
        vc = ann.fn_view.value_counts()
        r = {"sample_id": sid, "food": food, "variant": re.sub(r"^\D+-\d+", "", sid),
             "in_excel": int(len(x) > 0), "raw_folder": int((s.folder_role == "raw").any()), "annotated_folder": int((s.folder_role == "annotated").any()),
             "old_version_folder": int((s.folder_role == "annotated_old").any()),
             "n_raw_jpg": len(raw), "n_annotated_jpg": len(ann), "n_annotated_png": len(annp),
             "n_annotated_images_with_food_and_container_mask": n_img_2masks,
             "n_zip": int(((s.ext == "zip")).sum()), "n_mp4": int((s.ext == "mp4").sum()),
             "n_subfolder_files": int(s.subfolder.notna().sum()),
             **{f"n_annotated_{v}": int(vc.get(v, 0)) for v in ("top", "front", "back", "left", "right")},
             "container_tags": ";".join(ctags), "food_tags": ";".join(ftags),
             "container_type": ";".join(sorted({t.split()[-1] for t in ctags})), "container_color_from_tag": ";".join(sorted({t.split()[0].lower() for t in ctags})),
             "filename_weights_g": ";".join(map(str, weights)),
             "raw_median_width_px": raw.width_px.median(), "raw_median_height_px": raw.height_px.median(),
             "camera_models": ";".join(sorted(set(s[s.ext == "jpg"].exif_model.dropna().astype(str)) - {""})),
             "exif_date_min": s.exif_datetime_original.dropna().astype(str).min() if s.exif_datetime_original.notna().any() else "",
             "exif_date_max": s.exif_datetime_original.dropna().astype(str).max() if s.exif_datetime_original.notna().any() else ""}
        if len(x):
            x = x.iloc[0]
            r.update({"excel_weight_g": x.weight_g, "excel_volume3_ml": x.volume3_ml, "excel_volume2_ml": x.volume2_ml, "excel_water_ml": x.water_volume_ml,
                      "excel_volume1_ml": x.volume1_ml, "excel_plate_color": x.plate_color, "excel_source": x.source,
                      "excel_total_pictures": x.total_pictures, "excel_labeled_pictures": x.labeled_pictures, "excel_date_gregorian": x.date_taken_gregorian})
        rows.append(r)
        # --- checks
        if not r["in_excel"]:
            issue("on_disk_not_in_excel", "high", sid, "sample folder exists but no Excel row", sid)
        if r["in_excel"] and not r["raw_folder"]:
            issue("in_excel_missing_raw_folder", "high", sid, "Excel row without raw folder", sid)
        if r["in_excel"] and not r["annotated_folder"]:
            issue("in_excel_missing_annotated_folder", "high", sid, "", sid)
        if r["annotated_folder"] and r["n_annotated_png"] == 0:
            issue("annotated_folder_without_png_masks", "high", sid, f"{r['n_annotated_jpg']} jpg, masks only inside zip (n_zip={r['n_zip']})", sid)
        if r["annotated_folder"] and r["n_zip"] == 0:
            issue("annotated_folder_without_zip", "low", sid, "no Label Studio export zip kept", sid)
        if r["n_zip"] > 1:
            issue("multiple_zips", "medium", sid, f"{r['n_zip']} export zips (which one is final?)", sid)
        if len(weights) > 1:
            issue("filename_weight_inconsistent", "medium", sid, f"weights in filenames {weights}", sid)
        if len(ctags) > 1:
            issue("multiple_container_tags", "medium", sid, ";".join(ctags), sid)
        if len(ftags) and ftags != [food]:
            issue("food_tag_mismatch", "high", sid, f"food tags {ftags} in {food} folder", sid)
        if len(x) if isinstance(x, pd.DataFrame) else True:
            pass
        if r["in_excel"]:
            wcount = pd.concat([raw.fn_weight_g, ann.fn_weight_g]).dropna().astype(int).value_counts()
            if len(wcount) and int(wcount.idxmax()) != int(r["excel_weight_g"]):
                issue("excel_weight_vs_majority_filename_weight", "high", sid,
                      f"Excel {r['excel_weight_g']} g vs filenames { {int(k): int(v) for k, v in wcount.items()} } (majority {int(wcount.idxmax())} g)", sid)
            if ctags and r["excel_plate_color"] not in r["container_color_from_tag"].split(";"):
                issue("excel_plate_color_vs_mask_tag", "high", sid, f"Excel '{r['excel_plate_color']}' vs tag {ctags}", sid)
            if pd.notna(r["excel_total_pictures"]) and abs(r["excel_total_pictures"] - r["n_raw_jpg"]) > 0:
                issue("excel_total_pictures_vs_raw_count", "low", sid, f"Excel {int(r['excel_total_pictures'])} vs raw jpg {r['n_raw_jpg']}", sid)
            if pd.notna(r["excel_labeled_pictures"]) and r["excel_labeled_pictures"] != r["n_annotated_jpg"]:
                issue("excel_labeled_vs_annotated_count", "medium", sid, f"Excel {int(r['excel_labeled_pictures'])} vs annotated jpg {r['n_annotated_jpg']}", sid)
            if pd.isna(r["excel_volume3_ml"]):
                issue("excel_volume3_missing", "high", sid, "", sid)
            if pd.isna(r["excel_volume1_ml"]):
                issue("excel_volume1_value_missing", "low", sid, "only '±10' given", sid)
            xr = xl[xl.sample_id == sid].iloc[0]
            if pd.notna(xr.volume2_minus_water_ml) and pd.notna(xr.volume3_ml) and abs(xr.volume2_minus_water_ml - xr.volume3_ml) > 1:
                issue("excel_volume3_ne_volume2_minus_water", "medium", sid, f"v2-water={xr.volume2_minus_water_ml} vs v3={xr.volume3_ml}", sid)
            ed = str(r["exif_date_min"])[:10].replace(":", "-")
            if r["exif_date_min"] and isinstance(xr.date_taken_gregorian, str) and xr.date_taken_gregorian and ed != xr.date_taken_gregorian:
                issue("excel_date_vs_exif_date", "low", sid, f"Excel {xr.date_taken_jalali} = {xr.date_taken_gregorian} vs EXIF first photo {ed}", sid)
            if xr.plate_color_raw != xr.plate_color_raw.strip():
                issue("excel_whitespace_in_plate", "low", sid, repr(xr.plate_color_raw), sid)

    ps = pd.DataFrame(rows)
    write_csv(DATA / "per_sample_inventory.csv", ps.round(2).to_dict("records"))

    # Excel internals
    for sh, g in xl.groupby("sheet"):
        hdr = g.food_col_header.iloc[0]
        if sh not in hdr:
            issue("excel_header_wrong_food", "low", f"sheet {sh}", f"column '{hdr}'")
        n = g.excel_N.tolist()
        if n != list(range(1, len(n) + 1)):
            issue("excel_N_not_consecutive", "low", f"sheet {sh}", f"N values {n[-4:]} (len {len(n)})")
        d = g[g.sample_id.duplicated(keep=False)]
        for s in d.sample_id.unique():
            issue("excel_duplicate_id", "high", f"sheet {sh}", s, s)
        if g.source.nunique() and set(g.source) - {"home", "cafeteria", "self_cooked"}:
            issue("excel_source_vocab", "low", f"sheet {sh}", str(sorted(set(g.source))))

    # ---------------- image-level checks
    for _, r in jp.iterrows():
        if r.get("open_error", "") and isinstance(r.open_error, str) and r.open_error:
            issue("jpeg_unreadable", "high", r.rel_path, r.open_error, r.sample_id if isinstance(r.sample_id, str) else "")
        # NOTE: jpeg_eoi_ok (last 2 bytes == FFD9) is NOT used: this phone (HUAWEI INE-LX2) appends a trailer
        # ("...ctrace") after the JPEG end-of-image marker, so ~all files fail that naive test while decoding fine.
        if r.size_bytes < 100_000:
            issue("tiny_jpeg", "medium", r.rel_path, f"{r.size_bytes} B", r.sample_id if isinstance(r.sample_id, str) else "")
    # annotated jpgs without both masks; masks without image
    ann = jp[jp.folder_role == "annotated"]
    have = ms[ms.image_path.notna()].groupby("image_path").tag_kind.agg(lambda t: set(t))
    for _, r in ann.iterrows():
        k = have.get(r.rel_path, set())
        if not ({"food", "container"} <= k):
            issue("annotated_image_missing_mask", "high" if not k else "medium", r.rel_path, f"has {sorted(k)}", r.sample_id)
    for _, r in ms[ms.image_path.isna() & (ms.name_scheme != "labelstudio_task")].iterrows():
        issue("mask_without_image", "medium", r.mask_path, "", r.sample_id if isinstance(r.sample_id, str) else "")
    # size mismatch
    mm = ms[ms.image_path.notna() & ms.img_w.notna()]
    bad = mm[(mm.mask_w_px != mm.img_w) | (mm.mask_h_px != mm.img_h)]
    for _, r in bad.iterrows():
        swapped = (r.mask_w_px == r.img_h) and (r.mask_h_px == r.img_w) and r.exif_orientation in (5, 6, 7, 8)
        issue("mask_drawn_on_exif_rotated_image" if swapped else "mask_image_size_mismatch", "medium" if swapped else "high", r.mask_path,
              f"mask {r.mask_w_px}x{r.mask_h_px} vs stored image {int(r.img_w)}x{int(r.img_h)}, EXIF orientation {r.exif_orientation}",
              r.sample_id if isinstance(r.sample_id, str) else "")
    for _, r in ms[(ms.fg_frac_gt127 < 0.005) & (ms.read_error == 0)].iterrows():
        issue("near_empty_mask", "high", r.mask_path, f"fg={r.fg_frac_gt127:.4f}", r.sample_id if isinstance(r.sample_id, str) else "")
    for _, r in ms[ms.read_error == 1].iterrows():
        issue("mask_unreadable", "high", r.mask_path, "", "")
    fic = ms[ms.food_inside_container_frac.notna()].drop_duplicates("image_path")
    for _, r in fic[fic.food_inside_container_frac < 0.9].iterrows():
        issue("food_mask_outside_container", "medium", r.image_path, f"only {r.food_inside_container_frac:.2f} of food pixels inside container mask", r.sample_id if isinstance(r.sample_id, str) else "")
    # annotated jpg vs raw jpg
    raw_by = {(r.sample_id, r.file_name): r for _, r in jp[jp.folder_role == "raw"].iterrows()}
    n_copy, n_diff, n_missing = 0, 0, 0
    for _, r in ann.iterrows():
        q = raw_by.get((r.sample_id, r.file_name))
        if q is None:
            n_missing += 1; issue("annotated_jpg_not_in_raw_folder", "medium", r.rel_path, "no same-name file in raw folder", r.sample_id)
        elif q.size_bytes == r.size_bytes:
            n_copy += 1
        else:
            n_diff += 1; issue("annotated_jpg_differs_from_raw", "medium", r.rel_path, f"{r.size_bytes} vs raw {q.size_bytes} B", r.sample_id)
    # duplicates via size + partial hash across folders
    dup = inv[inv.partial_sha1.notna()].groupby("partial_sha1")
    dup_rows = []
    for h, g in dup:
        if len(g) < 2:
            continue
        roles = sorted(set(g.folder_role.fillna("")))
        dup_rows.append({"partial_sha1": h, "n_copies": len(g), "size_bytes": int(g.size_bytes.iloc[0]), "ext": g.ext.iloc[0],
                         "folder_roles": ";".join(roles), "tops": ";".join(sorted(set(g.top.fillna("")))),
                         "sample_ids": ";".join(sorted(set(g.sample_id.dropna()))), "paths": " | ".join(g.rel_path.tolist()[:4])})
    dd = pd.DataFrame(dup_rows)
    write_csv(DATA / "duplicate_groups_size_partialhash.csv", dup_rows if dup_rows else [{"partial_sha1": "", "n_copies": 0}])
    if len(dd):
        unexpected = dd[~dd.folder_roles.isin(["annotated;raw"])]
        for _, r in unexpected.iterrows():
            issue("duplicate_outside_raw_annotated_pair", "low", r.paths[:200], f"roles {r.folder_roles}; samples {r.sample_ids}", r.sample_ids)
    # naming
    for _, r in inv[inv.folder.fillna("").str.contains("annonated")].drop_duplicates("folder").iterrows():
        pass
    issue("folder_name_typo", "low", "all *-annonated folders", f"'annonated' (sic) in {inv.folder.fillna('').str.contains('annonated').groupby(inv.folder).any().sum()} folders")
    for _, r in inv[(inv.folder_role.isin(["raw", "annotated"])) & (inv.ext.isin(["jpg", "png"])) & (inv.name_scheme == "new")].iterrows():
        if r.fn_food != r.food:
            issue("filename_food_vs_folder", "high", r.rel_path, f"{r.fn_food} in {r.food}", r.sample_id)
    other = inv[(inv.ext.isin(["jpg", "png"])) & ~inv.name_scheme.isin(["new", "old", "labelstudio_task", "numeric"])]
    for _, r in other.iterrows():
        issue("nonstandard_filename", "low", r.rel_path, r.name_scheme, r.sample_id if isinstance(r.sample_id, str) else "")
    for _, r in inv[inv.folder_role == "loose_in_food_folder"].iterrows():
        issue("loose_file_outside_sample_folder", "medium", r.rel_path, f"{r.size_bytes} B", "")
    for _, r in inv[inv.file_name.str.startswith(("~$", ".~lock"))].iterrows():
        issue("office_temp_or_lock_file", "low", r.rel_path, "Excel may be open in LibreOffice / stale temp", "")
    for _, r in inv[(inv.folder_role.fillna("").str.endswith("_subdir"))].drop_duplicates(["sample_id", "subfolder"]).iterrows():
        issue("unexpected_subfolder", "medium", f"{r.top}/{r.folder}/{r.subfolder}", f"{int(((inv.subfolder == r.subfolder)).sum())} files", r.sample_id)
    # auxiliary (non-view) photos in raw folders: scale/measuring-cup/scene evidence
    aux = inv[(inv.ext == "jpg") & (inv.name_scheme == "other")].copy()
    stem = aux.file_name.str.lower().str.replace(r"\.jpe?g$", "", regex=True)
    aux["aux_category"] = np.select([stem.str.contains("weight"), stem.str.contains("volume"), stem.str.contains("scene"), stem.str.contains(r"-top-")],
                                    ["weight_scale_photo", "volume_measurement_photo", "scene_photo", "top_view_name_typo('top-')"], "other")
    write_csv(DATA / "auxiliary_photos.csv", aux[["rel_path", "sample_id", "folder_role", "aux_category", "size_bytes", "width_px", "height_px"]].to_dict("records"))
    for _, r in aux[aux.aux_category.str.startswith("top_view")].iterrows():
        issue("filename_typo_top_dash", "low", r.rel_path, "'top-' instead of 'top'", r.sample_id)
    # extra POLO folders: map each image to its canonical sample image through size + partial hash
    ex = inv[inv.top.isin(["Polo_Seg", "Polo_Seg_Renamed_1a", "Polo_Seg_Renamed_1b"]) & (inv.ext == "jpg")]
    canon = inv[(inv.folder_role.isin(["annotated", "raw"])) & inv.partial_sha1.notna()]
    emap = []
    for _, r in ex.iterrows():
        c = canon[canon.partial_sha1 == r.partial_sha1] if isinstance(r.partial_sha1, str) else canon.iloc[0:0]
        ca = c[c.folder_role == "annotated"]
        emap.append({"extra_image": r.rel_path, "extra_folder": r.top, "n_canonical_matches": len(c),
                     "canonical_sample_id": ";".join(sorted(set(c.sample_id))), "canonical_annotated_image": ca.rel_path.iloc[0] if len(ca) else "",
                     "canonical_raw_image": c[c.folder_role == "raw"].rel_path.iloc[0] if (c.folder_role == "raw").any() else ""})
    em = pd.DataFrame(emap)
    # which class do the extra masks encode? compare foreground fraction with the canonical annotated food / container masks
    exm = ms[ms.mask_path.str.startswith(("Polo_Seg", "POLO/POLO-1a-annonated-old"))][["mask_path", "image_path", "fg_frac_gt127", "tag_u"]]
    ann_fg = ms[ms.folder_role == "annotated"].pivot_table(index="image_path", columns="tag_kind", values="fg_frac_gt127", aggfunc="first")
    cmp_rows = []
    old = inv[(inv.folder_role == "annotated_old") & (inv.ext == "jpg")][["rel_path", "partial_sha1"]]
    lookup = dict(zip(em.extra_image, em.canonical_annotated_image)) if len(em) else {}
    for _, r in old.iterrows():
        c = canon[(canon.partial_sha1 == r.partial_sha1) & (canon.folder_role == "annotated")] if isinstance(r.partial_sha1, str) else canon.iloc[0:0]
        lookup[r.rel_path] = c.rel_path.iloc[0] if len(c) else ""
    for _, r in exm.iterrows():
        ca = lookup.get(r.image_path, "") if isinstance(r.image_path, str) else ""
        f = ann_fg.loc[ca] if ca in ann_fg.index else None
        cmp_rows.append({"extra_mask": r.mask_path, "extra_tag": r.tag_u, "extra_fg_frac": r.fg_frac_gt127, "canonical_annotated_image": ca,
                         "canonical_food_fg_frac": f.get("food") if f is not None else np.nan, "canonical_container_fg_frac": f.get("container") if f is not None else np.nan})
    cm = pd.DataFrame(cmp_rows)
    if len(cm):
        cm["closer_to"] = np.where((cm.extra_fg_frac - cm.canonical_food_fg_frac).abs() < (cm.extra_fg_frac - cm.canonical_container_fg_frac).abs(), "food", "container")
        cm.loc[cm.canonical_food_fg_frac.isna(), "closer_to"] = "no_canonical_match"
    write_csv(DATA / "extra_folders_image_mapping.csv", em.to_dict("records") if len(em) else [{"extra_image": ""}])
    write_csv(DATA / "extra_folders_mask_class_check.csv", cm.round(5).to_dict("records") if len(cm) else [{"extra_mask": ""}])

    # zips vs folder
    for _, z in zs.iterrows():
        sid = z.sample_id if isinstance(z.sample_id, str) else ""
        npng = int(inv[(inv.sample_id == sid) & (inv.folder_role == "annotated") & (inv.ext == "png")].shape[0]) if sid else 0
        if sid and npng and z.n_entries != npng:
            issue("zip_entry_count_vs_folder_pngs", "low", z.zip_rel_path, f"zip {z.n_entries} vs folder png {npng}", sid)
    # Excel duplicates of tag colours etc skip
    # variant pairs a/b
    iss = pd.DataFrame(issues)
    write_csv(DATA / "issues.csv", iss.to_dict("records"))
    ic = iss.groupby(["issue_type", "severity"]).size().reset_index(name="n").sort_values("n", ascending=False)
    write_csv(DATA / "issue_counts.csv", ic.to_dict("records"))

    # ---------------- per food
    pf = []
    for f in FOODS:
        p = ps[ps.food == f]
        x = xl[xl.food == f]
        pf.append({"food": f, "n_samples_on_disk": int(p.raw_folder.sum()), "n_samples_in_excel": int(p.in_excel.sum()),
                   "n_samples_with_volume3": int(x.volume3_ml.notna().sum()), "n_variant_pairs_ab": int(p.variant.isin(["a", "b"]).sum() // 2),
                   "n_raw_jpg": int(p.n_raw_jpg.sum()), "n_annotated_jpg": int(p.n_annotated_jpg.sum()),
                   "n_annotated_images_with_both_masks": int(p.n_annotated_images_with_food_and_container_mask.sum()),
                   "n_mp4": int(p.n_mp4.sum()), "n_samples_with_video": int((p.n_mp4 > 0).sum()),
                   "weight_g_values": ";".join(map(str, sorted(x.weight_g.dropna().astype(int).unique()))),
                   "volume3_ml_min": x.volume3_ml.min(), "volume3_ml_median": x.volume3_ml.median(), "volume3_ml_max": x.volume3_ml.max(),
                   "container_types": ";".join(sorted(set(";".join(p.container_tags.fillna("")).split(";")) - {""}))})
    write_csv(DATA / "per_food_summary.csv", pd.DataFrame(pf).round(1).to_dict("records"))
    # plate distribution
    pl = ps[ps.container_tags.fillna("") != ""].groupby(["food", "container_tags"]).size().reset_index(name="n_samples")
    write_csv(DATA / "container_by_food.csv", pl.to_dict("records"))
    # resolution distribution
    res = jp.groupby(["folder_role", "width_px", "height_px"]).size().reset_index(name="n_images")
    write_csv(DATA / "resolution_counts.csv", res.to_dict("records"))
    cam = jp.groupby(["exif_make", "exif_model"], dropna=False).size().reset_index(name="n_images")
    write_csv(DATA / "camera_models.csv", cam.to_dict("records"))
    # view x elevation for annotated
    ve = ann.groupby(["food", "fn_view", "fn_elev"], dropna=False).size().reset_index(name="n_images")
    write_csv(DATA / "annotated_views.csv", ve.to_dict("records"))
    # mask coverage summary
    mcov = ms[ms.folder_role == "annotated"].groupby(["food", "tag_kind"]).fg_frac_gt127.describe(percentiles=[.05, .5, .95]).reset_index()
    write_csv(DATA / "mask_coverage_summary.csv", mcov.round(5).to_dict("records"))
    menc = ms.groupby(["folder_role", "name_scheme"]).agg(n=("mask_path", "size"), channels=("mask_channels", lambda s: ";".join(map(str, sorted(s.dropna().unique())))),
                                                            median_unique_values=("n_unique_values", "median"), median_frac_mid=("frac_mid_1_254", "median"),
                                                            max_frac_mid=("frac_mid_1_254", "max")).reset_index()
    write_csv(DATA / "mask_encoding_summary.csv", menc.round(6).to_dict("records"))
    print({"annotated_jpg_identical_size_to_raw": n_copy, "differs": n_diff, "missing_in_raw": n_missing})
    (OUT / "logs" / "analyze_summary.json").write_text(json.dumps({"generated_at": now_tehran(), "annotated_jpg_same_size_as_raw": n_copy,
        "annotated_jpg_differs": n_diff, "annotated_jpg_missing_in_raw": n_missing, "n_issues": len(iss)}, indent=2))
    figures(ps, pf, res, ms, ic, xl)


def figures(ps, pf, res, ms, ic, xl):
    pf = pd.DataFrame(pf)
    # 1 counts per food
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(FOODS)); w = .38
    ax[0].bar(x - w / 2, pf.n_raw_jpg, w, label="raw photos", color="#9ecae1"); ax[0].bar(x + w / 2, pf.n_annotated_jpg, w, label="annotated photos (with masks)", color="#3182bd")
    for i, (a, b) in enumerate(zip(pf.n_raw_jpg, pf.n_annotated_jpg)):
        ax[0].text(i - w / 2, a, str(a), ha="center", va="bottom", fontsize=8); ax[0].text(i + w / 2, b, str(b), ha="center", va="bottom", fontsize=8)
    ax[0].set_xticks(x, FOODS); ax[0].set_ylabel("number of photos"); ax[0].legend(fontsize=8); ax[0].set_title("Photos per food")
    ax[1].bar(x - w / 2, pf.n_samples_on_disk, w, label="samples (dishes) on disk", color="#a1d99b"); ax[1].bar(x + w / 2, pf.n_samples_with_volume3, w, label="with volume label (Excel vol. 3)", color="#31a354")
    for i, (a, b) in enumerate(zip(pf.n_samples_on_disk, pf.n_samples_with_volume3)):
        ax[1].text(i - w / 2, a, str(a), ha="center", va="bottom", fontsize=8); ax[1].text(i + w / 2, b, str(b), ha="center", va="bottom", fontsize=8)
    ax[1].set_xticks(x, FOODS); ax[1].set_ylabel("number of samples"); ax[1].legend(fontsize=8, loc="lower right"); ax[1].set_title("Samples per food")
    fig.suptitle("v1 labeled dataset: counts per food (source: per_food_summary.csv)"); fig.tight_layout(); save_fig(fig, FIG, "counts_per_food")
    # 2 images per sample
    p = ps[ps.raw_folder == 1].copy()
    fig, ax = plt.subplots(figsize=(14, 4.5))
    xs = np.arange(len(p))
    ax.bar(xs, p.n_raw_jpg, color=[FCOL[f] for f in p.food], alpha=.45, label="raw")
    ax.bar(xs, p.n_annotated_jpg, color=[FCOL[f] for f in p.food], label="annotated")
    ax.set_xticks(xs, p.sample_id, rotation=90, fontsize=6); ax.set_ylabel("photos per sample")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=FCOL[f]) for f in FOODS] + [plt.Rectangle((0, 0), 1, 1, fc="grey", alpha=.45), plt.Rectangle((0, 0), 1, 1, fc="grey")],
              labels=FOODS + ["raw (light)", "annotated (dark)"], fontsize=7, ncol=6)
    ax.set_title("Photos per sample (source: per_sample_inventory.csv)"); save_fig(fig, FIG, "images_per_sample")
    # 3 resolution
    r = res.copy(); r["res"] = r.width_px.astype("Int64").astype(str) + "x" + r.height_px.astype("Int64").astype(str)
    g = r.groupby("res").n_images.sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.8)); ax.barh(g.index[::-1], g.values[::-1], color="#6a51a3")
    for i, v in enumerate(g.values[::-1]):
        ax.text(v, i, f" {v}", va="center", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("number of JPEG photos (log scale)"); ax.set_title("Image resolution (width x height px, as stored; source: resolution_counts.csv)")
    save_fig(fig, FIG, "resolution_hist")
    # 4 mask coverage
    m = ms[(ms.folder_role == "annotated") & ms.tag_kind.isin(["food", "container"])]
    fig, ax = plt.subplots(figsize=(9, 4)); pos, ticks = 0, []
    for f in FOODS:
        for k, c in (("container", "#bdbdbd"), ("food", FCOL[f])):
            v = m[(m.food == f) & (m.tag_kind == k)].fg_frac_gt127.values
            if len(v):
                b = ax.boxplot(v, positions=[pos], widths=.7, patch_artist=True, showfliers=False, whis=(5, 95)); b["boxes"][0].set_facecolor(c)
            pos += 1
        ticks.append(pos - 1.5); pos += .7
    ax.set_xticks(ticks, FOODS); ax.set_ylabel("mask foreground fraction of image")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#bdbdbd"), plt.Rectangle((0, 0), 1, 1, fc="#555")], labels=["container (plate/bowl) mask", "food mask"], fontsize=8)
    ax.set_title("Mask coverage per photo (box = IQR, whiskers 5-95%; source: mask_stats.csv)"); save_fig(fig, FIG, "mask_coverage")
    # 5 issue counts
    g = ic.groupby("issue_type").n.sum().sort_values()
    sev = ic.groupby("issue_type").severity.first().reindex(g.index)
    col = sev.map({"high": "#de2d26", "medium": "#fd8d3c", "low": "#fdd0a2"})
    fig, ax = plt.subplots(figsize=(9, max(3, .28 * len(g)))); ax.barh(g.index, g.values, color=col)
    for i, v in enumerate(g.values):
        ax.text(v, i, f" {v}", va="center", fontsize=7)
    ax.set_xscale("log"); ax.set_xlabel("number of occurrences (log scale)"); ax.tick_params(axis="y", labelsize=7)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c) for c in ("#de2d26", "#fd8d3c", "#fdd0a2")], labels=["high", "medium", "low"], fontsize=8, title="severity")
    ax.set_title("Audit issues by type (source: issue_counts.csv)"); save_fig(fig, FIG, "issue_counts")
    # 6 weight vs volume3
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for f in FOODS:
        q = xl[(xl.food == f) & xl.volume3_ml.notna()]
        ax.scatter(q.weight_g + {"POLO": -6, "GHORMEH": -2, "GHEIMEH": 2, "ESTAMBOLI": 6}[f], q.volume3_ml, c=FCOL[f], label=f, s=22)
    ax.set_xlabel("weight from Excel (g; small horizontal offset per food)"); ax.set_ylabel("volume 3 = water displacement (mL)")
    ax.legend(fontsize=8); ax.set_title("Excel labels: weight vs volume 3 (source: excel_samples_public.csv)"); save_fig(fig, FIG, "weight_vs_volume")


if __name__ == "__main__":
    main()
