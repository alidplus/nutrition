"""EXP-003: read-only audit of Ali's v1 dataset at /run/media/ali/STORAGE/nutrition/labeled.

    nice -n 19 ionice -c3 python exp003_v1_audit.py scan      # reads the HDD (never writes there), writes CSVs (~25 min)
    python exp003_v1_audit.py excel                           # only the Excel part (seconds)
    python exp003_v1_audit.py figures                         # figures from the CSVs only

READ-ONLY: nothing under labeled/ is opened for writing. The Excel file is copied to a temp dir first.
Zips are listed with zipfile (never extracted). Hashing: only size + partial hash (first/last 64 KiB) for files whose
sizes collide, to confirm duplicates cheaply.
Privacy: the raw Excel copy and row-level Excel notes go to report/private/ (gitignored); public CSVs hold only
file-level metadata (names, sizes, resolution, mask statistics) and ID/food/weight/volume/plate fields.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _common import EXPERIMENTS, REPORT, now_tehran, provenance, write_csv, write_json

ROOT = Path("/run/media/ali/STORAGE/nutrition/labeled")
OUT = EXPERIMENTS / "EXP-003_v1_dataset_audit"
DATA, FIG, LOGS = OUT / "data", OUT / "figures", OUT / "logs"
PRIV = REPORT / "private" / "EXP-003_v1_dataset_audit"
FOODS = ["POLO", "GHORMEH", "GHEIMEH", "ESTAMBOLI"]

# polo-150-back-A (1).jpg | gheimeh-225-top (3)-tag-BLACK BOWL.png
RE_NEW = re.compile(r"^(?P<food>[A-Za-z]+)-(?P<w>\d+)-(?P<view>top|back|front|left|right)(?:-(?P<elev>[A-Za-z]))? ?\((?P<idx>\d+)\)(?:-tag-(?P<tag>.+))?\.(?P<ext>jpg|jpeg|png)$", re.I)
# Polo-150-back-A1.jpg (old version)
RE_OLD = re.compile(r"^(?P<food>[A-Za-z]+)-(?P<w>\d+)-(?P<view>top|back|front|left|right)-?(?P<elev>[A-Za-z])?(?P<idx>\d+)\.(?P<ext>jpg|jpeg|png)$", re.I)
RE_TASK = re.compile(r"^task-(?P<task>\d+)-annotation-(?P<ann>\d+)-by-(?P<by>\d+)-tag-(?P<tag>.+)-(?P<k>\d+)\.png$")
RE_SAMPLE = re.compile(r"^(?P<food>[A-Z]+)-(?P<num>\d+)(?P<var>[a-z]?)(?P<suffix>-annonated(?:-old version)?)?$")


def parse_name(name: str) -> dict:
    for kind, rx in (("new", RE_NEW), ("old", RE_OLD)):
        m = rx.match(name)
        if m:
            d = m.groupdict()
            return {"name_scheme": kind, "fn_food": d["food"].upper(), "fn_weight_g": int(d["w"]), "fn_view": d["view"].lower(),
                    "fn_elev": (d.get("elev") or "").upper(), "fn_idx": int(d["idx"]), "fn_tag": d.get("tag") or ""}
    m = RE_TASK.match(name)
    if m:
        return {"name_scheme": "labelstudio_task", "fn_tag": m["tag"], "ls_task": int(m["task"]), "ls_annotation": int(m["ann"])}
    if re.match(r"^\d+\.(jpg|png)$", name):
        return {"name_scheme": "numeric"}
    if name.startswith("VID_"):
        return {"name_scheme": "video_timestamp"}
    if name.startswith("IMG_"):
        return {"name_scheme": "camera_default"}
    return {"name_scheme": "other"}


def classify(rel: str) -> dict:
    parts = rel.split("/")
    top = parts[0] if len(parts) > 1 else ""
    folder = parts[1] if len(parts) > 2 else ""
    sub = "/".join(parts[2:-1]) if len(parts) > 3 else ""
    d = {"top": top, "folder": folder, "subfolder": sub, "sample_id": "", "food": "", "folder_role": ""}
    if top in FOODS:
        m = RE_SAMPLE.match(folder) if folder else None
        if m:
            d["sample_id"] = f"{m['food']}-{m['num']}{m['var']}"
            d["food"] = m["food"]
            d["folder_role"] = {None: "raw", "-annonated": "annotated", "-annonated-old version": "annotated_old"}[m["suffix"]]
            if sub:
                d["folder_role"] += "_subdir"
        elif not folder:
            d["folder_role"] = "loose_in_food_folder"
            d["food"] = top
    elif top:
        d["folder_role"] = "extra_" + top.lower()
        d["food"] = "POLO"
    else:
        d["folder_role"] = "root"
    return d


def partial_hash(p: Path, n: int = 65536) -> str:
    h = hashlib.sha1()
    sz = p.stat().st_size
    with open(p, "rb") as fh:
        h.update(fh.read(n))
        if sz > n:
            fh.seek(max(n, sz - n)); h.update(fh.read(n))
    return h.hexdigest()


# ------------------------------------------------------------------ workers
def jpeg_info(path: str) -> dict:
    from PIL import ExifTags, Image
    r = {"path": path}
    try:
        with open(path, "rb") as fh:
            head = fh.read(3); fh.seek(-2, 2); tail = fh.read(2)
        r["jpeg_soi_ok"] = int(head[:2] == b"\xff\xd8"); r["jpeg_eoi_ok"] = int(tail == b"\xff\xd9")
        with Image.open(path) as im:
            r["width_px"], r["height_px"] = im.size
            e = im.getexif(); ex = e.get_ifd(0x8769)
            r["exif_make"] = str(e.get(271, "")).strip("\x00 ")
            r["exif_model"] = str(e.get(272, "")).strip("\x00 ")
            r["exif_orientation"] = e.get(274, "")
            r["exif_datetime_original"] = str(ex.get(36867, e.get(306, ""))).strip("\x00 ")
            r["exif_focal_mm"] = float(ex.get(37386, 0) or 0)
            r["exif_has_gps"] = int(bool(e.get_ifd(0x8825)))
        r["open_error"] = ""
    except Exception as exc:  # noqa: BLE001
        r["open_error"] = type(exc).__name__ + ": " + str(exc)[:120]
    return r


def mask_group_stats(args) -> list[dict]:
    """Load all masks belonging to one image (food + container tags), compute stats and overlap."""
    import cv2
    cv2.setNumThreads(1)
    img_path, masks = args
    out, arrs = [], {}
    for mp, tag in masks:
        r = {"mask_path": mp, "image_path": img_path, "tag": tag}
        a = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
        if a is None:
            r["read_error"] = 1; out.append(r); continue
        r["read_error"] = 0
        r["mask_channels"] = 1 if a.ndim == 2 else a.shape[2]
        if a.ndim == 3:
            a = a[..., :3].max(axis=2) if a.shape[2] >= 3 else a[..., 0]
        r["mask_h_px"], r["mask_w_px"] = a.shape
        hist = np.bincount(a.ravel(), minlength=256)
        n = a.size
        r["n_unique_values"] = int((hist > 0).sum())
        r["frac_zero"] = hist[0] / n
        r["frac_255"] = hist[255] / n
        r["frac_mid_1_254"] = hist[1:255].sum() / n
        r["fg_frac_gt127"] = hist[128:].sum() / n
        fg = a > 127
        if fg.any():
            ys, xs = np.where(fg[::4, ::4])
            r["bbox_x0_frac"] = xs.min() * 4 / a.shape[1]; r["bbox_x1_frac"] = xs.max() * 4 / a.shape[1]
            r["bbox_y0_frac"] = ys.min() * 4 / a.shape[0]; r["bbox_y1_frac"] = ys.max() * 4 / a.shape[0]
            ncc, _ = cv2.connectedComponents(fg[::4, ::4].astype(np.uint8))
            r["n_components_gt127_at_quarter_res"] = ncc - 1
        else:
            r["n_components_gt127_at_quarter_res"] = 0
        arrs[tag] = fg
        out.append(r)
    # food-inside-container overlap
    food = [t for t in arrs if t.upper() in FOODS]
    cont = [t for t in arrs if t.upper() not in FOODS]
    if food and cont:
        f, c = arrs[food[0]], arrs[cont[0]]
        if f.shape == c.shape and f.sum() > 0:
            inside = (f & c).sum() / f.sum()
            for r in out:
                r["food_inside_container_frac"] = inside
                r["food_to_container_area_ratio"] = f.sum() / max(1, c.sum())
    return out


# ------------------------------------------------------------------ Jalali -> Gregorian
def jalali_to_gregorian(jy: int, jm: int, jd: int) -> str:
    jy += 1595
    days = -355668 + (365 * jy) + ((jy // 33) * 8) + (((jy % 33) + 3) // 4) + jd + (((jm - 1) * 31) if jm < 7 else (((jm - 7) * 30) + 186))
    gy = 400 * (days // 146097); days %= 146097
    if days > 36524:
        days -= 1; gy += 100 * (days // 36524); days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461); days %= 1461
    if days > 365:
        gy += (days - 1) // 365; days = (days - 1) % 365
    gd = days + 1
    sal = [0, 31, 29 if (gy % 4 == 0 and gy % 100 != 0) or (gy % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    gm = 0
    while gm < 13 and gd > sal[gm]:
        gd -= sal[gm]; gm += 1
    return f"{gy:04d}-{gm:02d}-{gd:02d}"


def parse_num(v):
    """'⁓332' -> (332, 'approx'); '270±10' -> (270, 'pm10'); '±10' -> (None, 'tolerance_only'); 132 -> (132, 'number')."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None, "missing"
    if isinstance(v, (int, float)):
        return float(v), "number"
    s = str(v).strip()
    m = re.match(r"^[⁓~∼≈]\s*([\d.]+)$", s)
    if m:
        return float(m[1]), "approx_tilde"
    m = re.match(r"^([\d.]+)\s*±\s*([\d.]+)$", s)
    if m:
        return float(m[1]), f"plusminus_{m[2]}"
    if re.match(r"^±\s*[\d.]+$", s):
        return None, "tolerance_only_no_value"
    try:
        return float(s), "number_text"
    except ValueError:
        return None, "unparsed:" + s[:20]



PUBLIC_SOURCE = {"home": "self_cooked", "cafeteria": "self_cooked", "myself": "self_cooked", "self_cooked": "self_cooked"}  # D-030 (Ali, 2026-12-14): public outputs show only self_cooked / other_person


def public_source(s: str) -> str:
    """Excel 'source' may contain a person's name -> anything outside the known vocabulary becomes 'other_person'."""
    return PUBLIC_SOURCE.get(str(s).strip().lower(), "other_person")


def scan_excel():
    """Copy the workbook to a temp dir, profile it, write public + private CSVs."""
    for d in (DATA, PRIV / "data"):
        d.mkdir(parents=True, exist_ok=True)
    # 7. Excel (copy first)
    import pandas as pd
    tmp = Path(tempfile.mkdtemp(prefix="v1xlsx_"))
    xl_copy = tmp / "food-information.xlsx"
    shutil.copy2(ROOT / "food-information.xlsx", xl_copy)
    shutil.copy2(xl_copy, PRIV / "data" / "food-information_COPY_2026-12-10.xlsx")
    sheets = pd.read_excel(xl_copy, sheet_name=None)
    prof, rows_pub, rows_priv = [], [], []
    for sh, df in sheets.items():
        for c in df.columns:
            s = df[c]
            prof.append({"sheet": sh, "column": c, "pandas_dtype": str(s.dtype), "n_rows": len(s), "n_missing": int(s.isna().sum()),
                         "n_unique": int(s.nunique(dropna=True)),
                         "python_types": json.dumps(dict(collections.Counter(type(v).__name__ for v in s.dropna()))),
                         "example_values": "" if c in ("note", "source") else json.dumps([str(v) for v in s.dropna().unique()[:5]], ensure_ascii=False),
                         "has_persian_chars": int(any(re.search(r"[\u0600-\u06FF]", str(v)) for v in s.dropna()))})
        food_col = [c for c in df.columns if str(c).startswith("tag color (") and "PLATE" not in str(c)]
        for _, row in df.iterrows():
            if pd.isna(row.get("ID")):
                rows_priv.append({"sheet": sh, "excel_N": row.get("N"), "empty_id_row": 1}); continue
            v1, v1k = parse_num(row["volume 1 (ml)"]); v2, v2k = parse_num(row["volume 2 (ml)"]); v3, v3k = parse_num(row["volume 3 (ml)"])
            wv, _ = parse_num(row["water volume (ml)"])
            d = str(row["date (taken)"]).strip()
            m = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})$", d)
            pub = {"sheet": sh, "excel_N": row["N"], "sample_id": str(row["ID"]).strip(), "food": sh,
                   "weight_g": row["weight (gr)"], "volume1_ml": v1, "volume1_format": v1k, "volume1_raw": str(row["volume 1 (ml)"]),
                   "volume2_ml": v2, "volume2_format": v2k, "volume3_ml": v3, "volume3_format": v3k, "water_volume_ml": wv,
                   "volume2_minus_water_ml": (v2 - wv) if v2 is not None and wv is not None else None,
                   "source": public_source(row["source"]), "plate_color": str(row["plate"]).strip().lower(),
                   "plate_color_raw": str(row["plate"]), "total_pictures": row["total pictures"],
                   "tag_color_food": row[food_col[0]] if food_col else "", "food_col_header": food_col[0] if food_col else "",
                   "tag_color_plate": row["tag color (PLATE)"], "labeled_pictures": row["labeled pictures"],
                   **{f"labeled_{v}": row[v] for v in ("top", "right", "left", "front", "back")},
                   "date_taken_jalali": d, "date_taken_gregorian": jalali_to_gregorian(int(m[1]), int(m[2]), int(m[3])) if m else ""}
            rows_pub.append(pub)
            rows_priv.append({"sheet": sh, "excel_N": row["N"], "sample_id": pub["sample_id"], "note": row.get("note", "")})
    shutil.rmtree(tmp)

    write_csv(DATA / "excel_column_profile.csv", prof)
    write_csv(DATA / "excel_samples_public.csv", rows_pub)
    write_csv(PRIV / "data" / "excel_notes_PRIVATE.csv", rows_priv, sorted({k for r in rows_priv for k in r}))
    return prof, rows_pub, rows_priv


# ------------------------------------------------------------------ scan
def scan() -> None:
    t0 = time.time()
    for d in (DATA, LOGS, PRIV / "data"):
        d.mkdir(parents=True, exist_ok=True)
    log = []
    # 1. inventory
    files = []
    for dp, dns, fns in os.walk(ROOT):
        dns.sort()
        for fn in sorted(fns):
            p = Path(dp) / fn
            rel = str(p.relative_to(ROOT))
            st = p.stat()
            ext = fn.rsplit(".", 1)[-1].lower() if "." in fn else ""
            r = {"rel_path": rel, "file_name": fn, "ext": ext, "size_bytes": st.st_size,
                 "mtime_tehran": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)), **classify(rel), **parse_name(fn)}
            files.append(r)
    log.append(f"inventory: {len(files)} files")
    print(log[-1], flush=True)

    # 2. JPEG headers + EXIF (parallel, 2 workers, header-only reads)
    jpgs = [r for r in files if r["ext"] in ("jpg", "jpeg")]
    with ProcessPoolExecutor(2) as ex:
        infos = list(ex.map(jpeg_info, [str(ROOT / r["rel_path"]) for r in jpgs], chunksize=64))
    by = {i["path"]: i for i in infos}
    for r in jpgs:
        i = by[str(ROOT / r["rel_path"])]
        r.update({k: v for k, v in i.items() if k != "path"})
    log.append(f"jpeg headers: {len(jpgs)} in {time.time() - t0:.0f}s"); print(log[-1], flush=True)

    # 3. duplicates: size collisions -> partial hash
    sizes = collections.Counter(r["size_bytes"] for r in files if r["ext"] in ("jpg", "png"))
    for r in files:
        if r["ext"] in ("jpg", "png") and sizes[r["size_bytes"]] > 1:
            r["partial_sha1"] = partial_hash(ROOT / r["rel_path"])
    log.append(f"partial hashes: {sum(1 for r in files if r.get('partial_sha1'))}"); print(log[-1], flush=True)

    # 4. masks: group per image (same folder, base name)
    groups = collections.defaultdict(list)
    img_index = {}
    for r in files:
        if r["ext"] == "jpg":
            img_index[(str(Path(r["rel_path"]).parent), Path(r["file_name"]).stem.lower())] = r["rel_path"]
    for r in files:
        if r["ext"] != "png":
            continue
        folder = str(Path(r["rel_path"]).parent)
        stem = Path(r["file_name"]).stem
        if r["name_scheme"] == "new" and r.get("fn_tag"):
            base = stem.split("-tag-")[0].lower()
            tag = r["fn_tag"]
        elif r["name_scheme"] in ("old", "numeric"):
            base = stem.lower()
            tag = "UNTAGGED"
        else:  # label studio task pngs: no image pairing on disk
            base = "__task__" + stem
            tag = r.get("fn_tag", "")
        img = img_index.get((folder, base), "")
        r["paired_image"] = img
        r["mask_base"] = f"{folder}/{base}"
        groups[(img or f"{folder}/{base}", folder)].append((str(ROOT / r["rel_path"]), tag))
    jobs = [(str(ROOT / k[0]) if not k[0].startswith("__") else k[0], v) for k, v in groups.items()]
    mstats = []
    with ProcessPoolExecutor(2) as ex:
        for i, res in enumerate(ex.map(mask_group_stats, jobs, chunksize=4)):
            mstats.extend(res)
            if i % 500 == 0:
                print(f"  masks {i}/{len(jobs)} groups, {time.time() - t0:.0f}s, load {os.getloadavg()[0]:.2f}", flush=True)
    paired = {r["rel_path"]: r.get("paired_image", "") for r in files if r["ext"] == "png"}
    for m in mstats:
        m["mask_path"] = str(Path(m["mask_path"]).relative_to(ROOT))
        m["image_path"] = paired.get(m["mask_path"], "")
    log.append(f"mask stats: {len(mstats)} masks, {len(jobs)} groups, {time.time() - t0:.0f}s"); print(log[-1], flush=True)

    # 5. zips (list only)
    zrows, zentries = [], []
    for r in files:
        if r["ext"] != "zip":
            continue
        p = ROOT / r["rel_path"]
        try:
            with zipfile.ZipFile(p) as z:
                infos = z.infolist()
                tags = collections.Counter()
                tasks = set()
                for zi in infos:
                    m = RE_TASK.match(Path(zi.filename).name)
                    if m:
                        tags[m["tag"]] += 1; tasks.add(int(m["task"]))
                    zentries.append({"zip_rel_path": r["rel_path"], "entry": zi.filename, "size_bytes": zi.file_size,
                                     "date_time": "%04d-%02d-%02d %02d:%02d" % zi.date_time[:5]})
                exts = collections.Counter(Path(zi.filename).suffix.lower() for zi in infos)
                zrows.append({"zip_rel_path": r["rel_path"], "sample_id": r["sample_id"], "folder_role": r["folder_role"],
                              "n_entries": len(infos), "entry_exts": json.dumps(dict(exts)), "n_tasks": len(tasks),
                              "task_id_min": min(tasks) if tasks else "", "task_id_max": max(tasks) if tasks else "",
                              "tags": json.dumps(dict(tags), ensure_ascii=False), "uncompressed_bytes": sum(zi.file_size for zi in infos),
                              "testzip_ok": int(z.testzip() is None) if r["size_bytes"] < 30e6 else ""})
        except Exception as exc:  # noqa: BLE001
            zrows.append({"zip_rel_path": r["rel_path"], "sample_id": r["sample_id"], "error": str(exc)[:120]})
    log.append(f"zips: {len(zrows)}"); print(log[-1], flush=True)

    # 6. videos (ffprobe)
    vrows = []
    for r in files:
        if r["ext"] != "mp4":
            continue
        try:
            js = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                                                     str(ROOT / r["rel_path"])], text=True, timeout=60))
            v = next((s for s in js["streams"] if s["codec_type"] == "video"), {})
            tagsf = js.get("format", {}).get("tags", {})
            vrows.append({"rel_path": r["rel_path"], "sample_id": r["sample_id"], "size_bytes": r["size_bytes"],
                          "duration_s": float(js["format"].get("duration", 0)), "width_px": v.get("width"), "height_px": v.get("height"),
                          "codec": v.get("codec_name"), "fps": v.get("avg_frame_rate"), "rotation": (v.get("tags") or {}).get("rotate", ""),
                          "creation_time": tagsf.get("creation_time", "")})
        except Exception as exc:  # noqa: BLE001
            vrows.append({"rel_path": r["rel_path"], "sample_id": r["sample_id"], "error": str(exc)[:120]})
    log.append(f"videos: {len(vrows)}"); print(log[-1], flush=True)

    prof, rows_pub, rows_priv = scan_excel()

    # ---- write
    keys = sorted({k for r in files for k in r})
    first = ["rel_path", "top", "folder", "subfolder", "sample_id", "food", "folder_role", "file_name", "ext", "size_bytes", "name_scheme"]
    write_csv(DATA / "file_inventory.csv", files, first + [k for k in keys if k not in first])
    import gzip
    with open(DATA / "file_inventory.csv", "rb") as fi, gzip.open(DATA / "file_inventory.csv.gz", "wb", compresslevel=9) as fo:
        shutil.copyfileobj(fi, fo)  # the plain CSV (> 5 MB) is gitignored; the .gz copy is committed
    mk = sorted({k for r in mstats for k in r})
    write_csv(DATA / "mask_stats.csv", mstats, ["mask_path", "image_path", "tag"] + [k for k in mk if k not in ("mask_path", "image_path", "tag")])
    write_csv(DATA / "zip_contents_summary.csv", zrows, sorted({k for r in zrows for k in r}, key=lambda k: (k != "zip_rel_path", k)))
    write_csv(DATA / "zip_entries.csv", zentries)
    write_csv(DATA / "videos.csv", vrows, sorted({k for r in vrows for k in r}, key=lambda k: (k != "rel_path", k)))
    write_json(LOGS / "scan_provenance.json", {**provenance("ml/scripts/report/exp003_v1_audit.py scan"), "root": str(ROOT),
               "wall_seconds": round(time.time() - t0, 1), "log": log, "read_only": True,
               "workers": 2, "nice": "run under nice -n 19 ionice -c3"})


if __name__ == "__main__":
    if sys.argv[1:] == ["scan"]:
        scan()
    elif sys.argv[1:] == ["excel"]:
        scan_excel()
    else:
        print(__doc__)
