"""Build the organised v1 dataset: manifests, overrides, grouped splits and the resized SSD cache.

Phase 2 (approved by Ali on 2026-12-15). Reads the delivered dataset READ-ONLY
(`/run/media/ali/STORAGE/nutrition/labeled`, never written) and writes:

    ml/data_manifest/containers.csv             6 physical containers and verified dimensions (mm)
    ml/data_manifest/dishes.csv                 one row per dish (Excel labels + overrides)
    ml/data_manifest/images.csv                 one row per photo in the dish raw / annotated folders
    ml/data_manifest/overrides.csv              every correction, with reason and decision id
    ml/data_manifest/splits.csv                 5-fold grouped CV + one fixed train/val/test split, per dish
    ml/data_manifest/leave_one_container_out.csv
    ml/data_manifest/aux_photos.csv             weight / volume / scene photos (label evidence, not training photos)
    ml/data_manifest/ignored_files.csv          folders and files that are deliberately not used (D-028 etc.)
    ml/cache/v1_<size>/                         resized annotated images + masks (gitignored, rebuildable)

CLI (from ml/):
    .venv/bin/python -m nutrition_ml.data.build_v1 manifest
    .venv/bin/python -m nutrition_ml.data.build_v1 splits
    .venv/bin/python -m nutrition_ml.data.build_v1 loco
    .venv/bin/python -m nutrition_ml.data.build_v1 cache --sizes 1024 640 [--include-raw]
    .venv/bin/python -m nutrition_ml.data.build_v1 validate
    .venv/bin/python -m nutrition_ml.data.build_v1 all

Deterministic: fixed seed (SEED), sorted inputs, no randomness outside the seeded split search.
No training happens here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = False

SEED = 42
ML_ROOT = Path(__file__).resolve().parents[3]          # .../ml
PROJECT_ROOT = ML_ROOT.parent
LABELED = Path("/run/media/ali/STORAGE/nutrition/labeled")
EXCEL = LABELED / "food-information.xlsx"
MANIFEST_DIR = ML_ROOT / "data_manifest"
CACHE_ROOT = ML_ROOT / "cache"
FOODS = ("ESTAMBOLI", "GHEIMEH", "GHORMEH", "POLO")
FOOD_ID = {"ESTAMBOLI": "estamboli", "GHEIMEH": "gheymeh", "GHORMEH": "ghormeh", "POLO": "polo"}
MASK_THRESHOLD = 127                                   # D-020
ELEVATION_DEG = {"A": 20.1, "B": 43.3, "C": 63.1}       # EXP-004 medians, side views (D-031, proposed)
N_FOLDS = 5
KNOWN_INCOMPLETE_MASKS = {"GHEIMEH/GHEIMEH-12b-annonated/gheimeh-225-top (18).jpg": "zip task 2686 has only the GHEIMEH mask"}
FIXED_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

# ----------------------------------------------------------------------------- overrides (decisions)
EXCLUDED_DISHES = {"GHORMEH-17b": ("no volume measurement; Ali: ignore that row", "D-026")}
WEIGHT_OVERRIDES = {"POLO-7": (200, "Excel says 200 g; photo file names say 175 g; Ali confirmed 200 g", "D-025")}
IGNORED_TOP = ("Polo_Seg", "Polo_Seg_Renamed_1a", "Polo_Seg_Renamed_1b")
# annotated photo that is byte-identical to a photo of ANOTHER dish and has no masks (found in EXP-005)
MISFILED_ANNOTATED = {
    "GHORMEH/GHORMEH-11b-annonated/ghormeh-225-back-A (3).jpg":
        "byte-identical to GHORMEH-12a/ghormeh-225-back-A (3).jpg (EXIF 2026-02-24), not to GHORMEH-11b raw "
        "ghormeh-225-back-A (3).jpg (EXIF 2026-01-30); no masks. Excluded from GHORMEH-11b.",
}
BROKEN_REASON = "broken file (D-032): "

PUBLIC_SOURCE = {"home": "self_cooked", "cafeteria": "self_cooked", "myself": "self_cooked",
                 "self_cooked": "self_cooked"}          # D-030


def public_source(s) -> str:
    return PUBLIC_SOURCE.get(str(s).strip().lower(), "other_person")


# ----------------------------------------------------------------------------- helpers
def nat(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def sha1_file(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


NAME_RE = re.compile(
    r"^(?P<food>[A-Za-z]+)-(?P<w>\d+)-(?P<view>top|front|back|left|right)-?\s*(?:-(?P<elev>[ABC]))?\s*(?:\((?P<idx>\d+)\))?\.jpe?g$",
    re.I)


def parse_photo_name(name: str) -> dict | None:
    """Parse `<food>-<weight>-<view>[-<A|B|C>] [(n)].jpg`, tolerating the `top- (n)` typo."""
    m = NAME_RE.match(name)
    if not m:
        return None
    view = m["view"].lower()
    return {"fn_food": m["food"].lower(), "fn_weight_g": int(m["w"]), "view": view,
            "height": (m["elev"] or "").upper(), "shot_idx": int(m["idx"]) if m["idx"] else None,
            "name_typo": "top-" in name.lower()}


def norm_stem(stem: str) -> str:
    """Normalise a photo/mask stem for pairing: lowercase, `top- (` -> `top (`, `)-1` -> `)`."""
    s = stem.strip().lower()
    s = re.sub(r"top-\s*\(", "top (", s)
    s = re.sub(r"\)-1$", ")", s)
    return s


def parse_mask_name(name: str) -> dict:
    """Return dict(kind, stem, tag, task) for a mask PNG name (disk or zip entry)."""
    base = os.path.basename(name)
    stem = base[:-4] if base.lower().endswith(".png") else base
    task = None
    m = re.match(r"^task-(\d+)-annotation-(\d+)-by-1(?:-(.*))?$", stem)
    if m:
        task = int(m[1])
        rest = m[3] or ""
        tag = re.sub(r"-0$", "", rest)
        tag = tag[4:] if tag.startswith("tag-") else tag
        return {"kind": "task", "stem": None, "tag": tag.strip("- ").upper(), "task": task}
    m = re.match(r"^(?P<stem>.*?)-tag-(?P<tag>.*)$", stem)
    if m:
        tag = re.sub(r"-0$", "", m["tag"])
        return {"kind": "named", "stem": norm_stem(m["stem"]), "tag": tag.strip("- ").upper(), "task": None}
    return {"kind": "untagged", "stem": norm_stem(stem), "tag": None, "task": None}


CONTAINER_TAGS = {"GRAY PLATE": ("plate", "gray"), "PINK PLATE": ("plate", "pink"),
                  "BLACK PLATE": ("plate", "black"), "BLACK BOWL": ("bowl", "black")}
STEW_FOODS = {"GHORMEH", "GHEIMEH"}
RICE_FOODS = {"POLO", "ESTAMBOLI"}
# Canonical physical containers (Ali, 2026-12-19). Dimensions in millimetres.
# plate_height_mm / bowl_height_mm keep the outer height for compatibility with the earlier TODO columns.
CONTAINERS = [
    {"container_id": "stew_gray_plate", "dish_group": "stew", "container_type": "plate", "color": "gray",
     "diameter_mm": 180.0, "inner_depth_mm": 26.0, "outer_height_mm": 31.0, "hollow_arc_mm": 196.0,
     "outer_bottom_diameter_mm": 88.0, "rim_thickness_mm": None},
    {"container_id": "stew_pink_plate", "dish_group": "stew", "container_type": "plate", "color": "pink",
     "diameter_mm": 228.0, "inner_depth_mm": 26.0, "outer_height_mm": 34.0, "hollow_arc_mm": 244.0,
     "outer_bottom_diameter_mm": 110.0, "rim_thickness_mm": None},
    {"container_id": "stew_black_bowl", "dish_group": "stew", "container_type": "bowl", "color": "black",
     "diameter_mm": 149.0, "inner_depth_mm": 47.0, "outer_height_mm": 55.0, "hollow_arc_mm": 190.0,
     "outer_bottom_diameter_mm": 65.0, "rim_thickness_mm": 2.0},
    {"container_id": "rice_gray_plate", "dish_group": "rice", "container_type": "plate", "color": "gray",
     "diameter_mm": 239.0, "inner_depth_mm": 13.0, "outer_height_mm": 20.0, "hollow_arc_mm": 245.0,
     "outer_bottom_diameter_mm": 141.0, "rim_thickness_mm": None},
    {"container_id": "rice_pink_plate", "dish_group": "rice", "container_type": "plate", "color": "pink",
     "diameter_mm": 255.0, "inner_depth_mm": 15.0, "outer_height_mm": 21.5, "hollow_arc_mm": 263.0,
     "outer_bottom_diameter_mm": 147.0, "rim_thickness_mm": None},
    {"container_id": "rice_black_plate", "dish_group": "rice", "container_type": "plate", "color": "black",
     "diameter_mm": 245.0, "inner_depth_mm": 19.0, "outer_height_mm": 26.0, "hollow_arc_mm": 257.0,
     "outer_bottom_diameter_mm": 170.0, "rim_thickness_mm": 5.0},
]
CONTAINER_BY_ID = {c["container_id"]: c for c in CONTAINERS}
CONTAINER_COLS = ["container_id", "dish_group", "container_type", "color", "diameter_mm", "inner_depth_mm",
                  "outer_height_mm", "hollow_arc_mm", "outer_bottom_diameter_mm", "rim_thickness_mm"]


def dish_group(food: str) -> str:
    """Stew containers hold GHORMEH/GHEIMEH; rice containers hold POLO/ESTAMBOLI (D-044)."""
    if food in STEW_FOODS:
        return "stew"
    if food in RICE_FOODS:
        return "rice"
    raise ValueError(f"unknown food class for container mapping: {food}")


def physical_container_id(food: str, color: str, ctype: str) -> str:
    """Map a mask colour/type plus the food group onto one of the 6 physical container ids."""
    if not color or not ctype:
        return ""
    cid = f"{dish_group(food)}_{color}_{ctype}"
    if cid not in CONTAINER_BY_ID:
        raise ValueError(f"no physical container for food={food} color={color} type={ctype}")
    return cid


def container_dimension_fields(container_id: str) -> dict:
    """Unified millimetre columns plus the older plate_*/bowl_* compatibility columns."""
    empty = {"plate_diameter_mm": None, "plate_height_mm": None, "bowl_diameter_mm": None, "bowl_height_mm": None,
             "container_diameter_mm": None, "container_inner_depth_mm": None, "container_outer_height_mm": None,
             "container_hollow_arc_mm": None, "container_outer_bottom_diameter_mm": None,
             "container_rim_thickness_mm": None, "container_dimensions_status": ""}
    spec = CONTAINER_BY_ID.get(container_id)
    if spec is None:
        return empty
    fields = {
        "plate_diameter_mm": None, "plate_height_mm": None, "bowl_diameter_mm": None, "bowl_height_mm": None,
        "container_diameter_mm": spec["diameter_mm"],
        "container_inner_depth_mm": spec["inner_depth_mm"],
        "container_outer_height_mm": spec["outer_height_mm"],
        "container_hollow_arc_mm": spec["hollow_arc_mm"],
        "container_outer_bottom_diameter_mm": spec["outer_bottom_diameter_mm"],
        "container_rim_thickness_mm": spec["rim_thickness_mm"],
        "container_dimensions_status": "verified",
    }
    if spec["container_type"] == "plate":
        fields["plate_diameter_mm"] = spec["diameter_mm"]
        fields["plate_height_mm"] = spec["outer_height_mm"]
    else:
        fields["bowl_diameter_mm"] = spec["diameter_mm"]
        fields["bowl_height_mm"] = spec["outer_height_mm"]
    return fields


def write_containers() -> None:
    write_csv(MANIFEST_DIR / "containers.csv", CONTAINERS, CONTAINER_COLS)


def tag_role(tag: str | None, food: str) -> str:
    """'container' if the tag names a container, else 'food' (food class itself comes from the folder)."""
    if tag is None:
        return "unknown"
    t = tag.upper()
    if t in CONTAINER_TAGS or "PLATE" in t or "BOWL" in t or t == "BLACK BOW":   # 'BLACK BOW' = typo of BLACK BOWL
        return "container"
    return "food"


def zip_date(name: str) -> str:
    m = re.search(r"-at-(\d{4}-\d{2}-\d{2}-\d{2}-\d{2})-", name)
    return m[1] if m else ""


def batch_group(dish_id: str) -> str:
    return re.sub(r"[ab]$", "", dish_id)


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    return str(v)


def write_csv(path: Path, rows: list[dict], cols: list[str], gzip_copy: bool = False) -> None:
    """Write a CSV deterministically (LF line endings). gzip_copy also writes <name>.gz (mtime 0, reproducible)."""
    import gzip
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: fmt(r.get(c)) for c in cols})
    data = buf.getvalue().encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    if gzip_copy:
        gz = path.with_suffix(path.suffix + ".gz")
        with open(gz, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as fh:
                fh.write(data)
    print(f"wrote {path.relative_to(PROJECT_ROOT)} ({len(rows)} rows)")


# ----------------------------------------------------------------------------- Excel
def parse_num(v):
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
        return None, "unparsed"


def read_excel() -> dict[str, dict]:
    """Read the label workbook from a temp copy (original untouched). Private columns are never kept."""
    tmp = Path(tempfile.mkdtemp(prefix="v1xlsx_"))
    try:
        xl = tmp / "food-information.xlsx"
        shutil.copy2(EXCEL, xl)
        sheets = pd.read_excel(xl, sheet_name=None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = {}
    for sh, df in sheets.items():
        for _, row in df.iterrows():
            if pd.isna(row.get("ID")):
                continue
            v1, v1k = parse_num(row["volume 1 (ml)"])
            v3, v3k = parse_num(row["volume 3 (ml)"])
            sid = str(row["ID"]).strip()
            out[sid] = {"sheet": sh, "weight_g": int(row["weight (gr)"]), "vol1": v1, "vol1_fmt": v1k,
                        "vol3": v3, "vol3_fmt": v3k, "source": public_source(row["source"]),
                        "source_was_normalised": str(row["source"]).strip().lower() not in ("self_cooked", "other_person"),
                        "plate_color": str(row["plate"]).strip().lower(),
                        "labeled_pictures": row["labeled pictures"]}
    return out


# ----------------------------------------------------------------------------- image probe (decode + sha1)
def probe_image(path: str) -> dict:
    """Full SHA-1, EXIF orientation, size after EXIF rotation, broken flag (full pixel decode)."""
    p = Path(path)
    st = p.stat()
    res = {"path": path, "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha1": "", "exif_orientation": "",
           "width_px": "", "height_px": "", "broken": 0, "broken_reason": ""}
    try:
        res["sha1"] = sha1_file(p)
    except OSError as e:
        res["broken"], res["broken_reason"] = 1, f"unreadable: {e}"
        return res
    if st.st_size == 0:
        res["broken"], res["broken_reason"] = 1, "zero bytes"
        return res
    try:
        with Image.open(p) as im:
            if im.format != "JPEG":
                res["broken"], res["broken_reason"] = 1, f"not a JPEG ({im.format})"
                return res
            res["exif_orientation"] = im.getexif().get(274, "")
            im.load()                                   # full decode: catches truncation
            t = ImageOps.exif_transpose(im)
            res["width_px"], res["height_px"] = t.size
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        res["broken"] = 1
        res["broken_reason"] = "truncated JPEG" if "truncated" in msg else f"undecodable: {type(e).__name__}: {msg[:60]}"
        try:
            with Image.open(p) as im:
                res["exif_orientation"] = im.getexif().get(274, "")
                t = ImageOps.exif_transpose(im)
                res["width_px"], res["height_px"] = t.size
        except Exception:  # noqa: BLE001
            pass
    return res


def probe_all(paths: list[Path], cache_file: Path, workers: int = 3) -> dict[str, dict]:
    """Probe images, reusing a local cache keyed by (size, mtime_ns) so rebuilds are fast."""
    old = {}
    if cache_file.exists():
        for r in csv.DictReader(open(cache_file)):
            old[r["path"]] = r
    todo, out = [], {}
    for p in paths:
        st = p.stat()
        o = old.get(str(p))
        if o and int(o["size_bytes"]) == st.st_size and int(o["mtime_ns"]) == st.st_mtime_ns:
            out[str(p)] = o
        else:
            todo.append(str(p))
    if todo:
        print(f"probing {len(todo)} images (sha1 + full decode), {len(out)} cached", flush=True)
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(probe_image, todo, chunksize=16):
                out[r["path"]] = {k: str(v) for k, v in r.items()}
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cols = ["path", "size_bytes", "mtime_ns", "sha1", "exif_orientation", "width_px", "height_px", "broken", "broken_reason"]
    with open(cache_file, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for k in sorted(out):
            w.writerow({c: out[k][c] for c in cols})
    return out


# ----------------------------------------------------------------------------- dish folders
def list_dishes() -> list[tuple[str, str]]:
    out = []
    for food in FOODS:
        for d in sorted((LABELED / food).iterdir()):
            if d.is_dir() and re.fullmatch(rf"{food}-\d+[ab]?", d.name):
                out.append((food, d.name))
    return out


def annotated_dir(food: str, dish: str) -> Path:
    return LABELED / food / f"{dish}-annonated"


# ----------------------------------------------------------------------------- masks of one dish
def load_zip(zp: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(zp) as zf:
        return {os.path.basename(n): zf.read(n) for n in zf.namelist() if n.lower().endswith(".png")}


def dish_masks(food: str, dish: str, ann_jpgs: list[str], log: list[dict]) -> tuple[dict, dict]:
    """Pair masks with annotated photos of one dish.

    Returns ({photo_name: {"food": mask_ref, "container": mask_ref}}, info). A mask_ref is
    {"path": rel path or 'rel.zip!entry', "source": ..., "bytes": callable}.
    Rules (proposal section 3, D-023/D-028): named PNGs in the -annonated folder; task-named PNGs on disk
    are mapped by task order; if a photo/label has no disk PNG, take it from the NEWEST zip of the dish,
    mapped by task order (task order == natural sort of the annotated jpg names, verified in EXP-005).
    """
    ad = annotated_dir(food, dish)
    rel_ad = str(ad.relative_to(LABELED))
    disk_pngs = sorted(f for f in os.listdir(ad) if f.lower().endswith(".png"))
    zips = sorted((f for f in os.listdir(ad) if f.lower().endswith(".zip")), key=lambda z: (zip_date(z), z))
    newest_zip = zips[-1] if zips else None
    zip_data = {z: load_zip(ad / z) for z in zips}
    nz = zip_data.get(newest_zip, {})
    nz_by_sha = defaultdict(list)
    for e, b in nz.items():
        nz_by_sha[sha1_bytes(b)].append(e)

    # task -> photo mapping: natural order of annotated jpgs; misfiled extra photos are left out
    order = [j for j in sorted(ann_jpgs, key=nat) if f"{rel_ad}/{j}" not in MISFILED_ANNOTATED]
    zip_tasks = sorted({parse_mask_name(e)["task"] for e in nz})
    task_to_photo = {}
    if zip_tasks:
        if len(zip_tasks) != len(order):
            log.append({"dish": dish, "issue": "zip_task_count_mismatch", "detail": f"{len(zip_tasks)} tasks vs {len(order)} photos"})
        for t, j in zip(zip_tasks, order):
            task_to_photo[t] = j

    # disk sha -> photo via name, to verify task mapping where possible
    masks: dict[str, dict] = defaultdict(dict)
    disk_sha = {}
    pending_task_named = []
    for f in disk_pngs:
        b = (ad / f).read_bytes()
        disk_sha[f] = sha1_bytes(b)
        pm = parse_mask_name(f)
        ref = {"path": f"{rel_ad}/{f}", "source": "annotated_folder_png", "file": ad / f, "entry": None, "tag": pm["tag"]}
        if pm["kind"] == "task":
            pending_task_named.append((f, pm, ref))
            continue
        stem = pm["stem"]
        # GHEIMEH-1: ghormeh-named files belong to gheimeh photos
        cands = [j for j in ann_jpgs if norm_stem(j[:-4]) == stem]
        if not cands and stem.startswith("ghormeh-") and food == "GHEIMEH":
            cands = [j for j in ann_jpgs if norm_stem(j[:-4]) == "gheimeh-" + stem[len("ghormeh-"):]]
        tag = pm["tag"]
        if pm["kind"] == "untagged" or not cands:
            # untagged PNG or odd name: identify through the zip entry with identical bytes
            ents = nz_by_sha.get(disk_sha[f], [])
            if ents:
                t = parse_mask_name(ents[0])["task"]
                photo = task_to_photo.get(t)
                tag = tag or parse_mask_name(ents[0])["tag"]
                if photo:
                    cands = [photo]
                    ref["note"] = f"paired via identical zip entry {ents[0]}"
        if not cands and tag and tag.endswith("TAG-" + food) is False and "-tag-" in stem:
            pass
        if len(cands) != 1:
            # e.g. POLO-5 'polo-175-left-A (3)-tag-POLO-tag-POLO.png': belongs to another photo; resolved below via zip
            log.append({"dish": dish, "issue": "disk_mask_unpaired_by_name", "detail": f"{f} -> candidates {cands}"})
            pending_task_named.append((f, {**pm, "kind": "odd"}, ref))
            continue
        role = tag_role(tag, food)
        ref["tag"] = tag
        photo = cands[0]
        if role in masks[photo]:
            log.append({"dish": dish, "issue": "duplicate_mask_role", "detail": f"{photo} {role}: {f}"})
        masks[photo][role] = ref

    # task-named PNGs on disk (GHORMEH-18): task order
    disk_task_ids = sorted({pm["task"] for _, pm, _ in pending_task_named if pm["kind"] == "task"})
    for f, pm, ref in pending_task_named:
        photo = None
        if pm["kind"] == "task":
            photo = task_to_photo.get(pm["task"])
            ref["source"] = "annotated_folder_png_task_named"
        else:
            ents = nz_by_sha.get(disk_sha[f], [])
            if ents:
                photo = task_to_photo.get(parse_mask_name(ents[0])["task"])
                ref["tag"] = ref["tag"] or parse_mask_name(ents[0])["tag"]
                ref["note"] = f"misnamed file; paired via identical zip entry {ents[0]}"
        if photo is None:
            log.append({"dish": dish, "issue": "disk_mask_unresolved", "detail": f})
            continue
        role = tag_role(ref["tag"], food)
        if role in masks[photo]:
            # already have this role from a properly named file
            if pm["kind"] == "odd":
                continue
            log.append({"dish": dish, "issue": "duplicate_mask_role", "detail": f"{photo} {role}: {f}"})
        masks[photo][role] = ref
        log.append({"dish": dish, "issue": "mask_paired_by_task_order" if pm["kind"] == "task" else "mask_misnamed_paired_via_zip",
                    "detail": f"{f} -> {photo} ({role})"})

    # zip fallback for missing roles (newest zip, task order)
    for t, photo in task_to_photo.items():
        for e in sorted(nz):
            pm = parse_mask_name(e)
            if pm["task"] != t:
                continue
            role = tag_role(pm["tag"], food)
            if role not in masks[photo]:
                masks[photo][role] = {"path": f"{rel_ad}/{newest_zip}!{e}", "source": f"zip_newest:{newest_zip}",
                                      "file": ad / newest_zip, "entry": e, "tag": pm["tag"]}
                log.append({"dish": dish, "issue": "mask_from_zip", "detail": f"{photo} {role} <- {newest_zip}!{e}"})

    # record disk-vs-newest-zip differences (disk PNG wins; documented)
    for photo, roles in masks.items():
        for role, ref in roles.items():
            if ref["entry"] is None and nz:
                h = disk_sha.get(os.path.basename(ref["path"]))
                if h and h not in nz_by_sha:
                    # find zip entry of same task/role by pixel? compare bytes only; record
                    log.append({"dish": dish, "issue": "disk_mask_differs_from_newest_zip", "detail": f"{ref['path']}"})
    info = {"newest_zip": newest_zip, "zips": zips, "n_disk_png": len(disk_pngs), "n_zip_tasks": len(zip_tasks)}
    return masks, info


def read_mask_bytes(ref: dict) -> bytes:
    if ref["entry"] is None:
        return Path(ref["file"]).read_bytes()
    with zipfile.ZipFile(ref["file"]) as zf:
        names = [n for n in zf.namelist() if os.path.basename(n) == ref["entry"]]
        return zf.read(names[0])


# ----------------------------------------------------------------------------- manifest
DISH_COLS = ["dish_id", "food_class", "food_id", "batch_group", "replicate", "container", "container_type", "container_color",
             "weight_g", "weight_g_excel", "vol1_visual_ml", "vol1_format", "vol3_real_ml", "vol3_format",
             "ratio_vol3_over_vol1", "source", "excel_labeled_pictures", "n_raw_photos", "n_annotated_photos",
             "n_annotated_both_masks", "n_broken_files", "excluded", "exclude_reason", "use_for_segmentation",
             "use_for_volume_visual", "use_for_volume_real",
             "plate_diameter_mm", "plate_height_mm", "bowl_diameter_mm", "bowl_height_mm",
             "container_diameter_mm", "container_inner_depth_mm", "container_outer_height_mm",
             "container_hollow_arc_mm", "container_outer_bottom_diameter_mm", "container_rim_thickness_mm",
             "container_dimensions_status"]
IMAGE_COLS = ["image_id", "dish_id", "batch_group", "food_class", "rel_path", "folder_role", "raw_counterpart_rel_path",
              "photo_kind", "view", "height", "approx_elevation_deg", "shot_idx", "annotated", "has_food_mask",
              "has_container_mask", "food_mask_path", "container_mask_path", "food_mask_source", "container_mask_source",
              "food_mask_tag", "container_mask_tag", "broken", "broken_reason", "excluded", "exclude_reason",
              "sha1", "size_bytes", "exif_orientation", "width_px", "height_px", "flags"]
OVERRIDE_COLS = ["override_id", "category", "dish_id", "target", "field", "original_value", "new_value", "reason",
                 "decision_id", "decided_by"]


def image_id_for(dish: str, folder_role: str, name: str) -> str:
    stem = name.rsplit(".", 1)[0]
    s = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")
    return f"{dish}__{s}" + ("__ann" if folder_role == "annotated" else "")


def build_manifest(workers: int = 3) -> dict:
    t0 = time.time()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    xl = read_excel()
    dishes = list_dishes()
    overrides: list[dict] = []
    ignored: list[dict] = []
    aux: list[dict] = []
    mask_log: list[dict] = []

    # ---- collect photo files
    files = []   # dict(dish, food, role, name, path)
    for food, dish in dishes:
        for role, d in (("raw", LABELED / food / dish), ("annotated", annotated_dir(food, dish))):
            if not d.is_dir():
                continue
            for f in sorted(os.listdir(d), key=nat):
                p = d / f
                if p.is_file() and f.lower().endswith((".jpg", ".jpeg")):
                    files.append({"dish": dish, "food": food, "role": role, "name": f, "path": p})
                elif p.is_dir():
                    n = sum(len(fs) for _, _, fs in os.walk(p))
                    if "videos" in f.lower():
                        ignored.append({"rel_path": str(p.relative_to(LABELED)) + "/", "kind": "video_subfolder", "n_files": n,
                                        "reason": "videos; not used in v1", "decision_id": ""})
                    else:
                        ignored.append({"rel_path": str(p.relative_to(LABELED)) + "/", "kind": "subfolder", "n_files": n,
                                        "reason": "extracted Label Studio export; byte-identical to the zip and the folder PNGs",
                                        "decision_id": "D-023"})
                elif f.lower().endswith(".mp4"):
                    ignored.append({"rel_path": str(p.relative_to(LABELED)), "kind": "video", "n_files": 1,
                                    "reason": "video; not used in v1", "decision_id": ""})
                elif not f.lower().endswith((".png", ".zip")):
                    ignored.append({"rel_path": str(p.relative_to(LABELED)), "kind": "other_file", "n_files": 1,
                                    "reason": "not a photo/mask/zip", "decision_id": ""})
    # ignored folders / loose files
    for top in IGNORED_TOP:
        p = LABELED / top
        if p.exists():
            n = sum(len(fs) for _, _, fs in os.walk(p))
            ignored.append({"rel_path": top + "/", "kind": "folder", "n_files": n,
                            "reason": "Polo_Seg* duplicate folder, ignored", "decision_id": "D-028"})
    for food in FOODS:
        for d in sorted((LABELED / food).iterdir()):
            if d.is_dir() and "old version" in d.name:
                n = sum(len(fs) for _, _, fs in os.walk(d))
                ignored.append({"rel_path": str(d.relative_to(LABELED)) + "/", "kind": "folder", "n_files": n,
                                "reason": "old-version annotated folder, ignored", "decision_id": "D-028"})
        for f in sorted((LABELED / food).iterdir()):
            if f.is_file():
                ignored.append({"rel_path": str(f.relative_to(LABELED)), "kind": "loose_file", "n_files": 1,
                                "reason": "loose file directly in the food folder, not in a dish folder", "decision_id": ""})
    for f in sorted(LABELED.iterdir()):
        if f.is_file():
            ignored.append({"rel_path": f.name, "kind": "root_file", "n_files": 1,
                            "reason": "label workbook (read for labels) or Office temp/lock file", "decision_id": ""})

    probes = probe_all([f["path"] for f in files], CACHE_ROOT / "v1_probe_cache.csv", workers)
    for f in files:
        f["probe"] = probes[str(f["path"])]
    by_sha_raw = defaultdict(list)
    for f in files:
        if f["role"] == "raw":
            by_sha_raw[f["probe"]["sha1"]].append(f)

    # ---- masks per dish
    dish_rows, image_rows = [], []
    ann_mask_refs = {}
    for food, dish in dishes:
        d_ann = [f for f in files if f["dish"] == dish and f["role"] == "annotated"]
        d_raw = [f for f in files if f["dish"] == dish and f["role"] == "raw"]
        masks, minfo = dish_masks(food, dish, [f["name"] for f in d_ann], mask_log) if d_ann else ({}, {})
        ann_mask_refs[dish] = masks

        # container from mask tags (fallback: zip tags), checked against Excel colour
        tags = Counter(ref["tag"] for m in masks.values() for role, ref in m.items() if role == "container")
        ctag = tags.most_common(1)[0][0] if tags else ""
        ctype, ccolor = CONTAINER_TAGS.get(ctag, ("", ""))
        x = xl[dish]
        if ccolor and ccolor != x["plate_color"]:
            mask_log.append({"dish": dish, "issue": "container_color_differs_from_excel", "detail": f"{ctag} vs {x['plate_color']}"})
        container = physical_container_id(food, ccolor, ctype)

        excl = dish in EXCLUDED_DISHES
        weight = x["weight_g"]
        if dish in WEIGHT_OVERRIDES:
            weight = WEIGHT_OVERRIDES[dish][0]
        v1 = x["vol1"] if x["vol1_fmt"] != "tolerance_only_no_value" else None
        v3 = x["vol3"]
        ratio = (v3 / v1) if (v1 and v3) else None
        rep = dish[-1] if dish[-1] in "ab" else ""

        raw_by_name = {f["name"]: f for f in d_raw}
        raw_sha = defaultdict(list)
        for f in d_raw:
            raw_sha[f["probe"]["sha1"]].append(f)
        annotated_raw_paths = set()
        n_both = 0
        dish_imgs = []
        for f in d_ann:
            rel = str(f["path"].relative_to(LABELED))
            pr = f["probe"]
            pn = parse_photo_name(f["name"])
            flags = []
            counterpart = ""
            if f["name"] in raw_by_name and raw_by_name[f["name"]]["probe"]["sha1"] == pr["sha1"]:
                counterpart = str(raw_by_name[f["name"]]["path"].relative_to(LABELED))
            elif raw_sha.get(pr["sha1"]):
                counterpart = str(raw_sha[pr["sha1"]][0]["path"].relative_to(LABELED))
                flags.append("annotated_name_differs_from_raw_name")
            if counterpart:
                annotated_raw_paths.add(counterpart)
            excluded, reason = 0, ""
            if rel in MISFILED_ANNOTATED:
                excluded, reason = 1, "misfiled annotated copy of another dish's photo, no masks (EXP-005)"
                flags.append("misfiled")
            m = masks.get(f["name"], {}) if not excluded else {}
            fm, cm = m.get("food"), m.get("container")
            if fm and cm:
                n_both += 1
            if pn and pn["name_typo"]:
                flags.append("filename_typo_top_dash")
            if pn and pn["fn_food"] != food.lower():
                flags.append("filename_food_differs_from_folder")
            if fm and fm.get("note"):
                flags.append("food_mask:" + fm["note"])
            if cm and cm.get("note"):
                flags.append("container_mask:" + cm["note"])
            if fm and tag_role(fm["tag"], food) == "food" and fm["tag"] and food not in fm["tag"]:
                flags.append(f"food_mask_tag_{fm['tag'].replace(' ', '_')}_differs_from_folder")
            dish_imgs.append({
                "image_id": image_id_for(dish, "annotated", f["name"]), "dish_id": dish, "batch_group": batch_group(dish),
                "food_class": food, "rel_path": rel, "folder_role": "annotated", "raw_counterpart_rel_path": counterpart,
                "photo_kind": "dish_view", "view": pn["view"] if pn else "", "height": pn["height"] if pn else "",
                "approx_elevation_deg": ELEVATION_DEG.get(pn["height"], "") if pn else "",
                "shot_idx": pn["shot_idx"] if pn else "", "annotated": 1,
                "has_food_mask": int(fm is not None), "has_container_mask": int(cm is not None),
                "food_mask_path": fm["path"] if fm else "", "container_mask_path": cm["path"] if cm else "",
                "food_mask_source": fm["source"] if fm else "", "container_mask_source": cm["source"] if cm else "",
                "food_mask_tag": (fm["tag"] or "") if fm else "", "container_mask_tag": (cm["tag"] or "") if cm else "",
                "broken": int(pr["broken"]), "broken_reason": pr["broken_reason"], "excluded": excluded,
                "exclude_reason": reason, "sha1": pr["sha1"], "size_bytes": pr["size_bytes"],
                "exif_orientation": pr["exif_orientation"], "width_px": pr["width_px"], "height_px": pr["height_px"],
                "flags": ";".join(flags)})
        n_broken = 0
        for f in d_raw:
            rel = str(f["path"].relative_to(LABELED))
            pr = f["probe"]
            pn = parse_photo_name(f["name"])
            broken = int(pr["broken"])
            n_broken += broken
            flags = []
            if pn:
                kind = "dish_view"
                if pn["name_typo"]:
                    flags.append("filename_typo_top_dash")
            elif re.match(r"^IMG_\d+_\d+\.jpe?g$", f["name"]):
                kind = "camera_default_name"
            else:
                kind = "auxiliary"
            if rel in annotated_raw_paths:
                continue    # same photo is listed through its annotated copy
            excluded, reason = 0, ""
            if broken:
                excluded, reason = 1, BROKEN_REASON + pr["broken_reason"]
            row = {
                "image_id": image_id_for(dish, "raw", f["name"]), "dish_id": dish, "batch_group": batch_group(dish),
                "food_class": food, "rel_path": rel, "folder_role": "raw", "raw_counterpart_rel_path": rel,
                "photo_kind": kind, "view": pn["view"] if pn else "", "height": pn["height"] if pn else "",
                "approx_elevation_deg": ELEVATION_DEG.get(pn["height"], "") if pn else "",
                "shot_idx": pn["shot_idx"] if pn else "", "annotated": 0, "has_food_mask": 0, "has_container_mask": 0,
                "food_mask_path": "", "container_mask_path": "", "food_mask_source": "", "container_mask_source": "",
                "food_mask_tag": "", "container_mask_tag": "", "broken": broken, "broken_reason": pr["broken_reason"],
                "excluded": excluded, "exclude_reason": reason, "sha1": pr["sha1"], "size_bytes": pr["size_bytes"],
                "exif_orientation": pr["exif_orientation"], "width_px": pr["width_px"], "height_px": pr["height_px"],
                "flags": ";".join(flags)}
            if kind == "auxiliary":
                aux.append({"rel_path": rel, "dish_id": dish, "file_name": f["name"], "sha1": pr["sha1"]})
            dish_imgs.append(row)
        # dish-level exclusion propagates to its photos
        if excl:
            for r in dish_imgs:
                if not r["excluded"]:
                    r["excluded"], r["exclude_reason"] = 1, f"dish excluded: {EXCLUDED_DISHES[dish][0]}"
        image_rows.extend(dish_imgs)
        dish_rows.append({
            "dish_id": dish, "food_class": food, "food_id": FOOD_ID[food], "batch_group": batch_group(dish), "replicate": rep,
            "container": container, "container_type": ctype, "container_color": ccolor,
            "weight_g": weight, "weight_g_excel": x["weight_g"], "vol1_visual_ml": v1, "vol1_format": x["vol1_fmt"],
            "vol3_real_ml": v3, "vol3_format": x["vol3_fmt"],
            "ratio_vol3_over_vol1": round(ratio, 4) if ratio else None, "source": x["source"],
            "excel_labeled_pictures": x["labeled_pictures"],
            "n_raw_photos": len(d_raw), "n_annotated_photos": sum(1 for r in dish_imgs if r["annotated"] and not r["excluded"]),
            "n_annotated_both_masks": n_both, "n_broken_files": n_broken,
            "excluded": int(excl), "exclude_reason": EXCLUDED_DISHES[dish][0] if excl else "",
            "use_for_segmentation": int(not excl),
            "use_for_volume_visual": int(not excl and v1 is not None), "use_for_volume_real": int(not excl and v3 is not None),
            **container_dimension_fields(container)})

    image_rows.sort(key=lambda r: (FOODS.index(r["food_class"]), nat(r["dish_id"]), r["folder_role"] != "annotated", nat(r["rel_path"])))
    ids = Counter(r["image_id"] for r in image_rows)
    dup = [k for k, v in ids.items() if v > 1]
    if dup:
        raise SystemExit(f"duplicate image_id: {dup[:5]}")

    build_overrides(overrides, dish_rows, image_rows, xl, ignored, mask_log)
    write_containers()
    write_csv(MANIFEST_DIR / "dishes.csv", dish_rows, DISH_COLS)
    write_csv(MANIFEST_DIR / "images.csv", image_rows, IMAGE_COLS, gzip_copy=True)
    write_csv(MANIFEST_DIR / "overrides.csv", overrides, OVERRIDE_COLS)
    write_csv(MANIFEST_DIR / "aux_photos.csv", aux, ["rel_path", "dish_id", "file_name", "sha1"])
    write_csv(MANIFEST_DIR / "ignored_files.csv", ignored, ["rel_path", "kind", "n_files", "reason", "decision_id"])
    write_csv(MANIFEST_DIR / "mask_pairing_log.csv", mask_log, ["dish", "issue", "detail"])
    print(f"manifest built in {time.time() - t0:.1f}s")
    return {"dishes": dish_rows, "images": image_rows}


def build_overrides(out, dish_rows, image_rows, xl, ignored, mask_log):
    n = [0]

    def add(cat, dish, target, field, old, new, reason, dec, by):
        n[0] += 1
        out.append({"override_id": f"O-{n[0]:03d}", "category": cat, "dish_id": dish, "target": target, "field": field,
                    "original_value": old, "new_value": new, "reason": reason, "decision_id": dec, "decided_by": by})

    # label corrections
    for d, (w, why, dec) in WEIGHT_OVERRIDES.items():
        add("label", d, d, "weight_g", "175 (photo file names); 200 (Excel)", str(w), why, dec, "Ali")
    for d, (why, dec) in EXCLUDED_DISHES.items():
        add("exclusion", d, d, "excluded", "0", "1", why, dec, "Ali")
    # class from folder
    g4 = [r for r in image_rows if r["dish_id"] == "GHEIMEH-4a" and "food_mask_tag_GHORMEH" in r["flags"]]
    add("class", "GHEIMEH-4a", f"{len(g4)} food-mask PNGs '*-tag-GHORMEH.png' (+ identical zip entries)", "food_class",
        "GHORMEH (mask tag)", "GHEIMEH", "label-name typo: folder, photo names, Excel row and preview all say gheymeh (EXP-004 Q6a); "
        "food class always comes from the folder", "D-023", "proposed rule, confirmed by EXP-004 evidence")
    g1 = [r for r in image_rows if r["dish_id"] == "GHEIMEH-1" and "filename_food_differs_from_folder" in r["flags"]]
    for r in g1:
        add("name", "GHEIMEH-1", r["rel_path"], "food_class", "ghormeh (file-name prefix)", "GHEIMEH",
            "annotated copy is byte-identical to raw GHEIMEH-1/gheimeh-150-front-A (...).jpg; masks tagged GHEIMEH (EXP-004 Q6b)",
            "D-023", "proposed rule, confirmed by EXP-004 evidence")
    # broken files
    for r in image_rows:
        if r["broken"]:
            add("exclusion", r["dish_id"], r["rel_path"], "excluded", "0", "1", r["exclude_reason"], "D-032", "proposed (EXP-004 Q8)")
    # misfiled
    for rel, why in MISFILED_ANNOTATED.items():
        add("exclusion", rel.split("/")[1].replace("-annonated", ""), rel, "excluded", "0", "1", why, "D-039 (proposed)", "assistant, proposed")
    # ignored folders
    for g in ignored:
        if g["decision_id"] == "D-028":
            add("ignore", "", g["rel_path"], "used", "present on disk", "ignored", g["reason"] + f" ({g['n_files']} files)", "D-028", "Ali")
        elif g["kind"] in ("subfolder", "loose_file"):
            add("ignore", "", g["rel_path"], "used", "present on disk", "ignored", g["reason"] + f" ({g['n_files']} files)",
                "D-023" if g["kind"] == "subfolder" else "", "proposed")
    grp = defaultdict(list)
    for L in mask_log:
        grp[(L["dish"], L["issue"])].append(L["detail"])
    desc = {
        "mask_paired_by_task_order": ("mask pairing", "task-named PNG on disk", "paired by Label Studio task order (= natural sort of annotated jpg names)"),
        "mask_misnamed_paired_via_zip": ("mask pairing", "misnamed PNG on disk", "paired through the byte-identical zip entry and task order"),
        "mask_from_zip": ("mask source", "no PNG in annotated folder", "mask read from the newest zip of the dish (task order)"),
        "disk_mask_differs_from_newest_zip": ("mask source", "disk PNG differs from newest zip", "disk PNG kept (folder PNG first, proposal rule 1)"),
    }
    for (dish, issue), det in sorted(grp.items()):
        if issue in desc:
            cat, old, new = desc[issue]
            add(cat, dish, " | ".join(sorted(det)), "mask", old, new, f"{len(det)} mask(s)", "D-023", "proposed")
    # typos in mask names
    typ = [r for r in image_rows if "filename_typo_top_dash" in r["flags"]]
    for r in typ:
        add("typo", r["dish_id"], r["rel_path"], "view", "top-", "top", "'top- (n)' file-name typo normalised when parsing view and pairing masks", "", "assistant")
    names = set()
    for r in image_rows:
        for pth in (r["food_mask_path"], r["container_mask_path"]):
            if pth and "!" not in pth:
                names.add((r["dish_id"], pth))
    groups_t = defaultdict(list)
    for dish, pth in sorted(names):
        b = os.path.basename(pth)
        if b.startswith("task-"):
            continue                                   # handled as 'mask pairing' above
        if ")-1-tag-" in b:
            k = "')-1-tag-' instead of ')-tag-'"
        elif "-tag-POLO-tag-" in b:
            k = "duplicated '-tag-POLO'; file is the food mask of polo-175-left-A (7), saved under the wrong name"
        elif re.search(r"-tag-[A-Z ]+-\.png$", b):
            k = "trailing '-' after the tag"
        elif re.search(r"-0\.png$", b):
            k = "Label Studio '-0' suffix kept on a renamed disk PNG"
        elif "-tag-ESTAMBOL.png" in b:
            k = "tag 'ESTAMBOL' instead of 'ESTAMBOLI'"
        elif "-tag-BLACK BOW.png" in b:
            k = "tag 'BLACK BOW' instead of 'BLACK BOWL'"
        else:
            continue
        groups_t[k].append(pth)
    unt = sorted(pth for _, pth in names if "-tag-" not in os.path.basename(pth))
    for pth in unt:
        groups_t["no '-tag-' label in the file name; identified as the container mask via the identical zip entry"].append(pth)
    p5 = LABELED / "POLO/POLO-5-annonated/polo-175-left-A (3)-tag-POLO-tag-POLO.png"
    if p5.exists():
        groups_t["duplicated '-tag-POLO' and wrong photo number; byte-identical to zip task-922 POLO mask = food mask of "
                 "polo-175-left-A (7), which has no normally named food mask (verified by overlay)"] = [str(p5.relative_to(LABELED))]
    for k, lst in groups_t.items():
        add("typo", "", " | ".join(lst), "mask file name", k, "normalised when pairing masks (files not renamed)",
            f"{len(lst)} mask file(s)", "", "assistant")
    for (dish, issue), det in sorted(grp.items()):
        if issue == "mask_misnamed_paired_via_zip":
            add("mask pairing", dish, " | ".join(sorted(det)), "mask", "misnamed PNG", "paired via identical zip entry", f"{len(det)} mask(s)", "D-023", "proposed")
    # source normalisation
    ns = [d for d, x in xl.items() if x["source_was_normalised"]]
    add("privacy", "", f"Excel column 'source' ({len(ns)} of {len(xl)} dishes held a value other than self_cooked/other_person)", "source",
        "raw Excel values (private; may name a person or place)", "self_cooked / other_person",
        "public outputs show only self_cooked or other_person; raw values are not written anywhere in git", "D-030", "Ali")
    # plate dimensions (D-029 resolved 2026-12-19; 6 physical containers, D-044)
    add("label", "", "containers.csv and dishes.csv container dimension columns", "container dimensions",
        "empty (TODO); 4 colour/type labels", "verified millimetre dimensions; 6 physical container ids",
        "Ali provided confirmed measurements for the 6 distinct stew/rice containers", "D-029", "Ali")


# ----------------------------------------------------------------------------- splits
def _group_table(dishes: pd.DataFrame) -> pd.DataFrame:
    d = dishes[dishes["excluded"].astype(int) == 0].copy()
    rows = []
    for g, sub in d.groupby("batch_group"):
        r0 = sub.iloc[0]
        rows.append({"batch_group": g, "n_dishes": len(sub), "food_class": r0["food_class"], "container": r0["container"],
                     "weight_g": int(r0["weight_g"]),
                     "consistent": int(sub[["food_class", "container", "weight_g"]].drop_duplicates().shape[0] == 1)})
    return pd.DataFrame(rows).sort_values("batch_group", key=lambda s: s.map(nat)).reset_index(drop=True)


_FEAT_W = {"food": 3.0, "container": 2.0, "weight": 2.0, "food_container": 1.5, "food_weight": 1.5, "food_container_weight": 1.0}


def _prepare(groups: pd.DataFrame, parts: list[str]):
    gl = groups["batch_group"].tolist()
    nd = groups["n_dishes"].astype(int).tolist()
    feats = []
    for _, r in groups.iterrows():
        feats.append([("food", r["food_class"]), ("container", r["container"]), ("weight", str(r["weight_g"])),
                      ("food_container", f'{r["food_class"]}|{r["container"]}'), ("food_weight", f'{r["food_class"]}|{r["weight_g"]}'),
                      ("food_container_weight", f'{r["food_class"]}|{r["container"]}|{r["weight_g"]}')])
    level_tot = Counter()
    for n, fs in zip(nd, feats):
        for f in fs:
            level_tot[f] += n
    return gl, nd, feats, level_tot


def _score_fast(assign_idx, gl, nd, feats, level_tot, parts, targets) -> float:
    tot_d = sum(nd)
    P = len(parts)
    part_tot = [0] * P
    cnt = defaultdict(lambda: [0] * P)
    for i, p in enumerate(assign_idx):
        part_tot[p] += nd[i]
        for f in feats[i]:
            cnt[f][p] += nd[i]
    cost = 0.0
    for p in range(P):
        cost += 4.0 * (part_tot[p] - targets[parts[p]] * tot_d) ** 2 / max(tot_d, 1)
    for f, lt in level_tot.items():
        w = _FEAT_W[f[0]]
        tgt = lt
        for p in range(P):
            cost += w * (cnt[f][p] - targets[parts[p]] * tgt) ** 2 / max(tgt, 1)
    return cost


def _optimise(groups: pd.DataFrame, parts: list[str], targets: dict, seed: int, iters: int = 20000) -> dict:
    """Seeded simulated annealing over group -> part assignments (deterministic for a given seed)."""
    rng = np.random.default_rng(seed)
    gl, nd, feats, level_tot = _prepare(groups, parts)
    P = len(parts)
    ndd = dict(zip(gl, nd))
    order = sorted(range(len(gl)), key=lambda i: (-nd[i], nat(gl[i])))
    cur, fill = [-1] * len(gl), [0] * P
    for i in order:
        p = min(range(P), key=lambda p: ((fill[p] + nd[i]) / targets[parts[p]], p))
        cur[i] = p
        fill[p] += nd[i]
    sc = lambda a: _score_fast(a, gl, nd, feats, level_tot, parts, targets)
    cur_s = sc(cur)
    best, best_s = list(cur), cur_s
    n = len(gl)
    for it in range(iters):
        T = 0.5 * (1 - it / iters) + 1e-3
        new = list(cur)
        if rng.random() < 0.5:
            new[int(rng.integers(n))] = int(rng.integers(P))
        else:
            a, b = rng.choice(n, 2, replace=False)
            new[a], new[b] = cur[b], cur[a]
        s_ = sc(new)
        if s_ <= cur_s or rng.random() < np.exp((cur_s - s_) / T):
            cur, cur_s = new, s_
            if s_ < best_s - 1e-12:
                best, best_s = list(new), s_
    return {g: parts[p] for g, p in zip(gl, best)}


def build_loco(seed: int = SEED) -> None:
    """Leave-one-container-out: test = dishes of the held-out container; rest split 85/15 by batch_group."""
    dishes = pd.read_csv(MANIFEST_DIR / "dishes.csv", dtype=str, keep_default_na=False)
    groups = _group_table(dishes)
    if not (groups["consistent"] == 1).all():
        raise SystemExit("a/b batch groups with different food/container/weight: " + str(groups[groups.consistent != 1]))
    loco = []
    for cont in sorted(groups["container"].unique()):
        rest = groups[groups["container"] != cont].reset_index(drop=True)
        va = _optimise(rest, ["train", "val"], {"train": 0.85, "val": 0.15}, seed + 2)
        for _, d in dishes.iterrows():
            if int(d["excluded"]):
                role = "excluded"
            elif d["container"] == cont:
                role = "test"
            else:
                role = va[d["batch_group"]]
            loco.append({"held_out_container": cont, "dish_id": d["dish_id"], "batch_group": d["batch_group"],
                         "food_class": d["food_class"], "container": d["container"], "weight_g": d["weight_g"], "role": role})
    loco.sort(key=lambda r: (r["held_out_container"], nat(r["dish_id"])))
    write_csv(MANIFEST_DIR / "leave_one_container_out.csv", loco,
              ["held_out_container", "dish_id", "batch_group", "food_class", "container", "weight_g", "role"])


def build_splits(seed: int = SEED) -> None:
    dishes = pd.read_csv(MANIFEST_DIR / "dishes.csv", dtype=str, keep_default_na=False)
    groups = _group_table(dishes)
    if not (groups["consistent"] == 1).all():
        raise SystemExit("a/b batch groups with different food/container/weight: " + str(groups[groups.consistent != 1]))
    folds = [f"fold{k}" for k in range(N_FOLDS)]
    cv = _optimise(groups, folds, {f: 1 / N_FOLDS for f in folds}, seed)
    fixed = _optimise(groups, ["train", "val", "test"], FIXED_FRACTIONS, seed + 1)
    rows = []
    for _, d in dishes.iterrows():
        g = d["batch_group"]
        excl = int(d["excluded"])
        rows.append({"dish_id": d["dish_id"], "batch_group": g, "food_class": d["food_class"], "container": d["container"],
                     "weight_g": d["weight_g"], "excluded": excl,
                     "cv_fold": "" if excl else int(cv[g][4:]),
                     "fixed_split": "excluded" if excl else fixed[g]})
    rows.sort(key=lambda r: nat(r["dish_id"]))
    write_csv(MANIFEST_DIR / "splits.csv", rows, ["dish_id", "batch_group", "food_class", "container", "weight_g", "excluded",
                                                  "cv_fold", "fixed_split"])
    build_loco(seed)


# ----------------------------------------------------------------------------- cache
def _atomic_save(img: Image.Image, dst: Path, **kw) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    img.save(tmp, **kw)
    os.replace(tmp, dst)


def _cache_one(job: dict) -> dict:
    """Resize one annotated photo and its masks to long side `size`. Skips outputs that already exist."""
    size = job["size"]
    out_img = Path(job["out_img"])
    res = {"image_id": job["image_id"], "size": size, "status": "ok", "written": 0, "skipped": 0}
    try:
        need_img = not (out_img.exists() and out_img.stat().st_size > 0)
        outs = {k: Path(v) for k, v in job["masks"].items()}
        need_masks = {k: not (p.exists() and p.stat().st_size > 0) for k, p in outs.items()}
        if not need_img and not any(need_masks.values()):
            res["status"] = "skipped"
            res["skipped"] = 1 + len(outs)
            return res
        with Image.open(job["src"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            W, H = im.size
            scale = size / max(W, H)
            tw, th = max(1, round(W * scale)), max(1, round(H * scale))
            if need_img:
                _atomic_save(im.resize((tw, th), Image.LANCZOS), out_img, format="JPEG", quality=92)
                res["written"] += 1
            else:
                res["skipped"] += 1
        for k, p in outs.items():
            if not need_masks[k]:
                res["skipped"] += 1
                continue
            m = Image.open(io.BytesIO(read_mask_bytes(job["mask_refs"][k]))).convert("L")
            if m.size == (H, W) and (W, H) != (H, W):
                m = m.transpose(Image.ROTATE_90)     # mask stored in sensor orientation; rotate like the photo
            if m.size != (W, H):
                raise ValueError(f"mask size {m.size} != image size {(W, H)}")
            a = (np.asarray(m) > MASK_THRESHOLD).astype(np.uint8) * 255
            mr = Image.fromarray(a).resize((tw, th), Image.NEAREST)
            mr = Image.fromarray(((np.asarray(mr) > 127) * 255).astype(np.uint8))
            _atomic_save(mr, p, format="PNG", optimize=True)
            res["written"] += 1
        res["width_px"], res["height_px"] = tw, th
    except Exception as e:  # noqa: BLE001
        res["status"] = f"error: {type(e).__name__}: {e}"
    return res


def build_cache(sizes=(1024, 640), include_raw=False, workers=3) -> dict:
    images = pd.read_csv(MANIFEST_DIR / "images.csv", dtype=str, keep_default_na=False)
    ann = images[(images.annotated == "1") & (images.excluded == "0")]
    stats = {}
    for size in sizes:
        t0 = time.time()
        root = CACHE_ROOT / f"v1_{size}"
        for sub in ("images", "masks_food", "masks_container"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        jobs, index = [], []
        for _, r in ann.iterrows():
            masks, refs = {}, {}
            for role, col in (("food", "food_mask_path"), ("container", "container_mask_path")):
                if r[col]:
                    mp = r[col]
                    if "!" in mp:
                        zp, entry = mp.split("!", 1)
                        refs[role] = {"file": LABELED / zp, "entry": entry}
                    else:
                        refs[role] = {"file": LABELED / mp, "entry": None}
                    masks[role] = str(root / f"masks_{role}" / f"{r.image_id}.png")
            jobs.append({"size": size, "image_id": r.image_id, "src": str(LABELED / r.rel_path),
                         "out_img": str(root / "images" / f"{r.image_id}.jpg"), "masks": masks, "mask_refs": refs})
            index.append({"image_id": r.image_id, "dish_id": r.dish_id, "source_rel_path": r.rel_path,
                          "cache_image": f"images/{r.image_id}.jpg",
                          "cache_food_mask": f"masks_food/{r.image_id}.png" if "food" in masks else "",
                          "cache_container_mask": f"masks_container/{r.image_id}.png" if "container" in masks else ""})
        n_raw = 0
        if include_raw:
            raw = images[(images.annotated == "0") & (images.excluded == "0") & (images.broken == "0")]
            (root / "raw_images").mkdir(exist_ok=True)
            for _, r in raw.iterrows():
                jobs.append({"size": size, "image_id": r.image_id, "src": str(LABELED / r.rel_path),
                             "out_img": str(root / "raw_images" / f"{r.image_id}.jpg"), "masks": {}, "mask_refs": {}})
                n_raw += 1
        results = []
        with ProcessPoolExecutor(workers) as ex:
            for i, res in enumerate(ex.map(_cache_one, jobs, chunksize=8)):
                results.append(res)
                if (i + 1) % 500 == 0:
                    print(f"  {size}: {i + 1}/{len(jobs)}", flush=True)
        errs = [r for r in results if r["status"].startswith("error")]
        write_csv(root / "index.csv", index, list(index[0].keys()))
        nbytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        stats[size] = {"photos": len(jobs), "annotated": len(ann), "raw_included": n_raw,
                       "written": sum(r["written"] for r in results), "skipped": sum(r["skipped"] for r in results),
                       "errors": len(errs), "error_examples": [e["image_id"] + " " + e["status"] for e in errs[:5]],
                       "bytes": nbytes, "seconds": round(time.time() - t0, 1)}
        print(f"cache v1_{size}: {json.dumps(stats[size])}", flush=True)
    return stats


# ----------------------------------------------------------------------------- validation
def _mask_size(mp: str) -> tuple[int, int]:
    if "!" in mp:
        zp, entry = mp.split("!", 1)
        b = read_mask_bytes({"file": LABELED / zp, "entry": entry})
        with Image.open(io.BytesIO(b)) as m:
            return m.size
    with Image.open(LABELED / mp) as m:
        return m.size


def validate(check_cache=True) -> list[dict]:
    dishes = pd.read_csv(MANIFEST_DIR / "dishes.csv", dtype=str, keep_default_na=False)
    images = pd.read_csv(MANIFEST_DIR / "images.csv", dtype=str, keep_default_na=False)
    splits = pd.read_csv(MANIFEST_DIR / "splits.csv", dtype=str, keep_default_na=False)
    loco = pd.read_csv(MANIFEST_DIR / "leave_one_container_out.csv", dtype=str, keep_default_na=False)
    xl = read_excel()
    res = []

    def rec(name, ok, detail):
        res.append({"test": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    # T1 every file referenced in the manifest exists
    missing = []
    refs = list(images.rel_path) + [p for p in images.raw_counterpart_rel_path if p]
    for col in ("food_mask_path", "container_mask_path"):
        refs += [p for p in images[col] if p]
    for p in refs:
        f = p.split("!", 1)[0]
        if not (LABELED / f).is_file():
            missing.append(p)
        elif "!" in p:
            with zipfile.ZipFile(LABELED / f) as zf:
                if p.split("!", 1)[1] not in [os.path.basename(n) for n in zf.namelist()]:
                    missing.append(p)
    rec("T1 every file in the manifest exists", not missing, f"{len(refs)} references checked, {len(missing)} missing {missing[:3]}")

    # T2 masks match their image size (after EXIF rotation; a 90-degree swapped mask is allowed only if recorded)
    bad, checked, swapped = [], 0, 0
    for _, r in images[images.annotated == "1"].iterrows():
        if not r.width_px:
            continue
        W, H = int(r.width_px), int(r.height_px)
        for col in ("food_mask_path", "container_mask_path"):
            if r[col]:
                checked += 1
                s = _mask_size(r[col])
                if s == (W, H):
                    continue
                if s == (H, W):
                    swapped += 1
                    continue
                bad.append((r.image_id, col, s, (W, H)))
    rec("T2 masks match their image size", not bad, f"{checked} masks checked, {swapped} stored rotated by 90 deg (same pixels, transposed), {len(bad)} mismatched {bad[:3]}")

    # T3 no dish group crosses splits
    viol = []
    for col in ("cv_fold", "fixed_split"):
        g = splits[splits.excluded == "0"].groupby("batch_group")[col].nunique()
        viol += [f"{col}:{k}" for k in g[g > 1].index]
    for cont, sub in loco[loco.role != "excluded"].groupby("held_out_container"):
        g = sub.groupby("batch_group").role.nunique()
        viol += [f"loco {cont}:{k}" for k in g[g > 1].index]
    # photos: split is defined per dish, so all photos of a dish share it; check every image's dish is in splits
    orphan = set(images.dish_id) - set(splits.dish_id)
    rec("T3 no batch_group (a/b pair) or dish crosses splits", not viol and not orphan,
        f"{splits.batch_group.nunique()} batch groups checked in cv_fold, fixed_split and {loco.held_out_container.nunique()} LOCO protocols; violations {viol[:5]}; images with unknown dish {len(orphan)}")

    # T4 no excluded or broken file in the splits
    used_dishes = set(splits[splits.excluded == "0"].dish_id)
    ex_d = set(dishes[dishes.excluded == "1"].dish_id)
    in_split_imgs = images[images.dish_id.isin(used_dishes) & (images.excluded == "0")]
    n_broken_in = int((in_split_imgs.broken == "1").sum())
    n_ex_in = len(used_dishes & ex_d)
    excl_imgs = images[images.excluded == "1"]
    rec("T4 no excluded dish or broken/excluded file in the splits", n_broken_in == 0 and n_ex_in == 0,
        f"excluded dishes {sorted(ex_d)} not among {len(used_dishes)} split dishes: {n_ex_in} violations; broken files in split dishes: {n_broken_in}; "
        f"excluded image rows total {len(excl_imgs)} (broken {int((excl_imgs.broken == '1').sum())})")

    # T5 class counts match the Excel
    xc = Counter(x["sheet"] for x in xl.values())
    dc = Counter(dishes.food_class)
    per_dish_ok = all(xl.get(d.dish_id, {}).get("sheet") == d.food_class for _, d in dishes.iterrows())
    img_bad = int((images.food_class != images.dish_id.str.split("-").str[0]).sum())
    rec("T5 class counts match the Excel", dict(xc) == dict(dc) and per_dish_ok and img_bad == 0 and len(dishes) == len(xl),
        f"Excel {dict(sorted(xc.items()))} vs dishes.csv {dict(sorted(dc.items()))}; per-dish class equals Excel sheet: {per_dish_ok}; images with class != folder: {img_bad}")

    # T6 annotated photos with masks: every non-excluded annotated photo has both masks
    a = images[(images.annotated == "1") & (images.excluded == "0")]
    nb = int(((a.has_food_mask == "1") & (a.has_container_mask == "1")).sum())
    incomplete = a[~((a.has_food_mask == "1") & (a.has_container_mask == "1"))]
    known = set(KNOWN_INCOMPLETE_MASKS)
    unexpected = [p for p in incomplete.rel_path if p not in known]
    no_food = int((a.has_food_mask != "1").sum())
    rec("T6 mask completeness: only the known incomplete photo lacks a mask", not unexpected and no_food == 0,
        f"{nb}/{len(a)} used annotated photos have both masks; incomplete: {list(incomplete.rel_path)} "
        f"(known: GHEIMEH-12b zip task 2686 has no BLACK BOWL mask); without food mask: {no_food}; unexpected: {unexpected}")

    # T7 privacy: no private source values
    ok = set(dishes.source) <= {"self_cooked", "other_person"}
    rec("T7 source column only self_cooked / other_person", ok, f"{dict(Counter(dishes.source))}")

    # T8 cache consistency
    if check_cache:
        for size in (1024, 640):
            root = CACHE_ROOT / f"v1_{size}"
            if not (root / "index.csv").exists():
                continue
            idx = pd.read_csv(root / "index.csv", dtype=str, keep_default_na=False)
            miss, badsz = 0, 0
            for _, r in idx.iterrows():
                ip = root / r.cache_image
                if not ip.exists():
                    miss += 1
                    continue
                with Image.open(ip) as im:
                    s = im.size
                if max(s) != size:
                    badsz += 1
                for c in ("cache_food_mask", "cache_container_mask"):
                    if r[c]:
                        mp = root / r[c]
                        if not mp.exists():
                            miss += 1
                        else:
                            with Image.open(mp) as m:
                                if m.size != s:
                                    badsz += 1
            rec(f"T8 cache v1_{size}: all files present and masks match image size", miss == 0 and badsz == 0 and len(idx) == len(a),
                f"{len(idx)} cached photos (expected {len(a)}), missing files {miss}, size mismatches {badsz}")
    return res


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["manifest", "splits", "loco", "cache", "validate", "all"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[1024, 640])
    ap.add_argument("--include-raw", action="store_true", help="also cache raw unannotated photos (off by default)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--results", type=Path, default=None, help="write validation results CSV here")
    a = ap.parse_args(argv)
    if a.step in ("manifest", "all"):
        build_manifest(a.workers)
    if a.step in ("splits", "all"):
        build_splits(a.seed)
    if a.step == "loco":
        build_loco(a.seed)
    if a.step in ("cache", "all"):
        print(json.dumps(build_cache(a.sizes, a.include_raw, a.workers)))
    if a.step in ("validate", "all"):
        res = validate()
        for r in res:
            print(f"{r['result']}  {r['test']}: {r['detail']}")
        if a.results:
            write_csv(a.results.resolve(), res, ["test", "result", "detail"])
        if any(r["result"] == "FAIL" for r in res):
            sys.exit(1)


if __name__ == "__main__":
    main()
