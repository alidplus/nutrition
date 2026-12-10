# EXP-003 - Read-only audit of the v1 labeled dataset

**Question:** what exactly is in Ali's v1 dataset (`/run/media/ali/STORAGE/nutrition/labeled`, 83 GB, received 2026-12-09)? What are the sample IDs, labels, annotation format, plate information, video content and data-quality problems? What must be fixed or clarified before a training manifest can be built?
**Type:** data audit. No model, no training. **Strictly read-only**: nothing under `labeled/` was written, moved, renamed or extracted. The Excel workbook was copied to a temp dir before reading. Zips were listed with Python `zipfile` and never extracted.
**Date:** 2026-12-10, scan about 11:37-11:57 (Asia/Tehran), wall 1,195 s. Run under `nice -n 19 ionice -c3` with 2 worker processes; 1-min load average stayed at about 1.9-2.9 (logged in `logs/scan.log`).
**Code:** `ml/scripts/report/exp003_v1_audit.py scan` (HDD -> CSVs) and `excel` (Excel part only); `exp003_analyze.py` (CSVs -> checks, tables, figures; no HDD access); `exp003_previews.py` (PRIVATE previews). Provenance: `logs/scan_provenance.json`, `logs/scan.log`, `logs/analyze_summary.json`.
**Hashing:** no full hashes. Duplicate confirmation uses file size plus SHA-1 of the first and last 64 KiB, and only for files whose size collides with another file's (9,656 files).

## 1. What is on disk
| item | count | notes |
|---|---|---|
| files | 31,296 | 23,554 jpg (86.1 GB), 7,569 png (0.31 GB), 97 zip (0.20 GB), 73 mp4 (1.16 GB), 2 xlsx (workbook + `~$` temp), 1 LibreOffice lock |
| samples (dishes) | **96** | POLO 23, GHORMEH 25, GHEIMEH 27, ESTAMBOLI 21. Each has a raw folder and an `-annonated` folder (sic) |
| raw photos | 19,636 | POLO 4,014, GHORMEH 4,881, GHEIMEH 6,264, ESTAMBOLI 4,477; 77-437 per sample (median 191) |
| annotated photos | 3,733 | 39 per sample (40 for GHORMEH-11b, 36 for ESTAMBOLI-10). 3,729 are byte-size-identical copies of the same-named raw photo |
| annotated photos with both a food and a container mask on disk | 3,628 | POLO-14 and GHEIMEH-12b have their masks only inside the export zip |
| extra POLO folders | 183 jpg + 183 png | `Polo_Seg` (39), `Polo_Seg_Renamed_1a` (66), `Polo_Seg_Renamed_1b` (39), `POLO-1a-annonated-old version` (39). All are duplicates of photos already in POLO-1a/1b/2a (section 4) |
| videos | 73 | 9 samples, 6-12 clips each, 1920x1080 H.264 ~30 fps, 1-17 s per clip (`videos.csv`) |
| Excel rows | 96 | 4 sheets (one per food), 20 columns, 1:1 with the 96 sample folders |

Camera: all readable photos are HUAWEI INE-LX2, 4608x3456 px (116 stored portrait 3456x4608). EXIF dates run 2026-01-08 to 2026-04-18 and no photo has GPS. Data: `file_type_counts.csv`, `resolution_counts.csv`, `camera_models.csv`, `per_sample_inventory.csv`, `per_food_summary.csv`. Figures: `figures/counts_per_food.png`, `figures/images_per_sample.png`, `figures/resolution_hist.png`.

## 2. Taxonomy (decoded)
- **Sample ID** = `<FOOD>-<n><variant>`. The number n = 1..21 encodes a **design grid: 7 weights (150, 175, ..., 300 g) x 3 container colours**. The optional `a`/`b` suffix marks two dishes with the same weight and plate but a different source or cooking. Pairs: POLO 2, GHORMEH 4, GHEIMEH 6, ESTAMBOLI 0.
- **Photo file name** = `<food>-<weight g>-<view>[-<elevation A|B|C>] (<k>).jpg`. Views are `top`, `front`, `back`, `left`, `right`; A/B/C appears on the four side views only. Annotated set per sample: 3 top + 4 sides x 3 elevations x 3 = **39 photos**, exactly balanced (`annotated_views.csv`).
- **Masks** = `<photo stem>-tag-<LABEL>.png`, **one PNG per label**, single-channel 8-bit, **0 = background, 255 = object**. Edges contain a few intermediate values (median 0.04% of pixels), so threshold at > 127. Labels: the food (`POLO`, `GHORMEH`, `GHEIMEH`, `ESTAMBOLI`) and the container (`GRAY PLATE`, `PINK PLATE`, `BLACK PLATE`, `BLACK BOWL`). Masks have the photo's full resolution (`mask_encoding_summary.csv`; private figure `report/private/EXP-003_v1_dataset_audit/figures/mask_encoding_examples_PRIVATE.png`).
- **Zips** = **Label Studio** "brush to PNG" exports (`project-<id>-at-<date>-<hash>.zip`). Entries are named `task-<t>-annotation-<a>-by-1-tag-<LABEL>-0.png`, normally 78 PNGs (39 photos x 2 labels) and no JSON. The in-folder PNGs appear to be the same masks renamed to the photo name (counts and labels match; not checked pixel by pixel). Zip entry timestamps run 2026-01-18 to 2026-10-09 (`zip_contents_summary.csv`, `zip_entries.csv`).
- **Videos** sit in raw folders (one sample in a `videos/` subfolder). Their content (orbit around the dish?) is not yet confirmed.
- **Auxiliary photos in raw folders:** 82 scale ("weight") photos, 36 measuring-cup / water-displacement ("volume") photos, 3 scene photos, and 26 top views misnamed `top-` (`auxiliary_photos.csv`). They are the evidence behind the Excel labels.

## 3. Excel workbook (`food-information.xlsx`)
Four sheets (POLO 23, GHORMEH 25, GHEIMEH 27 rows plus 1 empty row, ESTAMBOLI 21). There are no merged cells and no Persian characters in any cell (dates use the Solar Hijri calendar, e.g. `1404/10/18`). Columns: `N, ID, weight (gr), volume 1 (ml), volume 2 (ml), volume 3 (ml), water volume (ml), source, plate, total pictures, tag color (<food>), tag color (PLATE), labeled pictures, top, right, left, front, back, date (taken), note`. Column profile: `excel_column_profile.csv`. Public label table: `excel_samples_public.csv` (notes removed; `source` names a person in 2 rows, so it is mapped to `other_person`). The raw copy and the notes are in `report/private/` only.

- **Units:** weight in g; volumes in mL. Values are mixed text and numbers: `⁓332` (approximate), `270±10`, a bare `±10` (19 rows of volume 1 with no value), and plain numbers.
- **volume 3 = volume 2 - water volume in all 95 rows where both exist (difference exactly 0)**. So volume 3 is the **water-displacement volume of the food**: food is added to a known water volume and the level is read. Weight/volume 3 is 1.10-1.16 g/mL (median per food), which is physically plausible.
- **volume 1** is probably the volume read directly in a measuring cup (bulk volume, including air gaps). It is about 1.8x volume 3 for POLO and 1.6x for ESTAMBOLI (the rice dishes), but only about 1.04x for the stews. This difference must be clarified before choosing the regression target.
- 95 of 96 samples have volume 3. GHORMEH-17b has no volume (only `⁓` and `±10`).
- `plate` is the colour only (gray/pink/black). The **type (plate vs bowl) appears only in the mask tags**: every "black" container is a BOWL for GHORMEH/GHEIMEH and a PLATE for POLO/ESTAMBOLI (`container_by_food.csv`). Only **4 container types** occur: gray plate, pink plate, black plate and black bowl.
- Excel dates converted to the Gregorian calendar match the EXIF date of the first photo for 90/96 samples (6 differ; `issues.csv`).

## 4. Issues (986 rows in `issues.csv`; counts in `issue_counts.csv`; figure `figures/issue_counts.png`)
High severity:
- **10 zero-byte JPEGs** (9 `IMG_*.jpg` in GHORMEH-11b, plus `POLO-13/polo-250-back-C (6).jpg`) and 1 unreadable `IMG_*.jpg` in GHORMEH-15b.
- **2 annotated samples without PNG masks on disk** (POLO-14, GHEIMEH-12b). Their masks exist only inside the zip.
- **POLO-7 weight conflict:** Excel says 200 g, but 166 of 180 photo names say 175 g.
- **GHEIMEH-4a food mask is tagged `GHORMEH`**.
- **GHEIMEH-1:** 3 annotated photos are named `ghormeh-150-...` and have no raw counterpart (misfiled? their masks are tagged GHEIMEH).
- **GHORMEH-17b has no volume.**
- 24 further annotated photos miss one or both masks, for example GHORMEH-18 (10 photos without masks) and GHORMEH-4/13 (3 each). Causes include typos such as `top- (2)` or `(11)-1-tag`, which break the photo-mask pairing.

Medium / low:
- 151 photos have less than 90% of the food mask inside the container mask. This is expected for heaped rice that overhangs the rim when viewed from the side, but it must be checked visually.
- 10 masks are drawn on the **EXIF-rotated** image: 5 top views stored portrait with orientation 8 while the masks are landscape. Loaders must apply EXIF transpose.
- `annonated` typo in all 97 folder names. Excel `labeled pictures` disagrees with the annotated count for 3 samples. Excel `total pictures` equals the raw JPEG count for only 14 samples; it is 1 lower for 58 and 2-17 lower for 24 (perhaps the scale and cup photos are not counted).
- Two zips for GHORMEH-3 and for POLO-1a (old and new); one annotated folder (POLO-2b) has no zip; an extracted Label Studio export sits in a subfolder (GHORMEH-2).
- 2 loose `IMG_*.jpg` files directly in `GHEIMEH/`. Office temp file `~$...` and the LibreOffice lock file (the workbook was open on 2026-12-09 23:20).
- Excel: header `tag color (GHORMEH)` on the GHEIMEH sheet; N skips 23 on the POLO sheet; `' black'` with a leading space in 2 rows; `source` vocabulary includes a person's name.
- One annotated photo (GHORMEH-11b) differs in bytes from its raw namesake.
- JPEG end-of-image test: this phone appends a trailer (`...ctrace`) after the JPEG end marker, so a naive "last bytes = FFD9" check fails for ~all files although they decode. It is therefore **not** used as a corruption test.

Duplicates (`duplicate_groups_size_partialhash.csv`, `extra_folders_image_mapping.csv`, `extra_folders_mask_class_check.csv`):
- `Polo_Seg` = the 39 annotated POLO-2a photos with **pink-plate masks only**.
- `Polo_Seg_Renamed_1a` = 39 POLO-1a + 27 POLO-1b photos (the name is misleading), with numeric names and **container masks only**.
- `Polo_Seg_Renamed_1b` = the 39 POLO-1b annotated photos, with container masks only.
- `POLO-1a-annonated-old version` = 39 photos with one untagged mask each. Where a match was found (20/39) it is the **food** mask.
- None of these add new photos. They are superseded by the per-sample annotated folders.

## 5. Mask coverage
Median foreground fraction per photo: container 0.17-0.22, food 0.085-0.091 (5-95%: food 0.02-0.32). No near-empty mask (< 0.5%) was found. Data: `mask_stats.csv` (7,569 masks), `mask_coverage_summary.csv`; figure `figures/mask_coverage.png`. Labels: `figures/weight_vs_volume.png`.

## Conclusions
1. The dataset is **well structured and balanced by design**: 96 dishes, 7 weights x 3 containers per food, 39 annotated photos per dish over 5 views x 3 elevations, and binary per-label masks. **95/96 dishes have a volume label.**
2. The **annotated subset (3,733 photos, 2 masks each) is the immediately usable training set**. The other ~15,900 raw photos carry the dish-level volume label but have no masks.
3. Container type is **confounded with food** (bowls only with stews, black plates only with rice dishes). A model could learn food from the container, so plate-stratified evaluation is required.
4. A short list of fixes and questions (see `datasets/v1_labeled.md` and the organisation proposal) must be resolved by Ali before building the manifest. All fixes can be applied in a manifest or override file without touching the original files.

## Limitations
Partial hashes only (no full-content hashes). Video content not inspected frame by frame. The "food outside container" threshold (90%) is heuristic. The 6 Excel/EXIF date mismatches are not investigated.
