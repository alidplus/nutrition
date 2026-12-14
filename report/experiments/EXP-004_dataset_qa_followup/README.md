# EXP-004 - Dataset QA follow-up after Ali's answers (v1 labeled dataset)

**Date:** 2026-12-14, 22:19 onwards (Asia/Tehran). **Code:** `ml/scripts/report/exp004_qa_followup.py` (stages `q6`, `q8`, `q5`, `q5post`, `ratio`, `figures`, `previews`). Base commit `aefff7a`.
**Read-only:** nothing under `/run/media/ali/STORAGE/nutrition/labeled` was written. Zips were only read with `zipfile`. HDD reads ran under `nice -n 19 ionice -c3`. No manifest, cache or split was built (Ali has not approved that phase).
**Input:** the EXP-003 audit tables (`../EXP-003_v1_dataset_audit/data/`) and the originals on the HDD. Ali answered the EXP-003 questions on 2026-12-14 (decisions D-024 to D-030).

## Questions
1. **Q6 (mislabelled photos):** give the exact paths of (a) GHEIMEH-4a annotations whose label says ghormeh and (b) the `ghormeh-*` photos in GHEIMEH-1, and say what evidence tells whether they are gheymeh or ghormeh.
2. **Q8 (broken photos):** confirm the broken photos, give exact paths and sizes, and look for intact copies.
3. **Q5 (height letters A/B/C):** can the camera elevation be estimated from the container, given that all containers are circular?
4. **Volume targets:** how constant is the ratio real volume / visual volume (vol3 / vol1) within each food class? This tests Ali's design: predict class and visual volume, then multiply by a class-dependent ratio.

## 1. Q6 - mislabelled names and tags
Search: every file on disk and every zip entry under `GHEIMEH/` whose name contains "ghormeh", plus every mask whose food tag differs from its top-level folder. Result: `data/q6_ghormeh_named_or_tagged_in_gheimeh.csv` (87 rows). No Label Studio JSON exists in any zip (all zip entries are PNG masks).

### (a) GHEIMEH-4a: all 39 food masks are tagged `GHORMEH`
The photos are named `gheimeh-175-...`. Every food-mask PNG is `<photo stem>-tag-GHORMEH.png`, with the label string **`GHORMEH`**. The container masks are correctly `GRAY PLATE`. The export zip `GHEIMEH/GHEIMEH-4a-annonated/project-20-at-2026-06-02-09-56-861dc368.zip` holds the same 39 masks as `task-473-annotation-471-...` to `task-511-annotation-509-...`, each named `-tag-GHORMEH-0.png`.

Files on disk (`GHEIMEH/GHEIMEH-4a-annonated/`):
```
gheimeh-175-back-A (11)-tag-GHORMEH.png   gheimeh-175-back-A (2)-tag-GHORMEH.png    gheimeh-175-back-A (7)-tag-GHORMEH.png
gheimeh-175-back-B (1)-tag-GHORMEH.png    gheimeh-175-back-B (4)-tag-GHORMEH.png    gheimeh-175-back-B (9)-tag-GHORMEH.png
gheimeh-175-back-C (11)-tag-GHORMEH.png   gheimeh-175-back-C (2)-tag-GHORMEH.png    gheimeh-175-back-C (6)-tag-GHORMEH.png
gheimeh-175-front-A (2)-tag-GHORMEH.png   gheimeh-175-front-A (6)-tag-GHORMEH.png   gheimeh-175-front-A (8)-tag-GHORMEH.png
gheimeh-175-front-B (13)-tag-GHORMEH.png  gheimeh-175-front-B (4)-tag-GHORMEH.png   gheimeh-175-front-B (9)-tag-GHORMEH.png
gheimeh-175-front-C (1)-tag-GHORMEH.png   gheimeh-175-front-C (6)-tag-GHORMEH.png   gheimeh-175-front-C (9)-tag-GHORMEH.png
gheimeh-175-left-A (1)-tag-GHORMEH.png    gheimeh-175-left-A (4)-tag-GHORMEH.png    gheimeh-175-left-A (7)-tag-GHORMEH.png
gheimeh-175-left-B (1)-tag-GHORMEH.png    gheimeh-175-left-B (10)-tag-GHORMEH.png   gheimeh-175-left-B (5)-tag-GHORMEH.png
gheimeh-175-left-C (10)-tag-GHORMEH.png   gheimeh-175-left-C (14)-tag-GHORMEH.png   gheimeh-175-left-C (2)-tag-GHORMEH.png
gheimeh-175-right-A (2)-tag-GHORMEH.png   gheimeh-175-right-A (5)-tag-GHORMEH.png   gheimeh-175-right-A (7)-tag-GHORMEH.png
gheimeh-175-right-B (11)-tag-GHORMEH.png  gheimeh-175-right-B (3)-tag-GHORMEH.png   gheimeh-175-right-B (6)-tag-GHORMEH.png
gheimeh-175-right-C (12)-tag-GHORMEH.png  gheimeh-175-right-C (3)-tag-GHORMEH.png   gheimeh-175-right-C (8)-tag-GHORMEH.png
gheimeh-175-top (2)-tag-GHORMEH.png       gheimeh-175-top (5)-tag-GHORMEH.png       gheimeh-175-top (8)-tag-GHORMEH.png
```
Zip entries: `task-473-annotation-471-by-1-tag-GHORMEH-0.png` ... `task-511-annotation-509-by-1-tag-GHORMEH-0.png` (39 entries; full list in the CSV). Each zip mask is pixel-identical to one disk PNG.

**Evidence:** the folder name, the photo names and the Excel row (`GHEIMEH-4a`, 175 g, gray plate) all say gheymeh. The preview (private) shows a red-orange tomato stew with fries, like GHEIMEH-4b and GHEIMEH-1, and unlike the green GHORMEH-4. The food masks outline that food. Also, the GHEIMEH sheet's column header reads `tag color (GHORMEH)`, which suggests the label name was copied from the GHORMEH project. **Conclusion: the dish is gheymeh; only the mask label string is wrong** (a label-name typo, not misfiled photos). The class should come from the folder (proposal rule 8).

### (b) GHEIMEH-1-annonated: 3 photos named `ghormeh-*`
```
GHEIMEH/GHEIMEH-1-annonated/ghormeh-150-front-A (13).jpg   (+ -tag-GHEIMEH.png, -tag-GRAY PLATE.png)
GHEIMEH/GHEIMEH-1-annonated/ghormeh-150-front-A (15).jpg   (+ -tag-GHEIMEH.png, -tag-GRAY PLATE.png)
GHEIMEH/GHEIMEH-1-annonated/ghormeh-150-front-A (17).jpg   (+ -tag-GHEIMEH.png, -tag-GRAY PLATE.png)
```
That is 9 files. Their masks are tagged **`GHEIMEH`**. The zip `project-16-at-2026-05-24-23-29-e412ba1d.zip` has no "ghormeh" in any entry name; its masks for these photos (task-392 to task-394) are tagged `GHEIMEH`.

**Evidence** (`data/q6_gheimeh1_identity_evidence.csv`):
- Each of the 3 files is **byte-identical (full SHA-1)** to a raw photo in the same dish: `GHEIMEH/GHEIMEH-1/gheimeh-150-front-A (13).jpg`, `(15)`, `(17)`. No other file in the tree has the same size.
- In the raw folder, front-A shots 1-22 are all named `gheimeh-...`. Shots 13, 15 and 17 sit in one capture sequence: EXIF 16:24:39, 16:24:44 and 16:24:50 on 2026-03-16, between (12) at 16:24:34 and (18) at 16:24:54.
- The Excel row GHEIMEH-1 is on the GHEIMEH sheet (150 g).
- The preview shows gheymeh with fries.

**Conclusion: they are gheymeh.** Only the file-name prefix of the annotated copies is wrong. EXP-003 said they had "no raw counterpart", which was true only by name; by content they are copies of raw GHEIMEH-1 photos.

## 2. Q8 - broken photos
Full-decode scan of every JPEG in `labeled/` (23,554 files, PIL `load`). It took 2,871 s because of HDD contention. It found the 11 known files plus **one more truncated file** (`POLO/POLO-12/polo-225-right-B (7).jpg`). Data: `data/q8_broken_photos.csv`, `data/q8_all_unloadable_jpegs.csv`, `data/q8_structure_and_copy_search.csv`, `data/q8_folder_context_exif_times.csv`.

| full path | size (bytes) | problem |
|---|---|---|
| `/run/media/ali/STORAGE/nutrition/labeled/GHORMEH/GHORMEH-11b/IMG_20260130_140704.jpg` | 0 | zero bytes (`file`: "empty") |
| `.../GHORMEH/GHORMEH-11b/IMG_20260130_140706.jpg` | 0 | zero bytes |
| `.../GHORMEH/GHORMEH-11b/IMG_20260130_140707.jpg` | 0 | zero bytes |
| `.../GHORMEH/GHORMEH-11b/IMG_20260130_140709.jpg` | 0 | zero bytes |
| `.../GHORMEH/GHORMEH-11b/IMG_20260130_140712.jpg` | 0 | zero bytes |
| `.../GHORMEH/GHORMEH-11b/IMG_20260130_140713.jpg` | 0 | zero bytes |
| `.../GHORMEH/GHORMEH-11b/IMG_20260130_140715.jpg` | 0 | zero bytes |
| `.../GHORMEH/GHORMEH-11b/IMG_20260130_140716.jpg` | 0 | zero bytes |
| `.../GHORMEH/GHORMEH-11b/IMG_20260130_140717.jpg` | 0 | zero bytes |
| `/run/media/ali/STORAGE/nutrition/labeled/POLO/POLO-13/polo-250-back-C (6).jpg` | 0 | zero bytes |
| `/run/media/ali/STORAGE/nutrition/labeled/GHORMEH/GHORMEH-15b/IMG_20260324_181949.jpg` | 5,376,074 | not a JPEG: bad header (`file`: "data"; PIL `UnidentifiedImageError`) |
| `/run/media/ali/STORAGE/nutrition/labeled/POLO/POLO-12/polo-225-right-B (7).jpg` | 2,592,768 | **truncated** (new finding): valid header and EXIF, but the main scan has no end marker; PIL `load` says "image file is truncated"; the bottom 943 of 3,456 rows are flat gray. `verify()` passes because it does not decode pixels |

- **GHORMEH-11b:** the 9 empty IMG files are the last files of the folder. Their names continue the capture sequence right after the last good photo, `ghormeh-225-right-C (7).jpg` (EXIF 2026:01:30 14:07:03), with names 14:07:04 to 14:07:17. None of the 9 is in the annotated folder (40 annotated photos, all intact).
- **POLO-13:** `polo-250-back-C (6).jpg` is the last shot of the back-C series. Shots (1)-(5) are intact and there is no (7).
- **GHORMEH-15b recovery assessment:** the file does not start with a JPEG header. Its byte entropy is about 7.94 bits/byte throughout. It contains two embedded JPEGs at cluster-aligned offsets (0x70000 and 0x428000). Both are dated **2026-03-18 16:55** and show **gheymeh in a gray bowl on a white plate**, i.e. another dish from another day, not GHORMEH-15b (captured 2026-03-24, last good photo `left-C (19)` at 18:19:47). The second embedded JPEG is itself truncated. This pattern fits leftover clusters of deleted earlier files, but that is not proven: checking the FAT allocation would need raw-disk access, which was not done. **The original GHORMEH-15b photo cannot be recovered from this file.**
- **Copies:** no file with the same name or IMG id exists elsewhere in `labeled/`. No photo elsewhere has a matching EXIF time. The zips hold 7,507 entries, all PNG masks and no JPEGs. The same name `polo-250-back-C (6).jpg` exists in POLO-14 and POLO-15, but those are other dishes photographed on other days. `POLO-12/polo-225-right-B (7).jpg` is not in the annotated set, and the same name in POLO-10/11 is a different dish. **No intact copy was found for any of the 12 files.**
- **Impact:** all broken files are in raw folders, so the annotated training set is not affected. GHORMEH-11b has 144 readable raw photos, POLO-13 has 5 of 6 back-C shots, and POLO-12 loses 1 of 19 right-B shots.

## 3. Q5 - camera elevation from the container ellipse
**Method:** 24 annotated dishes, 2 per food x container cell (first and last dish of the cell). For each dish: 4 side views x heights A/B/C x the first 2 shots = 576 container masks. For each mask: threshold > 127, take the largest external contour, run `cv2.fitEllipse`, and compute ratio = minor/major and elevation = arcsin(ratio) (weak perspective). The ratio does not change under rotation, so EXIF orientation does not matter. Scripts: stages `q5` and `q5post`. Data: `data/q5_ellipse_fits.csv`, `data/q5_ellipse_summary_by_height.csv`, `data/q5_height_order_within_dish_view.csv`. Figure: `figures/ellipse_elevation_by_height.{png,svg,csv}`.

| height letter | n | ratio median (IQR) | elevation median (IQR) | plates, elevation median | bowls, elevation median |
|---|---|---|---|---|---|
| A | 192 | 0.343 (0.297-0.405) | **20.1°** (17.3-23.9) | 19.3° | 31.9° |
| B | 192 | 0.686 (0.616-0.741) | **43.3°** (38.0-47.8) | 43.5° | 42.4° |
| C | 192 | 0.892 (0.849-0.921) | **63.1°** (58.1-67.1) | 64.1° | 59.0° |

- Within each dish and view, the median elevation rises A < B < C in **96 of 96** dish-view groups. So A, B and C are three distinct, ordered camera elevations: A low (about 20°), B medium (about 43°), C high (about 63°).
- By food, the medians are: A 15.3° POLO, 19.2° ESTAMBOLI, 23.7° GHORMEH, 23.7° GHEIMEH; B 42-44° for all; C 61-64° for all.
- **Caveats:**
  - Weak perspective ignores perspective distortion; the near rim is imaged larger than the far rim.
  - The mask outlines the visible silhouette. For bowls the silhouette includes the outer wall, so at low angles it is taller than the rim ellipse. This explains the bowl value of 31.9° at A against 19.3° for plates.
  - Food can cover the rim, so the mask edge may follow the food rather than the container.
  - The container may be tilted or not perfectly circular in projection if it is not on a level plane.
  - 5 masks touch the image border.
  - Treat the numbers as approximate elevation bands, not calibrated angles.

## 4. Real / visual volume ratio (vol3 / vol1)
Ali's definitions: vol1 = visual (dry, measuring-cup) volume; vol2 = level after adding water; vol3 = vol2 - water = real volume (water displacement). Design: the model predicts the food class and the visual volume, and real volume = class ratio x visual volume.

Ratio = vol3 / vol1 per dish, from `excel_samples_public.csv`. Excluded: GHORMEH-17b (Ali: ignore), and 18 other dishes whose vol1 is only "±10" with no value. That leaves 77 dishes. Data: `data/ratio_vol3_over_vol1_per_dish.csv`, `data/ratio_vol3_over_vol1_by_class.csv`, `data/ratio_vs_weight_correlation.csv`, `data/ratio_loo_conversion_error.csv`. Figure: `figures/vol3_over_vol1_ratio_by_class.{png,svg,csv}`.

| class | n | mean | median | std | CV | min-max | mean 95% bootstrap CI | LOO MAE of ratio x vol1 -> vol3 | baseline: class-mean vol3 |
|---|---|---|---|---|---|---|---|---|---|
| POLO | 16 | 0.553 | 0.566 | 0.049 | 8.9% | 0.407-0.607 | 0.527-0.574 | 13.1 mL (7.0%) | 37.3 mL (19.8%) |
| GHORMEH | 20 | 0.964 | 0.982 | 0.072 | 7.4% | 0.677-1.026 | 0.928-0.987 | 7.4 mL (4.6%) | 44.2 mL (24.4%) |
| GHEIMEH | 23 | 0.959 | 0.957 | 0.038 | 4.0% | 0.867-1.045 | 0.943-0.974 | 5.6 mL (3.0%) | 42.7 mL (23.7%) |
| ESTAMBOLI | 18 | 0.614 | 0.625 | 0.049 | 8.0% | 0.524-0.677 | 0.591-0.636 | 15.5 mL (7.3%) | 43.7 mL (24.4%) |
| all | 77 | 0.795 | 0.929 | 0.196 | 24.7% | 0.407-1.045 | | | |

- The ratio is clearly class-dependent: about 0.55-0.61 for the rice dishes and about 0.96 for the stews. Within a class it varies by 4-9% (CV).
- Two outliers: **POLO-3** (0.407; vol1 270, vol3 110) and **GHORMEH-4** (0.677; vol1 170, vol3 115). They are worth checking against the measuring-cup photos.
- The ratio rises slightly with weight for POLO (Pearson r = 0.57) and GHEIMEH (r = 0.31).
- The leave-one-dish-out (LOO) error assumes the **true** vol1 is known. It measures only the conversion step, not the model's visual-volume error.
- Visual volume is missing for 18 kept dishes, so those dishes can train real-volume prediction but not the visual-volume target.

## Figures
- `figures/ellipse_elevation_by_height.png` / `.svg`, data `figures/ellipse_elevation_by_height.csv`
- `figures/vol3_over_vol1_ratio_by_class.png` / `.svg`, data `figures/vol3_over_vol1_ratio_by_class.csv`

## Private previews (gitignored, `report/private/EXP-004_dataset_qa_followup/previews/`)
`q6a_gheimeh4a_food_mask_tag_PRIVATE.png`, `q6a_gheimeh4a_gheimeh-175-top(5)_overlay_PRIVATE.jpg`, `q6a_gheimeh4a_gheimeh-175-front-B(4)_overlay_PRIVATE.jpg`, `q6b_gheimeh1_ghormeh_named_PRIVATE.png`, `q6b_gheimeh1_annotated_ghormeh-150-front-A_(13|15|17)_PRIVATE.jpg`, `q8_polo12_truncated_PRIVATE.png`, `q8_ghormeh15b_embedded_PRIVATE.png`, `embedded_70000.jpg`, `embedded_428000.jpg`.

## Limitations
- The Q6 content judgement uses visual inspection of thumbnails plus metadata, not a classifier.
- The cause of the GHORMEH-15b corruption is inferred, not proven.
- Elevation estimates are uncalibrated (see caveats).
- Only 77 dishes have both volumes.
- The EXP-003 JPEG check missed the POLO-12 truncation because it did not decode pixels. A full decode should be part of future audits.

## Reproduce
From `ml/scripts/report/` with `../../.venv/bin/python`:
```bash
nice -n 19 ionice -c3 python exp004_qa_followup.py q6
nice -n 19 ionice -c3 python exp004_qa_followup.py q8     # full decode of all JPEGs, slow on the HDD
nice -n 19 ionice -c3 python exp004_qa_followup.py q5     # includes q5post
python exp004_qa_followup.py ratio
python exp004_qa_followup.py figures
nice -n 19 python exp004_qa_followup.py previews          # PRIVATE outputs
```
