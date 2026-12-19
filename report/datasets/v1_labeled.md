# Dataset card - v1 labeled dataset (Ali's own photos)

| field | value |
|---|---|
| location | `/run/media/ali/STORAGE/nutrition/labeled` (HDD, vfat; outside git; **private**) |
| received | 2026-12-09; audited 2026-12-10 in [EXP-003](../experiments/EXP-003_v1_dataset_audit/README.md) (read-only) |
| size | 83 GB, 31,296 files |
| foods (classes) | POLO (rice), GHORMEH (ghormeh sabzi stew), GHEIMEH (gheimeh stew), ESTAMBOLI (estamboli polo) |
| dishes (samples) | 96: POLO 23, GHORMEH 25, GHEIMEH 27, ESTAMBOLI 21 |
| photos | 19,636 raw JPEG (HUAWEI INE-LX2, 4608x3456); 3,733 annotated (39 per dish) |
| masks | binary PNG per label (food, container), full resolution, 0/255; 7,569 PNGs |
| labels per dish | weight (g), volume 1/2/3 and water volume (mL), container colour, source, date; 95/96 dishes have volume 3 |
| videos | 73 MP4 clips (1080p) in 9 dishes |
| capture period | 2026-01-08 to 2026-04-18 (EXIF) |
| licence / consent | Ali's own data, not public. Aggregate statistics are in git; photos, masks and the workbook are not |

## Layout
```
labeled/
  food-information.xlsx            one sheet per food, one row per dish
  POLO/  GHORMEH/  GHEIMEH/  ESTAMBOLI/
    <FOOD>-<n><a|b>/               raw photos (+ scale/cup photos, sometimes videos, an export zip)
    <FOOD>-<n><a|b>-annonated/     39 selected photos + <photo>-tag-<LABEL>.png masks (+ Label Studio zip)
  POLO/Polo_Seg, Polo_Seg_Renamed_1a, Polo_Seg_Renamed_1b, POLO-1a-annonated-old version   (duplicates; superseded)
```
- **Dish design:** n = 1..21 is a grid of 7 weights (150-300 g, step 25) x 3 containers. `a`/`b` are two dishes with the same nominal weight and container.
- **Photo name:** `<food>-<weight>-<view>[-<A|B|C>] (<k>).jpg`. Views: top, front, back, left, right. A/B/C is on side views only, probably the camera elevation (to confirm).
- **Annotated set:** 3 top + 4 sides x 3 elevations x 3 = 39 photos per dish.
- **Mask label names:** food class name, plus `GRAY PLATE`, `PINK PLATE`, `BLACK PLATE`, `BLACK BOWL`.

## Labels (Excel)
- `weight (gr)`: dish weight in g. In 95/96 dishes it agrees with the photo file names; the exception is POLO-7.
- `volume 3 (ml)` = `volume 2` - `water volume`, exactly, in all rows. This is the **water-displacement volume** and is the **proposed regression target** (decision D-021, open).
- `volume 1 (ml)` has values like `270±10`, or `±10` with no value. It is probably bulk measuring-cup volume (~1.8x volume 3 for rice, ~1.04x for stews).
- `plate`: colour only. The container type comes from the mask tags. Black = bowl for the stews and plate for the rice dishes.
- `date (taken)`: Solar Hijri calendar.
- `source`: who cooked it. A person's name occurs, so public tables use `self_cooked` / `other_person`.
- `note`: free text, kept private.

## How to read it correctly
1. Threshold masks at > 127.
2. Apply the EXIF orientation transpose to the photo before pairing it with its masks, because 10 masks are drawn on the rotated image.
3. Ignore files of 0 bytes. Ignore `~$*` and `.~lock*` files.
4. Do not use the JPEG end-marker as a corruption test: the phone writes a trailer after it.
5. Treat the dish (sample ID) as the unit of grouping in any split.

## Known issues
See [EXP-003 section 4](../experiments/EXP-003_v1_dataset_audit/README.md#4-issues-986-rows-in-issuescsv-counts-in-issue_countscsv-figure-figuresissue_countspng) and `issues.csv`.

## Organisation
See the [organisation proposal](v1_labeled_organization_proposal.md). **Built on 2026-12-15 as the organised v1 dataset** (EXP-005, see update below).

## Files
- Public (git): `experiments/EXP-003_v1_dataset_audit/data/*.csv` (except the plain `file_inventory.csv`; the `.gz` copy is committed) and `figures/`.
- Private (`report/private/EXP-003_v1_dataset_audit/`): the Excel copy, the notes CSV, and preview figures of photos and masks.

## Update 2026-12-14 (Ali's answers, EXP-004)
- Targets: both **visual volume** (vol1) and **real volume** (vol3). Real volume = class ratio x visual volume (D-024).
- POLO-7 = 200 g (override; file names wrong). GHORMEH-17b excluded. a/b pairs stay in the same split. Polo_Seg* and old-version folders ignored. Container set later confirmed as 6 physical containers (D-025 to D-029, D-044).
- A/B/C are ordered camera elevations, about 20° / 43° / 63° estimated from container ellipses (EXP-004).
- GHEIMEH-4a mask label `GHORMEH` and the `ghormeh-*` copies in GHEIMEH-1-annonated are naming errors; the content is gheymeh.
- Broken files: 10 zero-byte JPEGs, 1 non-JPEG (`GHORMEH-15b/IMG_20260324_181949.jpg`) and 1 truncated JPEG (`POLO/POLO-12/polo-225-right-B (7).jpg`). See [EXP-004](../experiments/EXP-004_dataset_qa_followup/README.md).

## Update 2026-12-15 - organised v1 dataset (EXP-005)
Ali approved building the dataset on 2026-12-15; no training has been run. Details: [EXP-005](../experiments/EXP-005_v1_dataset_build/README.md).

| item | value |
|---|---|
| manifest (git) | `ml/data_manifest/`: `containers.csv`, `dishes.csv`, `images.csv.gz` (plain `images.csv` gitignored), `overrides.csv`, `splits.csv`, `leave_one_container_out.csv`, `aux_photos.csv`, `ignored_files.csv`, `mask_pairing_log.csv` |
| builder | `cd ml && .venv/bin/python -m nutrition_ml.data.build_v1 {manifest,splits,cache,validate,all}` (seed 42) |
| dishes | 96 (ESTAMBOLI 21, GHEIMEH 27, GHORMEH 25, POLO 23); GHORMEH-17b excluded; 84 batch groups (a/b merged) |
| images | 19,637 rows: 3,733 annotated + 15,904 raw-only. An annotated photo and its identical raw copy are one row |
| annotated, used | 3,693; 3,692 with both food and container masks (GHEIMEH-12b `top (18)` has no container mask) |
| excluded image rows | 179 = 166 (GHORMEH-17b) + 12 broken + 1 misfiled (GHORMEH-11b annotated `back-A (3)`) |
| targets | `vol1_visual_ml` (empty for 19 dishes with only "±10"), `vol3_real_ml`, `ratio_vol3_over_vol1` |
| container dimensions | verified 2026-12-19 (D-029, D-044): 6 containers in `containers.csv`; unified `container_*_mm` columns plus compatibility `plate_*` / `bowl_*` (outer height) |
| splits | fixed train/val/test 69/13/13 dishes; 5-fold grouped CV (19 dishes per fold); leave-one-container-out with 6 physical containers; grouped by `batch_group` |
| SSD cache (gitignored) | `ml/cache/v1_1024/` (558 MB) and `ml/cache/v1_640/` (256 MB): annotated images + masks, EXIF-rotated |
| validation | 9/9 PASS (`EXP-005/data/validation_results.csv`) |

Images are fingerprinted by full SHA-1. `images.csv` paths are relative to `labeled/`; masks inside zips are written as `<zip path>!<entry>`.
