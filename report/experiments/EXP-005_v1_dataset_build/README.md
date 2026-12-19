# EXP-005 - Build of the organised v1 dataset (manifest, overrides, splits, SSD cache)

Date: 2026-12-15, about 00:17-02:30 (Asia/Tehran). Approved by Ali on 2026-12-15 ("Yes, you can make the dataset. Just don't start training yet").
**No training was run** (no smoke training, no YOLO, no volume net). The delivered dataset `/run/media/ali/STORAGE/nutrition/labeled` was only read, never written.

## Question
Can the v1 labeled dataset be turned into a reproducible, manifest-only dataset (proposal `report/datasets/v1_labeled_organization_proposal.md`, decisions D-022 to D-032) with grouped, stratified splits and a resized SSD cache, without changing the originals?

## Setup
- Code: `ml/src/nutrition_ml/data/build_v1.py`, CLI `python -m nutrition_ml.data.build_v1 {manifest|splits|cache|validate|all}` (run from `ml/` with `.venv/bin/python`).
- Report figures/tables: `ml/scripts/report/exp005_v1_build.py`.
- Seed 42 (splits: 42 for CV, 43 for the fixed split, 44 for the LOCO validation parts). Inputs are sorted, CSV output is deterministic (checked: rebuilding gives byte-identical files).
- Low priority: `nice -n 19 ionice -c3`, 3 worker processes. Hardware: VivoBook, Ryzen 7 3700U. Build times are wall times under normal desktop use, not benchmark figures.
- Labels: Excel `food-information.xlsx`, read from a temporary copy. The private `source`/`note` columns are never written; `source` is mapped to `self_cooked` / `other_person` (D-030).

## Method
1. **Dishes (`ml/data_manifest/dishes.csv`, 96 rows).** One row per dish folder. Food class = folder. `batch_group` drops the trailing `a`/`b`, so a/b replicates share a group (D-027): 84 groups. Weight from Excel, POLO-7 = 200 g (D-025). `vol1_visual_ml` is empty for the 19 dishes whose cell is only "±10"; `vol3_real_ml` is empty for GHORMEH-17b; `ratio_vol3_over_vol1` only where both exist. Container (`gray_plate`, `pink_plate`, `black_plate`, `black_bowl`) comes from the container-mask tag and agrees with the Excel colour for all dishes. GHORMEH-17b is `excluded=1` (D-026). Container dimension columns `plate_diameter_mm`, `plate_height_mm`, `bowl_diameter_mm`, `bowl_height_mm` are empty with `container_dimensions_status = TODO: pending from Ali (D-029)`.
2. **Images (`ml/data_manifest/images.csv`, 19,637 rows).** Photos in the dish raw folders and `-annonated` folders. An annotated photo is a byte-identical copy of a raw photo, so the pair is **one row** whose `rel_path` is the annotated copy and `raw_counterpart_rel_path` the raw file (checked by SHA-1). Raw photos without an annotated copy are listed with `annotated=0`. Columns: view, height letter, `approx_elevation_deg` (A 20.1, B 43.3, C 63.1; EXP-004 medians; empty for top views), shot index, mask paths and sources, broken/excluded flags, full SHA-1 of the file, size, EXIF orientation, width/height after EXIF rotation.
3. **Mask pairing.** Folder PNGs first. File-name typos are normalised (`top- (n)`, `)-1-tag-`, `-0` suffix, trailing `-`, `ESTAMBOL`, `BLACK BOW`). Label Studio task order equals the natural sort of the annotated jpg names; this maps the task-named PNGs of GHORMEH-18 (20 PNGs), the zip-only dishes POLO-14 and GHEIMEH-12b, and the misnamed POLO-5 file. If a photo/label has no folder PNG, the mask is read from the **newest** zip of the dish (never extracted). Zip paths are written as `<zip rel path>!<entry>`. Food class always comes from the folder, not the mask tag.
4. **Overrides (`overrides.csv`, 60 rows).** Every correction with reason, decision id and who decided it.
5. **Splits (`splits.csv`, `leave_one_container_out.csv`).** Unit = `batch_group`. Seeded simulated annealing minimises the deviation of dish counts from proportional targets for food, container, weight, food x container, food x weight and food x container x weight. Output: 5 CV folds (`cv_fold` = fold used as validation) and one fixed split. The excluded dish has empty `cv_fold` and `fixed_split=excluded`. LOCO: for each of the 4 containers, test = its dishes; the rest is split 85/15 into train/val by batch group.
6. **Cache (`ml/cache/v1_1024`, `ml/cache/v1_640`, gitignored).** The 3,693 used annotated photos and their masks, EXIF-rotated, long side 1024 or 640, aspect ratio kept. Images: Lanczos, JPEG quality 92. Masks: nearest neighbour, binarised > 127 (D-020), PNG. Writes are atomic; existing outputs are skipped, so the build is resumable and idempotent. Raw unannotated photos only with `--include-raw` (not used).
7. **Validation** `python -m nutrition_ml.data.build_v1 validate`.

## Results: counts (`data/dataset_counts.csv`)
| item | value |
|---|---|
| dishes | 96 (ESTAMBOLI 21, GHEIMEH 27, GHORMEH 25, POLO 23); 1 excluded (GHORMEH-17b); 84 batch groups |
| image rows | 19,637 = 3,733 annotated + 15,904 raw-only (15,770 dish views, 121 auxiliary, 13 camera-default names) |
| annotated images used (not excluded) | 3,693 (3,733 - 39 of GHORMEH-17b - 1 misfiled) |
| annotated images with both masks | 3,731 of 3,733; among used images 3,692 of 3,693 |
| broken files | 12 (10 zero-byte, 1 non-JPEG, 1 truncated), all in raw folders |
| excluded image rows | 179 = 166 of GHORMEH-17b + 12 broken + 1 misfiled |

Mask sources for annotated photos: folder PNG for almost all; newest zip for POLO-14 (78 masks), GHEIMEH-12b (77) and the POLO-5 `left-A (7)` food mask; task-named folder PNGs for 10 GHORMEH-18 photos.

## Splits (`data/split_counts.csv`)
| split | dishes | batch groups | annotated images |
|---|---|---|---|
| fixed train | 69 | 58 | 2,682 |
| fixed val | 13 | 13 | 504 |
| fixed test | 13 | 13 | 507 |
| CV fold k (validation part) | 19 each | 16-18 | 732-741 |
| excluded | 1 | | |

The fixed split is 72.6 / 13.7 / 13.7 % of the 95 used dishes; 70/15/15 is not reachable exactly because a/b pairs move together. Each part contains all 4 foods, all 4 containers and all 7 weights (see figures).
LOCO test sizes: black_bowl 18 dishes, black_plate 14, gray_plate 32, pink_plate 31.
Figures: `figures/fixed_split_counts.png|svg` (+ `.csv`), `figures/cv_fold_counts.png|svg` (+ `.csv`).

## Cache (`data/cache_build_stats.csv`, `data/build_timing.csv`)
| cache | photos | files | size on disk | first build | rerun |
|---|---|---|---|---|---|
| `ml/cache/v1_1024` | 3,693 | 11,078 | 558,007,180 B (532 MiB) | 854.9 s | 1.1 s, 0 written |
| `ml/cache/v1_640` | 3,693 | 11,078 | 256,316,064 B (244 MiB) | 808.3 s | 1.2 s, 0 written |

Disk (`data/disk_space.csv`): SSD free 90.9 GiB before Phase 2, 89.8 GiB after both caches.
The first manifest build took 1,922 s because it computes a full SHA-1 and a full JPEG decode of all 23,369 photos on the HDD; rebuilds reuse `ml/cache/v1_probe_cache.csv` (keyed by size + mtime) and take about 10 s.

## Validation (`data/validation_results.csv`, `logs/validate.log`) - all PASS
| test | result |
|---|---|
| T1 every file in the manifest exists (46,736 references incl. zip entries) | PASS, 0 missing |
| T2 masks match their image size (7,463 masks) | PASS, 0 mismatched |
| T3 no batch group or dish crosses splits (CV, fixed, 4 LOCO) | PASS |
| T4 no excluded dish or broken/excluded file in the splits | PASS |
| T5 class counts match the Excel (21/27/25/23; per dish and per image) | PASS |
| T6 mask completeness: only the known incomplete photo lacks a mask | PASS (see below) |
| T7 `source` only self_cooked / other_person | PASS |
| T8 cache files present and masks match image size (1024 and 640) | PASS |

Visual check: overlays of cached images with food mask (red) and container outline (cyan) in `report/private/EXP-005_v1_dataset_build/` (`overlay_special_cases_1024.jpg`, `overlay_random_sample_1024.jpg`, `overlay_random_sample_640.jpg`; panel list in `data/overlay_check_panels.csv`). All inspected panels show masks aligned with the food and container, including the zip-only dishes, the task-named GHORMEH-18 masks, POLO-5 `left-A (7)`, the GHORMEH-7 untagged mask and EXIF-rotated photos.

## New findings (EXP-005)
1. **Misfiled annotated photo.** `GHORMEH/GHORMEH-11b-annonated/ghormeh-225-back-A (3).jpg` is byte-identical to `GHORMEH-12a/ghormeh-225-back-A (3).jpg` (EXIF 2026-02-24), not to the GHORMEH-11b raw photo of the same name (EXIF 2026-01-30). It has no masks. It is excluded (proposed D-039). This also explains why GHORMEH-11b has 40 annotated jpgs but 39 Excel "labeled pictures".
2. **GHEIMEH-12b `gheimeh-225-top (18).jpg` has no container mask**: zip task 2686 contains only the GHEIMEH mask. It keeps its food mask; exclude it from container-mask training.
3. **POLO-5 `polo-175-left-A (7)`**: its food mask was saved as `polo-175-left-A (3)-tag-POLO-tag-POLO.png` (wrong photo number). It is byte-identical to zip task-922 `POLO`, and the overlay confirms it belongs to `left-A (7)`. The manifest takes it from the zip.
4. **GHORMEH-7** `ghormeh-200-right-C (5).png` has no tag; it is byte-identical to the zip `GRAY PLATE` entry, so it is the container mask.
5. **GHEIMEH-2** `gheimeh-150-right-A (6)-tag-PINK PLATE.png` on disk (2026-05-27) differs slightly from the newer zip export (2026-05-28), IoU 0.98. The folder PNG is kept (proposal rule 1: folder PNG first).
6. **GHORMEH-3** has two zips; the newer one (2026-05-19) equals the folder PNGs, the older one (2026-04-16) has 2 empty masks. POLO-1a: the second zip is in the ignored old-version folder.
7. Excel `labeled pictures` differs from the annotated photo count for ESTAMBOLI-10 (39 vs 36) and ESTAMBOLI-9 (36 vs 39).

## Limitations
- Elevation values are EXP-004 medians per height letter, not per-photo measurements.
- Container dimensions were pending at build time; they were filled on 2026-12-19 (J-020, D-044) without changing the EXP-005 fixed/CV dish assignments.
- Stratification is approximate: 95 dishes in up to 84 food x container x weight cells.
- The cache stores annotated photos only; raw photos can be cached later with `--include-raw`.

## Reproduce
```bash
cd ml
nice -n 19 ionice -c3 .venv/bin/python -m nutrition_ml.data.build_v1 manifest
.venv/bin/python -m nutrition_ml.data.build_v1 splits
nice -n 19 ionice -c3 .venv/bin/python -m nutrition_ml.data.build_v1 cache --sizes 1024 640
.venv/bin/python -m nutrition_ml.data.build_v1 validate --results ../report/experiments/EXP-005_v1_dataset_build/data/validation_results.csv
.venv/bin/python scripts/report/exp005_v1_build.py all     # counts, split charts, private overlays
```
