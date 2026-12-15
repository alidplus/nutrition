# Proposal - organising the v1 labeled dataset (status: BUILT on 2026-12-15 as EXP-005, see [v1_labeled.md](v1_labeled.md))

Date: 2026-12-10 (Asia/Tehran). Based on [EXP-003](../experiments/EXP-003_v1_dataset_audit/README.md). Decisions D-020 to D-023.

## 1. Layout: manifest-only (recommended) vs copied canonical tree
| | A. manifest-only (recommended) | B. copy into `nutrition/v1_dataset/{images,masks,...}` |
|---|---|---|
| disk | +~5 MB (CSV) | +3.7 GB for the annotated subset; +83 GB for everything (doubles HDD use) |
| originals | untouched; the manifest points at them | untouched but duplicated; two copies can drift apart |
| vfat limits | none (no symlinks needed) | fine (files < 4 GB) but slow; no symlinks or hardlinks on vfat, so it must be a real copy |
| fixing names/typos | done in the manifest (`overrides.csv`), auditable in git | done by renaming the copies; history is lost unless logged |
| speed for training | random reads from the HDD; mitigate with a cached, resized copy on the SSD (`ml/data_cache/`, rebuildable) | same HDD reads |
| reproducibility | manifest + overrides + script are versioned in git | needs a copy log |

**Recommendation: A.** A script `ml/scripts/build_v1_manifest.py` reads the originals read-only. It writes `/run/media/ali/STORAGE/nutrition/v1/manifest.csv` (plus a copy of the public columns in git, if Ali agrees) and an `overrides.csv` with every manual fix. A separate cache step creates SSD copies at training resolution (e.g. 1024 px long side, EXIF applied) and can be deleted and rebuilt at any time.

## 2. Manifest schema (one row per photo)
| column | example | note |
|---|---|---|
| `image_id` | `POLO-7__polo-175-left-B_(2)` | unique, stable |
| `sample_id` (dish) | `POLO-7` | grouping key |
| `food` | `POLO` | class |
| `design_n`, `replicate` | `7`, `a`/`b`/`-` | grid position |
| `weight_g` | `175` | Excel, after overrides |
| `volume_ml` (target) | `volume 3` | water displacement; see D-021 |
| `volume1_ml`, `volume1_approx` | | kept for analysis |
| `container_type`, `container_color` | `plate`, `gray` | from the mask tag |
| `view`, `elevation`, `shot_idx` | `left`, `B`, `2` | from the file name |
| `image_path` | relative to `labeled/` | original file |
| `food_mask_path`, `container_mask_path` | relative path or `zip://...!entry` | empty for unannotated photos |
| `mask_source` | `annotated_folder` / `zip:<name>` | precedence below |
| `annotation_version` | `v1` | bump on re-annotation |
| `exif_orientation`, `width`, `height` | | from EXIF |
| `capture_time` | EXIF | |
| `split` | `train`/`val`/`test` | section 4 |
| `flags` | `food_outside_container;exif_rotated_mask;...` | quality flags from EXP-003 |
| `excluded`, `exclude_reason` | | zero-byte, unreadable, misfiled |

## 3. Precedence and handling rules
1. **Masks.** Use the PNGs in `<dish>-annonated/` first. If missing, use the newest Label Studio zip of that dish, mapped through the task order (POLO-14, GHEIMEH-12b). The `old version` folder, `Polo_Seg` and `Polo_Seg_Renamed_*` are **not used**: they duplicate existing photos and carry only one label each.
2. **Weight / volume.** Use Excel, with fixes recorded in `overrides.csv` (POLO-7 after Ali confirms). Dishes without a target (GHORMEH-17b) stay usable for segmentation but are excluded from volume regression.
3. **Unannotated raw photos (~15,900).** Include them in the manifest with empty mask paths, for possible later use (pseudo-labels with SAM 2, or volume-only training). Leave them out of v1 segmentation training.
4. **Exclude:** zero-byte or unreadable files, Office temp and lock files, `top-` typo files until renamed in overrides, and misfiled photos (GHEIMEH-1 `ghormeh-*`) until Ali confirms.
5. **Auxiliary photos** (scale, measuring cup, scene): list them in a separate `aux_photos.csv` as label evidence, not as training photos.
6. **Videos:** list them in `videos.csv` (dish, duration, resolution). Not used in v1. Possible later use: frame sampling for extra views.
7. **Zips:** never extracted onto the HDD. When needed, the manifest builder reads masks straight from the zip.
8. **Food mask class:** derived from the folder's food, not the tag (fixes the GHEIMEH-4a `GHORMEH` tag), and logged in overrides.

## 4. Splits (grouped, stratified)
- **Unit = dish.** All photos of a dish go to the same split. If Ali confirms that `a`/`b` are the same cooked batch, the pair is grouped too.
- **Stratify** by food x container x weight band: 7 weights x 3 containers = 21 cells per food, 1 dish per cell (plus replicates). A fixed 70/15/15 split cannot cover every cell, so use a **dish-level rotation**: for each food, hold out a balanced set (e.g. 3 dishes for val and 3 for test, covering 3 containers and low/mid/high weight). Fixed seed; split file in git.
- **Also report** leave-one-container-out results, because the container is confounded with the food (black bowl = stews only; black plate = rice only).
- With only 96 dishes, report test metrics with dish-level bootstrap confidence intervals. Consider 5-fold grouped cross-validation for the volume regressor.

## 5. Questions for Ali (or the data provider)
1. What exactly are volume 1, 2 and 3? Is volume 3 (displacement) the target, or volume 1 (bulk in the container)? For rice they differ by 1.8x.
2. Is A/B/C the camera elevation (low/mid/high)? Roughly which angles?
3. Only 4 containers are present (gray, pink, black plate; black bowl). Is that the final set, or are more coming (we expected 6)? Stews only in bowls and rice only on plates is a confound: can a few cross-over dishes be photographed?
4. POLO-7: is it 175 g (file names) or 200 g (Excel)?
5. GHORMEH-17b: is there a volume measurement?
6. GHEIMEH-4a masks are tagged `GHORMEH`, and GHEIMEH-1 contains 3 `ghormeh-*` photos: tag typo or misfiled photos?
7. Are `a`/`b` dishes physically different (cooked separately)?
8. What are the videos for? Are more coming?
9. The 9 zero-byte `IMG_*` files in GHORMEH-11b: copy failures? Do the originals exist?
10. GHORMEH-3 and POLO-1a each have two exports. Which is final? Why does POLO-2b have no zip?
11. What were Polo_Seg / Renamed_1a / Renamed_1b for (an early plate-only experiment)? Can we ignore them?
12. 151 photos have the food mask partly outside the container mask (mostly side views of heaped rice). Is that intended?
13. The `source` column names a person. Is that fine to keep privately? Should it never be published?
14. May aggregate statistics (counts, label distributions, figures without photos) stay in the public repo, as now?
