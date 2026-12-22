# EXP-008 - Container-food shortcut test

**Question:** do the v1 Stage 1 (YOLO11n-seg) and Stage 2 (FastMultiViewVolumeNet) baselines use the food pixels, or can they recover class and **visual volume (vol1, mL)** from the container, the class ids, or the 14 geometry ratios alone?
**Status (2026-12-22, Asia/Tehran):** Part 1 (dataset confound audit) was computed on this repository's `ml/data_manifest/dishes.csv`. Parts 2-4 need Ali's laptop files (training manifest, YOLO cache, checkpoints) and are marked *Pending laptop run*. No inference number in those sections is estimated or filled in by hand.
**Volume target:** Stage 2 was trained on `vol1_visual_ml`. Real volume (`vol3`) conversion is **not** implemented in inference (D-024). Stage 2 volume probes measure `vol1_visual_ml` only. `logs/shortcut_meta.json` records `vol3_computed: false`.

This README is the full record for EXP-008. Journal, decisions, and the report index are updated separately so this experiment can merge without colliding with other documentation edits.

## Why this test exists
The v1 collection protocol put rice dishes (`polo`, `estamboli`) only in rice containers and stew dishes (`ghormeh`, `gheymeh`) only in stew containers. A model that sees the plate can therefore recover the food **group** `{rice, stew}` without reading the food. Stage 2 also receives the food id and plate id as embeddings, plus 14 mask-geometry ratios. EXP-007 already measured held-out error; this experiment asks how much of that behaviour is a shortcut.

Jargon used below, in one line each:

- **Cramér's V:** association between two categorical variables, from 0 (independent) to 1 (one determines the other). Computed from the dish-level contingency table, without bias correction.
- **Mutual information (bits):** how many bits knowing the container removes from uncertainty about the food. **Normalized MI** here is `I(food; container) / sqrt(H(food) H(container))`.
- **Conditional entropy `H(food | container)`:** remaining uncertainty about the food after the container is known. If it is close to `H(food)`, the container tells us little; if it is near 0, the container determines the food.
- **η² (eta-squared):** share of variance of a volume column explained by a grouping (container alone, food alone, or the food×container cell). 0 = the grouping does not move the mean; 1 = every dish in a group has the same volume.
- **Paired delta MAE:** MAE of a probe minus MAE of the unmodified baseline on the **same** dishes and view subsets. A large positive delta means the probe hurt the volume estimate.

## Setup
- Code: `python -m nutrition_ml.shortcut_test` (`ml/src/nutrition_ml/shortcut_test.py`). Figures: `ml/scripts/report/exp008_figures.py`, drawn only from the CSVs.
- Seed: 42 (`--seed`). Device: `--device auto|cpu|cuda`.
- Privacy (D-019 / D-030): public CSVs keep an allowlist of ids, class names, volumes and errors. `source`, `note`, and image paths are dropped. No photos, masks, or weights are committed.
- Part 1 input: `ml/data_manifest/dishes.csv` only. Dishes with `excluded=1` are dropped (GHORMEH-17b). Association and η² use one row per dish.
- Parts 2-4, when run on the laptop, reuse EXP-007 helpers: `load_eval_manifest`, `dish_view_plans` (`k1` and `primary_evenly_spaced`), `list_yolo_split_images` (`Path.iterdir()`, so YOLO symlinks are kept), and `pilot.pipeline.pack_stage2_batch`.
- Volume evaluation, when run, uses the same **11 test dishes / 429 images** as EXP-007. Stage 1 uses the YOLO test split (**13 dishes / 507 images**), including GHORMEH-9 and GHORMEH-10.
- `FastMultiViewVolumeNet` embeddings have `n_foods+1` / `n_plates+1` rows. Index `n_foods` / `n_plates` is the trained **unknown** slot. The CLI never passes an out-of-range id. Optional probes `food_id_unknown` and `plate_id_unknown` use that slot.

### Commands (Ali's laptop)
After `git pull`, with the laptop checkpoints, `manifest_with_splits.csv`, YOLO cache and `ml/cache/v1_640/` present:

```bash
cd ml
.venv/bin/python -m nutrition_ml.shortcut_test --mode all --charts --device auto --seed 42
```

Part 1 alone, which also runs on a machine that only has the manifest:

```bash
cd ml
.venv/bin/python -m nutrition_ml.shortcut_test --mode audit --charts --device cpu --seed 42
```

Redraw figures from the CSVs (does not re-run models):

```bash
cd ml/scripts/report
../../.venv/bin/python exp008_figures.py
```

`--mode all` still writes Part 1 if the laptop files are missing; Parts 2-4 then record a missing-file status under `logs/` and do not invent metrics.

## Hypotheses
1. **H1 (dataset):** container determines food group. Cramér's V for food×container is high; food-group accuracy from container alone is 100%.
2. **H2 (volume confound):** because rice and stew volumes differ, container alone explains a large share of `vol1` variance. `vol3` is reported as a dataset fact only; it is not an inference target here.
3. **H3 (tabular shortcut):** a train-fitted mean or geometry ridge can approach the EXP-007 Stage 2 MAE without pixels.
4. **H4 (Stage 1 shortcut):** YOLO still names the food when only the food pixels remain, and still names a food when the food pixels are painted gray (hallucination from the plate).
5. **H5 (Stage 2 shortcut):** swapping plate id or food id, or zeroing RGB / masks / geometry, moves the volume prediction. A large shift means that input is used.

H1 and H2 are answered by Part 1 below. H3-H5 stay open until the laptop run.

## Part 1 - Dataset confound audit (computed from `dishes.csv`)
Ran on 2026-12-22 14:58 Asia/Tehran with `--mode audit --charts --seed 42`. Source file: `ml/data_manifest/dishes.csv`. No photos, cache, or checkpoints were read. Provenance: `logs/shortcut_meta.json` (git commit `11d51994d227a26ece5c5be8dc75d98223cd5ff8`, Python 3.12.3).

After dropping `excluded=1`: **95 dishes**, **3,693 annotated photos**, 4 foods, 6 containers. Volume labels: **77** dishes have `vol1_visual_ml`; **95** have `vol3_real_ml` (GHORMEH-17b is the excluded row and is not in these counts).

### Food × container counts
`data/confound_food_x_container.csv`. Every rice dish sits in a rice container; every stew dish sits in a stew container. The off-block cells are empty.

| food | rice_gray | rice_pink | rice_black | stew_gray | stew_pink | stew_black_bowl | dishes | annotated photos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| polo | 8 | 8 | 7 | 0 | 0 | 0 | 23 | 897 |
| estamboli | 7 | 7 | 7 | 0 | 0 | 0 | 21 | 816 |
| ghormeh | 0 | 0 | 0 | 7 | 8 | 9 | 24 | 936 |
| gheymeh | 0 | 0 | 0 | 10 | 8 | 9 | 27 | 1044 |

![Dish counts by food and container](figures/confound_food_x_container_heatmap.png)

### Association (`data/confound_summary.csv`)
| Quantity | Value | Reading |
|---|---:|---|
| Cramér's V (food × container) | 0.5796 | Strong association. Not 1.0, because each food uses all three containers of its group. |
| χ² (food × container) | 95.75 | Contingency χ² on 95 dishes. |
| Mutual information | 0.9991 bits | Knowing the container removes about 1 bit of food uncertainty. |
| Normalized MI | 0.4405 | `I / sqrt(H(food) H(container))`. |
| `H(food)` | 1.9940 bits | Four foods, nearly balanced. |
| `H(container)` | 2.5798 bits | Six containers. |
| `H(food \| container)` | 0.9949 bits | After the container is known, about 1 bit remains: which of the two foods in that group. |
| Food group `{rice, stew}` from container alone | **1.000** | 95 / 95 dishes. Matches the protocol. |

Knowing the container cuts food uncertainty from 1.994 bits to 0.995 bits. The leftover bit is the within-group choice (`polo` vs `estamboli`, or `ghormeh` vs `gheymeh`).

### Volume by container and food (`data/confound_volume_by_container_food.csv`)
Means below are dish-level `vol1_visual_ml` / `vol3_real_ml`. η² uses only dishes with a positive value of that volume column.

| grouping | n dishes | n vol1 | vol1 mean (mL) | vol1 std | n vol3 | vol3 mean (mL) | vol3 std |
|---|---:|---:|---:|---:|---:|---:|---:|
| rice_gray_plate | 15 | 11 | 371.82 | 80.72 | 15 | 192.47 | 49.78 |
| rice_pink_plate | 15 | 11 | 358.18 | 80.60 | 15 | 198.27 | 54.42 |
| rice_black_plate | 14 | 12 | 355.83 | 81.96 | 14 | 197.00 | 51.88 |
| stew_gray_plate | 17 | 14 | 213.57 | 59.82 | 17 | 203.29 | 58.24 |
| stew_pink_plate | 16 | 14 | 201.36 | 36.71 | 16 | 206.81 | 43.47 |
| stew_black_bowl | 18 | 15 | 218.67 | 45.49 | 18 | 209.67 | 41.88 |
| polo | 23 | 16 | 392.50 | 62.02 | 23 | 191.91 | 55.28 |
| estamboli | 21 | 18 | 334.44 | 83.82 | 21 | 200.24 | 46.60 |
| ghormeh | 24 | 20 | 212.45 | 47.98 | 24 | 207.25 | 48.66 |
| gheymeh | 27 | 23 | 210.43 | 48.38 | 27 | 206.11 | 47.36 |
| all used dishes | 95 | 77 | 277.78 | 98.03 | 95 | 201.66 | 49.14 |

![Mean vol1 by container and food](figures/confound_volume_by_container.png)

| η² | vol1 (77 dishes) | vol3 (95 dishes) |
|---|---:|---:|
| container alone | 0.593 | 0.015 |
| food alone | 0.627 | 0.015 |
| food + container | 0.637 | 0.020 |

**vol1:** container alone explains 59% of visual-volume variance; food alone explains 63%; the food×container cell adds little beyond food (64%). Rice vol1 means sit near 356-372 mL; stew vol1 means sit near 201-219 mL. A volume model that only recognises the plate group already has a large vol1 cue.

**vol3:** container, food, and food×container each explain about 2% of real-volume variance. Rice vol3 means (192-198 mL) sit next to stew vol3 means (203-210 mL). The vol1 shortcut is therefore much stronger than a vol3 shortcut. Inference still does not convert vol1 to vol3 (D-024).

Per `(container, food)` vol1/vol3 count, mean, std, min and max are in the same CSV (`group_kind=container_food`).

## Part 2 - Tabular non-visual baselines
**Pending laptop run.** Needs `ml/runs/queue/jobs/job_bdea80829d/manifest_with_splits.csv` with train/test splits, and mask files (or precomputed geometry columns) for the ridge models.

Purpose: measure how much of the EXP-007 Stage 2 error a model can match **without pixels**. EXP-007 `data/stage2_oracle_summary.csv` records oracle MAE **30.1658 mL** on the 11 primary multi-view test dishes (and 32.5456 mL at K=1 on 429 images). Those EXP-007 figures are the comparison target; this experiment does not recompute them here.

Planned models, fit on `train` dishes only, scored on the same 11 test dishes / 429 images:

| model | inputs |
|---|---|
| `global_mean` | train dish-mean vol1 |
| `food_mean_only` | train mean vol1 by food |
| `container_mean_only` | train mean vol1 by container |
| `food_x_container_mean` | train mean by (food, container); unseen pair falls back to the food mean |
| `geom_ridge` | Ridge (α=1) on the 14 geometry ratios only |
| `geom_plus_ids_ridge` | Ridge on geometry + one-hot food id + one-hot plate id |

Outputs when the laptop run finishes: `data/tabular_baselines_summary.csv`, `data/tabular_baselines_per_dish.csv`.

| Item | Value |
|---|---|
| Tabular MAE, K=1 and primary multi-view | Pending laptop run |
| Geometry ridge vs EXP-007 oracle MAE | Pending laptop run |

## Part 3 - Stage 1 visual shortcut probes
**Pending laptop run.** No retraining. Uses YOLO `best.pt`, the YOLO test split (symlinks listed with `Path.iterdir()`), and GT food masks from `ml/cache/v1_640/masks_food/`.

Interventions (NumPy / OpenCV, GT food mask, threshold > 127):

| name | what the detector sees |
|---|---|
| `baseline` | unmodified photo |
| `food_only_gray` | food pixels kept; plate and background filled with gray `(114, 114, 114)` |
| `food_only_black` | food pixels kept; rest filled with black `(0, 0, 0)` |
| `food_crop_tight_gray` | tight food bbox + 5% padding, outside-mask pixels gray, YOLO resizes |
| `plate_only_no_food_gray` | food pixels painted gray; plate and background kept |

Recorded metrics: detection rate, food accuracy, plate accuracy, mean food confidence, mean food-mask IoU vs GT when a food is detected, within-group error rate (`polo`↔`estamboli` or `ghormeh`↔`gheymeh`), cross-group error rate (`rice`↔`stew`), and hallucinated-food rate on `plate_only_no_food_gray`.

Outputs: `data/stage1_shortcut_summary.csv`, `data/stage1_shortcut_per_food.csv`, `data/stage1_shortcut_confusion.csv`. Figure `figures/stage1_shortcut_accuracy.{png,svg}` is drawn only after that summary CSV exists.

| Item | Value |
|---|---|
| Stage 1 baseline food / plate accuracy | Pending laptop run |
| Food-only and crop probes | Pending laptop run |
| Hallucinated-food rate (`plate_only_no_food_gray`) | Pending laptop run |

## Part 4 - Stage 2 shortcut probes
**Pending laptop run.** No retraining. Same 11 volume test dishes / 429 images and the same deterministic `k1` and `primary_evenly_spaced` subsets as EXP-007. The CLI compares baseline K=1 predictions with EXP-007 `data/stage2_oracle_per_image.csv` and writes the max/mean absolute difference to `logs/stage2_exp007_repro.json`.

Oracle inputs are `(image_crop, food_id, plate_id, geom_14)` packed by `pack_stage2_batch`. Probes:

| probe | change |
|---|---|
| `baseline` | true oracle inputs |
| `plate_id_swap_within_type` | plate id → every other container of the same type (rice↔rice, stew↔stew) |
| `plate_id_swap_cross_type` | plate id → every container of the opposite type |
| `food_id_swap_within_group` | `polo`↔`estamboli`, `ghormeh`↔`gheymeh` |
| `food_id_swap_cross_group` | each rice food ↔ each stew food |
| `image_zeroed_gray` | RGB crop channels filled with gray 114; mask channels, geometry and ids kept |
| `image_and_mask_zeroed` | entire 5-channel crop zeroed; geometry and ids kept |
| `geom_zeroed` | 14 geometry features zeroed; crop and ids kept |
| `food_id_unknown` / `plate_id_unknown` | unknown embedding index (`n_foods` / `n_plates`) |

Saved tables: `data/stage2_shortcut_summary.csv`, `data/stage2_shortcut_per_food.csv`, `data/stage2_shortcut_per_plate_swap.csv` (paired mean signed shift, mean absolute shift `|pred_swapped - pred_base|`, MAE vs true vol1, delta MAE vs baseline, R²). Figure `figures/stage2_shortcut_mae_and_shift.{png,svg}` waits for the summary CSV.

| Item | Value |
|---|---|
| Baseline reproduces EXP-007 oracle K=1 | Pending laptop run (`logs/stage2_exp007_repro.json`) |
| Plate-id / food-id swap shift and delta MAE | Pending laptop run |
| Gray / zeroed crop and zeroed geometry | Pending laptop run |

## Figures
Generated only from the CSVs, and only when the source CSV exists and is non-empty:

| Figure | Source CSV | Status |
|---|---|---|
| `figures/confound_food_x_container_heatmap.{png,svg}` | `data/confound_food_x_container.csv` | Drawn from the Part 1 audit |
| `figures/confound_volume_by_container.{png,svg}` | `data/confound_volume_by_container_food.csv` | Drawn from the Part 1 audit |
| `figures/stage1_shortcut_accuracy.{png,svg}` | `data/stage1_shortcut_summary.csv` | Pending laptop run |
| `figures/stage2_shortcut_mae_and_shift.{png,svg}` | `data/stage2_shortcut_summary.csv` | Pending laptop run |
| `figures/tabular_vs_neural_mae.{png,svg}` | `data/tabular_baselines_summary.csv` | Pending laptop run |

## Optional Part B - Leave-one-container-out retraining
`ml/data_manifest/leave_one_container_out.csv` already holds a split for each of the six containers: test = dishes of the held-out container, the rest split into train/val by `batch_group`. Retraining Stage 1 and Stage 2 on those splits is **Part B**. It is heavier than the probes above (six Stage 1 runs and six Stage 2 runs on the GTX 1050).

Run Part B only if Parts 2-4 show heavy shortcut reliance, for example:

- a container-mean or geometry ridge reaches a test MAE close to the EXP-007 Stage 2 MAE;
- Stage 1 still names a food after `plate_only_no_food_gray`, or fails when only food pixels remain;
- Stage 2 volume moves a lot when the plate id is swapped, or stays accurate after the RGB crop is grayed out.

If the probes show the nets use food appearance, Part B can wait. Part B is not started in this change.

## Limitations
- Part 1 is dish-level. Photo-level association would overweight dishes with more annotated frames; the audit therefore counts photos in the contingency CSV and computes V / MI / η² on dishes.
- 18 used dishes have no `vol1_visual_ml` (`use_for_volume_visual=0`). vol1 η² uses the 77 dishes with a vol1 label.
- Test volume metrics, when measured, cover 11 dishes. Bootstrap intervals will be wide.
- Parts 2-4 cannot run on this repository's CI machine: the laptop manifest, cache and checkpoints are gitignored.
- vol3 is a dataset column in Part 1 only. Stage 2 probes do not predict vol3.

## Conclusion
Part 1: the v1 dishes table is fully confounded at the food-group level. Container determines `{rice, stew}` with accuracy 1.0. Container alone explains η² = 0.593 of vol1 variance and η² = 0.015 of vol3 variance. Parts 2-4 are pending the laptop run; after that command finishes, copy the measured rows from the CSVs into those sections. Do not fill the tables from memory.
