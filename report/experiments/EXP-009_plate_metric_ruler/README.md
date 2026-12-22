# EXP-009 - Plate-as-metric-ruler ablation

**Question:** do the verified container millimetres, an explicit camera-elevation angle, and a plate-rim ellipse turn the plate into a metric ruler that improves **visual volume (vol1, mL)** beyond the 14 scale-free geometry ratios used by v1 Stage 2?
**Status (2026-12-22, Asia/Tehran):** completed on `2026-12-22 21:36 (Asia/Tehran, UTC+3:30)`. Code is git commit `f020fa29061256e4da43c175fb12cbab2cf2aaa0` (`f020fa2`). Measured CSVs, logs and figures were committed in `7a18855`. Every number below is copied from those files. No number in this README is estimated or filled in by hand.
**Volume target:** Stage 2 is trained on `vol1_visual_ml`. Real volume (`vol3`) is **not** computed in inference: the repository does not implement the class-dependent vol3/vol1 conversion (D-024). All volume errors in this experiment are visual-volume errors. `logs/exp009_meta.json` and `logs/neural_run_summary.json` both record `vol3_computed: false`.

## Plain-English Summary
- A zero-pixel Ridge model that sees the 14 geometry ratios plus the new millimetre ruler (`geo14_plus_ruler_ridge`) reached **28.02 mL** primary MAE. That beat both neural nets on the same 11 test dishes: EXP-009 plate-ruler Stage 2 **29.65 mL**, EXP-007 v1 Stage 2 **30.17 mL**.
- Real millimetre sizes replaced the discrete `plate_id` shortcut. `ruler_only_ridge` (no ids) scored **31.68 mL**, next to `geo14_plus_ids_ridge` at **31.49 mL**. Adding food/plate ids back on top of the ruler raised MAE by **+2.50 mL** (`30.52` vs `28.02`).
- The opt-in neural net is an **18.9 MB** checkpoint trained on **54** dishes. Primary multi-view MAE improved slightly (`29.65` vs `30.17` mL) while K=1 MAE worsened (`33.68` vs `32.55` mL). Validation multi-view MAE at the best epoch was `30.84` mL. One seed is not enough to replace the v1 Stage 2 baseline.
- Stews, especially `ghormeh`, still need a true 3D height/depth cue. On `geo14_plus_ruler_ridge`, `ghormeh` dish MAE is `37.15` mL with bias `+37.15` mL (both test dishes overpredicted). The plate ruler measures width and projected area; it does not measure how high the stew sits.

## Why this test exists
EXP-007 measured the v1 Stage 2 oracle multi-view MAE at **30.165835293856535 mL** (`R²=0.8671756300839133`) on 11 test dishes / 429 images. EXP-008 then showed that a zero-pixel Ridge regression on the 14 scale-free mask-geometry features plus food/plate ids reached **31.491371848366477 mL** (`R²=0.8558955006584602`), 1.3255365545099416 mL worse than the neural net. Zeroing those 14 geometry features wrecked Stage 2.

The v1 geometry vector never uses the six verified container dimensions in `ml/data_manifest/dishes.csv`. It also never converts `dish_ellipse_ratio` into an explicit camera angle, and it fits `cv2.fitEllipse` on `dish | food`, which is skewed when food sticks above the rim at low camera angle **A**.

Jargon used below, in one line each:

- **Ridge regression:** a linear model that predicts volume from numeric features, with an L2 penalty (`α=1.0` here) that shrinks the coefficients so a small train set does not overfit. It uses **zero pixels**.
- **MAE:** mean absolute error in mL. **RMSE:** root mean square error; large misses count more than in MAE. **bias:** mean signed error `pred - true`; positive means overestimate.
- **R²:** coefficient of determination, `1 - SS_res/SS_tot`. 1 is a perfect fit; 0 matches predicting the test-set mean; a negative value is worse than that mean predictor. Per-food R² on 2-3 dishes is unstable and is reported as stored.
- **Ablation:** keep the same split and metric, then add or remove one feature group so the MAE change can be attributed to that group.
- **Overfitting:** the model fits the training dishes more closely than unseen test dishes. With 54 train dishes, a large neural net can memorise plate-specific patterns.
- **Ellipse foreshortening:** a circle viewed from an angle projects to an ellipse. The major axis stays close to the true diameter; the minor axis shrinks.
- **Camera elevation `theta`:** `arcsin(clip(minor/major, 0.05, 1.0))`. Top-down views give `theta ≈ 90°`. The lower clamp keeps `1/sin(theta)` finite when a near-edge-on fit collapses; the upper clamp covers numerical fits whose minor axis slightly exceeds the major axis.
- **De-projection:** projected area is recovered as `area_px / px_per_mm² / sin(theta)`. `px_per_mm = major_px / container_diameter_mm` uses the major axis, which is invariant to tilt for a circle whose camera axis crosses near the plate centre.
- **Frustum capacity:** geometric container volume `π h / 3 * (R² + R r + r²) / 1000` in mL, with `R = diameter/2`, `r = outer_bottom_diameter/2`, and `h = inner_depth`. This is a container proxy, not the food volume.
- **Rim-fit fallback:** if too few visible rim pixels remain (`dish & ~food`), the fitter falls back to the full dish ellipse and sets `rim_fit_fallback=1`.

## Setup
- Code: `python -m nutrition_ml.exp009_plate_ruler` (`ml/src/nutrition_ml/exp009_plate_ruler.py`). Feature module: `ml/src/nutrition_ml/plate_ruler.py`. Figures: `ml/scripts/report/exp009_figures.py`, drawn only from the CSVs.
- Tabular command (`logs/exp009_meta.json` `flags`): `--mode tabular --charts --device auto --seed 42`. Finished `2026-12-22 21:30:00 (Asia/Tehran, UTC+3:30)`. Wall clock `34.561244569999985` s.
- Neural training: `python -m nutrition_ml.train_volume --config configs/volume_v2_plate_ruler.yaml --run-name exp009_plate_ruler`. `logs/neural_run_summary.json`: start `2026-12-22T21:30:26+03:30`, end `2026-12-22T21:36:26+03:30`, wall clock `360` s (includes ~54 s view caching), `best_epoch` 30 of 60, checkpoint `18.9` MB (`18903884` bytes, not committed).
- Neural test evaluation used `eval_baselines.py` with `--skip-stage1 --skip-e2e --skip-bench`. The laptop run pointed `--volume-onnx` at a missing file so the default v1 ONNX (`geo` dim 14) would not be fed the 35-feature plate-ruler batch (`logs/neural_run_summary.json` `eval_note`). This documentation PR adds a guard in `eval_baselines.py`: the ONNX `geo` input dimension is inspected first, and a mismatch with the checkpoint `n_geo` / `use_plate_ruler` skips parity with a logged warning instead of raising `ONNXRuntimeError`.
- Host: `VivoBook`. Tabular device recorded as `cuda`. Neural device `NVIDIA GeForce GTX 1050 (4 GB)`. CPU governor `performance`; `power_mode=performance`. `/proc/loadavg` at the tabular snapshot: `1.43 0.98 0.50 1/1229 9941`.
- Software (`logs/exp009_meta.json` `versions`): Python 3.12.16, torch 2.6.0+cu124, scikit-learn 1.9.1.
- Seed: 42. Ridge models are fit on the **train** split only (`54` dishes / `2096` images). Test = **11 dishes / 429 images**. StandardScaler statistics never see test rows. Same `k1` and `primary_evenly_spaced` view subsets as EXP-007 / EXP-008.
- Privacy (D-019 / D-030): public CSVs keep an allowlist of ids, class names, volumes and errors. `source`, `note`, and image paths are dropped. No photos, masks, or weights are committed. Laptop JSON logs contain local filesystem paths; those paths are provenance for the run and are not copied into the tables below.
- `geometry.py` still returns the same 14 scale-free features. Stage 2 keeps `n_geo=14` unless `volume.use_plate_ruler: true` (`n_geo=35`).
- The training script's own test multi-view MAE (`34.338069915771484` mL in `logs/neural_run_summary.json`) uses the trainer's view packing. Headline neural numbers below come from `data/neural_stage2_oracle_summary.csv`, which uses the EXP-007 `primary_evenly_spaced` protocol.

### Commands (Ali's laptop)
Container audit, which also runs on a machine that only has the manifest:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp009_plate_ruler --mode audit --charts --device cpu --seed 42
```

The completed tabular run:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp009_plate_ruler --mode tabular --charts --device auto --seed 42
```

The completed neural run (D-047 settings: `batch_size: 4`, `amp: false`, `num_workers: 2`, `epochs: 60`, `seed: 42`, `use_plate_ruler: true`):

```bash
cd ml
.venv/bin/python -m nutrition_ml.train_volume --config configs/volume_v2_plate_ruler.yaml --run-name exp009_plate_ruler
```

Redraw figures from the CSVs (does not re-run models):

```bash
cd ml/scripts/report
../../.venv/bin/python exp009_figures.py
```

## Hypotheses
1. **H1 (metric scale):** physical millimetre features recover volume without food/plate ids, because the verified container size replaces part of the `plate_id` shortcut. **Supported.** `ruler_only_ridge` primary MAE `31.68408168445934` mL vs `geo14_plus_ids_ridge` `31.491371848366477` mL. `geo14_plus_ruler_ridge` (still no ids) reached `28.024979331276633` mL.
2. **H2 (angle):** adding explicit `theta`, `sin/cos`, and the rim-fit delta improves on the 14 scale-free ratios, especially at camera angle **A**. **Weakly supported.** `geo14_plus_angle_ridge` primary MAE `41.21950635043058` mL vs `geo14_ridge` `42.72238991477273` mL. Angle-A K=1 MAE moved from `41.68879075483842` to `43.688979524554625` mL, so the angle features alone did not fix low-camera error.
3. **H3 (rim fit):** the visible-rim ellipse disagrees with the full `dish | food` ellipse most at low angle, where food sits above the rim. **Supported.** Mean rim-minus-full elevation is `-0.9067746952167254°` at **A** and near 0° at **B**, **C** and **top**. Fallback rate `0.0`.
4. **H4 (neural):** Stage 2 trained with the metric-ruler vector appended (`n_geo = 14 + 21`) beats the v1 30.17 mL oracle multi-view MAE on the same test split. **Partly supported.** Primary MAE `29.654556274414062` mL vs `30.165835293856535` mL. K=1 MAE `33.68488729694784` mL vs `32.54558287578307` mL. The zero-pixel ruler ridge is still ahead of both nets.

## Part 1 - Verified container geometry (computed from `dishes.csv`)
Ran on 2026-12-22 16:17 Asia/Tehran with `--mode audit --charts --seed 42`. Source file: `ml/data_manifest/dishes.csv`. No photos, cache, or checkpoints were read. Missing `container_rim_thickness_mm` is stored as `0` with `rim_thickness_missing=1`.

Frustum capacity uses `π h / 3 * (R² + R r + r²) / 1000` with the verified millimetre columns. Values below are copied from `data/container_dimensions_summary.csv`.

| container | diameter_mm | inner_depth_mm | outer_height_mm | hollow_arc_mm | outer_bottom_diameter_mm | rim_thickness_mm | rim_thickness_missing | frustum_capacity_ml |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rice_black_plate | 245.0 | 19.0 | 26.0 | 257.0 | 170.0 | 5.0 | 0 | 649.5046461756048 |
| rice_gray_plate | 239.0 | 13.0 | 20.0 | 245.0 | 141.0 | 0.0 | 1 | 376.7589023737973 |
| rice_pink_plate | 255.0 | 15.0 | 21.5 | 263.0 | 147.0 | 0.0 | 1 | 487.41417321363934 |
| stew_black_bowl | 149.0 | 47.0 | 55.0 | 190.0 | 65.0 | 2.0 | 0 | 444.330371562309 |
| stew_gray_plate | 180.0 | 26.0 | 31.0 | 196.0 | 88.0 | 0.0 | 1 | 381.07100009023713 |
| stew_pink_plate | 228.0 | 26.0 | 34.0 | 244.0 | 110.0 | 0.0 | 1 | 606.9200959568074 |

![Verified container frustum capacity](figures/container_frustum_capacity.png)

Rice plates are wide and shallow, so their frustum capacity is not ordered by diameter alone: `rice_black_plate` has the largest capacity (`649.5046461756048` mL) because its inner depth is 19 mm and its outer bottom diameter is 170 mm. These capacities are geometric proxies for the empty container, not measured food volumes.

## Part 2 - Tabular ablation
Fit on train dishes only (`fit_split=train`), scored on the same 11 test dishes / 429 images as EXP-007 (`eval_split=test`). Ridge `α=1.0`. Status `ok` on every row. Volume kind `vol1_visual_ml`. `geo14_plus_ids_ridge` primary MAE `31.491371848366477` mL matches the EXP-008 `geom_plus_ids_ridge` benchmark (`logs/tabular_status.json`).

| model | what it sees |
|---|---|
| `geo14_ridge` | 14 scale-free geometry features |
| `geo14_plus_ids_ridge` | 14 + food/plate ids (EXP-008 benchmark 31.49 mL) |
| `geo14_plus_angle_ridge` | 14 + `theta_deg`, `sin/cos`, rim-fit delta |
| `ruler_only_ridge` | physical metric-ruler features, no ids |
| `geo14_plus_ruler_ridge` | 14 + metric ruler, no ids |
| `geo14_plus_ruler_plus_ids_ridge` | everything |

### Summary (`data/tabular_ablation_summary.csv`)
| model | eval_unit | view_mode | n | n_dishes | mae_ml | rmse_ml | pct_mae | bias_ml | r2 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| geo14_ridge | image | k1 | 429 | 11 | 47.57204303874836 | 59.23744788478397 | 16.352889794569748 | -3.37670948233082 | 0.6255748650262768 |
| geo14_ridge | dish | primary_evenly_spaced | 11 | 11 | 42.72238991477273 | 53.664046899288536 | 14.685821533203125 | 0.4767740423029119 | 0.6927165595390707 |
| geo14_plus_ids_ridge | image | k1 | 429 | 11 | 35.19978474792623 | 41.282134968117546 | 12.099926007099642 | 9.793433449485086 | 0.8181569887384209 |
| geo14_plus_ids_ridge | dish | primary_evenly_spaced | 11 | 11 | 31.491371848366477 | 36.749599677732604 | 10.825159072875975 | 9.227523110129617 | 0.8558955006584602 |
| geo14_plus_angle_ridge | image | k1 | 429 | 11 | 47.61090692551264 | 58.80427299701827 | 16.366249255644966 | -3.6034550166630246 | 0.6310308242966048 |
| geo14_plus_angle_ridge | dish | primary_evenly_spaced | 11 | 11 | 41.21950635043058 | 52.31580521954616 | 14.169205307960508 | -4.146517320112749 | 0.707962821368511 |
| ruler_only_ridge | image | k1 | 429 | 11 | 35.30271559495192 | 41.31987073214979 | 12.135308485764721 | 8.132192758413462 | 0.8178243934780336 |
| ruler_only_ridge | dish | primary_evenly_spaced | 11 | 11 | 31.68408168445934 | 36.92252714950885 | 10.891403079032896 | 9.27126763083718 | 0.8545361249172377 |
| geo14_plus_ruler_ridge | image | k1 | 429 | 11 | 32.5621024534141 | 37.5281754725998 | 11.193222718361096 | 8.33936909139851 | 0.8497248338002018 |
| geo14_plus_ruler_ridge | dish | primary_evenly_spaced | 11 | 11 | 28.024979331276633 | 32.12698573127199 | 9.633586645126341 | 7.84977236661044 | 0.8898683168664375 |
| geo14_plus_ruler_plus_ids_ridge | image | k1 | 429 | 11 | 35.14762003438456 | 39.949468878423055 | 12.08199438681969 | 8.548072903862089 | 0.8297079649877962 |
| geo14_plus_ruler_plus_ids_ridge | dish | primary_evenly_spaced | 11 | 11 | 30.52154367620295 | 34.31752962775476 | 10.491780638694763 | 8.388378143310547 | 0.8743378892328298 |

![Tabular ablation primary dish MAE](figures/plate_ruler_ablation_mae.png)

Headline: `geo14_plus_ruler_ridge` primary MAE `28.024979331276633` mL, RMSE `32.12698573127199` mL, R² `0.8898683168664375`. Adding ids on top of that model raises MAE to `30.52154367620295` mL, a delta of `2.496564344926316` mL. The millimetre ruler therefore carries the plate-size information that `plate_id` previously supplied, and the extra discrete ids hurt on this 11-dish test set.

### Error by camera angle (`data/tabular_ablation_by_angle.csv`)
K=1 MAE on 429 test images, grouped by the angle letter in `image_id`.

| model | A (n=132) | B (n=135) | C (n=129) | top (n=33) |
|---|---:|---:|---:|---:|
| geo14_ridge | 41.68879075483842 | 46.44054305465133 | 51.600790925728255 | 59.98517400568182 |
| geo14_plus_ids_ridge | 35.84787981437914 | 34.88963702166522 | 34.72574443964995 | 35.729257294625945 |
| geo14_plus_angle_ridge | 43.688979524554625 | 45.77087843153212 | 50.82203591516776 | 58.27341068152225 |
| ruler_only_ridge | 35.6618898565119 | 35.65329036006221 | 34.562016213587086 | 35.32731027314157 |
| geo14_plus_ruler_ridge | 31.182636723373875 | 33.244295586480035 | 32.99384443889293 | 33.601456613251656 |
| geo14_plus_ruler_plus_ids_ridge | 35.751145680745445 | 34.995767550998266 | 34.576537967652314 | 35.58714386911103 |

![Tabular K=1 MAE by camera angle](figures/plate_ruler_error_by_angle.png)

`geo14_plus_ruler_ridge` is the lowest K=1 MAE at every angle. Geometry-only models stay worst on top views (`geo14_ridge` top MAE `59.98517400568182` mL). Full RMSE / R² / bias by angle are in the CSV.

### Per food (`data/tabular_ablation_per_food.csv`)
Dish-level primary multi-view MAE. `ghormeh` has 2 test dishes; the other foods have 3.

| model | polo | ghormeh | gheymeh | estamboli |
|---|---:|---:|---:|---:|
| geo14_ridge | 46.8705088297526 | 24.61493492126465 | 37.85823186238607 | 55.51006571451823 |
| geo14_plus_ids_ridge | 19.222274780273438 | 39.2150936126709 | 19.914374033610027 | 50.18831888834635 |
| geo14_plus_angle_ridge | 40.843037923177086 | 24.5062198638916 | 31.434614817301433 | 62.523057301839195 |
| ruler_only_ridge | 15.777445475260416 | 37.49330711364746 | 22.153488159179688 | 53.248494466145836 |
| geo14_plus_ruler_ridge | 15.527706146240234 | 37.150238037109375 | 19.20137659708659 | 43.262349446614586 |
| geo14_plus_ruler_plus_ids_ridge | 13.058633168538412 | 45.81089782714844 | 25.29168701171875 | 43.02140808105469 |

![Tabular ablation per food](figures/plate_ruler_per_food_mae.png)

`ghormeh` dish MAE **jumps** once the model relies on the ruler and 2D geometry: `24.61493492126465` mL for `geo14_ridge` versus `37.150238037109375` mL for `geo14_plus_ruler_ridge` and `37.49330711364746` mL for `ruler_only_ridge`. Bias on those ruler rows equals MAE (`+37.150238037109375` and `+37.49330711364746` mL): both small ghormeh test dishes are overpredicted. Rice (`polo`) is where the ruler helps most (`15.527706146240234` mL). `estamboli` remains the hardest food (`43.262349446614586` mL). Per-food R² on 2-3 dishes is in the CSV and is not a stable ranking statistic.

### Per dish, best tabular model (`data/tabular_ablation_per_dish.csv`)
`geo14_plus_ruler_ridge`, primary multi-view.

| dish_id | food_class | plate_type | true_vol1_ml | pred_ml | err_ml | abs_err_ml |
|---|---|---|---:|---:|---:|---:|
| ESTAMBOLI-14 | estamboli | rice_pink_plate | 340.0 | 379.51221466064453 | 39.51221466064453 | 39.51221466064453 |
| ESTAMBOLI-21 | estamboli | rice_black_plate | 440.0 | 403.34605407714844 | -36.65394592285156 | 36.65394592285156 |
| ESTAMBOLI-4 | estamboli | rice_gray_plate | 250.0 | 303.62088775634766 | 53.620887756347656 | 53.620887756347656 |
| GHEIMEH-11 | gheymeh | stew_pink_plate | 220.0 | 219.94284057617188 | -0.057159423828125 | 0.057159423828125 |
| GHEIMEH-16 | gheymeh | stew_gray_plate | 270.0 | 298.26451873779297 | 28.26451873779297 | 28.26451873779297 |
| GHEIMEH-21 | gheymeh | stew_black_bowl | 280.0 | 250.71754837036133 | -29.282451629638672 | 29.282451629638672 |
| GHORMEH-3 | ghormeh | stew_black_bowl | 140.0 | 185.53739166259766 | 45.537391662597656 | 45.537391662597656 |
| GHORMEH-5 | ghormeh | stew_pink_plate | 160.0 | 188.7630844116211 | 28.763084411621094 | 28.763084411621094 |
| POLO-13 | polo | rice_gray_plate | 410.0 | 411.613037109375 | 1.613037109375 | 1.613037109375 |
| POLO-17 | polo | rice_pink_plate | 420.0 | 396.3801574707031 | -23.619842529296875 | 23.619842529296875 |
| POLO-3 | polo | rice_black_plate | 270.0 | 248.64976119995117 | -21.350238800048828 | 21.350238800048828 |

**ESTAMBOLI-21** (true `440.0` mL) is still underpredicted, error `-36.65394592285156` mL. EXP-007 Stage 2 primary error on this dish was `-59.07989501953125` mL; `geo14_ridge` was `-88.47615051269531` mL. **ESTAMBOLI-4** (true `250.0` mL) is overpredicted, error `+53.620887756347656` mL, the largest remaining miss of this model. The two ghormeh dishes stay overpredicted (`+45.537391662597656` and `+28.763084411621094` mL). `GHEIMEH-11` is essentially exact (`-0.057159423828125` mL). Predictions for the other five Ridge models are in the same CSV.

### Rim-fit vs full-silhouette ellipse (`data/ellipse_rim_vs_full.csv`)
429 test images. `rim_fit_fallback` is `0` on every row (fallback rate `0.0`). Mean camera elevation and rim-minus-full delta:

| camera_angle | n | mean full elevation (deg) | mean rim elevation (deg) | mean delta (deg) | mean abs delta (deg) |
|---|---:|---:|---:|---:|---:|
| A | 132 | 23.18657140506306 | 22.279796709846337 | -0.9067746952167254 | 0.9162191302223652 |
| B | 135 | 46.85459592954553 | 46.85416059230657 | -0.00043533723896218733 | 0.0008212243840466305 |
| C | 129 | 65.10804319647687 | 65.10734818665479 | -0.0006950098220909548 | 0.0009487333398706467 |
| top | 33 | 83.79768112055878 | 83.78195455483839 | -0.01572656572039157 | 0.01572656572039157 |

![Rim-fit vs full-silhouette camera elevation](figures/ellipse_rim_vs_full_angle.png)

Angle **A** is the only view where the rim fit systematically lowers the estimated elevation (about `-0.91°`). **B**, **C** and **top** stay at `0.00°` when rounded to two decimal places. The visible rim is recoverable on every test photo in this split.

## Part 3 - Opt-in neural Stage 2
Config: `ml/configs/volume_v2_plate_ruler.yaml`. Checkpoint metadata stores `use_plate_ruler`, the concatenated feature names, and the train-split `geo_mean` / `geo_std`. v1 checkpoints without those keys still load as `n_geo=14`. Best validation checkpoint is epoch 30: val single-view MAE `30.62685203552246` mL, val multi-view MAE `30.837186813354492` mL (`logs/neural_run_summary.json`). Those validation numbers are not test results.

### Test summary vs EXP-007
EXP-009: `data/neural_stage2_oracle_summary.csv`. EXP-007: `report/experiments/EXP-007_baseline_test_eval/data/stage2_oracle_summary.csv`. Same 11 test dishes / 429 images, oracle masks and classes, `vol1_visual_ml`.

| run | n_geo | view_mode | n | mae_ml | rmse_ml | r2 | bias_ml | mae 95% CI (mL) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| EXP-007 v1 Stage 2 | 14 | k1 | 429 | 32.54558287578307 | 41.88990392032877 | 0.8127632715123638 | 4.045880439953926 | 21.629879679824366 to 44.8086391368946 |
| EXP-009 plate-ruler Stage 2 | 35 | k1 | 429 | 33.68488729694784 | 40.729419282800436 | 0.8229936887047505 | 4.128856952373798 | 25.14000869964386 to 42.58915992950226 |
| EXP-007 v1 Stage 2 | 14 | primary_evenly_spaced | 11 | 30.165835293856535 | 35.28196171117444 | 0.8671756300839133 | 3.6529541015625 | 19.28334371393377 to 40.929424840753725 |
| EXP-009 plate-ruler Stage 2 | 35 | primary_evenly_spaced | 11 | 29.654556274414062 | 34.21289946325683 | 0.8751029794959142 | 5.498342340642756 | 19.831366764415396 to 40.43203582763672 |
| EXP-009 `geo14_plus_ruler_ridge` | 0 pixels | primary_evenly_spaced | 11 | 28.024979331276633 | 32.12698573127199 | 0.8898683168664375 | 7.84977236661044 | (tabular; no bootstrap CI in that CSV) |

Primary delta vs EXP-007: `29.654556274414062 - 30.165835293856535 = -0.5112790194424726` mL. K=1 delta: `33.68488729694784 - 32.54558287578307 = 1.1393044211647734` mL. The bootstrap intervals overlap. Chunked and seeded-random multi-view rows are in the EXP-009 summary CSV (`chunked_k4` MAE `32.07799654873935` mL, `seeded_random_k4` MAE `33.36180669611151` mL).

### Neural per food (`data/neural_stage2_oracle_per_food.csv`)
Primary multi-view. EXP-007 values from `report/experiments/EXP-007_baseline_test_eval/data/stage2_oracle_per_food.csv`.

| food_class | n dishes | EXP-009 mae_mv_ml | EXP-007 mae_mv_ml | EXP-009 mae_single_ml | EXP-009 bias_ml | EXP-009 r2 |
|---|---:|---:|---:|---:|---:|---:|
| estamboli | 3 | 49.03954060872396 | 44.97510782877604 | 52.68145204201723 | 11.512908935546875 | 0.5642126588720134 |
| gheymeh | 3 | 20.87451680501302 | 20.593673706054688 | 25.804830306615585 | -2.6431732177734375 | 0.23441049728170782 |
| ghormeh | 2 | 35.05525207519531 | 42.78398895263672 | 33.72261849427834 | 35.05525207519531 | -11.307562071972061 |
| polo | 3 | 15.449147542317709 | 16.516621907552082 | 22.54322541065705 | -12.079315185546875 | 0.9318394286643882 |

`ghormeh` primary MAE improved versus EXP-007 (`35.05525207519531` vs `42.78398895263672` mL) and remains a systematic overprediction (bias equals MAE). `estamboli` primary MAE worsened (`49.03954060872396` vs `44.97510782877604` mL). Per-plate neural rows are in `data/neural_stage2_oracle_per_plate.csv`.

### Neural per-dish highlights (`data/neural_stage2_oracle_per_dish.csv`, `primary_evenly_spaced`)
| dish_id | true_vol1_ml | EXP-009 pred_mv_ml | EXP-009 err_mv_ml | EXP-007 err_mv_ml |
|---|---:|---:|---:|---:|
| ESTAMBOLI-14 | 340.0 | 402.43994140625 | 62.43994140625 | 46.73175048828125 |
| ESTAMBOLI-21 | 440.0 | 383.7100524902344 | -56.289947509765625 | -59.07989501953125 |
| ESTAMBOLI-4 | 250.0 | 278.38873291015625 | 28.38873291015625 | 29.113677978515625 |
| GHEIMEH-11 | 220.0 | 212.6608123779297 | -7.3391876220703125 | 2.077362060546875 |
| GHEIMEH-16 | 270.0 | 297.3470153808594 | 27.347015380859375 | -13.971405029296875 |
| GHEIMEH-21 | 280.0 | 252.06265258789062 | -27.937347412109375 | -45.73225402832031 |
| GHORMEH-3 | 140.0 | 173.68211364746094 | 33.68211364746094 | 38.6505126953125 |
| GHORMEH-5 | 160.0 | 196.4283905029297 | 36.42839050292969 | 46.91746520996094 |
| POLO-13 | 410.0 | 415.05474853515625 | 5.05474853515625 | 1.241302490234375 |
| POLO-17 | 420.0 | 405.70574951171875 | -14.29425048828125 | -27.03729248046875 |
| POLO-3 | 270.0 | 243.00155639648438 | -26.998443603515625 | 21.271270751953125 |

**ESTAMBOLI-21** remains underpredicted (`-56.289947509765625` mL). **ESTAMBOLI-4** remains overpredicted (`+28.38873291015625` mL). The largest neural miss is now **ESTAMBOLI-14** (`+62.43994140625` mL). Both ghormeh dishes improved versus EXP-007 and stay overpredicted. `POLO-3` stays in the test split.

## Figures
| Figure | Source CSV |
|---|---|
| `figures/container_frustum_capacity.{png,svg}` | `data/container_dimensions_summary.csv` |
| `figures/plate_ruler_ablation_mae.{png,svg}` | `data/tabular_ablation_summary.csv` |
| `figures/plate_ruler_error_by_angle.{png,svg}` | `data/tabular_ablation_by_angle.csv` |
| `figures/plate_ruler_per_food_mae.{png,svg}` | `data/tabular_ablation_per_food.csv` |
| `figures/ellipse_rim_vs_full_angle.{png,svg}` | `data/ellipse_rim_vs_full.csv` |

The five PNG figures are embedded in Parts 1-2 above. This documentation PR moves the `plate_ruler_per_food_mae` legend above the axes so it no longer covers the tallest `estamboli` bar.

## High-error EXP-007 samples (kept)
The held-out errors that motivated this experiment are systematic, not obviously bad labels. They stay in the test split.

- Worst K=1 photo in EXP-007: `ESTAMBOLI-4` right-A, true 250 mL, error **+121.6 mL**. Several other `ESTAMBOLI-4` angle-A photos sit at +98 to +122 mL. That dish's K=1 MAE is 49.1 mL, with angle-A MAE 97.5 mL versus 14.9 mL on top views.
- Largest dish: `ESTAMBOLI-21`, true 440 mL, EXP-007 K=1 bias **-74.7 mL**, primary multi-view error **-59.1 mL**.
- Small ghormeh dishes are overpredicted in EXP-007 (`GHORMEH-5` primary multi-view **+46.9 mL**; `GHORMEH-3` **+38.7 mL**).

Removing those dishes would hide the low-angle and large-portion failures this ablation is built to measure, and the volume test set is already only 11 dishes.

## Limitations
- Test volume metrics cover 11 dishes. Per-food cells have 2-3 dishes, so per-food R² is unstable.
- `vol3` is not reported as an inference target. Every volume error here is `vol1_visual_ml`.
- Frustum capacity assumes a circular frustum from the verified rim and bottom diameters; it is not a measured fill volume.
- `vol_proxy_fill_ml` and `vol_proxy_mound_ml` are geometric proxies, not ground truth.
- The neural comparison is one seed (`42`) and one 60-epoch run. It is not a multi-seed replacement test for the v1 Stage 2 baseline.
- The laptop neural eval skipped ONNX parity because the default v1 ONNX expects `n_geo=14`. This PR adds the shape guard; it does not export a new 35-feature ONNX file.
- Official speed numbers are out of scope here. The tabular log records governor `performance`; this experiment does not quote latency.
- The laptop JSON logs contain local filesystem paths. Those paths are provenance for the run; they are not copied into the public tables above.

## Conclusion
The plate-as-metric-ruler features work as a volume cue. Zero-pixel `geo14_plus_ruler_ridge` sets a new primary benchmark of `28.024979331276633` mL (R² `0.8898683168664375`) on the 11 test dishes, ahead of EXP-009 Stage 2 (`29.654556274414062` mL) and EXP-007 Stage 2 (`30.165835293856535` mL). Real millimetre sizes replace the discrete `plate_id` shortcut; putting ids back on the ruler raises MAE by `2.496564344926316` mL. Rim-fit fallback is `0.0`; the rim and full ellipses disagree mainly at angle **A** (`-0.9067746952167254°`).

The single-seed plate-ruler neural net is **not** adopted as the Stage 2 baseline: primary MAE changed by `-0.5112790194424726` mL and K=1 MAE changed by `1.1393044211647734` mL versus EXP-007. `ghormeh` remains overpredicted, which is the missing 3D height/depth signal. Next measurement work is depth pre-processing (Depth Anything V2 vs AnyDepth). Real volume (`vol3`) is still not computed.
