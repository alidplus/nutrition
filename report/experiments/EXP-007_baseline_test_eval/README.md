# EXP-007 - v1 baseline test-set evaluation and inference-speed benchmark

**Question:** on the held-out v1 test split, how well do the trained Stage 1 (YOLO11n-seg) and Stage 2 (FastMultiViewVolumeNet) baselines recover food/plate class and **visual volume (vol1, mL)** from one photo and from several photos, and how fast is each model in PyTorch and ONNX?
**Status (2026-12-22, Asia/Tehran):** completed. The laptop run finished at `2026-12-22 14:26:22 (Asia/Tehran, UTC+3:30)`. Evaluation code is git commit `b49ca84193bd8709254b1de44c581d4c54a44341` (`b49ca84`). Measured CSVs, logs and figures were committed in `11d5199`. Every accuracy and latency number below is copied from those files. No number in this README is estimated or filled in by hand.
**Volume target:** Stage 2 was trained on `vol1_visual_ml`. Real volume (`vol3`) is **not** computed: the repository does not implement the class-dependent vol3/vol1 conversion (D-024). All volume errors in this experiment are visual-volume errors.

## Setup
- Hardware: Ali's laptop `VivoBook`; GPU `NVIDIA GeForce GTX 1050`, compute capability 6.1 (Pascal sm_61). Evaluation device recorded as `cuda`.
- CPU governor: `performance`; `power_mode=performance`; `official_benchmark=true`. `/proc/loadavg` at the recorded snapshot: `4.26 9.39 18.25 1/1505 90396`. Official latency numbers require governor `performance` on every core (D-017, AGENTS.md rule 10). The 1-minute load was elevated during this run; the latency CSVs are still the official `performance` measurement, and the load is recorded here so a later re-time can be compared.
- Software (`logs/eval_meta.json`): Python 3.12.16, torch 2.6.0+cu124, Ultralytics 8.4.225, ONNX Runtime 1.32.0.
- Split: fixed v1 **test** split, grouped by `batch_group` / `dish_id` (no photo of a test dish is in train or val).
- Volume evaluation uses `ml/runs/queue/jobs/job_bdea80829d/manifest_with_splits.csv`. Test = 429 rows / 11 dishes (`logs/stage1_extra_dishes.json`).
- Stage 1 YOLO test split has **13 dishes / 507 images**. Two of those dishes, **GHORMEH-9** and **GHORMEH-10**, have empty `vol1_visual_ml` (`use_for_volume_visual=0` in `ml/data_manifest/dishes.csv`), so they stay in Stage 1 segmentation / class scoring and are excluded from volume MAE. The YOLO image folders contain **symlinks**; the script lists them with `Path.iterdir()` and does not skip links.
- Seed: 42 (CLI `--seed`). Multi-view subsets are deterministic (see below). Bootstrap: `1000` resamples of dishes, seed 42. Latency: `5` warmup iterations and `20` timed iterations.
- Wall clock: `2323.410772153` s (`logs/eval_meta.json`).
- Command: `python -m nutrition_ml.eval_baselines --charts --device auto` (`logs/eval_meta.json` `cli`).
- Privacy (D-019 / D-030): public CSVs keep an allowlist of ids, class names, volumes and errors. Private Excel columns (`source`, `note`, home/cafeteria/provider details) are dropped. Image paths are used in memory and are not written to the public CSVs. No photos or masks are committed.

### Checkpoints (laptop paths, gitignored)
| Stage | File | Notes already verified on the laptop |
|---|---|---|
| Stage 1 PyTorch | `ml/runs/seg/job_b6a84f99db-from-weights/weights/best.pt` | Continuation of `job_b6a84f99db`: 82 original epochs + 18 weights-only epochs = 100. Best checkpoint is continuation epoch 18. SHA-256 `5dd8d610d702d51560b300abde5b7a9787ccaac31a5f673bd60c73c64648a30b`. |
| Stage 1 ONNX | `ml/runs/seg/job_b6a84f99db-from-weights/weights/best.onnx` | SHA-256 `f0026c4eff42a0cfa5dcfb039edc8621c8e2289f31c4dd5176640b42b7cf8ca3`. Test val of this file ran on CPU (`logs/stage1_eval_onnx.json`). |
| Stage 2 PyTorch | `ml/runs/queue/jobs/job_bdea80829d/best.pt` | Best **validation** checkpoint is epoch 30. SHA-256 `6e9e24c08b555f9dddd7284bbe45c5679d3e5d3c237dd6dfd65a9310e9d0767d`. Backbone `mobilenetv3_large_100`, target `vol1_visual_ml`, `max_views: 4`. |
| Stage 2 ONNX | `ml/runs/queue/jobs/job_bdea80829d/volume_net.onnx` | SHA-256 `0bae3114489bb3aa06e282795c37f6595b397c067c4ad85f01001de0df1c0693`. |

The earlier **validation** numbers (Stage 1 mask mAP50 = 0.99987, mask mAP50-95 = 0.9977; Stage 2 val multi-view MAE = 31.675 mL, val single-view MAE = 32.107 mL) are **not** test-set results. Test numbers are in the Results section.

### Stage 2 ONNX parity already verified on dummy inputs (CPU)
Recorded on the laptop after export. These are dummy-tensor diffs, not test-dish diffs.

| shape | max \|dvolume\| |
|---|---|
| B=1 K=1 | 0.00e+00 mL |
| B=1 K=2 | 6.10e-05 mL |
| B=2 K=3 | 1.53e-05 mL |

Real test-dish PyTorch vs ONNX Runtime diffs are in `data/stage2_onnx_parity_real.csv` (Results below).

## What the script measures
Command (from `ml/`, after `git pull` and with the laptop checkpoints and cache present):

```bash
cd ml
.venv/bin/python -m nutrition_ml.eval_baselines --charts --device auto
```

That single command writes CSVs under `data/`, logs under `logs/`, and (because of `--charts`) PNG 300 dpi + SVG under `figures/`. Charts can be redrawn later from the CSVs with:

```bash
cd ml/scripts/report
../../.venv/bin/python exp007_figures.py
```

### Stage 1
Ultralytics `model.val(..., split='test')` on `best.pt`, and on `best.onnx` when that file exists. Outputs: `data/stage1_test_summary.csv`, `data/stage1_test_per_class.csv`, `logs/stage1_eval.json`, `logs/stage1_eval_onnx.json`. Plots are disabled so validation does not write photos.

Jargon: **precision** is the fraction of predicted instances that are correct; **recall** is the fraction of true instances that are found. **mAP50** is mean average precision at intersection-over-union (IoU) 0.50: a predicted mask counts as a hit if it overlaps the true mask by at least half. **mAP50-95** averages that score over IoU thresholds from 0.50 to 0.95, so it penalises loose masks more than mAP50 does.

### Stage 2 oracle
Ground-truth masks and ground-truth food/plate ids from the manifest. Inputs are packed with `pilot.pipeline.pack_stage2_batch` (same crop and 14 geometry features as the pilot). Every test photo is scored at K=1. Each dish is also scored on deterministic multi-view subsets:

| `view_mode` | Rule |
|---|---|
| `k1` | every photo alone |
| `primary_evenly_spaced` | K = min(4, n) photos, evenly spaced on sorted `image_id` |
| `chunked_k4` | non-overlapping windows of 4 along sorted `image_id`, only when n > 4 |
| `seeded_random_k4` | seeded size-4 subsets, only when n > 4 (`--n-random-subsets`, default 5) |

Headline multi-view numbers use `primary_evenly_spaced`. The other modes measure how much the chosen photos change the dish prediction.

Outputs: `data/stage2_oracle_per_image.csv`, `data/stage2_oracle_per_dish.csv`, `data/stage2_oracle_per_food.csv`, `data/stage2_oracle_per_plate.csv`, `data/stage2_oracle_summary.csv`.

Volume metrics, all on visual volume in mL:
- **MAE**: mean absolute error.
- **RMSE**: root mean square error; large misses count more than in MAE.
- **MAPE**: mean absolute percentage error, `100 * mean(|pred-true|/true)`.
- **%MAE**: Nutrition5k-style `100 * MAE / mean(true volume)`.
- **bias**: mean signed error `pred - true`; positive means the model overestimates.
- **R²**: coefficient of determination, `1 - SS_res/SS_tot`. 1 is a perfect fit; 0 matches predicting the test-set mean; a negative value is worse than that mean predictor. R² is undefined when a group has fewer than 2 dishes or zero volume variance.
- **95% bootstrap CI**: percentile interval of MAE after resampling dishes with replacement (`bootstrap_n=1000`, unit=`dish`, seed 42).

### End-to-end (Stage 1 + Stage 2)
Same 11 volume-test dishes. Stage 1 is `pilot.segment.YoloSegmenter`. Stage 2 packing is again `pack_stage2_batch`, so this path matches the pilot. A missed plate or food is recorded (`n_failed`, `failure_rate`, `failure_reason`) and does not abort the run. Multi-view subsets are the **same** `image_id` lists as the oracle, so oracle vs end-to-end is paired. `data/oracle_vs_e2e_summary.csv` reports oracle MAE (Stage 2 with perfect masks/classes), end-to-end MAE, and the delta (end-to-end minus oracle), which is the extra error from Stage 1.

### Speed
File sizes in `data/model_sizes.csv`. Latency after warmup, with `torch.cuda.synchronize()` on CUDA: Stage 1 at imgsz 640; Stage 2 at K=1 and K=4; PyTorch and ONNX; CPU, plus CUDA when available. Summaries (`mean_ms`, `std_ms`, `median_ms`, `p95_ms`, `min_ms`, `max_ms`) in `data/latency_summary.csv`; every timed iteration in `data/latency_raw.csv`. Dummy inputs are used for timing so the measurement does not depend on disk decode.

## Results
All values below are copied from the committed CSVs and JSON logs. Full floating-point strings are kept so the tables can be checked cell by cell against those files.

### Stage 1 test detection and masks
Data: `data/stage1_test_summary.csv`; JSON: `logs/stage1_eval.json` (PyTorch, CUDA device `0`) and `logs/stage1_eval_onnx.json` (ONNX, CPU). PyTorch and ONNX agree on mAP50 and mAP50-95; precision and recall differ only in later digits.

| runtime | device | precision_box | recall_box | map50_box | map50_95_box | precision_mask | recall_mask | map50_mask | map50_95_mask |
|---|---|---|---|---|---|---|---|---|---|
| pytorch | cuda | 0.9988570028446879 | 0.9990972032356998 | 1.0 | 0.9944495982458555 | 0.9988570028446879 | 0.9990972032356998 | 1.0 | 0.99540502921388 |
| onnx | cpu | 0.9988570005441424 | 0.9990972043952553 | 1.0 | 0.9944495982458555 | 0.9988570005441424 | 0.9990972043952553 | 1.0 | 0.99540502921388 |

`GHORMEH-9` and `GHORMEH-10` have no vol1 label, so they are scored only for Stage 1 class accuracy (`data/stage1_extra_test_dishes_no_vol1.csv`, `logs/stage1_extra_dishes.json`):

| dish_id | n_images | food_correct | plate_correct | true_food_class | true_plate_type |
|---|---|---|---|---|---|
| GHORMEH-9 | 39 | 39/39 | 39/39 | ghormeh | stew_black_bowl |
| GHORMEH-10 | 39 | 39/39 | 39/39 | ghormeh | stew_gray_plate |
| both dishes | 78 | 78/78 | 78/78 | ghormeh | (see rows) |

On the 11 volume-test dishes, end-to-end food accuracy and plate accuracy are 1.0 and the failure rate is 0.0 in every `view_mode` (`data/e2e_summary.csv`).

### Stage 1 per-class test mask metrics
Data: `data/stage1_test_per_class.csv` (PyTorch CUDA val). The lowest mask mAP50-95 is `food_ghormeh`.

| class_name | instances | precision_mask | recall_mask | map50_mask | map50_95_mask |
|---|---|---|---|---|---|
| food_polo | 117 | 0.999171269566197 | 1.0 | 1.0 | 0.9989168147583989 |
| food_ghormeh | 156 | 1.0 | 0.9953795656131357 | 1.0 | 0.9703342024358129 |
| food_gheymeh | 117 | 0.9987171420207659 | 1.0 | 1.0 | 0.9948922504534975 |
| food_estamboli | 117 | 0.9990540284149968 | 1.0 | 1.0 | 0.9978658973014483 |
| plate_stew_gray_plate | 78 | 0.9986679574923205 | 1.0 | 1.0 | 0.997994414826098 |
| plate_stew_pink_plate | 78 | 0.9968690086252251 | 1.0 | 1.0 | 0.9980071084031479 |
| plate_stew_black_bowl | 117 | 1.0 | 0.9955924667438623 | 1.0 | 0.9980198019801982 |
| plate_rice_gray_plate | 78 | 0.998603489124416 | 1.0 | 1.0 | 1.0 |
| plate_rice_pink_plate | 78 | 0.9988154288324647 | 1.0 | 1.0 | 0.998019801980198 |
| plate_rice_black_plate | 78 | 0.9986717043704947 | 1.0 | 1.0 | 1.0 |

### Stage 2 oracle vs end-to-end, all view modes
Data: `data/stage2_oracle_summary.csv`, `data/e2e_summary.csv`, `data/oracle_vs_e2e_summary.csv`. Volume kind: `vol1_visual_ml`. Bootstrap CI is the 95% interval of MAE, resampling dishes.

| view_mode | n_oracle | oracle_mae_ml | oracle_rmse_ml | oracle_pct_mae | oracle_mape_pct | oracle_bias_ml | oracle_r2 | oracle_mae_ml_ci95_lo | oracle_mae_ml_ci95_hi | n_e2e | e2e_mae_ml | e2e_rmse_ml | e2e_pct_mae | e2e_mape_pct | e2e_bias_ml | e2e_r2 | e2e_mae_ml_ci95_lo | e2e_mae_ml_ci95_hi | delta_mae_ml_e2e_minus_oracle | e2e_failure_rate | e2e_food_acc | e2e_plate_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k1 | 429 | 32.54558287578307 | 41.88990392032877 | 11.18754411355043 | 12.702983425378145 | 4.045880439953926 | 0.8127632715123638 | 21.629879679824366 | 44.8086391368946 | 429 | 33.00446947360094 | 41.99420945604622 | 11.345286381550324 | 12.904695753813833 | 3.3100260487803213 | 0.8118296746310123 | 21.982738478867326 | 44.861407262628724 | 0.4588865978178731 | 0.0 | 1.0 | 1.0 |
| primary_evenly_spaced | 11 | 30.165835293856535 | 35.28196171117444 | 10.369505882263184 | 12.074411900648387 | 3.6529541015625 | 0.8671756300839133 | 19.28334371393377 | 40.929424840753725 | 11 | 32.87217989834872 | 37.66044154843776 | 11.299811840057371 | 12.99854154068527 | 2.7205130837180396 | 0.8486636933223819 | 21.83222479386763 | 43.63327688737349 | 2.706344604492184 | 0.0 | 1.0 | 1.0 |
| chunked_k4 | 110 | 30.836498607288707 | 39.18558874106371 | 10.600046396255493 | 12.07808961740278 | 2.9455201582475143 | 0.83615806511196 | 19.240157092701306 | 44.021647151600234 | 110 | 31.612012689763848 | 39.639440480757145 | 10.866629362106321 | 12.40155374646118 | 2.338357960094105 | 0.8323408163695537 | 19.99226150859486 | 44.04469901344992 | 0.7755140824751408 | 0.0 | 1.0 | 1.0 |
| seeded_random_k4 | 55 | 32.23501614657315 | 40.3659933634563 | 11.08078680038452 | 12.694289333822331 | 3.2323239413174716 | 0.8261384269431655 | 19.360520976673474 | 45.87366156144575 | 55 | 32.85438065962358 | 40.99479929509188 | 11.293693351745604 | 12.868981492140353 | 3.0315302068536933 | 0.820679539789569 | 19.93156314503063 | 46.55265113136985 | 0.619364513050428 | 0.0 | 1.0 | 1.0 |

Headline multi-view (`primary_evenly_spaced`, n=11 dishes): oracle MAE `30.165835293856535` mL, end-to-end MAE `32.87217989834872` mL, delta `2.706344604492184` mL. Single-view (`k1`, n=429 photos): oracle MAE `32.54558287578307` mL, end-to-end MAE `33.00446947360094` mL, delta `0.4588865978178731` mL.

### Stage 2 oracle vs end-to-end per food (`primary_evenly_spaced`)
Data: `data/stage2_oracle_per_food.csv` and `data/e2e_per_food.csv`. Oracle `mae_mv_ml` is the multi-view MAE; `mae_single_ml` is the K=1 MAE. End-to-end `mae_ml` is the multi-view MAE. Each food has only 2 or 3 test dishes, so per-food R² is unstable (ghormeh R² is largely negative because both dishes sit at the low end of the volume range and are overpredicted).

| food_class | n_items | oracle_mae_mv_ml | oracle_mae_single_ml | oracle_rmse_ml | oracle_pct_mae | oracle_mape_pct | oracle_bias_ml | oracle_r2 | e2e_mae_ml | e2e_rmse_ml | e2e_pct_mae | e2e_mape_pct | e2e_bias_ml | e2e_r2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| polo | 3 | 16.516621907552082 | 15.1885987632295 | 19.8747995876652 | 4.504533247514204 | 4.872818574057439 | -1.50823974609375 | 0.9157566604775187 | 18.8570556640625 | 20.603346591447977 | 5.142833362926136 | 5.446300689556801 | -4.618977864583333 | 0.909467274480901 |
| ghormeh | 2 | 42.78398895263672 | 39.67108154296875 | 42.98319830665471 | 28.522659301757812 | 28.46546241215297 | 42.78398895263672 | -17.47555336669204 | 42.65601348876953 | 42.65805857609995 | 28.437342325846355 | 28.545647348676408 | 42.65601348876953 | -17.197099614819745 |
| gheymeh | 3 | 20.593673706054688 | 23.013574583917602 | 27.634245964829468 | 8.023509236125202 | 7.483932601539718 | -19.208765665690105 | -0.10852644361326513 | 22.515167236328125 | 29.97926727292079 | 8.77214307908888 | 8.267488337411738 | -22.515167236328125 | -0.30464648322435095 |
| estamboli | 3 | 44.97510782877604 | 54.68424283541166 | 46.62580381667971 | 13.09954596954642 | 12.93911751867828 | 5.588511149088542 | 0.6390094052774254 | 50.721761067708336 | 51.6146440458089 | 14.773328466322818 | 14.917098389759845 | 8.672017415364584 | 0.5576265070151291 |

### Stage 2 oracle vs end-to-end per plate (`primary_evenly_spaced`)
Data: `data/stage2_oracle_per_plate.csv` and `data/e2e_per_plate.csv`. `stew_gray_plate` has one test dish, so R² is undefined.

| plate_type | n_items | oracle_mae_mv_ml | oracle_mae_single_ml | oracle_rmse_ml | oracle_pct_mae | oracle_mape_pct | oracle_bias_ml | oracle_r2 | e2e_mae_ml | e2e_rmse_ml | e2e_pct_mae | e2e_mape_pct | e2e_bias_ml | e2e_r2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stew_gray_plate | 1 | 13.971405029296875 | 18.04819860213842 | 13.971405029296875 | 5.174594455295139 | 5.174594455295138 | -13.971405029296875 |  | 11.94781494140625 | 11.94781494140625 | 4.425116644965278 | 4.425116644965278 | -11.94781494140625 |  |
| stew_pink_plate | 2 | 24.497413635253906 | 25.73456280048077 | 33.20816145813025 | 12.893375597502056 | 15.133835619146174 | 24.497413635253906 | -0.22531331936583032 | 24.21148681640625 | 30.69168867676776 | 12.742887798108553 | 14.676276553760875 | 18.862228393554688 | -0.046644170924038164 |
| stew_black_bowl | 2 | 42.191383361816406 | 39.43278131729517 | 42.33970471154311 | 20.091134934198287 | 21.970228467668807 | -3.5408706665039062 | 0.6341529397835375 | 46.243370056152344 | 46.4164816207037 | 22.020652407691593 | 24.0580449785505 | -4.005058288574219 | 0.5603082110111992 |
| rice_gray_plate | 2 | 15.177490234375 | 29.444201934031952 | 20.60518232519392 | 4.599239464962121 | 5.974113948170731 | 15.177490234375 | 0.9336603845852369 | 23.731521606445312 | 28.65392432021178 | 7.191370183771307 | 8.893706679925687 | 16.058090209960938 | 0.8717113470393087 |
| rice_pink_plate | 2 | 36.884521484375 | 30.257022564227764 | 38.17637809152007 | 9.706453022203947 | 10.091041543570553 | 9.84722900390625 | 0.0891025973833166 | 38.42083740234375 | 39.931690440458205 | 10.110746684827303 | 10.528800387342436 | 10.880218505859375 | 0.0034125616046367657 |
| rice_black_plate | 2 | 40.17558288574219 | 45.108037899702026 | 44.40101887863459 | 11.317065601617518 | 10.652748647362294 | -18.904312133789062 | 0.7271348820123371 | 42.21586608886719 | 47.08786229734076 | 11.89179326446963 | 11.122591551706847 | -20.858749389648438 | 0.6931118649504048 |

### Stage 2 real-input ONNX parity
Data: `data/stage2_onnx_parity_real.csv`. PyTorch fp32 vs ONNX Runtime `CPUExecutionProvider` on 605 real test inputs.

| n | max_abs_diff_ml | mean_abs_diff_ml | runtime_pytorch | runtime_onnx | volume_kind |
|---|---|---|---|---|---|
| 605 | 0.000274658203125 | 5.0467499031508265e-05 | fp32 | CPUExecutionProvider | vol1_visual_ml |

### Official latency benchmark and model sizes
Data: `data/latency_summary.csv`, `data/model_sizes.csv`. Governor `performance` (`logs/eval_meta.json`). Warmup `5`, timed iterations `20` (also stored as `n_warmup` / `n_iters` on every latency summary row). Dummy tensors, not photo decode.

| stage | runtime | device | k_views | imgsz_px | n_warmup | n_iters | mean_ms | std_ms | median_ms | p95_ms | min_ms | max_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1 | pytorch | cpu | 1 | 640 | 5 | 20 | 984.4966685000145 | 271.2055399098862 | 896.0269184999561 | 1577.6815495991286 | 529.2421949998243 | 1605.8758320014022 |
| stage1 | pytorch | cuda | 1 | 640 | 5 | 20 | 35.18222329994387 | 2.608319850303382 | 34.6064325003681 | 40.361588999803644 | 31.966051001290907 | 41.03928100084886 |
| stage1 | onnx | cpu | 1 | 640 | 5 | 20 | 686.052117050167 | 71.1276705445319 | 693.6703629999101 | 796.7841224000949 | 579.0721920002397 | 868.1749580009637 |
| stage2 | pytorch | cpu | 1 | 224 | 5 | 20 | 98.47786189993712 | 6.823910554624193 | 95.94845399988117 | 112.56362735148286 | 91.6708339991601 | 114.52502300016931 |
| stage2 | pytorch | cuda | 1 | 224 | 5 | 20 | 33.62509375001537 | 6.247474796182115 | 33.72032599963859 | 42.108927149729425 | 24.397448998570326 | 45.323578000534326 |
| stage2 | pytorch | cpu | 4 | 224 | 5 | 20 | 354.0871255503589 | 48.420056045090945 | 372.1116685010202 | 407.78783175119315 | 261.90608000069915 | 418.60906799956865 |
| stage2 | pytorch | cuda | 4 | 224 | 5 | 20 | 45.32977230001052 | 6.401970666498305 | 45.83265199926245 | 53.48670610001136 | 36.133226998572354 | 57.70964800103684 |
| stage2 | onnx | cpu | 1 | 224 | 5 | 20 | 33.57580894989951 | 7.004617071998151 | 35.12390200012305 | 43.381661000239546 | 23.388920000797953 | 47.528049999527866 |
| stage2 | onnx | cpu | 4 | 224 | 5 | 20 | 204.44496054969932 | 68.38483034634012 | 187.63674599904334 | 319.77534530024064 | 124.16185899928678 | 359.9850509999669 |

CPU Stage 2 ONNX vs PyTorch median speedup, computed from `median_ms`: K=1 `95.94845399988117` / `35.12390200012305` = 2.731713976412559; K=4 `372.1116685010202` / `187.63674599904334` = 1.983149230817067.

| stage | format | present | size_mb |
|---|---|---|---|
| stage1 | pt | 1 | 5.748318672180176 |
| stage1 | onnx | 1 | 10.977526664733887 |
| stage2 | pt | 1 | 18.021556854248047 |
| stage2 | onnx | 1 | 17.83079433441162 |

Checkpoint paths in `model_sizes.csv` are laptop paths and are omitted from this public table; sizes are the measured `size_mb` values.

## Figures
Generated only from the CSVs by `python -m nutrition_ml.eval_baselines --charts` (redraw: `ml/scripts/report/exp007_figures.py`). PNG 300 dpi files are embedded; SVG copies sit beside them.

| Figure | Source CSV |
|---|---|
| `figures/stage1_mask_map_per_class.{png,svg}` | `data/stage1_test_per_class.csv` |
| `figures/per_dish_true_vs_pred_vol1.{png,svg}` | `data/stage2_oracle_per_dish.csv`, `data/e2e_per_dish.csv` |
| `figures/per_food_mae_comparison.{png,svg}` | oracle/e2e per-image and per-food CSVs |
| `figures/bland_altman_vol1.{png,svg}` | per-dish oracle and e2e CSVs |
| `figures/latency_comparison.{png,svg}` | `data/latency_summary.csv` |

![Stage 1 test mask mAP50 by class](figures/stage1_mask_map_per_class.png)

The committed Stage 1 class chart plots **mask mAP50**, which is 1.0 for every class in `data/stage1_test_per_class.csv`. The stricter mask mAP50-95 values are in the per-class table above.

![Per-dish true vs predicted vol1, primary multi-view](figures/per_dish_true_vs_pred_vol1.png)

![Per-food visual-volume MAE](figures/per_food_mae_comparison.png)

![Bland-Altman style signed error vs true vol1](figures/bland_altman_vol1.png)

A **Bland-Altman** plot (here: signed error `pred - true` against the true volume) shows whether errors grow with portion size and whether the model systematically over- or under-estimates. Points above zero are overestimates.

![Inference latency: median bars, p95 markers](figures/latency_comparison.png)

## Limitations
- Test volume metrics cover 11 dishes. That is a small grouped test set; the bootstrap CIs are wide (primary oracle MAE CI `19.28334371393377` to `40.929424840753725` mL).
- Two segmentation test dishes have no vol1 label.
- vol3 is not reported.
- Per-food and per-plate groups have 1-3 dishes, so those MAE and R² values are descriptive, not precise class-level estimates.
- `/proc/loadavg` at the recorded snapshot was `4.26 9.39 18.25 1/1505 90396`. The governor was `performance`, so the latency rows remain the official measurement, but a quieter machine could still change CPU timings.
- Latency uses dummy inputs. End-to-end photo decode, mask packing and disk I/O are not included.

## Conclusion
Stage 1 is near-perfect on the held-out test split: PyTorch mask mAP50 = `1.0`, mask mAP50-95 = `0.99540502921388`, and ONNX matches those mAP values. End-to-end food and plate accuracy on the 11 volume-test dishes is 1.0 with failure rate 0.0; GHORMEH-9 and GHORMEH-10 are 78/78 food and 78/78 plate.

Stage 1 therefore adds only a small amount of volume error: delta MAE `0.4588865978178731` mL at K=1 and `2.706344604492184` mL on the primary multi-view subset. Most of the remaining error is Stage 2. Oracle primary multi-view MAE is `30.165835293856535` mL (%MAE `10.369505882263184`); K=1 oracle MAE is `32.54558287578307` mL.

The dish-level pattern is regression toward the mean. The two smallest volume-test dishes are ghormeh (`GHORMEH-3` true `140.0` mL, oracle pred `178.6505126953125` mL; the other ghormeh dish is also overpredicted). The largest dish is estamboli `ESTAMBOLI-21` at `440.0` mL, oracle pred `380.92010498046875` mL (underpredicted). Polo is the most accurate food on this split; estamboli and ghormeh have the largest MAE.

ONNX on CPU is faster than PyTorch CPU for Stage 2: median speedup 2.731713976412559 at K=1 and 1.983149230817067 at K=4, from `data/latency_summary.csv`. Real volume (`vol3`) is still not computed. With n=11 volume test dishes the MAE confidence intervals remain wide, so these numbers are the v1 baseline, not a tight estimate of field error.
