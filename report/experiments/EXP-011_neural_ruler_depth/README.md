# EXP-011 - Neural Stage 2 with plate-ruler + depth height features

**Question:** does the opt-in neural Stage 2 net, given the same 48-d vector as the EXP-010 Ridge winner (`geo14 + metric21 + depth13`), beat the committed visual-volume baselines on the grouped v1 split?
**Status (2026-12-22, Asia/Tehran):** completed on the laptop. Results, diagnostics and figures were committed in `12d8566ca16b01122d2b2de4821067ced97e6aa6` (`12d8566`). Export metadata in `logs/exp011_meta.json` is stamped `2026-12-22 23:22:33 (Asia/Tehran, UTC+3:30)` on host `VivoBook`. Every number below is copied from the committed CSVs and JSONs, plus the `vol3` ratio/eval tables rewritten after `GHORMEH-4` was excluded from real-volume fitting only (D-055). No number in this README is estimated or filled in by hand.
**Volume target:** Stage 2 is trained and scored on `vol1_visual_ml`. Real volume (`vol3`) is **not** the training target. The diagnostic evaluates the class-dependent `vol3 / vol1` conversion separately. `logs/eval_status.json` records `vol3_computed: false`.

## Plain-English Summary
- The neural net that sees the plate as a millimetre ruler **and** a depth-height map is the new all-time best visual-volume model on the same 11 test dishes. Multi-view (several photos of one plate) MAE is **24.82 mL** (`24.819595336914062` mL) with **R² 0.917** (`0.9167272370816515`). Single-view (`k1`, one photo at a time) MAE is **28.21 mL** (`28.211139207675462` mL). The previous best was EXP-010 Ridge at **25.40 mL** / R² **0.911**. ONNX export kept `n_geo=48` and matched PyTorch within max abs diff **1.53e-05** (`1.52587890625e-05` mL, `data/onnx_parity.csv`). The committed EXP-011 logs do not record the ONNX file size, so that size is not stated here.
- Neural + depth helped the foods whose 3D shape is the hard part. `estamboli` dish MAE fell from EXP-010 Ridge `37.67422993977865` mL to **25.24 mL** (`25.244598388671875` mL). `ESTAMBOLI-4` (true `250.0` mL) is now **+0.78 mL** (`0.781829833984375` mL); EXP-010 Ridge had overpredicted the same dish by `+46.26383972167969` mL. `ghormeh` dish MAE fell from `37.65504837036133` mL to **23.57 mL** (`23.568038940429688` mL).
- EXP-010 Ridge is still stronger on the two foods it already fitted well: `polo` **12.82 mL** (`12.823015848795572` mL) versus EXP-011 **20.98 mL** (`20.979909261067707` mL), and `gheymeh` **17.52 mL** (`17.522576649983723` mL) versus EXP-011 **29.07 mL** (`29.068649291992188` mL). EXP-011 `gheymeh` is underpredicted on every test dish (bias `-29.068649291992188` mL).
- `ghormeh` still looks biased (`+23.568038940429688` mL, about **+24 mL**) because the volume test set has only two `ghormeh` dishes with a visual-volume label: `GHORMEH-3` true `140.0` mL and `GHORMEH-5` true `160.0` mL. The train-split `ghormeh` mean `vol1` is `211.33333333333334` mL (`ghormeh_train_test_distribution.csv`). `GHORMEH-9` and `GHORMEH-10` are test dishes with `vol3` only (`use_for_volume_visual=0`), so they never enter the 11-dish volume MAE.
- Train-only `vol1 → vol3` conversion ratios, after Ali's 2026-12-22 rule that `GHORMEH-4` stays out of **vol3 only**: `polo` median `0.5538684719535784`, `estamboli` `0.5954545454545455`, `gheymeh` `0.9565217391304348`, `ghormeh` `0.9713949843260188` (`n_train=14`). Raw `GHORMEH-4` `vol3=115` is kept. Oracle `vol1` converted with the median ratio scores test MAE `13.475219397510669` mL on `vol3`.
- A later simple ensemble of this neural net and the EXP-010 Ridge model is a natural next check: Ridge is better on `polo` / `gheymeh`, the net is better on `estamboli` / `ghormeh`. That ensemble has **not** been measured.

## Why this test exists
EXP-010 `geo14_plus_ruler_plus_depth_ridge` was the previous best held-out Ridge score on **54 train → 11 test dishes / 429 images**: **25.397233096036043 mL MAE** / R² `0.9110579363213467` (`data/depth_ablation_summary.csv` in EXP-010, dish / `primary_evenly_spaced`). EXP-009 Ridge was **28.024979331276633 mL**. Neural Stage 2 still sat behind those zero-pixel models: EXP-007 v1 **30.165835293856535 mL**, EXP-009 plate-ruler Stage 2 **29.654556274414062 mL**.

EXP-009 and EXP-010 both showed that concatenating food/plate one-hot ids **hurts** generalisation. EXP-011 therefore trains the neural net on the 48 geometric/depth features only. The Stage 2 graph still receives `food_idx` / `plate_idx` as the existing class-embedding inputs; those ids are not appended to `geo`.

Jargon used below, in one line each:

- **n_geo:** width of the Stage 2 `geo` input. v1 = 14, EXP-009 plate-ruler = 35, EXP-011 ruler+depth = 48.
- **MAE:** mean absolute error in mL on `vol1_visual_ml` unless a table says `vol3_real_ml`.
- **primary_evenly_spaced:** one K=min(4, n) subset per dish, evenly spaced on sorted `image_id` (EXP-007 protocol).
- **k1:** every test photo scored alone.
- **Ridge:** zero-pixel linear model with L2 penalty, fit on train only.
- **R²:** coefficient of determination. **bias:** mean signed error `pred - true`; positive means overestimate.

## Setup
- Code: `python -m nutrition_ml.exp011_neural_ruler_depth` (`ml/src/nutrition_ml/exp011_neural_ruler_depth.py`).
- Config: `ml/configs/volume_v3_ruler_depth.yaml` (`use_plate_ruler: true`, `use_depth_features: true`, `target: vol1_visual_ml`, seed 42, fp32).
- Features, in order: 14 `FEATURE_NAMES`, then 21 `METRIC_FEATURE_NAMES`, then 13 `DEPTH_FEATURE_NAMES`. Same order as EXP-010 `geo14_plus_ruler_plus_depth_ridge`.
- Depth cache (gitignored): `ml/cache/depth/dav2_small/<image_id>.npy`.
- Photos: `ml/cache/v1_640/`.
- Checkpoints (gitignored): `ml/runs/volume/exp011_ruler_depth/`. Never commit `*.pt` / `*.onnx`.
- Diagnostic: `ml/scripts/experiments/diagnose_ghormeh_and_vol3.py`.
- Split: same grouped v1 train/val/test split as EXP-007 / EXP-008 / EXP-009 / EXP-010 (`seed=42`).
- Privacy: public CSVs drop `source`, `note`, and image paths. Cooker labels, if kept, are only `self-cooked` or `other person`.
- Provenance (`logs/exp011_meta.json`): host `VivoBook`; export device `cpu`; CPU governor `performance`; `power_mode=performance`; `/proc/loadavg` `2.26 2.89 2.41 4/1761 27072`; seed 42; Python 3.12.16, torch 2.6.0+cu124; git commit at export `ddb26f6baf910084e4da04bfd1368eb04a63b274`. Train wall clock `707.8665057210001` s (`logs/train_status.json`). Export wall clock `3.08709142600037` s.

Backward compatibility:

| checkpoint | `n_geo` | config flag |
|---|---:|---|
| v1 Stage 2 | 14 | `use_plate_ruler: false` |
| EXP-009 plate-ruler Stage 2 | 35 | `use_plate_ruler: true` |
| EXP-011 ruler+depth Stage 2 | 48 | `use_plate_ruler: true` and `use_depth_features: true` |

## Commands (Ali's laptop / VivoBook)

CPU smoke (also runs on a machine with no cache; writes a tiny checkpoint under the gitignored run dir):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode smoke --device cpu --seed 42
```

Train (~6-7 min on the GTX 1050 after the EXP-010 depth cache exists). Stage 2 stays fp32. Checkpoints land in `ml/runs/volume/exp011_ruler_depth/`:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode train --device auto --seed 42
```

Equivalent trainer call:

```bash
cd ml
.venv/bin/python -m nutrition_ml.train_volume --config configs/volume_v3_ruler_depth.yaml --run-name exp011_ruler_depth
```

Oracle eval on the held-out test split (`k1` and `primary_evenly_spaced`, `vol1_visual_ml`):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode eval --charts --device auto --seed 42 \
  --manifest runs/queue/jobs/job_bdea80829d/manifest_with_splits.csv
```

ONNX export with the `n_geo=48` width guard (PyTorch vs ONNX Runtime max abs diff):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode export --device cpu --seed 42 \
  --ckpt runs/volume/exp011_ruler_depth/best.pt
```

Redraw figures from the CSVs (does not re-run models):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode figures --charts --seed 42
```

Read-only `ghormeh` bias + `vol3` conversion diagnostic:

```bash
cd ml
.venv/bin/python scripts/experiments/diagnose_ghormeh_and_vol3.py \
  --manifest data_manifest/dishes.csv \
  --splits data_manifest/splits.csv
```

If a stripped dishes table without `vol3_real_ml` is used, pass that file with `--manifest`. The script records `missing_vol3` and still writes the `ghormeh` / outlier tables. When `use_for_volume_real` is present, `fit_vol3_ratios_train_only` and `evaluate_vol3_conversion` keep only rows with `use_for_volume_real == 1`.

`--mode all` runs train, eval, then export. Missing laptop files write a status JSON under `logs/` and do not invent metrics.

## Hypotheses
1. **H1 (neural 48-d):** EXP-011 Stage 2 primary MAE beats EXP-009 neural **29.654556274414062 mL** and EXP-007 **30.165835293856535 mL**. **Supported.** Primary MAE `24.819595336914062` mL.
2. **H2 (vs Ridge):** the neural net may or may not beat EXP-010 Ridge **25.397233096036043 mL**. **Supported on this one seed.** Primary MAE `24.819595336914062` mL. One seed is not a replacement test.
3. **H3 (ghormeh):** depth height features reduce the `GHORMEH-3` / `GHORMEH-5` overprediction. **Supported, with remaining same-sign bias.** Dish MAE `23.568038940429688` mL vs EXP-010 `37.65504837036133` mL. `GHORMEH-3` error `+23.539794921875` mL (EXP-010 `+43.90587615966797`); `GHORMEH-5` error `+23.596282958984375` mL (EXP-010 `+31.404220581054688`).
4. **H4 (vol3):** a train-only class ratio converts oracle `vol1` and EXP-010 Ridge `vol1` predictions into `vol3` with reported MAE/RMSE/R² on val and test. **Measured** after excluding `GHORMEH-4` from vol3 fitting (`data/diagnostics/vol3_conversion_eval.csv`). Inference still does not emit `vol3`.

## Neural Stage 2
Source: `data/neural_stage2_oracle_summary.csv`, `logs/eval_status.json`. Fit split `train`, eval split `test`, volume `vol1_visual_ml`, `n_geo=48`. Headline unit is dish-level `primary_evenly_spaced` (n=11). `k1` is image-level (n=429). `logs/eval_status.json`: `n_test_images=429`, `n_test_dishes=11`, `k1_mae_ml=28.211139207675462`, `primary_mae_ml=24.819595336914062`.

### Held-out summary

| eval_unit | view_mode | n | n_dishes | MAE (mL) | RMSE (mL) | %MAE | bias (mL) | R² |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| image | k1 | 429 | 11 | 28.211139207675462 | 33.558374195919924 | 9.69757910263844 | -1.254633372202342 | 0.8798360653267376 |
| dish | primary_evenly_spaced | 11 | 11 | 24.819595336914062 | 27.936071227267018 | 8.531735897064209 | -1.913517345081676 | 0.9167272370816515 |

### Comparison vs committed baselines
Source: `data/comparison_vs_baselines.csv`. Dish / `primary_evenly_spaced`, `vol1_visual_ml`.

| model | n_geo | dish MAE (mL) | source |
|---|---:|---:|---|
| EXP-007 v1 Stage 2 | 14 | 30.165835293856535 | committed EXP-007 |
| EXP-009 plate-ruler Stage 2 | 35 | 29.654556274414062 | committed EXP-009 |
| EXP-009 `geo14_plus_ruler_ridge` | 35 | 28.024979331276633 | committed EXP-009 |
| EXP-010 `geo14_plus_ruler_plus_depth_ridge` | 48 | 25.397233096036043 | committed EXP-010 |
| EXP-011 neural ruler+depth | 48 | 24.819595336914062 | this experiment |

### Per food
Source: `data/neural_stage2_oracle_per_food.csv`. EXP-010 Ridge dish MAE is from EXP-010 `data/depth_ablation_per_food.csv` (`geo14_plus_ruler_plus_depth_ridge`, `primary_evenly_spaced`).

| food_class | eval_unit | view_mode | n | n_dishes | MAE (mL) | RMSE (mL) | %MAE | bias (mL) | R² |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| estamboli | image | k1 | 117 | 3 | 36.88091349805522 | 43.717073512639 | 10.742013640210258 | -2.413191184019431 | 0.6826449695832963 |
| gheymeh | image | k1 | 117 | 3 | 28.728703947148773 | 32.14940421579268 | 11.19300153785017 | -27.8004888550848 | -0.5003641488506214 |
| ghormeh | image | k1 | 78 | 2 | 24.824395791078224 | 28.98028812585428 | 16.549597194052147 | 24.27411064734826 | -7.398570998575305 |
| polo | image | k1 | 117 | 3 | 21.281629122220554 | 24.991964987921193 | 5.804080669696515 | 9.430617242796808 | 0.866791828776841 |
| estamboli | dish | primary_evenly_spaced | 3 | 3 | 25.244598388671875 | 32.11548508906685 | 7.352795647185983 | -7.693471272786458 | 0.8287335896207625 |
| gheymeh | dish | primary_evenly_spaced | 3 | 3 | 29.068649291992188 | 30.352671450981894 | 11.325447776100852 | -29.068649291992188 | -0.3373487061131071 |
| ghormeh | dish | primary_evenly_spaced | 2 | 2 | 23.568038940429688 | 23.568055864287878 | 15.712025960286459 | 23.568038940429688 | -4.554532572221942 |
| polo | dish | primary_evenly_spaced | 3 | 3 | 20.979909261067707 | 23.20697579872576 | 5.721793434836647 | 14.033864339192709 | 0.8851404376420903 |

| food_class | EXP-010 Ridge dish MAE (mL) | EXP-011 dish MAE (mL) |
|---|---:|---:|
| polo | 12.823015848795572 | 20.979909261067707 |
| ghormeh | 37.65504837036133 | 23.568038940429688 |
| gheymeh | 17.522576649983723 | 29.068649291992188 |
| estamboli | 37.67422993977865 | 25.244598388671875 |

### Per dish
Source: `data/neural_stage2_oracle_per_dish.csv`. Dish / `primary_evenly_spaced`.

| dish_id | food_class | plate_type | n_images | true_vol1_ml | pred_ml | err_ml | abs_err_ml |
|---|---|---|---:|---:|---:|---:|---:|
| ESTAMBOLI-14 | estamboli | rice_pink_plate | 39 | 340.0 | 365.54486083984375 | 25.54486083984375 | 25.54486083984375 |
| ESTAMBOLI-21 | estamboli | rice_black_plate | 39 | 440.0 | 390.5928955078125 | -49.4071044921875 | 49.4071044921875 |
| ESTAMBOLI-4 | estamboli | rice_gray_plate | 39 | 250.0 | 250.78182983398438 | 0.781829833984375 | 0.781829833984375 |
| GHEIMEH-11 | gheymeh | stew_pink_plate | 39 | 220.0 | 190.1464080810547 | -29.853591918945312 | 29.853591918945312 |
| GHEIMEH-16 | gheymeh | stew_gray_plate | 39 | 270.0 | 252.00021362304688 | -17.999786376953125 | 17.999786376953125 |
| GHEIMEH-21 | gheymeh | stew_black_bowl | 39 | 280.0 | 240.64743041992188 | -39.352569580078125 | 39.352569580078125 |
| GHORMEH-3 | ghormeh | stew_black_bowl | 39 | 140.0 | 163.539794921875 | 23.539794921875 | 23.539794921875 |
| GHORMEH-5 | ghormeh | stew_pink_plate | 39 | 160.0 | 183.59628295898438 | 23.596282958984375 | 23.596282958984375 |
| POLO-13 | polo | rice_gray_plate | 39 | 410.0 | 428.2626953125 | 18.2626953125 | 18.2626953125 |
| POLO-17 | polo | rice_pink_plate | 39 | 420.0 | 409.5809326171875 | -10.4190673828125 | 10.4190673828125 |
| POLO-3 | polo | rice_black_plate | 39 | 270.0 | 304.2579650878906 | 34.257965087890625 | 34.257965087890625 |

### K=1 by camera angle
Source: `data/neural_stage2_oracle_by_angle.csv`.

| camera_angle | n | n_dishes | MAE (mL) | RMSE (mL) | %MAE | bias (mL) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 132 | 11 | 28.58164538759174 | 35.17490328055611 | 9.82494060198466 | 9.481484615441525 | 0.8679804829661607 |
| B | 135 | 11 | 27.997614768699364 | 33.03561047976252 | 9.588224235855947 | -3.9362491183810766 | 0.8815807769346142 |
| C | 129 | 11 | 28.530687435652858 | 33.3492176135321 | 9.846063882287904 | -8.422986407612646 | 0.8833286291962374 |
| top | 33 | 11 | 26.353480483546402 | 29.645371525722382 | 9.059008916219074 | -5.207115404533617 | 0.906225207759549 |

### Training curve
Source: `data/training_curve.csv` (60 epochs). First epoch: `train_loss=0.6859182027670053`, `val_mae_ml=88.7131118774414`. Lowest validation multi-view MAE is epoch 51: `val_mae_ml=30.905271530151367`, `train_loss=0.10047888698486182`. Last epoch: `train_loss=0.10807615862442897`, `val_mae_ml=33.15725326538086`. `logs/train_status.json` notes that headline test metrics come from `--mode eval`, not the trainer packing. The figure uses a dual y-axis so the ~0.09–0.69 train loss and the ~31–89 mL validation MAE are both readable.

### ONNX parity
Source: `data/onnx_parity.csv`, `logs/export_status.json`.

| n_geo | onnx_geo_dim | max_abs_diff | status | volume_kind |
|---:|---:|---:|---|---|
| 48 | 48 | 1.52587890625e-05 | ok | vol1_visual_ml |

## Diagnostic: ghormeh bias and vol3
The committed `ml/data_manifest/dishes.csv` contains `vol3_real_ml` and `ratio_vol3_over_vol1`. `data/diagnostics/diagnostic_status.json`: `vol3_present=true`, `n_vol3=95`, `n_dishes=96`, `n_ghormeh_rows=25`. Those counts did not change after the `GHORMEH-4` vol3 flag, because the raw `vol3=115` value is still present.

### Why ghormeh looks biased
Only two test dishes have `vol1`: `GHORMEH-3` `140.0` mL and `GHORMEH-5` `160.0` mL. Train `ghormeh` dishes with `vol1` have mean `211.33333333333334` mL (n=15). `GHORMEH-9` and `GHORMEH-10` are test dishes with `vol3` only. EXP-011 still overpredicts both labelled test bowls, but by about 24 mL rather than the EXP-010 Ridge errors of `+43.90587615966797` / `+31.404220581054688` mL.

`data/diagnostics/ghormeh_bias_breakdown.csv` keeps the EXP-010 Ridge predictions on those two test dishes. Depth-stat columns were not present in the committed breakdown and were not added or dropped in this documentation pass.

### GHORMEH-4 vol3 rule (D-055)
`GHORMEH-4` (`ghormeh`, `175` g, `vol1_visual_ml=170.0`, `vol3_real_ml=115.0`, `ratio_vol3_over_vol1=0.6765`) stays in segmentation and vol1: `excluded=0`, `exclude_reason` empty, `use_for_segmentation=1`, `use_for_volume_visual=1`. Only `use_for_volume_real` is `0`. Loaders in `ml/src/nutrition_ml/data/v1_manifest.py` filter on `excluded` and the `use_for_*` flags; they do not drop a dish because `exclude_reason` is non-empty. Other `ghormeh` dishes with both volumes have `ratio_vol3_over_vol1` from `0.9333` to `1.0262`.

### Train-only vol3 / vol1 ratios
Source: `data/diagnostics/vol3_ratios_train_only.csv`. Fit split `train`. `ghormeh` `n_train` moved from 15 to 14 after `GHORMEH-4` was excluded from vol3 fitting.

Before (`12d8566`, `GHORMEH-4` still in the fit):

| food_class | median_ratio | ratio_of_means | ols_zero_intercept_slope | n_train |
|---|---:|---:|---:|---:|
| estamboli | 0.5954545454545455 | 0.5950617283950618 | 0.5891667239128942 | 12 |
| gheymeh | 0.9565217391304348 | 0.9588068181818181 | 0.9607702349869451 | 17 |
| ghormeh | 0.9655172413793104 | 0.9577287066246056 | 0.9615406684837182 | 15 |
| polo | 0.5538684719535784 | 0.5528535980148883 | 0.5528153221407358 | 10 |

After (current CSV, `use_for_volume_real == 1`):

| food_class | median_ratio | ratio_of_means | ols_zero_intercept_slope | n_train | fit_split | status | volume_kind |
|---|---:|---:|---:|---:|---|---|---|
| estamboli | 0.5954545454545455 | 0.5950617283950618 | 0.5891667239128942 | 12 | train | ok | vol3_real_ml |
| gheymeh | 0.9565217391304348 | 0.9588068181818181 | 0.9607702349869451 | 17 | train | ok | vol3_real_ml |
| ghormeh | 0.9713949843260188 | 0.9736666666666667 | 0.9738700987728225 | 14 | train | ok | vol3_real_ml |
| polo | 0.5538684719535784 | 0.5528535980148883 | 0.5528153221407358 | 10 | train | ok | vol3_real_ml |

`ghormeh` before → after: median `0.9655172413793104` → `0.9713949843260188`; ratio of means `0.9577287066246056` → `0.9736666666666667`; OLS zero-intercept slope `0.9615406684837182` → `0.9738700987728225`; `n_train` `15` → `14`.

### vol3 conversion eval
Source: `data/diagnostics/vol3_conversion_eval.csv`. Ratios fit on train. `exp010_ridge` rows use EXP-010 `geo14_plus_ruler_plus_depth_ridge` dish predictions; val `n=0` because that per-dish CSV is test-only. `GHORMEH-4` is a train dish, so val/test `n` is unchanged.

| eval_split | estimator | vol1_source | n | mae_ml | rmse_ml | r2 | bias_ml |
|---|---|---|---:|---:|---:|---:|---:|
| val | median_ratio | oracle | 12 | 10.477394251375278 | 13.313524886181606 | 0.930186781148793 | -7.876694601200366 |
| test | median_ratio | oracle | 11 | 13.475219397510669 | 17.304929091161767 | 0.8984651859980761 | -4.86238769133105 |
| val | median_ratio | exp010_ridge | 0 |  |  |  |  |
| test | median_ratio | exp010_ridge | 11 | 21.742245790570987 | 24.33470946405203 | 0.7992166664368576 | 2.4814318844525967 |
| val | ratio_of_means | oracle | 12 | 10.558473301912144 | 13.386443717961978 | 0.9294199460081412 | -7.752521188182253 |
| test | ratio_of_means | oracle | 11 | 13.458088458778825 | 17.32798067869523 | 0.8981945003991665 | -4.778746539700842 |
| val | ratio_of_means | exp010_ridge | 0 |  |  |  |  |
| test | ratio_of_means | exp010_ridge | 11 | 21.849989426849856 | 24.496626763782864 | 0.796535849302844 | 2.583420450818923 |
| val | ols_zero_intercept_slope | oracle | 12 | 10.808276468885722 | 13.962563448339354 | 0.9232140303742795 | -8.1147685727654 |
| test | ols_zero_intercept_slope | oracle | 11 | 13.968992271981977 | 17.976434377397073 | 0.8904323273351404 | -5.191573585737739 |
| val | ols_zero_intercept_slope | exp010_ridge | 0 |  |  |  |  |
| test | ols_zero_intercept_slope | exp010_ridge | 11 | 22.08336491157083 | 24.855278671770236 | 0.7905344517050631 | 2.1499249408688543 |

### Outlier audit
Source: `data/diagnostics/manifest_outlier_audit.csv`. All four named dishes remain `removed=0`, `status=audited_kept`. `GHORMEH-4` `vol1=170.0`, `vol3=115.0`, `z_vol1=-0.90771306585588`.

## Figures

| Figure | Source CSV |
|---|---|
| `figures/comparison_primary_mae.{png,svg}` | `data/comparison_vs_baselines.csv` |
| `figures/per_food_mae.{png,svg}` | `data/neural_stage2_oracle_per_food.csv` |
| `figures/error_by_angle.{png,svg}` | `data/neural_stage2_oracle_by_angle.csv` |
| `figures/training_curve.{png,svg}` | `data/training_curve.csv` |

`training_curve.{png,svg}` was redrawn from the committed CSV with a dual y-axis. The other three PNG/SVG pairs were left unchanged.

## Limitations
- Test volume metrics still cover 11 dishes. `ghormeh` volume MAE is two dishes.
- Headline EXP-011 numbers are `vol1_visual_ml`. `vol3` conversion is a separate diagnostic, not a Stage 2 training target, and is not wired into pilot inference.
- Depth maps are relative; millimetre scale still comes from the plate ruler.
- One training seed. Official timings need the laptop GTX 1050 and the `performance` CPU governor.
- Pilot inference (`n_geo=14` default checkpoint) is unchanged. EXP-011 eval uses this experiment script so the 48-d depth cache is read.
- A neural + Ridge ensemble has not been measured.
- Rebuilding `dishes.csv` with `python -m nutrition_ml.data.build_v1 manifest` would currently reset `use_for_volume_real` from `vol3` presence; D-055 must be re-applied until an override is added.

## Conclusion
EXP-011 neural Stage 2 with plate-ruler + depth features is the new best held-out visual-volume model: primary MAE `24.819595336914062` mL, R² `0.9167272370816515`, K=1 MAE `28.211139207675462` mL. It beats EXP-010 Ridge overall and on `estamboli` / `ghormeh`. EXP-010 Ridge remains better on `polo` and `gheymeh`. `ghormeh` is still overpredicted on the two small labelled test bowls. `GHORMEH-4` is excluded from vol3 fitting only; raw `vol3=115` is kept.
