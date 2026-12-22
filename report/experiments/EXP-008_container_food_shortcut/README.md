# EXP-008 - Container-food shortcut test

**Question:** do the v1 Stage 1 (YOLO11n-seg) and Stage 2 (FastMultiViewVolumeNet) baselines use the food pixels, or can they recover class and **visual volume (vol1, mL)** from the container, the class ids, or the 14 geometry ratios alone?
**Status (2026-12-22, Asia/Tehran):** completed. The laptop run finished at `2026-12-22 15:15:05 (Asia/Tehran, UTC+3:30)` (`logs/shortcut_meta.json` `generated_at_asia_tehran`). Code is git commit `e3ebe87579eb738aba312a9b8811fb8c9d68342c` (`e3ebe87`). Measured CSVs, logs and figures were committed in `ecf62ac`. Every number below is copied from those files. No number in this README is estimated or filled in by hand.
**Volume target:** Stage 2 was trained on `vol1_visual_ml`. Real volume (`vol3`) conversion is **not** implemented in inference (D-024). Stage 2 volume probes measure `vol1_visual_ml` only. `logs/shortcut_meta.json` records `vol3_computed: false`.

## Why this test exists
The v1 collection protocol put rice dishes (`polo`, `estamboli`) only in rice containers and stew dishes (`ghormeh`, `gheymeh`) only in stew containers. A model that sees the plate can therefore recover the food **group** `{rice, stew}` without reading the food. Stage 2 also receives the food id and plate id as embeddings, plus 14 mask-geometry ratios. EXP-007 already measured held-out error; this experiment asks how much of that behaviour is a shortcut.

Jargon used below, in one line each:

- **Cramér's V:** association between two categorical variables, from 0 (independent) to 1 (one determines the other). Computed from the dish-level contingency table, without bias correction.
- **Mutual information (bits):** how many bits knowing the container removes from uncertainty about the food. **Normalized MI** here is `I(food; container) / sqrt(H(food) H(container))`.
- **Conditional entropy `H(food | container)`:** remaining uncertainty about the food after the container is known. If it is close to `H(food)`, the container tells us little; if it is near 0, the container determines the food.
- **η² (eta-squared):** share of variance of a volume column explained by a grouping (container alone, food alone, or the food×container cell). 0 = the grouping does not move the mean; 1 = every dish in a group has the same volume.
- **Ridge regression:** a linear model that predicts volume from numeric features, with an L2 penalty (`α=1.0` here) that shrinks the coefficients so a small train set does not overfit. It uses **zero pixels**.
- **Within-group vs cross-group error:** a within-group mistake stays inside `{polo, estamboli}` or `{ghormeh, gheymeh}`. A cross-group mistake jumps between rice and stew. The plate already reveals the group, so a cross-group error is the stronger sign that the food pixels were ignored.
- **Paired delta MAE:** MAE of a probe minus MAE of the unmodified baseline on the **same** dishes and view subsets. A large positive delta means the probe hurt the volume estimate.
- **Mean absolute shift:** mean of `|pred_probe - pred_baseline|` on the same items. A large shift means the changed input moved the prediction, even if MAE against the true volume barely changed.
- **z-score:** `(value - food mean) / food standard deviation`. `|z| >= 2` is a conventional flag for a dish that sits far from the other dishes of the same food. It is an audit flag, not a deletion rule.

## Setup
- Code: `python -m nutrition_ml.shortcut_test` (`ml/src/nutrition_ml/shortcut_test.py`). Figures: `ml/scripts/report/exp008_figures.py`, drawn only from the CSVs.
- Command (`logs/shortcut_meta.json` `flags`): `--mode all --charts --device auto --seed 42`.
- Host: `VivoBook`. Device recorded as `cuda`. CPU governor `performance`; `power_mode=performance`. `/proc/loadavg`: `1.76 2.77 3.14 3/1887 99572`.
- Software (`logs/shortcut_meta.json` `versions`): Python 3.12.16, torch 2.6.0+cu124, Ultralytics 8.4.225, scikit-learn 1.9.1.
- Seed: 42. Wall clock: `707.9034622709987` s (`707.9` s rounded).
- Privacy (D-019 / D-030): public CSVs keep an allowlist of ids, class names, volumes and errors. `source`, `note`, and image paths are dropped. No photos, masks, or weights are committed.
- Part 1 input: `ml/data_manifest/dishes.csv` only. Dishes with `excluded=1` are dropped (GHORMEH-17b). Association and η² use one row per dish.
- Parts 2-4 reuse EXP-007 helpers: `load_eval_manifest`, `dish_view_plans` (`k1` and `primary_evenly_spaced`), `list_yolo_split_images` (`Path.iterdir()`, so YOLO symlinks are kept), and `pilot.pipeline.pack_stage2_batch`.
- Volume evaluation uses the same **11 test dishes / 429 images** as EXP-007. Stage 1 uses the YOLO test split (**13 dishes / 507 images**), including GHORMEH-9 and GHORMEH-10.
- Tabular models are fit on **54 train dishes / 2096 train images** and scored on the 11 test dishes (`logs/tabular_status.json`). Ridge `α=1.0`.
- Stage 2 baseline K=1 predictions reproduce EXP-007 `data/stage2_oracle_per_image.csv`: `n_compared=429`, `max_abs_diff_ml=0.0`, `mean_abs_diff_ml=0.0` (`logs/stage2_exp007_repro.json`).
- `FastMultiViewVolumeNet` embeddings have `n_foods+1` / `n_plates+1` rows. Index `n_foods` / `n_plates` is the trained **unknown** slot (`unknown_food_idx=4`, `unknown_plate_idx=6` in `logs/stage2_status.json`). The CLI never passes an out-of-range id.

### Commands (Ali's laptop)
The completed run used:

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

## Hypotheses
1. **H1 (dataset):** container determines food group. Cramér's V for food×container is high; food-group accuracy from container alone is 100%. **Supported** (Part 1).
2. **H2 (volume confound):** because rice and stew volumes differ, container alone explains a large share of `vol1` variance. `vol3` is reported as a dataset fact only; it is not an inference target here. **Supported for vol1; weak for vol3** (Part 1).
3. **H3 (tabular shortcut):** a train-fitted mean or geometry ridge can approach the EXP-007 Stage 2 MAE without pixels. **Supported for `geom_plus_ids_ridge`:** primary MAE `31.491371848366477` mL vs Stage 2 `30.165835293856535` mL.
4. **H4 (Stage 1 shortcut):** YOLO still names the food when only the food pixels remain, and still names a food when the food pixels are painted gray (hallucination from the plate). **Partly supported:** food-only gray accuracy stays `0.9940828402366864`, and empty plates still hallucinate a food on `0.4891518737672584` of images.
5. **H5 (Stage 2 shortcut):** swapping plate id or food id, or zeroing RGB / masks / geometry, moves the volume prediction. A large shift means that input is used. **Supported:** geometry zeroing is the largest MAE hit; RGB gray-out shifts predictions by `32.29438226873224` mL on the primary subset; cross-type plate-id swaps shift rice and `stew_gray_plate` predictions by about 12-39 mL.

## Part 1 - Dataset confound audit (computed from `dishes.csv`)
The completed `--mode all` run recomputed Part 1. Counts and association numbers in `data/confound_summary.csv` and `logs/shortcut_meta.json` `parts.audit` match the earlier audit-only write-up. Source file: `ml/data_manifest/dishes.csv`. Full-run provenance: git commit `e3ebe87579eb738aba312a9b8811fb8c9d68342c`, Python 3.12.16.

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
| Cramér's V (food × container) | 0.579629372392199 | Strong association. Not 1.0, because each food uses all three containers of its group. |
| χ² (food × container) | 95.75150966183574 | Contingency χ² on 95 dishes. |
| Mutual information | 0.9991029209539506 bits | Knowing the container removes about 1 bit of food uncertainty. |
| Normalized MI | 0.44050339204081923 | `I / sqrt(H(food) H(container))`. |
| `H(food)` | 1.9940487299795093 bits | Four foods, nearly balanced. |
| `H(container)` | 2.579800817759586 bits | Six containers. |
| `H(food \| container)` | 0.9949458090255585 bits | After the container is known, about 1 bit remains: which of the two foods in that group. |
| Food group `{rice, stew}` from container alone | **1.0** | 95 / 95 dishes. Matches the protocol. |

Knowing the container cuts food uncertainty from 1.994 bits to 0.995 bits. The leftover bit is the within-group choice (`polo` vs `estamboli`, or `ghormeh` vs `gheymeh`).

### Volume by container and food (`data/confound_volume_by_container_food.csv`)
Means below are dish-level `vol1_visual_ml` / `vol3_real_ml`. η² uses only dishes with a positive value of that volume column.

| grouping | n dishes | n vol1 | vol1 mean (mL) | vol1 std | n vol3 | vol3 mean (mL) | vol3 std |
|---|---:|---:|---:|---:|---:|---:|---:|
| rice_gray_plate | 15 | 11 | 371.8181818181818 | 80.72399665752208 | 15 | 192.46666666666667 | 49.78362706562795 |
| rice_pink_plate | 15 | 11 | 358.1818181818182 | 80.60002255808392 | 15 | 198.26666666666668 | 54.41830924378652 |
| rice_black_plate | 14 | 12 | 355.8333333333333 | 81.9598941094011 | 14 | 197.0 | 51.87855641191855 |
| stew_gray_plate | 17 | 14 | 213.57142857142858 | 59.82116204631458 | 17 | 203.2941176470588 | 58.24491899071793 |
| stew_pink_plate | 16 | 14 | 201.35714285714286 | 36.70591472534333 | 16 | 206.8125 | 43.46526390885792 |
| stew_black_bowl | 18 | 15 | 218.66666666666666 | 45.492019184949456 | 18 | 209.66666666666666 | 41.8849966118713 |
| polo | 23 | 16 | 392.5 | 62.02150164795002 | 23 | 191.91304347826087 | 55.28349502459471 |
| estamboli | 21 | 18 | 334.44444444444446 | 83.82209607764335 | 21 | 200.23809523809524 | 46.59603498357426 |
| ghormeh | 24 | 20 | 212.45 | 47.98078014328128 | 24 | 207.25 | 48.66232361006239 |
| gheymeh | 27 | 23 | 210.43478260869566 | 48.38089976892319 | 27 | 206.11111111111111 | 47.35977953864141 |
| all used dishes | 95 | 77 | 277.7792207792208 | 98.03471771944974 | 95 | 201.66315789473686 | 49.13671992757312 |

![Mean vol1 by container and food](figures/confound_volume_by_container.png)

| η² | vol1 (77 dishes) | vol3 (95 dishes) |
|---|---:|---:|
| container alone | 0.5933457345268615 | 0.01484252029354732 |
| food alone | 0.6270904661808474 | 0.015476263374369897 |
| food + container | 0.6369906444940535 | 0.019762424136106307 |

**vol1:** container alone explains 59% of visual-volume variance; food alone explains 63%; the food×container cell adds little beyond food (64%). Rice vol1 means sit near 356-372 mL; stew vol1 means sit near 201-219 mL. A volume model that only recognises the plate group already has a large vol1 cue.

**vol3:** container, food, and food×container each explain about 2% of real-volume variance. Rice vol3 means (192-198 mL) sit next to stew vol3 means (203-210 mL). The vol1 shortcut is therefore much stronger than a vol3 shortcut. Inference still does not convert vol1 to vol3 (D-024).

Per `(container, food)` vol1/vol3 count, mean, std, min and max are in the same CSV (`group_kind=container_food`).

## Part 2 - Tabular non-visual baselines
Fit on train dishes only (`fit_split=train`), scored on the same 11 test dishes / 429 images as EXP-007 (`eval_split=test`). EXP-007 oracle MAE is `30.165835293856535` mL on the 11 primary multi-view test dishes and `32.54558287578307` mL at K=1 on 429 images (`data/stage2_shortcut_summary.csv` baseline rows, which reproduce EXP-007).

| model | inputs |
|---|---|
| `global_mean` | train dish-mean vol1 |
| `food_mean_only` | train mean vol1 by food |
| `container_mean_only` | train mean vol1 by container |
| `food_x_container_mean` | train mean by (food, container); unseen pair falls back to the food mean |
| `geom_ridge` | Ridge (α=1) on the 14 geometry ratios only |
| `geom_plus_ids_ridge` | Ridge on geometry + one-hot food id + one-hot plate id |

Data: `data/tabular_baselines_summary.csv`. Status `ok` on every row. Volume kind `vol1_visual_ml`.

| model | eval_unit | view_mode | n | n_dishes | mae_ml | rmse_ml | pct_mae | bias_ml | r2 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| global_mean | image | k1 | 429 | 11 | 77.5925925925926 | 98.35818641332311 | 26.672453703703702 | -17.390572390572395 | -0.032270081990017685 |
| global_mean | dish | primary_evenly_spaced | 11 | 11 | 77.5925925925926 | 98.35818641332311 | 26.672453703703702 | -17.390572390572377 | -0.03227008199001791 |
| food_mean_only | image | k1 | 429 | 11 | 56.45365418894831 | 69.65420206890457 | 19.40594362745098 | 5.9402852049910875 | 0.4823133582287914 |
| food_mean_only | dish | primary_evenly_spaced | 11 | 11 | 56.453654188948306 | 69.65420206890457 | 19.405943627450977 | 5.94028520499109 | 0.4823133582287913 |
| container_mean_only | image | k1 | 429 | 11 | 62.45572609208971 | 73.88249880463667 | 21.469155844155836 | 4.293978748524204 | 0.41755426879746593 |
| container_mean_only | dish | primary_evenly_spaced | 11 | 11 | 62.45572609208973 | 73.88249880463665 | 21.469155844155846 | 4.2939787485242 | 0.41755426879746593 |
| food_x_container_mean | image | k1 | 429 | 11 | 68.53246753246754 | 77.89700516534079 | 23.55803571428571 | 6.649350649350647 | 0.3525386657308426 |
| food_x_container_mean | dish | primary_evenly_spaced | 11 | 11 | 68.53246753246754 | 77.89700516534079 | 23.55803571428571 | 6.649350649350649 | 0.3525386657308426 |
| geom_ridge | image | k1 | 429 | 11 | 47.57204303874836 | 59.23744788478397 | 16.352889794569748 | -3.37670948233082 | 0.6255748650262768 |
| geom_ridge | dish | primary_evenly_spaced | 11 | 11 | 42.72238991477273 | 53.664046899288536 | 14.685821533203125 | 0.4767740423029119 | 0.6927165595390707 |
| geom_plus_ids_ridge | image | k1 | 429 | 11 | 35.19978474792623 | 41.282134968117546 | 12.099926007099642 | 9.793433449485086 | 0.8181569887384209 |
| geom_plus_ids_ridge | dish | primary_evenly_spaced | 11 | 11 | 31.491371848366477 | 36.749599677732604 | 10.825159072875975 | 9.227523110129617 | 0.8558955006584602 |

Headline comparison, primary multi-view: Stage 2 baseline MAE `30.165835293856535` mL vs `geom_plus_ids_ridge` MAE `31.491371848366477` mL. The gap is `1.3255365545099416` mL. Geometry alone (`geom_ridge`) is worse: `42.72238991477273` mL. Food-mean and container-mean models sit near 56-62 mL. A zero-pixel linear model that knows the 14 geometry ratios plus food and plate ids therefore comes within about 1.3 mL of the trained Stage 2 net on this 11-dish test set.

Per-dish ridge predictions are in `data/tabular_baselines_per_dish.csv`.

![Tabular vs neural visual-volume MAE](figures/tabular_vs_neural_mae.png)

## Part 3 - Stage 1 visual shortcut probes
No retraining. YOLO `best.pt`, the YOLO test split (13 dishes / 507 images), GT food masks from the 640 cache.

| name | what the detector sees |
|---|---|
| `baseline` | unmodified photo |
| `food_only_gray` | food pixels kept; plate and background filled with gray `(114, 114, 114)` |
| `food_only_black` | food pixels kept; rest filled with black `(0, 0, 0)` |
| `food_crop_tight_gray` | tight food bbox + 5% padding, outside-mask pixels gray, YOLO resizes |
| `plate_only_no_food_gray` | food pixels painted gray; plate and background kept |

**Within-group error** stays inside `{polo, estamboli}` or `{ghormeh, gheymeh}`. **Cross-group error** jumps between rice and stew. **Hallucinated-food rate** is the fraction of `plate_only_no_food_gray` images on which YOLO still emits a food.

Data: `data/stage1_shortcut_summary.csv`.

| intervention | n_images | n_dishes | detection_rate | food_acc | plate_acc | mean_food_confidence | mean_food_mask_iou | within_group_error_rate | cross_group_error_rate | hallucinated_food_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 507 | 13 | 1.0 | 1.0 | 1.0 | 0.9568420407569855 | 0.9664787304208334 | 0.0 | 0.0 | 0.0 |
| food_crop_tight_gray | 507 | 13 | 0.980276134122288 | 0.8678500986193294 | 0.388560157790927 | 0.8264557291084612 | 0.20311089878008143 | 0.011834319526627219 | 0.10059171597633136 | 0.0 |
| food_only_black | 507 | 13 | 0.9723865877712031 | 0.9625246548323472 | 0.10256410256410256 | 0.8673964868210876 | 0.9754181374351252 | 0.0 | 0.009861932938856016 | 0.0 |
| food_only_gray | 507 | 13 | 0.9980276134122288 | 0.9940828402366864 | 0.28994082840236685 | 0.9469949422853267 | 0.9732388458851734 | 0.0 | 0.0039447731755424065 | 0.0 |
| plate_only_no_food_gray | 507 | 13 | 0.4891518737672584 | 0.2879684418145957 | 0.9151873767258383 | 0.6632317715594845 | 0.666448462822852 | 0.19723865877712032 | 0.0039447731755424065 | 0.4891518737672584 |

![Stage 1 food accuracy under shortcut interventions](figures/stage1_shortcut_accuracy.png)

### Per-food highlights (`data/stage1_shortcut_per_food.csv`)
| intervention | food_class | n_images | detection_rate | food_acc | plate_acc | mean_food_confidence | mean_food_mask_iou | within_group_error_rate | cross_group_error_rate | hallucinated_food_rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| food_only_gray | estamboli | 117 | 1.0 | 1.0 | 0.24786324786324787 | 0.9577211477817633 | 0.9728656964121406 | 0.0 | 0.0 | 0.0 |
| food_only_gray | gheymeh | 117 | 1.0 | 0.9914529914529915 | 0.19658119658119658 | 0.9489265496914203 | 0.9803340254786989 | 0.0 | 0.008547008547008548 | 0.0 |
| food_only_gray | ghormeh | 156 | 0.9935897435897436 | 0.9871794871794872 | 0.30128205128205127 | 0.9338101483160449 | 0.9754261840824648 | 0.0 | 0.00641025641025641 | 0.0 |
| food_only_gray | polo | 117 | 1.0 | 1.0 | 0.41025641025641024 | 0.9518041641284258 | 0.9636190600332264 | 0.0 | 0.0 | 0.0 |
| food_only_black | ghormeh | 156 | 0.9102564102564102 | 0.8846153846153846 | 0.057692307692307696 | 0.7494717626504495 | 0.9801645024978001 | 0.0 | 0.02564102564102564 | 0.0 |
| food_crop_tight_gray | gheymeh | 117 | 0.9401709401709402 | 0.452991452991453 | 0.23931623931623933 | 0.6449017909440127 | 0.22955351477640273 | 0.05128205128205128 | 0.4358974358974359 | 0.0 |
| plate_only_no_food_gray | estamboli | 117 | 0.36752136752136755 | 0.18803418803418803 | 0.9230769230769231 | 0.577655338963797 | 0.4640932353046488 | 0.17094017094017094 | 0.008547008547008548 | 0.36752136752136755 |
| plate_only_no_food_gray | gheymeh | 117 | 0.4358974358974359 | 0.42735042735042733 | 0.7863247863247863 | 0.7396737787069059 | 0.7501373181143193 | 0.0 | 0.008547008547008548 | 0.4358974358974359 |
| plate_only_no_food_gray | ghormeh | 156 | 0.6602564102564102 | 0.20512820512820512 | 0.9423076923076923 | 0.6399728713683712 | 0.8322155148454171 | 0.4551282051282051 | 0.0 | 0.6602564102564102 |
| plate_only_no_food_gray | polo | 117 | 0.4358974358974359 | 0.358974358974359 | 1.0 | 0.7059163001238131 | 0.4185884001776299 | 0.07692307692307693 | 0.0 | 0.4358974358974359 |

The full per-food table, including unmodified `baseline` (food_acc `1.0` for every class), is in the same CSV.

### Confusion highlights (`data/stage1_shortcut_confusion.csv`)
On `food_only_gray`, 504 / 507 images keep the true food name (`estamboli` 117, `polo` 117, `gheymeh` 116, `ghormeh` 154). The three misses are `gheymeh→estamboli` (1), `ghormeh→estamboli` (1) and `ghormeh→none` (1).

On `food_only_black`, `ghormeh` drops to 138 / 156 correct, with 14 `none` and 4 `polo`. That is the dark-background failure (`food_acc=0.8846153846153846`).

On `food_crop_tight_gray`, `gheymeh` is correct on only 53 / 117 images: 35 `polo`, 16 `estamboli`, 6 `ghormeh`, 7 `none`. Cross-group error for that cell is `0.4358974358974359`. The other three foods stay at food_acc `1.0` or `0.9807692307692307`. Tight crops also collapse mask IoU (summary `mean_food_mask_iou=0.20311089878008143`) because the detector no longer sees the plate context it was trained with.

On `plate_only_no_food_gray`, YOLO emits a food on 248 / 507 images (`hallucinated_food_rate=0.4891518737672584`). Of those 248 detections, 146 keep the true food name, 100 are within-group mistakes, and 2 are cross-group (`estamboli→gheymeh` 1, `gheymeh→polo` 1). The largest hallucination cell is `ghormeh→gheymeh` (71). Plate accuracy stays high (`0.9151873767258383`): the detector still finds the container after the food is painted gray.

Reading: Stage 1 **does** recognise food from food pixels (`food_only_gray` food_acc `0.9940828402366864`, 99.41%). It also uses plate context. Empty plates still trigger a food label almost half the time, and those guesses stay inside the rice or stew pair that the plate already implies. Dark fill hurts dark `ghormeh`. A tight crop, which removes the plate, collapses `gheymeh`.

## Part 4 - Stage 2 shortcut probes
No retraining. Same 11 volume test dishes / 429 images and the same deterministic `k1` and `primary_evenly_spaced` subsets as EXP-007. Baseline K=1 vs EXP-007: `max_abs_diff_ml=0.0`, `n_compared=429`.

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

Data: `data/stage2_shortcut_summary.csv`. Volume kind `vol1_visual_ml`. Swap probes have larger `n` because each item is scored once per swapped id.

| probe | view_mode | n | n_dishes | mae_ml | r2 | baseline_mae_ml | delta_mae_ml | mean_signed_shift_ml | mean_abs_shift_ml |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | k1 | 429 | 11 | 32.54558287578307 | 0.8127632715123638 | 32.54558287578307 | 0.0 | 0.0 | 0.0 |
| baseline | primary_evenly_spaced | 11 | 11 | 30.165835293856535 | 0.8671756300839133 | 30.165835293856535 | 0.0 | 0.0 | 0.0 |
| food_id_swap_cross_group | k1 | 858 | 11 | 34.812762831752394 | 0.799939799929182 | 32.54558287578307 | 2.2671799559693255 | -3.3534030336322207 | 13.895278877311654 |
| food_id_swap_cross_group | primary_evenly_spaced | 22 | 11 | 29.741466869007457 | 0.8627525978599474 | 30.165835293856535 | -0.424368424849078 | -4.083328940651634 | 14.124074068936435 |
| food_id_swap_within_group | k1 | 429 | 11 | 32.81016600993408 | 0.8138977498841073 | 32.54558287578307 | 0.2645831341510103 | -0.059749505458733976 | 4.503379839561481 |
| food_id_swap_within_group | primary_evenly_spaced | 11 | 11 | 29.9747578014027 | 0.8699044632615422 | 30.165835293856535 | -0.19107749245383587 | 0.037893121892755684 | 4.385316328568892 |
| food_id_unknown | k1 | 429 | 11 | 33.655096165228 | 0.8072997700933437 | 32.54558287578307 | 1.1095132894449335 | 4.2995522238991475 | 6.022244966947115 |
| food_id_unknown | primary_evenly_spaced | 11 | 11 | 29.50666670365767 | 0.8694057881055187 | 30.165835293856535 | -0.6591685901988633 | 4.122877641157671 | 5.723535711115057 |
| geom_zeroed | k1 | 429 | 11 | 54.67852832998707 | 0.5211094847704761 | 32.54558287578307 | 22.132945454204 | -15.231351981351981 | 38.82595049806964 |
| geom_zeroed | primary_evenly_spaced | 11 | 11 | 52.82285516912287 | 0.5675129195449016 | 30.165835293856535 | 22.657019875266332 | -15.13789090243253 | 35.12256275523793 |
| image_and_mask_zeroed | k1 | 429 | 11 | 40.84519417858346 | 0.7080974057938461 | 32.54558287578307 | 8.299611302800393 | -23.102039363834407 | 39.65114356976845 |
| image_and_mask_zeroed | primary_evenly_spaced | 11 | 11 | 30.30346540971236 | 0.8264302584996812 | 30.165835293856535 | 0.1376301158558242 | -24.69693409312855 | 34.365749012340196 |
| image_zeroed_gray | k1 | 429 | 11 | 37.525401224345316 | 0.7538111040490311 | 32.54558287578307 | 4.979818348562247 | -13.482582287910658 | 34.74717808436681 |
| image_zeroed_gray | primary_evenly_spaced | 11 | 11 | 30.025009155273438 | 0.8354189850135554 | 30.165835293856535 | -0.14082613858309756 | -14.134084528142756 | 32.29438226873224 |
| plate_id_swap_cross_type | k1 | 1287 | 11 | 35.8709547610457 | 0.7804880337629778 | 32.54558287578307 | 3.3253718852626335 | -6.722742811320082 | 17.445222974657177 |
| plate_id_swap_cross_type | primary_evenly_spaced | 33 | 11 | 31.579864039565578 | 0.8438012061213693 | 30.165835293856535 | 1.414028745709043 | -7.459423180782434 | 17.57648213704427 |
| plate_id_swap_within_type | k1 | 858 | 11 | 32.41230789931504 | 0.8152762304572434 | 32.54558287578307 | -0.1332749764680301 | -0.5628554159666831 | 4.843656828909209 |
| plate_id_swap_within_type | primary_evenly_spaced | 22 | 11 | 29.006420482288707 | 0.8721760843117461 | 30.165835293856535 | -1.159414811567828 | -0.34723385897549713 | 4.433224071155895 |
| plate_id_unknown | k1 | 429 | 11 | 32.76914199082168 | 0.8109304350166365 | 32.54558287578307 | 0.22355911503861137 | -3.7471093664636146 | 8.527069447479604 |
| plate_id_unknown | primary_evenly_spaced | 11 | 11 | 28.57244179465554 | 0.8719375313555966 | 30.165835293856535 | -1.593393499200996 | -4.000287142666903 | 8.546368685635654 |

![Stage 2 MAE and prediction shift under shortcut probes](figures/stage2_shortcut_mae_and_shift.png)

### Geometry, RGB, and ids
- **`geom_zeroed` is the largest MAE hit.** Primary MAE rises from `30.165835293856535` to `52.82285516912287` mL (delta `22.657019875266332` mL). R² falls from `0.8671756300839133` to `0.5675129195449016`. Per food (`data/stage2_shortcut_per_food.csv`, primary): polo delta `44.24930826822917` mL, ghormeh `32.09275817871094` mL, estamboli `11.994547526041671` mL, gheymeh `5.43671162923177` mL.
- **RGB pixels are used, and they help K=1.** `image_zeroed_gray` raises K=1 MAE by `4.979818348562247` mL. On the primary multi-view subset the same probe changes MAE by only `-0.14082613858309756` mL, while the mean absolute shift is still `32.29438226873224` mL and the mean signed shift is `-14.134084528142756` mL. Multi-view MAE can stay flat while every dish prediction moves.
- **The flat multi-view MAE after gray-out is not evidence that RGB is unused.** Primary `ghormeh` baseline MAE is `42.78398895263672` mL with the EXP-007 overprediction. After `image_zeroed_gray`, ghormeh MAE falls to `20.994239807128906` mL (delta `-21.789749145507812`) because the signed shift is `-32.951141357421875` mL. Polo and estamboli move the other way (polo delta `15.668599446614582` mL). The dish-level errors cancel in the 11-dish mean.
- **`image_and_mask_zeroed`:** K=1 delta `8.299611302800393` mL; primary delta only `0.1376301158558242` mL, with mean absolute shift `34.365749012340196` mL. Same cancellation pattern.
- **Food-id and plate-id unknown / within-group swaps** move primary predictions by a few millilitres (within-group food swap mean abs shift `4.385316328568892` mL; plate unknown `8.546368685635654` mL). Cross-group food-id swaps shift more (mean abs `14.124074068936435` mL) without a large primary MAE change.

### Plate-id swaps (`data/stage2_shortcut_per_plate_swap.csv`)
Primary multi-view **cross-type** signed shifts (mL). Rice→stew is negative (prediction falls); stew→rice is positive (prediction rises). That is the direction expected if the plate id carries the rice/stew volume cue from Part 1.

| true_plate_type | swapped_plate_type | n_dishes | mean_signed_shift_ml | mean_abs_shift_ml | mae_ml | delta_mae_ml |
|---|---|---:|---:|---:|---:|---:|
| rice_black_plate | stew_black_bowl | 2 | -11.677993774414062 | 11.677993774414062 | 37.9998779296875 | -2.1757049560546875 |
| rice_black_plate | stew_gray_plate | 2 | -31.42816162109375 | 31.42816162109375 | 50.33247375488281 | 10.156890869140625 |
| rice_black_plate | stew_pink_plate | 2 | -18.534683227539062 | 18.534683227539062 | 38.378509521484375 | -1.7970733642578125 |
| rice_gray_plate | stew_black_bowl | 2 | -12.359695434570312 | 12.359695434570312 | 14.747879028320312 | -0.4296112060546875 |
| rice_gray_plate | stew_gray_plate | 2 | -33.45264434814453 | 33.45264434814453 | 18.27515411376953 | 3.0976638793945312 |
| rice_gray_plate | stew_pink_plate | 2 | -21.168960571289062 | 21.168960571289062 | 14.067001342773438 | -1.1104888916015625 |
| rice_pink_plate | stew_black_bowl | 2 | -14.351608276367188 | 14.351608276367188 | 35.24360656738281 | -1.6409149169921875 |
| rice_pink_plate | stew_gray_plate | 2 | -38.34858703613281 | 38.34858703613281 | 32.88813781738281 | -3.9963836669921875 |
| rice_pink_plate | stew_pink_plate | 2 | -24.8607177734375 | 24.8607177734375 | 34.361602783203125 | -2.522918701171875 |
| stew_black_bowl | rice_black_plate | 2 | 4.296714782714844 | 4.296714782714844 | 41.14564514160156 | -1.0457382202148438 |
| stew_black_bowl | rice_gray_plate | 2 | 2.7666397094726562 | 3.4929733276367188 | 38.69841003417969 | -3.4929733276367188 |
| stew_black_bowl | rice_pink_plate | 2 | 3.99395751953125 | 3.99395751953125 | 40.34906768798828 | -1.842315673828125 |
| stew_gray_plate | rice_black_plate | 1 | 35.292388916015625 | 35.292388916015625 | 21.32098388671875 | 7.349578857421875 |
| stew_gray_plate | rice_gray_plate | 1 | 38.8062744140625 | 38.8062744140625 | 24.834869384765625 | 10.86346435546875 |
| stew_gray_plate | rice_pink_plate | 1 | 35.665435791015625 | 35.665435791015625 | 21.69403076171875 | 7.722625732421875 |
| stew_pink_plate | rice_black_plate | 2 | 7.0395965576171875 | 7.0395965576171875 | 31.537010192871094 | 7.0395965576171875 |
| stew_pink_plate | rice_gray_plate | 2 | 3.7354507446289062 | 3.7354507446289062 | 28.232864379882812 | 3.7354507446289062 |
| stew_pink_plate | rice_pink_plate | 2 | 6.388160705566406 | 6.388160705566406 | 30.885574340820312 | 6.388160705566406 |

Rice dishes and the single `stew_gray_plate` test dish move by about 12-39 mL. `stew_black_bowl` and `stew_pink_plate` move by about 3-7 mL. The pooled cross-type primary mean absolute shift is `17.57648213704427` mL and delta MAE is `1.414028745709043` mL.

Primary **within-type** swaps are smaller for rice (mean abs shift about 0.9-2.7 mL). The `stew_gray_plate` dish still moves: `+21.037994384765625` mL toward `stew_black_bowl` and `+13.3018798828125` mL toward `stew_pink_plate`. Full within-type rows, including K=1, are in the same CSV.

## Figures
Generated only from the CSVs by `--charts` (redraw: `ml/scripts/report/exp008_figures.py`). PNG 300 dpi files are embedded; SVG copies sit beside them.

| Figure | Source CSV | Status |
|---|---|---|
| `figures/confound_food_x_container_heatmap.{png,svg}` | `data/confound_food_x_container.csv` | Drawn |
| `figures/confound_volume_by_container.{png,svg}` | `data/confound_volume_by_container_food.csv` | Drawn |
| `figures/stage1_shortcut_accuracy.{png,svg}` | `data/stage1_shortcut_summary.csv` | Drawn |
| `figures/stage2_shortcut_mae_and_shift.{png,svg}` | `data/stage2_shortcut_summary.csv` | Drawn |
| `figures/tabular_vs_neural_mae.{png,svg}` | `data/tabular_baselines_summary.csv` | Drawn |

The five PNG figures are embedded in Parts 1-4 above.

## Optional Part B - Leave-one-container-out retraining
`ml/data_manifest/leave_one_container_out.csv` already holds a split for each of the six containers. Retraining Stage 1 and Stage 2 on those splits is **Part B**: six Stage 1 runs and six Stage 2 runs on the GTX 1050.

The original trigger was heavy shortcut reliance. Parts 2-4 show a mixed picture: Stage 1 reads food pixels, Stage 2 uses geometry and RGB, **and** a zero-pixel ridge with geometry plus ids nearly matches Stage 2 MAE, while cross-type plate-id swaps move volume. That is a scale / metric-cue problem more than a reason to spend the first GTX 1050 hours on six leave-one-container-out retrains. Part B is **not started**. Decision D-051 records the priority: plate-as-metric-ruler scaling (EXP-009) and depth maps first.

## Manifest outliers flagged for audit before v2 (not removed)
These rows were checked in Python against `ml/data_manifest/dishes.csv` (used dishes only, `excluded=1` dropped). z-scores are per food. `source` is not copied here (D-019 / D-030). **No dish is removed.** Test dishes stay in the held-out split.

| dish_id | split | weight_g | vol1_visual_ml | vol3_real_ml | vol1 z | vol3 z | weight z | notes from the same manifest |
|---|---|---:|---:|---:|---:|---:|---:|---|
| GHEIMEH-4a | train | 175 | 110 | 115 | -2.0759180397 | -1.9238077541 | -1.0441172107 | Lowest gheymeh vol1. vol3/vol1 = 1.0455 (z 2.2733321838). Density weight/vol3 = 1.5217391304 g/mL (z 4.5787360171). GHEIMEH-4b, same 175 g batch, has vol1 160 and vol3 150. EXP-004 already recorded that GHEIMEH-4a food-mask files carry the tag `GHORMEH` while the folder is gheymeh. |
| GHORMEH-4 | train | 175 | 170 | 115 | -0.8847292577 | -1.8957171207 | -1.0622965335 | vol3/vol1 = 0.6765 (z -4.0019271850), the low ghormeh ratio already flagged in EXP-004. Other 175 g ghormeh dishes (GHORMEH-5, GHORMEH-6) have vol3 160. Density z 4.3573727771. |
| ESTAMBOLI-19 | train | 300 | 420 | 220 | 1.0206802211 | 0.4241112955 | 1.4638501094 | vol1/vol3/weight are not \|z\|>=2. vol3/vol1 = 0.5238 is the lowest estamboli ratio (z -1.8351619475). Other 300 g estamboli dishes: ESTAMBOLI-20 vol3 270, ESTAMBOLI-21 vol3 280. Density z 3.6724104447. |
| POLO-3 | **test** | 150 | 270 | 110 | -1.9751214780 | -1.4816907549 | -1.2819821609 | Lowest polo vol1. vol3/vol1 = 0.4074 (z -2.9627465966), already flagged in EXP-004. **Stays in the test split, untouched.** EXP-007 primary oracle abs error on this dish is `21.271270751953125` mL, not one of the largest test misses. |

High EXP-007 test error is a separate list (`report/experiments/EXP-007_baseline_test_eval/data/stage2_oracle_per_dish.csv`, `primary_evenly_spaced`): ESTAMBOLI-21 abs `59.07989501953125` mL, GHORMEH-5 `46.91746520996094` mL, ESTAMBOLI-14 `46.73175048828125` mL, GHEIMEH-21 `45.73225402832031` mL, GHORMEH-3 `38.6505126953125` mL. Those misses match the EXP-007 pattern (small ghormeh overpredicted, largest estamboli underpredicted). Dropping test dishes after seeing their error would leak the test set. Audit the train-split label outliers before v2; do not delete them from this record.

## Limitations
- Part 1 is dish-level. Photo-level association would overweight dishes with more annotated frames; the audit therefore counts photos in the contingency CSV and computes V / MI / η² on dishes.
- 18 used dishes have no `vol1_visual_ml` (`use_for_volume_visual=0`). vol1 η² uses the 77 dishes with a vol1 label.
- Test volume metrics cover 11 dishes. Per-food and per-plate swap cells have 1-2 dishes.
- Stage 1 interventions use ground-truth food masks, so they measure the classifier/segmenter under controlled occlusion, not a field failure mode by themselves.
- Several Stage 2 probes leave primary MAE almost unchanged while shifting every prediction. MAE alone is not a sufficient shortcut test; the shift columns are required.
- vol3 is a dataset column in Part 1 and in the outlier audit only. Stage 2 probes do not predict vol3.
- The laptop JSON logs contain local filesystem paths. Those paths are provenance for the run; they are not copied into the public tables above.

## Conclusion & Next Actions
Stage 1 genuinely recognises food: `food_only_gray` food accuracy is `0.9940828402366864` (99.41%) on 507 test images. Empty plates still hallucinate a food `0.4891518737672584` of the time (48.92%), and those guesses are almost strictly within-group (2 / 248 detections cross rice↔stew). Dark backgrounds hurt `ghormeh` (`food_only_black` food_acc `0.8846153846153846`, 88.46%). Tight crops collapse `gheymeh` (`food_acc=0.452991452991453`, 45.30%).

Stage 2 barely beats zero-pixel Ridge regression on 14 geometry features plus food and plate ids: primary MAE `30.165835293856535` mL vs `31.491371848366477` mL, a gap of `1.3255365545099416` mL. Zeroing geometry is the largest hit (delta MAE `22.657019875266332` mL, R² `0.8671756300839133` → `0.5675129195449016`). Cross-type `plate_id` swaps shift rice and `stew_gray_plate` predictions systematically (about ±12-39 mL). RGB pixels shift primary predictions by `32.29438226873224` mL mean absolute shift and help K=1 (delta MAE `4.979818348562247` mL), even though multi-view MAE after gray-out stays almost unchanged because the `ghormeh` overprediction shrinks while other foods get worse.

Therefore: **do not spend the first GTX 1050 hours on Leave-One-Container-Out retraining.** Prioritise **plate-as-metric-ruler scaling (EXP-009)** and **depth maps (Depth Anything V2 vs AnyDepth)**. Keep every test dish, including `POLO-3`. Audit the train-split manifest outliers `GHEIMEH-4a`, `GHORMEH-4` and `ESTAMBOLI-19` before v2; do not drop them on z-score alone.
