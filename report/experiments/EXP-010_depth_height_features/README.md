# EXP-010 - Depth height-feature ablation (Depth Anything V2 Small)

**Question:** does a monocular depth map, converted into height-above-the-plate-rim features, beat the current best visual-volume Ridge model on the same grouped v1 split?
**Status (2026-12-22, Asia/Tehran):** completed on the laptop. Tabular ablation finished `2026-12-22 22:49:04 (Asia/Tehran, UTC+3:30)` (`logs/exp010_meta.json`). Code at run time is git commit `e33d9d7d40c19301812d25f3aa92e329f9d0a620` (`e33d9d7`). Measured CSVs, logs and figures were committed in `05ab853699955edefc2b0756ec250a19d904968d` (`05ab853`). Every number below is copied from those files. No number in this README is estimated or filled in by hand.
**Volume target:** Stage 2 and the Ridge models score `vol1_visual_ml` only. Real volume (`vol3`) is **not** computed in inference: the repository does not implement the class-dependent vol3/vol1 conversion (D-024). All volume errors in this experiment are visual-volume errors. `logs/exp010_meta.json` records `vol3_computed: false`.

## Plain-English Summary
- **Depth Anything V2 Small** looks at one ordinary photo and paints a dense "how close is this pixel?" map. It does not know millimetres. Pixels that the model thinks are nearer the camera get a higher score. The project then uses the empty plate rim as a ruler: it fits a flat sheet across that rim and measures how far the food sits above or below the sheet.
- **Height-above-the-plate-rim** is the everyday idea of a rice mound versus a recessed stew. If the rice piles up toward the camera, the height is positive. If ghormeh sits down inside a bowl, most food pixels sit below the rim. That is the 3D cue a 2D silhouette cannot give.
- Adding those height features to the EXP-009 millimetre-ruler Ridge model improved held-out **visual** volume on the same 11 test dishes. Primary multi-view MAE moved **30.17 mL → 28.02 mL → 25.40 mL** (EXP-007 Stage 2, EXP-009 `geo14_plus_ruler_ridge`, EXP-010 `geo14_plus_ruler_plus_depth_ridge`). R² moved **0.867 → 0.890 → 0.911**.
- Camera angle **A** (the lowest side view) benefited most. On the best EXP-010 model, K=1 MAE at **A** is `26.91474267208215` mL, down from `31.182636723373875` mL on `geo14_plus_ruler_ridge` (a `4.267894051291725` mL drop). Top views barely moved (`33.601456613251656` → `33.418194857510656` mL).
- What remains hard: **ghormeh** is still overpredicted on the two 140–160 mL test bowls. Best-model dish MAE is `37.65504837036133` mL with bias `+37.65504837036133` mL. `GHORMEH-3` (true `140.0` mL) is predicted `183.90587615966797` mL; `GHORMEH-5` (true `160.0` mL) is predicted `191.4042205810547` mL. Putting food/plate ids back on the depth model still hurts (`+2.633107618852097` mL). Real volume (`vol3`) is still not implemented in inference.

## Why this test exists
EXP-009 `geo14_plus_ruler_ridge` was the previous best held-out score on **54 train → 11 test dishes / 429 images**: **28.024979331276633 mL MAE / R² = 0.8898683168664375** (`k1` 32.5621024534141 mL / R² = 0.8497248338002018). That model uses **zero pixels**: 14 scale-free mask-geometry ratios plus verified container millimetres. Both neural Stage 2 nets still lagged behind it (EXP-007 **30.165835293856535 mL**, EXP-009 plate-ruler Stage 2 **29.654556274414062 mL**).

The remaining blind spot was **3D food height inside the container**. A 2D silhouette plus plate width cannot tell a shallow `ghormeh` stew from a deep one, or a tall `estamboli` rice mound from a flat one. After `geo14+ruler`, `ghormeh` dish MAE was **37.150238037109375 mL**, and `ESTAMBOLI-21` still had a **−36.65394592285156 mL** bias. EXP-010 asks whether relative depth, after a plate-rim plane fit, supplies that missing height cue.

Jargon used below, in one line each:

- **Relative monocular depth:** a network predicts a dense map whose shift and scale are unknown. Only differences and ratios are meaningful until a plate ruler supplies millimetres.
- **Disparity / inverse depth:** Depth Anything V2 predicts relative inverse depth. **Higher value = closer to the camera.** The Depth Anything V2 authors state that the model predicts inverse depth (`1 / depth`). `logs/extract_status.json` records `output_kind: disparity`.
- **Depth (distance):** the opposite convention, **higher value = farther from the camera**. The feature code accepts both and always returns positive height when food rises toward the camera.
- **Rim plane:** a robust 2D sheet `z = a x + b y + c` fitted to visible empty-plate pixels (`dish & ~food`). Height is then measured off that sheet.
- **Height-above-plate `H`:** signed offset from the rim plane. Positive = closer to the camera than the rim (a mound). Negative = recessed below the rim (stew in a bowl).
- **Ridge regression:** a linear volume model with L2 penalty `α=1.0`, fit on the train split only.
- **MAE:** mean absolute error in mL. **RMSE:** root mean square error. **bias:** mean signed error `pred - true`; positive means overestimate. **R²:** coefficient of determination.

## Plane-fitting intuition
Fit a flat sheet across the empty plate rim, then measure how high the food sticks up — or dips below — that sheet. The rim is the physical reference: it belongs to the container, not the food. After the sheet is known, a rice mound should show positive centre-minus-rim height, and a recessed stew should show a high fraction of food pixels below the plane. The laptop stats match that picture: median `depth_h_rim_to_center` is `1.1370137929916382` (`polo`) and `1.169884204864502` (`estamboli`), versus `0.14906814694404602` (`ghormeh`) and `0.17263951152563095` (`gheymeh`). Median `depth_h_neg_frac` is `0.9677281975746155` for `ghormeh` and `0.3038559556007385` for `polo`.

## Model cards (verified identifiers)
| backend | identifier | size / licence | loader | output convention |
|---|---|---|---|---|
| Depth Anything V2 Small (used in this run) | `depth-anything/Depth-Anything-V2-Small-hf` | 24.8M params, Apache-2.0 | Hugging Face `transformers`: `AutoImageProcessor` + `AutoModelForDepthEstimation` | relative inverse depth / disparity; higher = closer |
| Depth Anything V2 Base (optional, not run) | `depth-anything/Depth-Anything-V2-Base-hf` | larger V2 backbone, CC-BY-NC-4.0 | same `transformers` API | same disparity convention |
| AnyDepth (optional, not run) | `arXiv:2601.02760` (6 Jan 2026), code `https://github.com/AIGeeksGroup/AnyDepth` | CC BY-NC-SA 4.0 | local clone + downloaded checkpoint | paper trains disparity `d' = 1/d`; adapter caches the same float16 format |

AnyDepth uses a DINOv3 encoder in the paper and a compact Simple Depth Transformer (SDT) decoder with 85–89% fewer decoder parameters than DPT. The project publishes two checkpoints:

- `DAv2 + SDT (ViT-B)`: `https://huggingface.co/AIGeeksGroup/AnyDepth/resolve/main/dav2_sdt_vitb.pth`
- `DA3 + SDT (ViT-L)`: `https://huggingface.co/AIGeeksGroup/AnyDepth/resolve/main/da3_sdt_vitl.pth`

Citations:

- Yang et al., *Depth Anything V2*, arXiv:2406.09414, 2024. Hugging Face model card: `depth-anything/Depth-Anything-V2-Small-hf`.
- Ren, Zhang, Li, Liu, Tang, *AnyDepth: Depth Estimation Made Easy*, arXiv:2601.02760, January 2026.

The AnyDepth adapter never fabricates weights. If the clone or checkpoint is missing, `--backend anydepth` stops with setup instructions. This laptop run used Depth Anything V2 Small only. AnyDepth was not extracted, so H5 stays open.

## Setup
- Code: `python -m nutrition_ml.exp010_depth` (`ml/src/nutrition_ml/exp010_depth.py`).
- Features: `ml/src/nutrition_ml/depth_features.py` (NumPy/OpenCV only).
- Backends: `ml/src/nutrition_ml/depth_backends.py` (lazy `transformers` / AnyDepth import).
- Figures: `ml/scripts/report/exp010_figures.py`, drawn only from the CSVs.
- Depth cache (gitignored): `ml/cache/depth/<backend>/<image_id>.npy` as float16, with a JSON sidecar recording `output_kind`.
- Photos: `ml/cache/v1_640/` is enough; the HDD does not need to be mounted.
- Seed: 42. Ridge scaler statistics are fit on the **train** split only (`54` dishes / `2096` images). Test = **11 dishes / 429 images**.
- Host / device (`logs/exp010_meta.json`): `VivoBook`, `cuda`, GPU `NVIDIA GeForce GTX 1050`. CPU governor `performance`; `power_mode=performance`. `/proc/loadavg` at the tabular snapshot: `2.62 2.42 1.90 2/1792 21972`.
- Software: Python 3.12.16, torch 2.6.0+cu124, scikit-learn 1.9.1, transformers 5.27.1.
- Tabular wall clock: `186.265196931` s. Volume kind `vol1_visual_ml`.
- Privacy (D-019 / D-030): public CSVs keep an allowlist of ids, class names, volumes and errors. Image paths, `source`, and `note` are dropped. Public text may say only `self-cooked` or `other person` if a source is referenced. No photos, masks, or weights are committed. Laptop JSON logs contain local filesystem paths; those paths are provenance for the run and are not copied into the tables below.
- Split: same grouped v1 train/val/test split as EXP-007 / EXP-008 / EXP-009 (`seed=42`, **11 test dishes / 429 images**), with `k1` and `primary_evenly_spaced` from `eval_baselines.py`.
- Qualitative 4-sample preview: saved locally as gitignored `report/private/depth_samples_preview.png`. That file is never committed.

Height features (`DEPTH_FEATURE_NAMES`, 13 values):

`depth_h_mean`, `depth_h_median`, `depth_h_p90`, `depth_h_max`, `depth_h_std`, `depth_h_sum_norm`, `depth_h_neg_frac`, `depth_h_rim_to_center`, `depth_plane_rmse`, `depth_h_vol_proxy_cm3`, `depth_rim_plane_fallback`, `depth_valid_frac`, `depth_h_metric_proxy_mm`.

### Commands (Ali's laptop)

Install the optional depth extra once (`transformers` is not required for `pytest`):

```bash
cd ml
~/.local/bin/uv sync --all-groups --group depth
```

1. Twenty-image speed benchmark:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp010_depth --mode benchmark --limit 20 --backend dav2_small --device auto --seed 42
```

2. Full resumable Depth Anything V2 Small extraction (safe to interrupt; existing `.npy` files are skipped):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp010_depth --mode extract --backend dav2_small --device auto --seed 42
```

3. Fast tabular ablation after the depth cache exists:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp010_depth --mode tabular --charts --backend dav2_small --device auto --seed 42
```

`--mode all` runs benchmark, extract, then tabular.

4. Optional AnyDepth setup (not run in this experiment):

```bash
git clone https://github.com/AIGeeksGroup/AnyDepth /path/to/AnyDepth
# download dav2_sdt_vitb.pth from the Hugging Face link above
cd ml
.venv/bin/python -m nutrition_ml.exp010_depth --mode extract --backend anydepth \
  --anydepth-repo /path/to/AnyDepth --anydepth-checkpoint /path/to/dav2_sdt_vitb.pth \
  --device auto --seed 42
.venv/bin/python -m nutrition_ml.exp010_depth --mode tabular --charts \
  --backend dav2_small --compare-backends dav2_small,anydepth --seed 42
```

Redraw figures from the CSVs (does not re-run models):

```bash
cd ml/scripts/report
../../.venv/bin/python exp010_figures.py
```

## Hypotheses
1. **H1 (pure 3D signal):** `depth_only_ridge` recovers some volume from height features alone. **Partly supported.** Primary MAE `50.003409298983485` mL / R² `0.6729859135589242` is better than predicting the test mean, and far worse than geometry or the ruler.
2. **H2 (main test):** `geo14_plus_ruler_plus_depth_ridge` beats the EXP-009 **28.024979331276633 mL** dish MAE. **Supported.** Primary MAE `25.397233096036043` mL / R² `0.9110579363213467`.
3. **H3 (ghormeh / mounds):** height features reduce `ghormeh` MAE and the `ESTAMBOLI-21` / `ESTAMBOLI-4` dish errors. **Partly supported.** `ESTAMBOLI-21` error moved from `-36.65394592285156` to `-35.187469482421875` mL; `ESTAMBOLI-4` from `+53.620887756347656` to `+46.26383972167969` mL. `ghormeh` dish MAE moved from `37.150238037109375` to `37.65504837036133` mL and remains a same-sign overprediction on both 140–160 mL bowls.
4. **H4 (ids):** adding food/plate ids on top of ruler+depth still hurts or helps, as in EXP-008 / EXP-009. **Ids still hurt.** Primary MAE `28.03034071488814` vs `25.397233096036043` mL (`+2.633107618852097` mL).
5. **H5 (backends):** once both caches exist, AnyDepth and Depth Anything V2 Small can be compared on the same Ridge table. **Open.** AnyDepth was not run.

## Part 1 - Speed benchmark and extraction
Source: `logs/benchmark_status.json`, `logs/extract_status.json`. Backend `dav2_small`, model `depth-anything/Depth-Anything-V2-Small-hf`, `output_kind=disparity`. The benchmark JSON notes: "Timing estimate only. Official numbers need the laptop GTX 1050 and performance governor." The later tabular log records governor `performance` on that laptop. The 20-image row is reported as stored.

| quantity | value | source |
|---|---|---|
| timed images | 20 | `benchmark_status.json` `n_timed` |
| seconds / image | 0.1701442781500191 | `sec_per_image` |
| images / second | 5.87736485101358 | `images_per_sec` |
| timed elapsed (s) | 3.402885563000382 | `elapsed_s` |
| estimated minutes for 2,990 volume-split photos | 8.478856527809285 | `estimate_volume_split_2990_min` |
| estimated minutes for 3,693 annotated cache photos | 10.472380320133675 | `estimate_annotated_cache_3693_min` |
| peak VRAM (MiB) | 278.76318359375 | `peak_vram_mib` |
| extract rows / wrote / skipped / missing | 2990 / 2990 / 0 / 0 | `extract_status.json` |
| extract wall clock (s) | 606.1741325140001 | `wall_clock_s` |
| extract peak VRAM (MiB) | 278.76318359375 | `peak_vram_mib` |

Extraction completed **2,990 / 2,990** depth maps for the volume-split photos. No image was missing.

## Part 2 - Tabular ablation
Source: `data/depth_ablation_summary.csv`. Fit split `train`, eval split `test`, Ridge `α=1.0`, backend `dav2_small`, volume `vol1_visual_ml`. Headline unit is dish-level `primary_evenly_spaced` (n=11). `k1` is image-level (n=429).

### Primary multi-view (dish)

| model | n | MAE (mL) | RMSE (mL) | %MAE | bias (mL) | R² |
|---|---:|---:|---:|---:|---:|---:|
| `geo14_plus_ruler_ridge` | 11 | 28.024979331276633 | 32.12698573127199 | 9.633586645126341 | 7.84977236661044 | 0.8898683168664375 |
| `geo14_plus_ids_ridge` | 11 | 31.491371848366477 | 36.749599677732604 | 10.825159072875975 | 9.227523110129617 | 0.8558955006584602 |
| `depth_only_ridge` | 11 | 50.003409298983485 | 55.36012632731878 | 17.188671946525574 | -0.6753397854891691 | 0.6729859135589242 |
| `ruler_plus_depth_ridge` | 11 | 29.856433868408203 | 35.0599525172574 | 10.263149142265318 | 11.316221410577947 | 0.8688419464444501 |
| `geo14_plus_ruler_plus_depth_ridge` | 11 | 25.397233096036043 | 28.871373366984262 | 8.730298876762388 | 7.562526009299538 | 0.9110579363213467 |
| `geo14_plus_ruler_plus_depth_plus_ids_ridge` | 11 | 28.03034071488814 | 32.477406587521706 | 9.635429620742796 | 8.71793573552912 | 0.8874527208317504 |

`geo14_plus_ruler_plus_depth_ridge` is the new best primary score. Versus EXP-009 `geo14_plus_ruler_ridge` the MAE drop is `2.627746235240590` mL. Versus EXP-007 Stage 2 (`30.165835293856535` mL / R² `0.8671756300839133`) the MAE drop is `4.768602197820492` mL.

### K=1 (image)

| model | n | MAE (mL) | RMSE (mL) | %MAE | bias (mL) | R² |
|---|---:|---:|---:|---:|---:|---:|
| `geo14_plus_ruler_ridge` | 429 | 32.5621024534141 | 37.5281754725998 | 11.193222718361096 | 8.33936909139851 | 0.8497248338002018 |
| `geo14_plus_ids_ridge` | 429 | 35.19978474792623 | 41.282134968117546 | 12.099926007099642 | 9.793433449485086 | 0.8181569887384209 |
| `depth_only_ridge` | 429 | 57.547179251006156 | 67.00760597340049 | 19.781842867533364 | -5.4720012958233175 | 0.5209062343450916 |
| `ruler_plus_depth_ridge` | 429 | 33.334129671394685 | 39.18294520924616 | 11.458607074541922 | 8.349621432644504 | 0.8361801705222529 |
| `geo14_plus_ruler_plus_depth_ridge` | 429 | 29.17116758262083 | 34.117525733119415 | 10.02758885652591 | 7.372468428178267 | 0.8757983483067391 |
| `geo14_plus_ruler_plus_depth_plus_ids_ridge` | 429 | 32.74933170772099 | 37.692156185101744 | 11.257582774529089 | 8.136806710338815 | 0.8484086991325093 |

K=1 MAE on the best model is `3.39093487079327` mL below EXP-009 `geo14_plus_ruler_ridge`.

![Primary dish MAE by model](figures/depth_ablation_mae.png)

## Part 3 - Per-food breakdown
Source: `data/depth_ablation_per_food.csv`. Dish-level `primary_evenly_spaced`. Per-food R² on 2–3 dishes is unstable and is reported as stored.

### Best model `geo14_plus_ruler_plus_depth_ridge`

| food | n dishes | MAE (mL) | RMSE (mL) | %MAE | bias (mL) | R² |
|---|---:|---:|---:|---:|---:|---:|
| estamboli | 3 | 37.67422993977865 | 38.18923473232404 | 10.973076681488926 | 14.215916951497396 | 0.7578273275836733 |
| gheymeh | 3 | 17.522576649983723 | 20.252791479693734 | 6.826977915578073 | 1.2329953511555989 | 0.40458386056780704 |
| ghormeh | 2 | 37.65504837036133 | 38.17034864689894 | 25.103365580240887 | 37.65504837036133 | -13.569755158258195 |
| polo | 3 | 12.823015848795572 | 14.712664985432916 | 3.4971861405806104 | -12.823015848795572 | 0.9538350095080035 |

### All models, dish MAE (mL)

| model | polo | ghormeh | gheymeh | estamboli |
|---|---:|---:|---:|---:|
| `geo14_plus_ruler_ridge` | 15.527706146240234 | 37.150238037109375 | 19.20137659708659 | 43.262349446614586 |
| `geo14_plus_ids_ridge` | 19.222274780273438 | 39.2150936126709 | 19.914374033610027 | 50.18831888834635 |
| `depth_only_ridge` | 45.78279368082682 | 73.23014450073242 | 24.69943364461263 | 64.04351043701172 |
| `ruler_plus_depth_ridge` | 13.335016886393229 | 40.27665710449219 | 20.425423940022785 | 48.86204528808594 |
| `geo14_plus_ruler_plus_depth_ridge` | 12.823015848795572 | 37.65504837036133 | 17.522576649983723 | 37.67422993977865 |
| `geo14_plus_ruler_plus_depth_plus_ids_ridge` | 9.733769734700521 | 47.84202003479004 | 22.41001256306966 | 38.739453633626304 |

`polo`, `gheymeh` and `estamboli` dish MAE all fell versus EXP-009 `geo14_plus_ruler_ridge`. `ghormeh` dish MAE rose by `0.504810333251955` mL and stays a full overprediction (`bias = MAE`). Adding ids on the best depth model raises `ghormeh` dish MAE to `47.84202003479004` mL.

![Per-food dish MAE](figures/depth_per_food_mae.png)

## Part 4 - K=1 by camera angle
Source: `data/depth_ablation_by_angle.csv`. Image-level K=1. Angle labels come from `image_id`.

### Best model `geo14_plus_ruler_plus_depth_ridge`

| angle | n | n dishes | MAE (mL) | RMSE (mL) | %MAE | bias (mL) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 132 | 11 | 26.91474267208215 | 34.06934537851676 | 9.251942793528237 | 6.051539565577651 | 0.8761488927363316 |
| B | 135 | 11 | 30.00706549750434 | 33.888636625374154 | 10.27639229366587 | 10.196755981445312 | 0.8753863181069172 |
| C | 129 | 11 | 29.51884176564771 | 33.538873672381165 | 10.187080224099933 | 5.268528783044149 | 0.8819978422694897 |
| top | 33 | 11 | 33.418194857510656 | 37.33449080911826 | 11.487504482269287 | 9.32677159164891 | 0.8512719852900243 |

### K=1 MAE (mL) versus EXP-009 ruler baseline

| model | A | B | C | top |
|---|---:|---:|---:|---:|
| `geo14_plus_ruler_ridge` | 31.182636723373875 | 33.244295586480035 | 32.99384443889293 | 33.601456613251656 |
| `geo14_plus_ids_ridge` | 35.84787981437914 | 34.88963702166522 | 34.72574443964995 | 35.729257294625945 |
| `depth_only_ridge` | 52.31327091563832 | 57.520575290256076 | 60.03473964957304 | 68.86754723751184 |
| `ruler_plus_depth_ridge` | 33.52769169662938 | 33.613171612774885 | 32.217615999916724 | 35.78289979876894 |
| `geo14_plus_ruler_plus_depth_ridge` | 26.91474267208215 | 30.00706549750434 | 29.51884176564771 | 33.418194857510656 |
| `geo14_plus_ruler_plus_depth_plus_ids_ridge` | 32.52808854074189 | 33.043377007378474 | 32.21271177779796 | 34.5290878758286 |

On the best model versus `geo14_plus_ruler_ridge`, angle **A** MAE fell by `4.267894051291725` mL, **B** by `3.237230088975695` mL, **C** by `3.47500267324522` mL, and **top** by `0.183261755741000` mL. Low side views show the food silhouette against the rim; a top view already sees the mound from above, so the extra height map adds less.

![K=1 error by camera angle](figures/depth_error_by_angle.png)

## Part 5 - Per-dish signed errors
Source: `data/depth_ablation_per_dish.csv`. Dish-level `primary_evenly_spaced`. Signed error is `pred - true` (`err_ml`).

### Best model `geo14_plus_ruler_plus_depth_ridge`

| dish | food | container | true vol1 (mL) | pred (mL) | err (mL) | abs err (mL) |
|---|---|---|---:|---:|---:|---:|
| ESTAMBOLI-14 | estamboli | rice_pink_plate | 340.0 | 371.5713806152344 | 31.571380615234375 | 31.571380615234375 |
| ESTAMBOLI-21 | estamboli | rice_black_plate | 440.0 | 404.8125305175781 | -35.187469482421875 | 35.187469482421875 |
| ESTAMBOLI-4 | estamboli | rice_gray_plate | 250.0 | 296.2638397216797 | 46.26383972167969 | 46.26383972167969 |
| GHEIMEH-11 | gheymeh | stew_pink_plate | 220.0 | 223.1638069152832 | 3.163806915283203 | 3.163806915283203 |
| GHEIMEH-16 | gheymeh | stew_gray_plate | 270.0 | 294.9695510864258 | 24.96955108642578 | 24.96955108642578 |
| GHEIMEH-21 | gheymeh | stew_black_bowl | 280.0 | 255.5656280517578 | -24.434371948242188 | 24.434371948242188 |
| GHORMEH-3 | ghormeh | stew_black_bowl | 140.0 | 183.90587615966797 | 43.90587615966797 | 43.90587615966797 |
| GHORMEH-5 | ghormeh | stew_pink_plate | 160.0 | 191.4042205810547 | 31.404220581054688 | 31.404220581054688 |
| POLO-13 | polo | rice_gray_plate | 410.0 | 407.33121490478516 | -2.6687850952148438 | 2.6687850952148438 |
| POLO-17 | polo | rice_pink_plate | 420.0 | 401.25260162353516 | -18.747398376464844 | 18.747398376464844 |
| POLO-3 | polo | rice_black_plate | 270.0 | 252.94713592529297 | -17.05286407470703 | 17.05286407470703 |

`GHORMEH-3` and `GHORMEH-5` stay overpredicted. `ESTAMBOLI-21` stays underpredicted. `POLO-3` stays in the test split.

### EXP-009 ruler vs EXP-010 best, signed error (mL)

| dish | true vol1 (mL) | `geo14_plus_ruler_ridge` err | `geo14_plus_ruler_plus_depth_ridge` err |
|---|---:|---:|---:|
| ESTAMBOLI-14 | 340.0 | 39.51221466064453 | 31.571380615234375 |
| ESTAMBOLI-21 | 440.0 | -36.65394592285156 | -35.187469482421875 |
| ESTAMBOLI-4 | 250.0 | 53.620887756347656 | 46.26383972167969 |
| GHEIMEH-11 | 220.0 | -0.057159423828125 | 3.163806915283203 |
| GHEIMEH-16 | 270.0 | 28.26451873779297 | 24.96955108642578 |
| GHEIMEH-21 | 280.0 | -29.282451629638672 | -24.434371948242188 |
| GHORMEH-3 | 140.0 | 45.537391662597656 | 43.90587615966797 |
| GHORMEH-5 | 160.0 | 28.763084411621094 | 31.404220581054688 |
| POLO-13 | 410.0 | 1.613037109375 | -2.6687850952148438 |
| POLO-17 | 420.0 | -23.619842529296875 | -18.747398376464844 |
| POLO-3 | 270.0 | -21.350238800048828 | -17.05286407470703 |

## Part 6 - Height-profile stats
Source: `data/depth_feature_stats.csv`. Medians over the volume-split photos, backend `dav2_small`. Rim-plane fallback is `0.0` and `depth_valid_frac` is `1.0` for every food.

| food | n images | n dishes | depth_h_mean | depth_h_median | depth_h_p90 | depth_h_max | depth_h_std | depth_h_sum_norm | depth_h_neg_frac | depth_h_rim_to_center | depth_plane_rmse | depth_h_vol_proxy_cm3 | depth_rim_plane_fallback | depth_valid_frac | depth_h_metric_proxy_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| estamboli | 585 | 15 | 0.5309140086174011 | 0.494801789522171 | 2.1301212310791016 | 3.2460062503814697 | 1.2127646207809448 | 16542.408203125 | 0.36481648683547974 | 1.169884204864502 | 0.7485121488571167 | 165.424072265625 | 0.0 | 1.0 | 53.85684585571289 |
| gheymeh | 770 | 20 | -0.749943733215332 | -0.8126020133495331 | -0.08405628800392151 | 0.9482547044754028 | 0.4793163537979126 | 269.70689392089844 | 0.9210618436336517 | 0.17263951152563095 | 0.6178893744945526 | 2.697068691253662 | 0.0 | 1.0 | -3.9066312313079834 |
| ghormeh | 663 | 17 | -0.8981541395187378 | -0.9422985315322876 | -0.3434840142726898 | 0.6389226913452148 | 0.4151875674724579 | 63.58631134033203 | 0.9677281975746155 | 0.14906814694404602 | 0.575162410736084 | 0.6358631253242493 | 0.0 | 1.0 | -18.051876068115234 |
| polo | 507 | 13 | 0.6359215378761292 | 0.6727046370506287 | 2.001354455947876 | 2.7211344242095947 | 1.0941132307052612 | 17788.11328125 | 0.3038559556007385 | 1.1370137929916382 | 0.6591204404830933 | 177.88113403320312 | 0.0 | 1.0 | 58.362918853759766 |

Rice (`polo`, `estamboli`) sits above the rim. Stews (`ghormeh`, `gheymeh`) sit mostly below it. `depth_h_vol_proxy_cm3` and `depth_h_metric_proxy_mm` are proxies, not ground-truth volume.

![Median height-feature profile by food](figures/depth_height_profile_by_food.png)

## Figures
| Figure | Source CSV |
|---|---|
| `figures/depth_ablation_mae.{png,svg}` | `data/depth_ablation_summary.csv` |
| `figures/depth_per_food_mae.{png,svg}` | `data/depth_ablation_per_food.csv` |
| `figures/depth_error_by_angle.{png,svg}` | `data/depth_ablation_by_angle.csv` |
| `figures/depth_height_profile_by_food.{png,svg}` | `data/depth_feature_stats.csv` |

The MAE chart includes dashed reference lines at EXP-009 **28.02 mL** and EXP-007 **30.17 mL**. The 4-sample qualitative preview is local only: `report/private/depth_samples_preview.png` (gitignored, never committed).

## Limitations
- Test volume metrics cover 11 dishes. Per-food cells have 2–3 dishes, so per-food R² is unstable.
- `vol3` is not reported as an inference target. Every volume error here is `vol1_visual_ml`.
- Relative depth is not metric until combined with the plate ruler; `depth_h_vol_proxy_cm3` is a proxy, not ground truth.
- AnyDepth was not run. Depth Anything V2 Base is CC-BY-NC-4.0; Small is Apache-2.0.
- The 20-image benchmark JSON still carries the "timing estimate only" note. The tabular log records governor `performance` on the GTX 1050 laptop.
- `ghormeh` overprediction on the 140–160 mL test bowls is unresolved.
- The laptop JSON logs contain local filesystem paths. Those paths are provenance for the run; they are not copied into the public tables above.

## Conclusion
Depth Anything V2 Small height-above-rim features improve visual-volume Ridge on the same 11 test dishes. `geo14_plus_ruler_plus_depth_ridge` sets a new primary benchmark of `25.397233096036043` mL (R² `0.9110579363213467`), ahead of EXP-009 `geo14_plus_ruler_ridge` (`28.024979331276633` mL) and EXP-007 Stage 2 (`30.165835293856535` mL). Camera angle **A** gained the most. Food/plate ids still hurt (`+2.633107618852097` mL). `ghormeh` remains overpredicted on the 140–160 mL bowls. Next measurement work is a neural Stage 2 model that sees ruler + depth features, an investigation of the `ghormeh` bias, and the D-024 `vol3` real-volume conversion. Real volume (`vol3`) is still not computed.
