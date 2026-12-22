# EXP-010 - Depth height-feature ablation (Depth Anything V2 vs AnyDepth)

**Question:** does a monocular depth map, converted into height-above-plate features, beat the current best visual-volume Ridge model on the same grouped v1 split?
**Status (2026-12-22, Asia/Tehran):** scaffold only. Depth extraction, the 20-image speed benchmark, and the Ridge ablation need Ali's laptop (`ml/cache/v1_640/`, `manifest_with_splits.csv`, GTX 1050). Those sections are marked *Pending laptop run*. No ablation MAE, timing, or per-food height number in this README is estimated or filled in by hand.
**Volume target:** Stage 2 and the Ridge models score `vol1_visual_ml` only. Real volume (`vol3`) is **not** computed in inference. `logs/exp010_meta.json` records `vol3_computed: false`.

This README is the full record for EXP-010. `report/README.md`, `report/decisions.md`, `report/journal.md`, `report/experiments/EXP-009_plate_metric_ruler/README.md`, `ml/src/nutrition_ml/eval_baselines.py`, and `ml/scripts/report/exp009_figures.py` are left unchanged so this experiment can merge without colliding with other documentation edits.

## Why this test exists
EXP-009 `geo14_plus_ruler_ridge` is the current best held-out score on **54 train → 11 test dishes / 429 images**: **28.02 mL MAE / R² = 0.890** (`k1` 32.56 mL / R² = 0.850). That model uses **zero pixels**: 14 scale-free mask-geometry ratios plus verified container millimetres. Both neural Stage 2 nets still lag behind it (EXP-007 **30.17 mL**, EXP-009 plate-ruler Stage 2 **29.65 mL**).

The remaining blind spot is **3D food height inside the container**. A 2D silhouette plus plate width cannot tell a shallow `ghormeh` stew from a deep one, or a tall `estamboli` rice mound from a flat one. After `geo14+ruler`, `ghormeh` dish MAE is **37.15 mL**, and `ESTAMBOLI-21` still has a **−36.65 mL** bias (`data/tabular_ablation_per_food.csv` and `data/tabular_ablation_per_dish.csv` in EXP-009). EXP-010 asks whether relative depth, after a plate-rim plane fit, supplies that missing height cue.

Jargon used below, in one line each:

- **Relative monocular depth:** a network predicts a dense map whose shift and scale are unknown. Only differences and ratios are meaningful until a plate ruler supplies millimetres.
- **Disparity / inverse depth:** Depth Anything V2 predicts relative inverse depth. **Higher value = closer to the camera.** The Depth Anything V2 authors state that the model predicts inverse depth (`1 / depth`).
- **Depth (distance):** the opposite convention, **higher value = farther from the camera**. The feature code accepts both and always returns positive height when food rises toward the camera.
- **Rim plane:** a robust 2D sheet `z = a x + b y + c` fitted to visible empty-plate pixels (`dish & ~food`). Height is then measured off that sheet.
- **Height-above-plate `H`:** signed offset from the rim plane. Positive = closer to the camera than the rim (a mound). Negative = recessed below the rim (stew in a bowl).
- **Ridge regression:** a linear volume model with L2 penalty `α=1.0`, fit on the train split only.

## Plane-fitting intuition
Fit a flat sheet across the empty plate rim, then measure how high the food sticks up — or dips below — that sheet. The rim is the physical reference: it belongs to the container, not the food. After the sheet is known, a rice mound should show positive centre-minus-rim height, and a recessed stew should show a high fraction of food pixels below the plane.

## Model cards (verified identifiers)
| backend | identifier | size / licence | loader | output convention |
|---|---|---|---|---|
| Depth Anything V2 Small (default) | `depth-anything/Depth-Anything-V2-Small-hf` | 24.8M params, Apache-2.0 | Hugging Face `transformers`: `AutoImageProcessor` + `AutoModelForDepthEstimation` | relative inverse depth / disparity; higher = closer |
| Depth Anything V2 Base (optional) | `depth-anything/Depth-Anything-V2-Base-hf` | larger V2 backbone, CC-BY-NC-4.0 | same `transformers` API | same disparity convention |
| AnyDepth (optional) | `arXiv:2601.02760` (6 Jan 2026), code `https://github.com/AIGeeksGroup/AnyDepth` | CC BY-NC-SA 4.0 | local clone + downloaded checkpoint | paper trains disparity `d' = 1/d`; adapter caches the same float16 format |

AnyDepth uses a DINOv3 encoder in the paper and a compact Simple Depth Transformer (SDT) decoder with 85–89% fewer decoder parameters than DPT. The project publishes two checkpoints:

- `DAv2 + SDT (ViT-B)`: `https://huggingface.co/AIGeeksGroup/AnyDepth/resolve/main/dav2_sdt_vitb.pth`
- `DA3 + SDT (ViT-L)`: `https://huggingface.co/AIGeeksGroup/AnyDepth/resolve/main/da3_sdt_vitl.pth`

Citations:

- Yang et al., *Depth Anything V2*, arXiv:2406.09414, 2024. Hugging Face model card: `depth-anything/Depth-Anything-V2-Small-hf`.
- Ren, Zhang, Li, Liu, Tang, *AnyDepth: Depth Estimation Made Easy*, arXiv:2601.02760, January 2026.

The AnyDepth adapter never fabricates weights. If the clone or checkpoint is missing, `--backend anydepth` stops with setup instructions.

## Setup
- Code: `python -m nutrition_ml.exp010_depth` (`ml/src/nutrition_ml/exp010_depth.py`).
- Features: `ml/src/nutrition_ml/depth_features.py` (NumPy/OpenCV only).
- Backends: `ml/src/nutrition_ml/depth_backends.py` (lazy `transformers` / AnyDepth import).
- Figures: `ml/scripts/report/exp010_figures.py`, drawn only from the CSVs.
- Depth cache (gitignored): `ml/cache/depth/<backend>/<image_id>.npy` as float16, with a JSON sidecar recording `output_kind`.
- Photos: `ml/cache/v1_640/` is enough; the HDD does not need to be mounted. EXP-009 already ran from that cache.
- Seed: 42. Ridge scaler statistics are fit on the **train** split only.
- Privacy: public CSVs keep an allowlist of ids, class names, volumes and errors. Image paths, `source`, and `note` are dropped.
- Split: same grouped v1 train/val/test split as EXP-007 / EXP-008 / EXP-009 (`seed=42`, **11 test dishes / 429 images**), with `k1` and `primary_evenly_spaced` from `eval_baselines.py`.

Height features (`DEPTH_FEATURE_NAMES`, 13 values):

`depth_h_mean`, `depth_h_median`, `depth_h_p90`, `depth_h_max`, `depth_h_std`, `depth_h_sum_norm`, `depth_h_neg_frac`, `depth_h_rim_to_center`, `depth_plane_rmse`, `depth_h_vol_proxy_cm3`, `depth_rim_plane_fallback`, `depth_valid_frac`, `depth_h_metric_proxy_mm`.

### Commands (Ali's laptop)

Install the optional depth extra once (`transformers` is not required for `pytest`):

```bash
cd ml
~/.local/bin/uv sync --all-groups --group depth
```

1. Twenty-image speed benchmark (a short daytime check before a full cache run):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp010_depth --mode benchmark --limit 20 --backend dav2_small --device auto --seed 42
```

The log estimates wall-clock minutes for all **2,990** volume-split photos and all **3,693** annotated cache photos. Those estimates are laptop measurements; this VM run does not invent them.

2. Full resumable Depth Anything V2 Small extraction (safe to interrupt; existing `.npy` files are skipped):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp010_depth --mode extract --backend dav2_small --device auto --seed 42
```

Progress prints every 100 images with sec/image, ETA, and peak GPU VRAM.

3. Fast tabular ablation after the depth cache exists:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp010_depth --mode tabular --charts --backend dav2_small --device auto --seed 42
```

`--mode all` runs benchmark, extract, then tabular. Missing laptop files write a status JSON under `logs/` and do not invent metrics.

4. Optional AnyDepth setup and head-to-head comparison:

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
1. **H1 (pure 3D signal):** `depth_only_ridge` recovers some volume from height features alone.
2. **H2 (main test):** `geo14_plus_ruler_plus_depth_ridge` beats the EXP-009 **28.02 mL** dish MAE.
3. **H3 (ghormeh / mounds):** height features reduce `ghormeh` MAE and the `ESTAMBOLI-21` / `ESTAMBOLI-4` dish errors.
4. **H4 (ids):** adding food/plate ids on top of ruler+depth still hurts or helps, as in EXP-008 / EXP-009.
5. **H5 (backends):** once both caches exist, AnyDepth and Depth Anything V2 Small can be compared on the same Ridge table.

H1–H5 stay open until the laptop run.

## Tabular ablation (*Pending laptop run*)
Needs `manifest_with_splits.csv`, `ml/cache/v1_640/`, and `ml/cache/depth/<backend>/`. This VM has none of those laptop files, so no ablation CSV is written.

When the laptop run finishes, this section will report, from the CSVs only:

| model | what it sees | dish MAE (mL) | R² |
|---|---|---:|---:|
| `geo14_plus_ruler_ridge` | EXP-009 best baseline (28.02 mL) | *Pending laptop run* | *Pending laptop run* |
| `geo14_plus_ids_ridge` | EXP-008 benchmark (31.49 mL) | *Pending laptop run* | *Pending laptop run* |
| `depth_only_ridge` | depth height features alone | *Pending laptop run* | *Pending laptop run* |
| `ruler_plus_depth_ridge` | physical mm ruler + depth height | *Pending laptop run* | *Pending laptop run* |
| `geo14_plus_ruler_plus_depth_ridge` | main test vs 28.02 mL | *Pending laptop run* | *Pending laptop run* |
| `geo14_plus_ruler_plus_depth_plus_ids_ridge` | ruler + depth + ids | *Pending laptop run* | *Pending laptop run* |

Also pending: `data/depth_ablation_per_food.csv` (watch `ghormeh`), `data/depth_ablation_per_dish.csv` (`ESTAMBOLI-21`, `ESTAMBOLI-4`, `GHORMEH-5`, `GHORMEH-3`), `data/depth_ablation_by_angle.csv`, and `data/depth_feature_stats.csv` (rice mounds should show positive `depth_h_rim_to_center` versus flatter stews).

Figures that wait on those CSVs:

| Figure | Source CSV |
|---|---|
| `figures/depth_ablation_mae.{png,svg}` | `data/depth_ablation_summary.csv` |
| `figures/depth_per_food_mae.{png,svg}` | `data/depth_ablation_per_food.csv` |
| `figures/depth_error_by_angle.{png,svg}` | `data/depth_ablation_by_angle.csv` |
| `figures/depth_height_profile_by_food.{png,svg}` | `data/depth_feature_stats.csv` |

The MAE chart, once drawn, includes dashed reference lines at EXP-009 **28.02 mL** and EXP-007 **30.17 mL**.

## Limitations
- Test volume metrics, once measured, still cover 11 dishes.
- `vol3` is not reported as an inference target.
- Relative depth is not metric until combined with the plate ruler; `depth_h_vol_proxy_cm3` is a proxy, not ground truth.
- AnyDepth is optional and licence-restricted (CC BY-NC-SA 4.0). Depth Anything V2 Base is CC-BY-NC-4.0; Small is Apache-2.0.
- Official speed numbers need the laptop GTX 1050 and the `performance` CPU governor.

## Conclusion
The EXP-010 scaffold can extract, cache, and ablate height-above-plate features. Whether those features beat **28.02 mL** remains *Pending laptop run*. Real volume (`vol3`) is still not computed.
