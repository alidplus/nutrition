# EXP-014 - Stronger depth models and higher-resolution depth maps

**Question:** do Depth Anything V2 Base / Large, a custom Hugging Face depth estimator, or depth extracted from the 1024 px cache lower the EXP-010 Ridge visual-volume error versus `dav2_small` on the same grouped v1 split?
**Status (2026-12-24, Asia/Tehran):** depth extraction and the Ridge comparison finished on the laptop GTX 1050. Five depth caches are complete (`dav2_small` 640, `dav2_small_1024`, `dav2_base_640`, `dav2_base_1024`, `dav2_large_640`; 2,990/2,990 maps each, 0 empty or unreadable). `dav2_large_1024` was not extracted (see Results). **Result: Depth Anything V2 Base lowers the test dish primary MAE from `25.40` mL (`dav2_small`, 640) to `23.07` mL (`dav2_base_1024`) / `23.09` mL (`dav2_base_640`).** The 1024 px input does not measurably help, and Large is not better than Base.
**Volume target:** `vol1_visual_ml` only. Real volume (`vol3`) is not computed.

## Plain-English Summary
EXP-010 used Depth Anything V2 Small on 640 px cache photos. This experiment keeps that Ridge protocol and swaps only the depth source: a larger Depth Anything V2 checkpoint, an optional custom Hugging Face model (including AnyDepth if its files are present), and/or the already-built `ml/cache/v1_1024/` photos. All camera angles stay in the evaluation. Speed is secondary; the question is whether a stronger or higher-resolution depth map lowers dish MAE.

Jargon, in one line each:
- **Relative monocular depth:** a dense map whose shift and scale are unknown until the plate rim is used as a ruler.
- **Disparity:** Depth Anything V2 predicts inverse depth; higher value = closer to the camera.
- **Ridge protocol:** the EXP-010 `geo14_plus_ruler_plus_depth_ridge` model, StandardScaler + Ridge `α=1.0`, fit on train only.
- **Paired dish comparison:** for each test dish, `abs_err_candidate − abs_err_dav2_small`. Negative means the candidate is better. Reported with a 95% dish-bootstrap CI, a two-sided sign test and a Wilcoxon signed-rank p-value.

## Setup
- Baseline cache: existing `ml/cache/depth/dav2_small/` from `ml/cache/v1_640/`.
- New maps: `ml/cache/depth/<backend>_<cache_size>/`, resumable, skip-if-exists.
- Backends: `dav2_small`, `dav2_base` (`depth-anything/Depth-Anything-V2-Base-hf`), `dav2_large` (`depth-anything/Depth-Anything-V2-Large-hf`), `anydepth` (optional local files), `hf` plus `--hf-model-id`.
- Inference: FP16/AMP on CUDA when requested, `torch.cuda.empty_cache()`, CPU fallback if a model does not fit in 4 GB.
- Split / seed: same grouped v1 split as EXP-010; seed 42.
- Hardware target: NVIDIA GeForce GTX 1050 4 GB. This cloud environment has no GPU and no v1 cache, so it ran `--mode smoke` only.

## Commands (VivoBook)
```bash
cd ml
# 4 GB preflight on one cached photo
.venv/bin/python -m nutrition_ml.exp014_stronger_depth --mode preflight --backend dav2_base --cache-dir cache/v1_1024 --device auto --seed 42

# Extract, resumable. Repeat for dav2_large and for cache/v1_640.
.venv/bin/python -m nutrition_ml.exp014_stronger_depth --mode extract --backend dav2_base --cache-dir cache/v1_1024 --device auto --seed 42
.venv/bin/python -m nutrition_ml.exp014_stronger_depth --mode extract --backend dav2_large --cache-dir cache/v1_640 --device auto --seed 42

# Optional custom Hugging Face depth model
.venv/bin/python -m nutrition_ml.exp014_stronger_depth --mode extract --backend hf --hf-model-id ORG/MODEL --cache-dir cache/v1_1024 --device auto --seed 42

# Ridge comparison versus dav2_small (640). Writes CSVs; --charts draws PNG/SVG from those CSVs.
.venv/bin/python -m nutrition_ml.exp014_stronger_depth --mode compare --compare-backends dav2_small,dav2_base,dav2_large --compare-cache-dirs cache/v1_640,cache/v1_1024 --charts --device auto --seed 42
```

## Results
Command (VivoBook, 2026-12-24 14:35–15:03 Asia/Tehran, 1,673 s including thermal cooldown pauses):
```bash
cd ml
.venv/bin/python -m nutrition_ml.exp014_stronger_depth --mode compare --compare-backends dav2_small,dav2_base,dav2_large --compare-cache-dirs cache/v1_640,cache/v1_1024 --charts --device auto --seed 42 --no-amp
```
Environment: commit `05e8eda`, NVIDIA GeForce GTX 1050 4 GB, FP32 depth inference, Python 3.12.16, torch 2.6.0+cu124, transformers 5.27.1, scikit-learn 1.9.1, seed 42, CPU governor `performance`. Ridge `α=1.0`, scaler and Ridge fit on train only (54 dishes, 2,096 images). See `logs/exp014_meta.json`.

### Extraction
| Depth cache | Maps written | Failed | Peak VRAM (MiB) | Wall clock |
|---|---|---|---|---|
| `dav2_small` (640, EXP-010) | 2,990 | 0 | — | — |
| `dav2_small_1024` | 2,990 | 0 | 279 | 1,237 s |
| `dav2_base_640` | 2,990 | 0 | 684 | 2,531 s |
| `dav2_base_1024` | 2,990 | 0 | 684 | 2,593 s |
| `dav2_large_640` | 2,990 | 0 | 1,881 | several sessions (interrupted by laptop restarts; resumed) |

`dav2_large_640` was interrupted twice by sudden laptop restarts. After the last resume, 29 `.npy` files were zero bytes; they were re-extracted (29 written, 0 failed, `logs/extract/dav2_large_v1_640_repair.log`). Final check: all five caches have 2,990 `.npy` files, 0 zero-byte and 0 unreadable. The dual-sensor thermal watchdog (pause at GPU ≥ 78 °C or CPU Tctl ≥ 85 °C) guarded the daytime sessions (`logs/extract/thermal_watchdog.log`).

### Test metrics, primary model `geo14_plus_ruler_plus_depth_ridge`
Source: `data/depth_backend_summary.csv`. Dish = `primary_evenly_spaced` (11 test dishes); K=1 = image level (429 test images). The runner evaluates the **test** split only; no validation-split metric is produced by this protocol.

| Depth backend | Input | Dish primary MAE (mL) | Dish RMSE | Dish MAPE (%) | Dish bias | Dish R² | K=1 MAE (mL) | K=1 R² |
|---|---|---|---|---|---|---|---|---|
| `dav2_small` (baseline) | 640 | 25.397 | 28.871 | 10.693 | +7.563 | 0.9111 | 29.171 | 0.8758 |
| `dav2_small_1024` | 1024 | 25.052 | 28.563 | 10.535 | +7.696 | 0.9129 | 29.097 | 0.8764 |
| `dav2_base_640` | 640 | 23.085 | 26.205 | 9.529 | +5.744 | 0.9267 | 28.229 | 0.8846 |
| `dav2_base_1024` | 1024 | **23.069** | 26.108 | 9.531 | +5.806 | 0.9273 | 28.023 | 0.8861 |
| `dav2_large_640` | 640 | 23.762 | 26.051 | 9.678 | +5.103 | 0.9276 | 27.250 | 0.8901 |

The `dav2_small` 640 baseline reproduces EXP-010 exactly (25.3972 mL).

### Paired dish comparison vs `dav2_small` 640 (test, 11 dishes)
Source: `data/paired_vs_dav2_small.csv`. Difference = candidate abs error − baseline abs error; negative = candidate better. 10,000 dish bootstraps, seed 42.

| Candidate | Better / worse | Mean diff (mL) | Bootstrap 95% CI (mL) | Sign-test p | Wilcoxon p |
|---|---|---|---|---|---|
| `dav2_base_640` | 9 / 2 | −2.312 | [−4.328, −0.377] | 0.0654 | 0.0420 |
| `dav2_large_640` | 10 / 1 | −1.635 | [−4.593, +2.586] | 0.0117 | 0.0537 |
| `dav2_small_1024` | 7 / 4 | −0.345 | [−0.817, +0.123] | 0.5488 | 0.2061 |
| `dav2_base_1024` | 9 / 2 | −2.328 | [−4.867, +0.149] | 0.0654 | 0.0420 |

### Extra paired comparisons (640 vs 1024, Base vs Large)
Source: `data/paired_extra_comparisons.csv`, same `paired_dish_comparison` function, seed 42.

| Comparison (candidate vs baseline) | Better / worse | Mean diff (mL) | Bootstrap 95% CI (mL) | Sign-test p | Wilcoxon p |
|---|---|---|---|---|---|
| `dav2_small_1024` vs `dav2_small` | 7 / 4 | −0.345 | [−0.817, +0.123] | 0.5488 | 0.2061 |
| `dav2_base_1024` vs `dav2_base_640` | 5 / 6 | −0.016 | [−0.809, +0.767] | 1.0000 | 0.8984 |
| `dav2_large_640` vs `dav2_base_640` | 6 / 5 | +0.677 | [−1.243, +3.422] | 1.0000 | 0.8311 |
| `dav2_large_640` vs `dav2_base_1024` | 7 / 4 | +0.693 | [−1.068, +3.079] | 0.5488 | 0.5771 |

### Per-food dish primary MAE (mL, test)
Source: `backends/<backend>/data/depth_ablation_per_food.csv`.

| Food | Dishes | `dav2_small` | `dav2_small_1024` | `dav2_base_640` | `dav2_base_1024` | `dav2_large_640` |
|---|---|---|---|---|---|---|
| estamboli | 3 | 37.67 | 37.58 | 35.05 | 34.50 | 33.74 |
| gheymeh | 3 | 17.52 | 17.84 | 16.72 | 17.13 | 16.75 |
| ghormeh | 2 | 37.66 | 36.60 | 31.47 | 31.75 | 32.25 |
| polo | 3 | 12.82 | 12.04 | 11.90 | 11.79 | 15.14 |

### Figures
- `figures/backend_primary_mae.{png,svg}` (chart data `figures/backend_primary_mae.csv`): test dish primary MAE per depth backend.
- `figures/paired_vs_dav2_small.{png,svg}` (chart data `figures/paired_vs_dav2_small.csv`): mean paired dish abs-error difference vs `dav2_small` 640.
- Per-backend tables: `backends/<backend>/data/`.

### Conclusion
- **Winning depth backend: Depth Anything V2 Base.** Lowest test dish primary MAE is `dav2_base_1024` (`23.069` mL), with `dav2_base_640` (`23.085` mL) indistinguishable (−0.016 mL, CI [−0.81, +0.77]). Because 640 and 1024 give the same accuracy, `dav2_base_640` is the cheaper choice; `dav2_base_1024` is the nominal best.
- Base improves on `dav2_small` by about 2.3 mL on 9 of 11 test dishes. The Wilcoxon p is 0.042 but the bootstrap CI for `dav2_base_1024` touches zero ([−4.87, +0.15]) and the sign test gives p = 0.065, so with 11 test dishes the gain is consistent but not conclusive.
- **640 vs 1024:** no meaningful difference (Small −0.35 mL, Base −0.02 mL). Depth Anything V2 resizes its input to 518×686 internally, which explains this.
- **Large** beats Small (10/11 dishes, sign-test p 0.012) but is not better than Base (+0.68 mL vs `dav2_base_640`), and costs about 3× the extraction time and VRAM.
- The Ridge model with Base depth (`23.07` mL) is below the EXP-011 neural single-model best (`24.82` mL) on the same test dishes. This comparison was not paired here, and the official best is not changed by this record alone.
- `dav2_large_1024` was not extracted: the 1024 input gave no gain for Small or Base, and Large was not better than Base at 640.

## Limitations
- Depth Anything V2 Base and Large checkpoints are CC BY-NC 4.0; Small is Apache-2.0.
- A 1024 px input raises VRAM use. Preflight records whether the chosen model fits; a failed fit is a result, not a guessed score.
- This record does not change the official EXP-010 / EXP-011 best scores.
- Only 11 test dishes; paired tests have low power.
- Validation-split metrics are not produced by the EXP-014 Ridge comparison.
- The stored 1024 px maps are 768×1024 and the 640 px maps 480×640 (float16); they are not identical, but the Ridge scores barely differ.
