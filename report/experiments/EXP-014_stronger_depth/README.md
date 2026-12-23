# EXP-014 - Stronger depth models and higher-resolution depth maps

**Question:** do Depth Anything V2 Base / Large, a custom Hugging Face depth estimator, or depth extracted from the 1024 px cache lower the EXP-010 Ridge visual-volume error versus `dav2_small` on the same grouped v1 split?
**Status (2026-12-24, Asia/Tehran):** experiment code, unit tests and this record are in the repository. The laptop GTX 1050 extraction and Ridge comparison have **not** been run in this environment. No MAE, RMSE, MAPE, bias, R² or paired p-value is reported here, because none has been measured.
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
Laptop measurements are missing. After the commands above finish, copy the numbers from:
- `data/depth_backend_summary.csv` (MAE, RMSE, MAPE, bias, R²)
- `data/paired_vs_dav2_small.csv` (95% CI, sign-test p, Wilcoxon p)
- `figures/backend_primary_mae.{png,svg}` and `figures/paired_vs_dav2_small.{png,svg}`

Do not fill this section by hand.

## Limitations
- Depth Anything V2 Base and Large checkpoints are CC BY-NC 4.0; Small is Apache-2.0.
- A 1024 px input raises VRAM use. Preflight records whether the chosen model fits; a failed fit is a result, not a guessed score.
- This record does not change the official EXP-010 / EXP-011 best scores.
