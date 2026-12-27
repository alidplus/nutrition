# EXP-015 - Stronger Stage 2 backbone, 384–512 px crops, configurable depth

**Question:** with all camera angles kept, does a stronger timm backbone and a 384 or 512 px crop, optionally with the EXP-014 depth winner, lower held-out visual-volume MAE versus EXP-011?
**Status (2026-12-27, Asia/Tehran):** laptop training and held-out evaluation are done and recorded below. Training of the 512 px ConvNeXt-Tiny run with `dav2_base_1024` depth ran from 02:18 to 09:57 Asia/Tehran on 2026-12-27 and saved its best checkpoint at **epoch 46 of 60**; the laptop then powered off at 09:59 (system journal: boot ended 09:59:33), before the last 14 epochs and the automatic evaluation. The saved epoch-46 `best.pt` was evaluated on the test split later the same day (11:20 Asia/Tehran). **Result: test dish primary MAE `32.19` mL, worse than EXP-011 (`24.82` mL). EXP-011 stays the official single-model best.**
**Earlier status (2026-12-24):** experiment code, unit tests and this record were in the repository; laptop training had not been run and no MAE was reported.
**Volume target:** `vol1_visual_ml` only. Real volume (`vol3`) is not computed.

## Plain-English Summary
EXP-011 is the current single-model best: MobileNetV3, 224 px crops, Depth Anything V2 Small, dish MAE `24.819595336914062` mL on the committed 11-dish test split. EXP-015 keeps the same 48-d geometry vector and the same 5-channel crop contract, then changes the vision backbone and crop size. The first convolution is adapted by copying the pretrained RGB weights and zero-initialising the food-mask and dish-mask channels. Existing v1 / EXP-011 checkpoints and ONNX files stay loadable.

The 11-dish test split is small, so the runner also offers grouped k-fold CV from `splits.csv`. Same-batch `a`/`b` dishes stay in one fold (`batch_group`).

## Setup
- Default backbone: `convnext_tiny.fb_in22k_ft_in1k_384` (also supported: `convnext_tiny`, `efficientnet_b3`, `efficientnet_b0`).
- Default crop: 384 px from `ml/cache/v1_1024/`. 512 px is a CLI option.
- Depth: `--depth-dir` and `--depth-backend` so EXP-014's winner, or `dav2_small` for a controlled ablation, can be plugged in.
- 4 GB safety: AMP, `--grad-accum`, optional gradient checkpointing, configurable `--batch-size` and `--max-views`, backbone freeze for the first epochs, smaller backbone learning rate.
- `--mode preflight` runs one dummy forward/backward and reports whether the chosen size fits.
- `--smoke-test` / `--epochs 1` is the short path.
- Seed 42. Hardware target: GTX 1050 4 GB.

## Commands (VivoBook)
```bash
cd ml
# Confirm the planned batch / crop fits in 4 GB before a long run
.venv/bin/python -m nutrition_ml.exp015_stronger_stage2 --mode preflight --device auto --crop-size 384 --batch-size 2 --max-views 4 --backbone convnext_tiny.fb_in22k_ft_in1k_384 --cache-dir cache/v1_1024 --seed 42

# One-epoch smoke on the real cache (optional)
.venv/bin/python -m nutrition_ml.exp015_stronger_stage2 --mode train --smoke-test --epochs 1 --device auto --crop-size 384 --cache-dir cache/v1_1024 --depth-dir cache/depth --depth-backend dav2_small --seed 42

# Full accuracy run. Point --depth-backend at the EXP-014 winner when that cache exists.
.venv/bin/python -m nutrition_ml.exp015_stronger_stage2 --mode train --device auto --seed 42 --cache-dir cache/v1_1024 --crop-size 384 --backbone convnext_tiny.fb_in22k_ft_in1k_384 --depth-dir cache/depth --depth-backend dav2_small --batch-size 2 --grad-accum 2 --max-views 4 --grad-checkpoint

.venv/bin/python -m nutrition_ml.exp015_stronger_stage2 --mode eval --charts --device auto --seed 42 --cache-dir cache/v1_1024 --crop-size 384 --manifest runs/queue/jobs/job_bdea80829d/manifest_with_splits.csv

# Optional grouped CV; a/b pairs stay in the same fold
.venv/bin/python -m nutrition_ml.exp015_stronger_stage2 --mode cv --cv-folds 5 --device auto --seed 42 --cache-dir cache/v1_1024 --crop-size 384 --epochs 20
```

## Results (laptop, 2026-12-27)

### Run actually executed
- Backbone `convnext_tiny` (28,159,382 parameters in the saved checkpoint), crop 512 px from `ml/cache/v1_1024/`, depth `dav2_base_1024` (the EXP-014 winner, D-059), `n_geo=48`.
- Planned 60 epochs, seed 42, FP32 (`--no-amp`), gradient checkpointing, batch size 2, gradient accumulation 2, max 4 views. Preflight at 512 px: fits, peak VRAM `1276` MiB (`logs/preflight_status.json`).
- Training command (detached, under the dual-sensor thermal watchdog):
  ```bash
  cd ml
  .venv/bin/python -u -m nutrition_ml.exp015_stronger_stage2 \
    --mode all --device auto --seed 42 --epochs 60 --no-amp --grad-checkpoint \
    --backbone convnext_tiny --crop-size 512 --batch-size 2 --grad-accum 2 --max-views 4 \
    --cache-dir cache/v1_1024 --depth-dir cache/depth --depth-backend dav2_base_1024
  ```
- Evaluation of the saved checkpoint (228.8 s, `logs/exp015_meta.json`):
  ```bash
  cd ml
  .venv/bin/python -m nutrition_ml.exp015_stronger_stage2 --mode eval --charts --device auto --seed 42 \
    --backbone convnext_tiny --crop-size 512 --cache-dir cache/v1_1024 \
    --depth-dir cache/depth --depth-backend dav2_base_1024 --no-amp \
    --manifest runs/queue/jobs/job_bdea80829d/manifest_with_splits.csv
  ```
- Hardware / software: NVIDIA GeForce GTX 1050 4 GB (driver 580.196.07), Python 3.12.16, torch 2.6.0+cu124, timm 1.0.31. Code commit at evaluation: `bba23f1`.
- Split: same grouped v1 split as EXP-007 to EXP-014; 54 train / 12 val / 11 test dishes with a visual-volume label.
- Checkpoint: `best.pt` and `last.pt` are both epoch 46 (train loss `0.0925`, val dish MAE `37.57417424519857` mL). Checkpoints are not committed.

### Test-set metrics
Source: `data/neural_stage2_summary.csv`, `logs/eval_status.json`. Volume `vol1_visual_ml`; real volume (`vol3`) is not computed.

| Model | Test dish primary MAE (mL) | Test K=1 MAE (mL) | Dish RMSE (mL) | Dish bias (mL) | Dish R² |
|---|---|---|---|---|---|
| EXP-015 ConvNeXt-Tiny 512 px + `dav2_base_1024` (epoch 46) | `32.187291925603695` | `34.48825610323108` | `37.749093595286425` | `+18.32209639115767` | `0.8479503684839955` |
| EXP-011 MobileNetV3 224 px + `dav2_small` (official single-model best) | `24.819595336914062` | `28.211139207675462` | – | – | `0.9167272370816515` |

Validation: best val dish MAE `37.57` mL at epoch 46 (from the checkpoint metrics).

### Paired comparison with EXP-011 (11 test dishes)
Source: `data/paired_vs_exp011.csv`. Difference = EXP-015 absolute error − EXP-011 absolute error per dish.

| n dishes | EXP-015 better | EXP-015 worse | Ties | Mean abs-err difference (mL) | 95% dish-bootstrap CI (mL) | Sign test p | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 11 | 4 | 7 | 0 | `+7.367696588689631` | `[−6.723072814941406, +21.987954087690866]` | `0.548828125` | `0.365234375` |

The confidence interval crosses zero, so the difference is not statistically significant on 11 dishes, but the point estimate is clearly worse and no evidence favours EXP-015.

### Per-dish errors (test, dish primary)
Source: `data/neural_stage2_per_dish.csv` and EXP-011 `../EXP-011_neural_ruler_depth/data/neural_stage2_oracle_per_dish.csv`.

| Dish | True vol1 (mL) | EXP-015 pred (mL) | EXP-015 abs err (mL) | EXP-011 abs err (mL) | Better |
|---|---|---|---|---|---|
| ESTAMBOLI-14 | 340.0 | 370.47 | 30.47 | 25.54 | EXP-011 |
| ESTAMBOLI-21 | 440.0 | 430.54 | 9.46 | 49.41 | EXP-015 |
| ESTAMBOLI-4 | 250.0 | 305.16 | 55.16 | 0.78 | EXP-011 |
| GHEIMEH-11 | 220.0 | 191.87 | 28.13 | 29.85 | EXP-015 |
| GHEIMEH-16 | 270.0 | 280.85 | 10.85 | 18.00 | EXP-015 |
| GHEIMEH-21 | 280.0 | 251.84 | 28.16 | 39.35 | EXP-015 |
| GHORMEH-3 | 140.0 | 177.96 | 37.96 | 23.54 | EXP-011 |
| GHORMEH-5 | 160.0 | 206.27 | 46.27 | 23.60 | EXP-011 |
| POLO-13 | 410.0 | 431.10 | 21.10 | 18.26 | EXP-011 |
| POLO-17 | 420.0 | 409.49 | 10.51 | 10.42 | EXP-011 |
| POLO-3 | 270.0 | 345.99 | 75.99 | 34.26 | EXP-011 |

Per-class dish MAE for EXP-015: estamboli `31.70`, gheymeh `22.38`, ghormeh `42.12`, polo `35.87` mL. Both `ghormeh` test bowls are overpredicted, as in earlier experiments.

### Figures
- `figures/summary_mae.png` / `.svg`, with the plotted values in `figures/summary_mae.csv`, drawn by `ml/scripts/report/exp015_figures.py`.
- Chart fix (2026-12-27): the first version labelled bars by position (`["EXP-015 dish", "EXP-015 K=1"]`), but the summary CSV lists the K=1 row first, so the left bar (`34.49` mL, K=1) was labelled "dish" and the right bar (`32.19` mL, dish) "K=1". The script now labels each bar from its own `eval_unit` / `view_mode` and prints the value on each bar. Figures were redrawn with `--mode figures`; the evaluation metadata in `logs/exp015_meta.json` was kept.
- No training-curve CSV was written: the run ended when the laptop powered off, and the per-epoch log was not kept. Only the epoch-46 checkpoint metrics are available.

### Interpretation
- The larger backbone at higher resolution did not help. With only 54 training dishes that have a visual-volume label, a 28.6M-parameter ConvNeXt-Tiny at 512 px has far more capacity than the data can constrain, and it generalises worse than the small MobileNetV3 at 224 px. The validation error (`37.57` mL) is well above the test error, and the test predictions are biased high by about `+18` mL on average.
- The run stopped at epoch 46 of 60, so it is not a complete 60-epoch result. Epoch 46 was the best saved checkpoint, and the remaining epochs were unlikely to close a gap of about 7 mL, but this is an inference, not a measurement.
- This was a single split and a single seed; grouped 5-fold CV was not run.
- Conclusion: do not adopt ConvNeXt-Tiny 512 px. EXP-011 remains the official single-model best (decision D-060).

## Limitations
- The 512 px run is incomplete (epoch 46 of 60) because the laptop powered off; no per-epoch training curve survives.
- 384 px and the other backbones (EfficientNet-B0/B3) were not trained. The 512 px result alone does not rule out every stronger-backbone setting, but it argues against adding capacity on ~54 training dishes.
- Stage 2 AMP was slower than fp32 on this Pascal card in EXP-002 / EXP-006. EXP-015 enables AMP only as a 4 GB fit lever for the larger backbone and crop; a later speed experiment can turn it off if the run fits in fp32.
- Swin / EVA / DINOv2 names are registered but need their native size (or a size divisible by the patch). ConvNeXt and EfficientNet are the defaults for 384 / 512.
- CV retrains once per fold and is optional.
