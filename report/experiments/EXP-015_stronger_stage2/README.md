# EXP-015 - Stronger Stage 2 backbone, 384–512 px crops, configurable depth

**Question:** with all camera angles kept, does a stronger timm backbone and a 384 or 512 px crop, optionally with the EXP-014 depth winner, lower held-out visual-volume MAE versus EXP-011?
**Status (2026-12-24, Asia/Tehran):** experiment code, unit tests and this record are in the repository. Training and held-out evaluation on the laptop GTX 1050 have **not** been run here. No MAE or paired p-value is reported, because none has been measured.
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

## Results
Laptop measurements are missing. After a real run, read:
- `data/neural_stage2_summary.csv`
- `data/neural_stage2_per_dish.csv`
- `data/paired_vs_exp011.csv` (95% dish-bootstrap CI, two-sided sign test, Wilcoxon signed-rank)
- `data/cv_fold_metrics.csv` if CV was run
- figures generated from those CSVs by `ml/scripts/report/exp015_figures.py`

Do not fill this section by hand. EXP-011 remains the official single-model best until a laptop EXP-015 eval is committed.

## Limitations
- Stage 2 AMP was slower than fp32 on this Pascal card in EXP-002 / EXP-006. EXP-015 enables AMP only as a 4 GB fit lever for the larger backbone and crop; a later speed experiment can turn it off if the run fits in fp32.
- Swin / EVA / DINOv2 names are registered but need their native size (or a size divisible by the patch). ConvNeXt and EfficientNet are the defaults for 384 / 512.
- CV retrains once per fold and is optional.
