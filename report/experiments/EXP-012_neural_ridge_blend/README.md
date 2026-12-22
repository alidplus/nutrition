# EXP-012 - Neural (EXP-011) + Ridge (EXP-010) blend

Date: 2026-12-23 (Asia/Tehran). Volume target: `vol1_visual_ml`. Code: `ml/scripts/experiments/exp012_neural_ridge_blend.py`.

## Plain-English Summary
The EXP-011 neural model and the EXP-010 Ridge model make different mistakes. Averaging them 50/50 gives the lowest held-out test error so far: dish MAE `21.39` mL vs `24.82` mL for EXP-011 alone. However, the blend weight chosen honestly on the validation split is `w*=0.00` (Ridge alone), and on only 11 test dishes the 50/50 gain is not statistically distinguishable from noise. EXP-011 stays the official single-model best. The 50/50 blend is a promising diversity prior, not a proven new best. Confirming it needs K-fold cross-validation or more test dishes.

## Protocol (leakage-free)
- Same grouped v1 split as EXP-007..011: train / val (12 dishes, 465 images) / test (11 dishes, 429 images). There is no dish overlap with train (asserted).
- Ridge (`geo14_plus_ruler_plus_depth_ridge`, no ids, alpha 1.0) is refit on **train only**, exactly as in EXP-010. Neural predictions use `runs/volume/exp011_ruler_depth/best.pt` (`n_geo=48`).
- Blend: `pred = w * neural + (1 - w) * ridge`.
- **Weights are selected on `val` only** (grid `0.00..1.00`, step `0.01`), then evaluated once on `test`. The test sweep (step `0.05`) is **diagnostic only** and was not used for any selection.
- Caveat: the EXP-011 best epoch was itself chosen on `val`, so `val` is not perfectly independent of the neural model.
- Dish-level prediction = `primary_evenly_spaced` view plan (seed 42). K=1 = every single image.

## Baseline reproduction (test)
| Model | Primary MAE (mL) | Primary R² | K=1 MAE (mL) | K=1 R² |
|---|---|---|---|---|
| EXP-010 Ridge | `25.3972` | `0.9111` | `29.1712` | `0.8758` |
| EXP-011 Neural | `24.8196` | `0.9167` | `28.2111` | `0.8798` |

Both models match the committed EXP-010 / EXP-011 numbers exactly.

## Selected weights (val only)
- Global, minimising val primary MAE: **`w* = 0.00`** (Ridge alone). Minimising val K=1 MAE gives `0.19`; minimising val primary MSE gives `0.01`.
- Per-class (min val primary MAE): estamboli `1.00`, gheymeh `0.00`, ghormeh `0.00`, polo `0.48`. **High variance:** `n_val = 3` dishes per class.
- On val, the neural model is much weaker than Ridge (`31.48` vs `25.53` mL). On test it is slightly stronger. This val/test disagreement is why val tuning picks Ridge.

## Main results
MAE / RMSE / MAPE / bias / R²:

| Model | Val primary (12) | Val K=1 (465) | Test primary (11) | Test K=1 (429) |
|---|---|---|---|---|
| EXP-010 Ridge | 25.53 / 30.60 / 8.71% / −3.98 / 0.882 | 29.60 / 36.52 / 10.52% / −2.47 / 0.832 | 25.40 / 28.87 / 10.69% / +7.56 / 0.911 | 29.17 / 34.12 / 11.63% / +7.37 / 0.876 |
| EXP-011 Neural | 31.48 / 36.62 / 11.26% / −2.75 / 0.831 | 35.99 / 43.62 / 12.79% / +3.15 / 0.761 | 24.82 / 27.94 / 9.50% / −1.91 / 0.917 | 28.21 / 33.56 / 10.80% / −1.25 / 0.880 |
| 50/50 blend (untuned) | 26.65 / 32.19 / 9.46% / −3.37 / 0.869 | 30.27 / 37.21 / 10.55% / +0.34 / 0.826 | **21.39** / 24.51 / 8.73% / +2.82 / 0.936 | **24.31** / 29.48 / 9.57% / +3.06 / 0.907 |
| Val-tuned global (w*=0.00) | = Ridge | = Ridge | 25.40 | 29.17 |
| Val-tuned per-class | 24.50 / 30.78 / 8.81% / −1.20 / 0.880 | 33.52 / 40.97 / 12.14% / +3.58 / 0.789 | 21.21 / 26.23 / 8.87% / +5.10 / 0.927 | 26.27 / 32.48 / 10.58% / +5.36 / 0.887 |

### Per food (test primary MAE, mL)
| Food | Dishes | Ridge | Neural | 50/50 |
|---|---|---|---|---|
| estamboli | 3 | 37.7 | **25.2** | 31.5 |
| gheymeh | 3 | 17.5 | 29.1 | **16.2** |
| ghormeh | 2 | 37.7 | **23.6** | 30.6 |
| polo | 3 | 12.8 | 21.0 | **10.3** |

The val-tuned global blend equals Ridge.

### K=1 by camera angle (test MAE, mL)
| Angle | Ridge | Neural | 50/50 | Per-class |
|---|---|---|---|---|
| A | 26.9 | 28.6 | 25.0 | 24.6 |
| B | 30.0 | 28.0 | 24.4 | 26.7 |
| C | 29.5 | 28.5 | 23.9 | 27.3 |
| top | 33.4 | 26.4 | 22.5 | 27.3 |

### Dish-level paired comparison (11 test dishes)
The difference is |error| of the candidate minus |error| of the reference. The CI is a 10,000-sample bootstrap; the p-value is a two-sided sign test.

| Candidate vs reference | Better / worse | Mean diff (mL) | 95% CI | p |
|---|---|---|---|---|
| 50/50 vs Neural | 6 / 5 | −3.43 | [−11.0, +4.5] | 1.0 |
| 50/50 vs Ridge | 7 / 4 | −4.01 | [−10.5, +2.1] | 0.55 |
| Per-class vs Neural | 4 / 4 | −3.61 | [−12.0, +4.5] | 1.0 |
| Per-class vs Ridge | 4 / 2 | −4.19 | [−13.8, +2.7] | 0.69 |
| Val-tuned global vs Neural | 5 / 6 | +0.58 | [−10.8, +12.7] | 1.0 |

## vol3 conversion
This uses the PR #17 train-only ratios (`EXP-011 data/diagnostics/vol3_ratios_train_only.csv`, fit with `use_for_volume_real == 1`, so `GHORMEH-4` is excluded). The test set has 11 dishes.

| Model | MAE, median ratio | MAE, ratio of means |
|---|---|---|
| Ridge | 21.74 | 21.85 |
| Neural | 25.22 | 25.15 |
| 50/50 | **20.59** | **20.69** |
| Per-class | 22.85 | 22.98 |

## Figures
- [figures/blend_sweep.png](figures/blend_sweep.png) ([svg](figures/blend_sweep.svg)): MAE vs w; val is the selection curve, test is diagnostic only.
- [figures/blend_comparison_mae.png](figures/blend_comparison_mae.png) ([svg](figures/blend_comparison_mae.svg)): test primary and K=1 MAE by model.
- [figures/blend_per_food_mae.png](figures/blend_per_food_mae.png) ([svg](figures/blend_per_food_mae.svg)): per-food test primary MAE.

## Data
[blend_sweep.csv](data/blend_sweep.csv), [comparison_bars.csv](data/comparison_bars.csv), [per_food_blend.csv](data/per_food_blend.csv), [per_dish_predictions_val.csv](data/per_dish_predictions_val.csv), [per_dish_predictions_test.csv](data/per_dish_predictions_test.csv), [per_image_predictions_val.csv](data/per_image_predictions_val.csv), [per_image_predictions_test.csv](data/per_image_predictions_test.csv), [vol3_eval_blend.csv](data/vol3_eval_blend.csv), [angle_eval_blend.csv](data/angle_eval_blend.csv), [logs/summary.json](logs/summary.json).

## Command
```
cd ml && uv run python scripts/experiments/exp012_neural_ridge_blend.py
```
This needs the laptop manifest, the v1 cache, the `cache/depth/dav2_small` maps and `runs/volume/exp011_ruler_depth/best.pt`.

## Limitations
- There are only 11 test and 12 val dishes, about 3 per class. The confidence intervals are wide, and val and test disagree on the best weight.
- Neural checkpoint selection used val.
- This is single-seed and single-split.

## Conclusion
The untuned 50/50 blend is a **promising diversity prior, not yet statistically proven on 11 test dishes**. The honest val-selected blend (`w*=0.00`) does not beat EXP-011. EXP-011 (`24.82` mL) remains the official single-model best. Next step: K-fold grouped cross-validation (or more test dishes) to estimate the blend weight and its gain reliably (D-056).
