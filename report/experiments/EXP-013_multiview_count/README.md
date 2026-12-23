# EXP-013 - Multi-view photo count ablation (1 vs 2 vs 3 vs more photos)

Date: 2026-12-23 (Asia/Tehran). Volume target: `vol1_visual_ml`. No retraining. Code: `ml/scripts/experiments/exp013_multiview_count.py`. Parent commit: `f270d40`.

## Plain-English Summary
**Asking users for 2 or 3 photos instead of 1 does not measurably improve volume accuracy.** On the 11 held-out test dishes, averaged over random photo choices:

| Photos | EXP-011 neural | EXP-010 Ridge | 50/50 blend |
|---|---|---|---|
| 1 | 25.25 mL | 26.94 mL | 22.79 mL |
| 2 | 25.44 mL (+0.20 vs 1) | 27.37 mL (+0.42) | 22.62 mL (−0.17) |
| 3 | 24.57 mL (−0.68 vs 1) | 26.87 mL (−0.08) | 22.47 mL (−0.32) |

The changes are below 1 mL. For the 50/50 blend, 3 photos improved only 2 of the 11 test dishes. On the 12 validation dishes, 2 and 3 photos were slightly *worse* than 1 photo for every model (+0.8 to +2.2 mL). Using more than 3 photos (4 to all ~39) does not help either: test MAE stays flat within about ±1 mL.

**Practical conclusion (1–3 photos):** one photo is enough. Extra photos are not worth asking users for, at least with the current models. Counts above 3 are kept only as experimental context. The photos of one dish seem to repeat the same information, so the error is mostly a systematic per-dish bias that averaging cannot remove.

The practical product idea that *does* help is combining models: the 50/50 blend is about 2.5 mL better than neural alone at every photo count (see EXP-012, D-056).

## Question and hypotheses
- Question: how much does dish-level accuracy improve as the number of photos K of the same dish grows?
- Hypothesis: more views reduce random per-photo error, so MAE falls with K.
- Result: **not supported.** MAE is flat from K=1 to K=all.

## Setup
- Same grouped v1 split: val 12 dishes (465 images), test 11 dishes (429 images). Ridge is fit on train only, as in EXP-010. Neural: `runs/volume/exp011_ruler_depth/best.pt` (`n_geo=48`). 50/50 blend: `0.5*neural + 0.5*ridge`, where neural and ridge use the same photo subset. The blend weight is fixed (untuned), as in EXP-012.
- **Photos per dish** (`data/photos_per_dish.csv`): every test dish has 39 photos. Every val dish has 39 except `ESTAMBOLI-10` (36). Most dishes have about 12 photos each from angles A, B and C, plus 3 top views. Therefore **every K is supported by all dishes**, and the same dishes are used for every K.
- **K values:** 1, 2, 3, 4, 6, 8, 12, 16, 24, all (36–39).
- **Subsets:** for each dish and K, 1 deterministic evenly-spaced subset (`evenly_spaced_indices`) plus up to 20 seeded random subsets (seed 42, per dish and K). When K equals the number of photos, there is one "all" subset.
  - Protocol `random_avg`: the per-dish prediction is the mean over all subsets (random + evenly spaced). This is the main result.
  - Protocol `evenly_spaced`: a single deterministic subset per dish. It is noisier, because one particular choice can be lucky or unlucky.
- **What `primary_evenly_spaced` uses:** `dish_view_plans` picks `min(max_views, n) = 4` evenly spaced photos. So the committed "primary" metric is a K=4 evenly-spaced result.
- **Neural view limit:** the model was trained with `max_views=4`, but its attention pooling accepts any number of views. For K>4 the main neural result feeds all K views natively (an extrapolation beyond training). A second variant, `neural_chunk4`, averages neural predictions over consecutive chunks of 4 photos. The two agree within about 0.3 mL. At K=1, feeding 1 unpadded view gives exactly the same predictions as the EXP-011 path, which pads to 4.
- **Ridge:** the mean of per-image Ridge predictions over the subset.
- Seed 42. Hardware: VivoBook, NVIDIA GTX 1050 (CUDA), Python 3.12.16, torch 2.6.0+cu124, scikit-learn 1.9.1. Wall clock 635 s (`logs/run_meta.json`).

## Sanity checks (`data/sanity_checks.csv`)
| Check | Value | Expected |
|---|---|---|
| Test K=1 pooled-over-images MAE, neural | 28.2111 | 28.2111 |
| Test K=1 pooled MAE, Ridge | 29.1712 | 29.1712 |
| Test K=1 pooled MAE, 50/50 | 24.3099 | 24.3099 |
| Test primary (K=4 evenly spaced) dish MAE, neural | 24.8196 | 24.8196 |
| Test primary dish MAE, Ridge | 25.3972 | 25.3972 |
| Test primary dish MAE, 50/50 | 21.3916 | 21.3916 |

**Why K=1 here differs from "k1":** the committed k1 MAE pools all 429 test images (each image is one error). The K=1 result in this experiment is a **dish-level** metric. It averages a dish's single-photo predictions over subsets (about the mean prediction of the dish's photos) and then takes one error per dish. Averaging predictions within a dish cancels part of the per-image noise, so dish-level K=1 (neural 25.25) is lower than pooled k1 (28.21).

## Results: dish MAE (mL), random subsets averaged per dish
| K | Test neural | Test Ridge | Test 50/50 | Val neural | Val Ridge | Val 50/50 |
|---|---|---|---|---|---|---|
| 1 | 25.25 | 26.94 | 22.79 | 32.44 | 26.15 | 28.34 |
| 2 | 25.44 | 27.37 | 22.62 | 34.61 | 27.80 | 29.90 |
| 3 | 24.57 | 26.87 | 22.47 | 33.96 | 26.92 | 29.22 |
| 4 | 24.98 | 25.61 | 22.21 | 34.92 | 27.18 | 30.06 |
| 6 | 25.44 | 26.79 | 22.83 | 34.67 | 27.83 | 30.18 |
| 8 | 24.72 | 26.42 | 22.53 | 33.71 | 26.89 | 29.24 |
| 12 | 25.10 | 25.84 | 22.50 | 34.17 | 27.73 | 29.75 |
| 16 | 24.90 | 26.43 | 22.34 | 34.13 | 27.37 | 29.66 |
| 24 | 25.28 | 26.42 | 22.55 | 34.01 | 27.71 | 29.69 |
| all | 25.17 | 26.19 | 22.49 | 34.06 | 27.61 | 29.67 |

RMSE, MAPE, bias, R² and dish-bootstrap 95% CIs for every row are in `data/summary_by_k.csv`. The evenly-spaced protocol is in the same file and in the lower panels of the figure.

### Paired change vs K=1 (dish-level, random-averaged; negative = better)
| Split | Model | K | Mean change (mL) | 95% bootstrap CI | Improved / worse |
|---|---|---|---|---|---|
| test | neural | 2 | +0.20 | [−2.06, +2.19] | 4 / 7 |
| test | neural | 3 | −0.68 | [−5.18, +2.23] | 2 / 9 |
| test | Ridge | 2 | +0.42 | [−1.85, +2.60] | 4 / 7 |
| test | Ridge | 3 | −0.08 | [−1.77, +1.61] | 5 / 6 |
| test | 50/50 | 2 | −0.17 | [−2.12, +1.73] | 6 / 5 |
| test | 50/50 | 3 | −0.32 | [−3.08, +1.45] | 2 / 9 |
| test | 50/50 | all | −0.30 | [−2.48, +1.31] | 4 / 7 |
| val | 50/50 | 2 | +1.57 | [+0.43, +3.12] | 2 / 10 |
| val | 50/50 | 3 | +0.89 | [−0.37, +2.21] | 5 / 7 |

All rows are in `data/paired_vs_k1.csv`. Every test CI includes 0. On val, several CIs lie entirely above 0, meaning more photos made things slightly worse.

### Per food (test, random-averaged, MAE mL at K = 1 / 2 / 3)
| Food | Dishes | Neural | Ridge | 50/50 |
|---|---|---|---|---|
| estamboli | 3 | 31.19 / 29.59 / 26.15 | 44.28 / 43.16 / 43.07 | 37.73 / 36.38 / 34.61 |
| gheymeh | 3 | 26.69 / 27.51 / 29.15 | 19.62 / 17.97 / 17.68 | 14.90 / 14.20 / 14.68 |
| ghormeh | 2 | 24.71 / 24.39 / 25.40 | 32.78 / 36.53 / 34.23 | 28.75 / 30.46 / 29.81 |
| polo | 3 | 18.21 / 19.94 / 17.87 | 13.04 / 14.86 / 14.94 | 11.76 / 12.07 / 13.24 |

Only estamboli with the neural model improves steadily from 1 to 3 photos (31.2 → 26.2 mL, 3 dishes). The other foods are flat or slightly worse. With 2–3 dishes per food, none of these differences is reliable. See `data/per_food_by_k.csv`.

### Camera angle (`data/angle_analysis.csv`)
- **K=1, test, pooled per image.** Neural: top 26.35, B 28.00, C 28.53, A 28.58 mL. Ridge: A 26.91, C 29.52, B 30.01, top 33.42. 50/50: top 22.50, C 23.93, B 24.44, A 25.00.
- **K=1, val.** Ridge is best on top (25.06) and C (25.65). The best angle is not consistent across splits.
- **K=2, test.** Mixed-angle pairs beat same-angle pairs for neural (25.96 vs 28.27 mL) and 50/50 (23.19 vs 24.32). Ridge shows no difference (28.55 vs 28.40). On val the same direction holds but is smaller.

### vol3 conversion (`data/vol3_by_k.csv`)
Uses the train-only ratios with `use_for_volume_real == 1`, so GHORMEH-4 is excluded. Test, median ratio, random-averaged, at K = 1 / 2 / 3 / all:
- 50/50: 20.96 / 21.16 / 20.74 / 20.66 mL
- Ridge: 22.69 / 22.58 / 22.02 / 21.75 mL
- Neural: 23.99 / 23.82 / 25.04 / 24.54 mL

The photo count makes no meaningful difference for vol3 either.

### Inference cost (`data/inference_timing.csv`)
Neural forward pass on the GTX 1050: about 15–17 ms for K = 1–4, 23 ms at K=8, 59 ms at K=24, 93 ms for all 39. Loading and preprocessing one view costs about 80–105 ms, so cost grows roughly linearly with K. This does not change the conclusion.

## Figures
- [figures/mae_vs_photo_count.png](figures/mae_vs_photo_count.png) ([svg](figures/mae_vs_photo_count.svg)): dish MAE vs K for the three models, val and test, both protocols. Shaded bands are dish-bootstrap 95% CIs. The green band marks the practical range K = 1–3.
- [figures/per_food_mae_vs_photo_count.png](figures/per_food_mae_vs_photo_count.png) ([svg](figures/per_food_mae_vs_photo_count.svg)): per-food test MAE vs K (random subsets).

## Data
[summary_by_k.csv](data/summary_by_k.csv), [per_dish_by_k.csv](data/per_dish_by_k.csv), [per_subset_predictions.csv](data/per_subset_predictions.csv), [per_image_k1_predictions.csv](data/per_image_k1_predictions.csv), [per_food_by_k.csv](data/per_food_by_k.csv), [paired_vs_k1.csv](data/paired_vs_k1.csv), [angle_analysis.csv](data/angle_analysis.csv), [vol3_by_k.csv](data/vol3_by_k.csv), [photos_per_dish.csv](data/photos_per_dish.csv), [sanity_checks.csv](data/sanity_checks.csv), [inference_timing.csv](data/inference_timing.csv), [logs/run_meta.json](logs/run_meta.json), [config.yaml](config.yaml).

## Command
```
cd ml && uv run python scripts/experiments/exp013_multiview_count.py
```

## Limitations
- Only 11 test and 12 validation dishes, so the CIs are wide (about ±3–5 mL).
- The photos of a dish are lab captures from fixed sides and elevations. Real users' photos may vary more, and there extra views could help more.
- For K>4, the neural model extrapolates beyond its training max_views of 4. The chunked-4 variant agrees.
- The evenly-spaced protocol uses a single subset and is noisy.

## Conclusion
Extra photos do not help. Going from 1 to 2 or 3 photos changes test MAE by less than 1 mL, and the change is within noise. Validation gets slightly worse, and larger counts stay flat. **For the product, ask for one photo.** Counts above 3 are experimental context only. Improving accuracy further should come from better models or model combination (EXP-012 50/50), not from more photos (D-057).
