# EXP-001 - Nutrition5k audit

**Question:** is the downloaded Nutrition5k overhead subset complete, leak-free and well-behaved enough to use for baselines/pre-training, and what do the labels look like?
**Dataset version:** Nutrition5k as downloaded 2026-12-02 (see `datasets/nutrition5k.md`); 3,490 overhead dishes; project split = official `depth_train_ids` (minus 4 unusable) / `depth_test_ids`.
**Seed:** none (deterministic descriptive statistics). **Hardware:** CPU only. **Code:** `ml/scripts/report/nutrition5k_audit.py` (ml commit `42af6da`+).
**History:** the original audit script (`prepare_manifest.py`, 2026-12-02) lived in the deleted `Nutrition5k` clone; only its outputs survived on the HDD (`nutrition5k/processed/`). This experiment **re-derives every table from those processed CSVs with a new script and cross-checks 31 numbers against the original `sanity_report.json`: 31/31 match** (`../../datasets/nutrition5k/logs/crosscheck_vs_sanity_report.csv`).

This experiment's data, figures and conclusions live in the dataset card folder (single source of truth, no duplication):
- Card: [`../../datasets/nutrition5k.md`](../../datasets/nutrition5k.md)
- CSVs: [`../../datasets/nutrition5k/data/`](../../datasets/nutrition5k/data/) (`dish_values.csv` 3,490 rows is the per-dish raw table; the others are summaries / chart data)
- Figures (PNG 300 dpi + SVG): [`../../datasets/nutrition5k/figures/`](../../datasets/nutrition5k/figures/): `split_counts`, `distributions_hist`, `distributions_box`, `atwater_consistency`, `depth_validity`, `baseline_vs_paper`, `top_ingredients`
- Raw record: `../../datasets/nutrition5k/logs/sanity_report.json` (unmodified copy of the 2026-12-02 audit output)

## Headline results
| Finding | Value | File |
|---|---|---|
| Overhead dishes | 3,490 (cafe1 3,262; cafe2 228) | `overhead_split_cafe_counts.csv` |
| Usable split | train 2,754 / test 507 (all cafe1, no leakage) | `official_split_counts.csv`, `manifest_counts.csv` |
| Excluded | 3 official train ids with no overhead folder + 1 zero-byte depth file | `excluded_from_train_overhead.csv` |
| Image integrity | 10,470 files decoded; only the one 0-byte `depth_raw.png` failed; all 640x480 | `image_integrity.csv` |
| Depth validity | median 84.7% valid pixels; 288 images contain saturated value 65535 | `depth_summary.csv` |
| Label consistency | median |kcal - Atwater| / kcal = 3.9% | `atwater_summary.csv` |
| cafe2 quirk | 228/228 cafe2 overhead dishes have 0 kcal/macros at dish level | `zero_calorie_by_cafe.csv` |
| Mean-prediction baseline (test, train mean) | calories MAE 168.5 kcal (66.0%), mass 121.9 g (61.4%), fat 10.7 g (83.1%), carb 13.7 g (69.7%), protein 15.1 g (86.6%) | `baseline_mae_vs_paper.csv` |
| vs paper Table 3 baseline | 150.8 kcal (60.2%), 124.6 g (58.5%), 8.2 g (67.6%), 12.5 g (62.1%), 10.5 g (62.1%) - different test subset, not directly comparable | same |

**Conclusion:** the subset is usable. Splits are clean; labels are right-skewed (use MAE/Huber); cafe2 must not be used without re-summing from ingredients; depth needs clamping. Nutrition5k cannot be the v1 training set (different foods, no masks, no volume labels) - see decision D-004.
