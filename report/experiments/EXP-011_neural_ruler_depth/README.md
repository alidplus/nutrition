# EXP-011 - Neural Stage 2 with plate-ruler + depth height features

**Question:** does the opt-in neural Stage 2 net, given the same 48-d vector as the EXP-010 Ridge winner (`geo14 + metric21 + depth13`), beat the committed visual-volume baselines on the grouped v1 split?
**Status (2026-12-22, Asia/Tehran):** scaffold only. Training, oracle eval, ONNX export, figures, and the `ghormeh` / `vol3` diagnostic need Ali's laptop (`ml/cache/v1_640/`, `ml/cache/depth/dav2_small/`, `manifest_with_splits.csv`, GTX 1050). Those sections are marked *Pending laptop run*. No MAE, R², or conversion number in this README is estimated or filled in by hand.
**Volume target:** Stage 2 is trained and scored on `vol1_visual_ml`. Real volume (`vol3`) is **not** the training target. The diagnostic script evaluates the class-dependent `vol3 / vol1` conversion separately.

This README is the standalone scaffold record for EXP-011. `report/README.md`, `report/decisions.md`, `report/journal.md`, and every file under `report/experiments/EXP-010_*` are left unchanged so this experiment can merge without colliding with other documentation edits.

## Why this test exists
EXP-010 `geo14_plus_ruler_plus_depth_ridge` is the current best held-out Ridge score on **54 train → 11 test dishes / 429 images**: **25.40 mL MAE** (`data/depth_ablation_summary.csv` in EXP-010, dish / `primary_evenly_spaced`). EXP-009 Ridge was **28.02 mL**. Neural Stage 2 still sits behind those zero-pixel models: EXP-007 v1 **30.17 mL**, EXP-009 plate-ruler Stage 2 **29.65 mL**.

EXP-009 and EXP-010 both showed that concatenating food/plate one-hot ids **hurts** generalisation. EXP-011 therefore trains the neural net on the 48 geometric/depth features only. The Stage 2 graph still receives `food_idx` / `plate_idx` as the existing class-embedding inputs; those ids are not appended to `geo`.

`ghormeh` remains the awkward class. On EXP-010 Ridge, `GHORMEH-3` (true 140 mL) is overpredicted by **+43.91 mL** and `GHORMEH-5` (true 160 mL) by **+31.40 mL**. The diagnostic script asks whether that bias tracks plate type, true `vol1`, weight, and depth-height stats, and whether a train-only `vol3/vol1` ratio can convert visual volume to real volume without test leakage.

Jargon used below, in one line each:

- **n_geo:** width of the Stage 2 `geo` input. v1 = 14, EXP-009 plate-ruler = 35, EXP-011 ruler+depth = 48.
- **MAE:** mean absolute error in mL on `vol1_visual_ml` unless a table says `vol3_real_ml`.
- **primary_evenly_spaced:** one K=min(4, n) subset per dish, evenly spaced on sorted `image_id` (EXP-007 protocol).
- **k1:** every test photo scored alone.
- **Ridge:** zero-pixel linear model with L2 penalty, fit on train only.

## Setup
- Code: `python -m nutrition_ml.exp011_neural_ruler_depth` (`ml/src/nutrition_ml/exp011_neural_ruler_depth.py`).
- Config: `ml/configs/volume_v3_ruler_depth.yaml` (`use_plate_ruler: true`, `use_depth_features: true`, `target: vol1_visual_ml`, seed 42, fp32).
- Features, in order: 14 `FEATURE_NAMES`, then 21 `METRIC_FEATURE_NAMES`, then 13 `DEPTH_FEATURE_NAMES`. Same order as EXP-010 `geo14_plus_ruler_plus_depth_ridge`.
- Depth cache (gitignored): `ml/cache/depth/dav2_small/<image_id>.npy`.
- Photos: `ml/cache/v1_640/`.
- Checkpoints (gitignored): `ml/runs/volume/exp011_ruler_depth/`. Never commit `*.pt` / `*.onnx`.
- Diagnostic: `ml/scripts/experiments/diagnose_ghormeh_and_vol3.py`.
- Split: same grouped v1 train/val/test split as EXP-007 / EXP-008 / EXP-009 / EXP-010 (`seed=42`).
- Privacy: public CSVs drop `source`, `note`, and image paths. Cooker labels, if kept, are only `self-cooked` or `other person`.

Backward compatibility:

| checkpoint | `n_geo` | config flag |
|---|---:|---|
| v1 Stage 2 | 14 | `use_plate_ruler: false` |
| EXP-009 plate-ruler Stage 2 | 35 | `use_plate_ruler: true` |
| EXP-011 ruler+depth Stage 2 | 48 | `use_plate_ruler: true` and `use_depth_features: true` |

## Commands (Ali's laptop / VivoBook)

CPU smoke (also runs on a machine with no cache; writes a tiny checkpoint under the gitignored run dir):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode smoke --device cpu --seed 42
```

Train (~6-7 min on the GTX 1050 after the EXP-010 depth cache exists). Stage 2 stays fp32. Checkpoints land in `ml/runs/volume/exp011_ruler_depth/`:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode train --device auto --seed 42
```

Equivalent trainer call:

```bash
cd ml
.venv/bin/python -m nutrition_ml.train_volume --config configs/volume_v3_ruler_depth.yaml --run-name exp011_ruler_depth
```

Oracle eval on the held-out test split (`k1` and `primary_evenly_spaced`, `vol1_visual_ml`):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode eval --charts --device auto --seed 42 \
  --manifest runs/queue/jobs/job_bdea80829d/manifest_with_splits.csv
```

ONNX export with the `n_geo=48` width guard (PyTorch vs ONNX Runtime max abs diff):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode export --device cpu --seed 42 \
  --ckpt runs/volume/exp011_ruler_depth/best.pt
```

Redraw figures from the CSVs (does not re-run models):

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp011_neural_ruler_depth --mode figures --charts --seed 42
```

Read-only `ghormeh` bias + `vol3` conversion diagnostic:

```bash
cd ml
.venv/bin/python scripts/experiments/diagnose_ghormeh_and_vol3.py \
  --manifest data_manifest/dishes.csv \
  --splits data_manifest/splits.csv
```

If a stripped dishes table without `vol3_real_ml` is used, pass that file with `--manifest`. The script records `missing_vol3` and still writes the `ghormeh` / outlier tables.

`--mode all` runs train, eval, then export. Missing laptop files write a status JSON under `logs/` and do not invent metrics.

## Hypotheses
1. **H1 (neural 48-d):** EXP-011 Stage 2 primary MAE beats EXP-009 neural **29.65 mL** and EXP-007 **30.17 mL**.
2. **H2 (vs Ridge):** the neural net may or may not beat EXP-010 Ridge **25.40 mL**. One seed is not a replacement test.
3. **H3 (ghormeh):** depth height features reduce the `GHORMEH-3` / `GHORMEH-5` overprediction.
4. **H4 (vol3):** a train-only class ratio converts oracle `vol1` and EXP-010 Ridge `vol1` predictions into `vol3` with reported MAE/RMSE/R² on val and test.

H1-H4 stay open until the laptop run.

## Neural Stage 2 (*Pending laptop run*)
Needs `manifest_with_splits.csv`, `ml/cache/v1_640/`, `ml/cache/depth/dav2_small/`, and a trained `best.pt`. This VM has none of those laptop files, so no eval CSV is written.

When the laptop run finishes, this section will report, from the CSVs only:

| model | n_geo | dish MAE (mL) | source |
|---|---:|---:|---|
| EXP-007 v1 Stage 2 | 14 | 30.165835293856535 | committed EXP-007 |
| EXP-009 plate-ruler Stage 2 | 35 | 29.654556274414062 | committed EXP-009 |
| EXP-009 `geo14_plus_ruler_ridge` | 35 | 28.024979331276633 | committed EXP-009 |
| EXP-010 `geo14_plus_ruler_plus_depth_ridge` | 48 | 25.397233096036043 | committed EXP-010 |
| EXP-011 neural ruler+depth | 48 | *Pending laptop run* | this experiment |

Also pending: `data/neural_stage2_oracle_per_food.csv`, `data/neural_stage2_oracle_per_dish.csv`, `data/neural_stage2_oracle_by_angle.csv`, `data/training_curve.csv`, `data/onnx_parity.csv`.

Figures that wait on those CSVs:

| Figure | Source CSV |
|---|---|
| `figures/comparison_primary_mae.{png,svg}` | `data/comparison_vs_baselines.csv` |
| `figures/per_food_mae.{png,svg}` | `data/neural_stage2_oracle_per_food.csv` |
| `figures/error_by_angle.{png,svg}` | `data/neural_stage2_oracle_by_angle.csv` |
| `figures/training_curve.{png,svg}` | `data/training_curve.csv` |

## Diagnostic: ghormeh bias and vol3 (*Pending laptop run*)
The committed `ml/data_manifest/dishes.csv` **does** contain `vol3_real_ml` and `ratio_vol3_over_vol1`. The diagnostic still accepts `--manifest` so a stripped table can be tested.

Pending outputs under `data/diagnostics/`:

- `ghormeh_bias_breakdown.csv` — dish, plate, true `vol1`, weight, EXP-009/010 error, optional depth stats
- `ghormeh_train_test_distribution.csv` — train vs test `ghormeh` volumes
- `vol3_ratios_train_only.csv` — median ratio, ratio-of-means, OLS zero-intercept slope, fit on train only
- `vol3_conversion_eval.csv` — val/test MAE/RMSE/R² from oracle `vol1` and from EXP-010 Ridge predictions
- `manifest_outlier_audit.csv` — z-scores for `GHEIMEH-4a`, `GHORMEH-4`, `ESTAMBOLI-19`, `POLO-3` (kept, never removed)

## Limitations
- Test volume metrics, once measured, still cover 11 dishes.
- Headline EXP-011 numbers are `vol1_visual_ml`. `vol3` conversion is a separate diagnostic, not a Stage 2 training target.
- Depth maps are relative; millimetre scale still comes from the plate ruler.
- Official timings need the laptop GTX 1050 and the `performance` CPU governor.
- Pilot inference (`n_geo=14` default checkpoint) is unchanged. EXP-011 eval uses this experiment script so the 48-d depth cache is read.

## Conclusion
The EXP-011 scaffold can train, evaluate, export, and diagnose a 48-d ruler+depth Stage 2 net. Whether that net beats **25.40 mL** remains *Pending laptop run*.
