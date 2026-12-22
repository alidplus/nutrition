# EXP-007 - v1 baseline test-set evaluation and inference-speed benchmark

**Question:** on the held-out v1 test split, how well do the trained Stage 1 (YOLO11n-seg) and Stage 2 (FastMultiViewVolumeNet) baselines recover food/plate class and **visual volume (vol1, mL)** from one photo and from several photos, and how fast is each model in PyTorch and ONNX?
**Status (2026-12-22, Asia/Tehran):** the evaluation script and this scaffold are in the repository. **Test-set metrics have not been measured yet.** Every accuracy and latency cell below that depends on the laptop run is marked *Pending laptop run*. No number in those cells is estimated or filled in by hand.
**Volume target:** Stage 2 was trained on `vol1_visual_ml`. Real volume (`vol3`) is **not** computed: the repository does not implement the class-dependent vol3/vol1 conversion (D-024). All volume errors in this experiment are visual-volume errors.

## Setup
- Hardware for the pending run: Ali's laptop (NVIDIA GTX 1050 4 GB, Pascal sm_61). Official latency numbers require the CPU governor `performance` on every core (D-017, AGENTS.md rule 10). The script records `cpu_governor`, `power_mode`, `/proc/loadavg` and GPU name in `logs/eval_meta.json` and does not invent a governor.
- Software: project venv (`torch==2.6.0+cu124`). Exact versions of the laptop run will be copied from `logs/eval_meta.json`.
- Split: fixed v1 **test** split, grouped by `batch_group` / `dish_id` (no photo of a test dish is in train or val).
- Volume evaluation uses `ml/runs/queue/jobs/job_bdea80829d/manifest_with_splits.csv`. On the laptop that file has **test = 429 rows / 11 dishes**.
- Stage 1 YOLO test split has **13 dishes / 507 images**. Two of those dishes, **GHORMEH-9** and **GHORMEH-10**, have empty `vol1_visual_ml` (`use_for_volume_visual=0` in `ml/data_manifest/dishes.csv`), so they stay in Stage 1 segmentation / class scoring and are excluded from volume MAE. The YOLO image folders contain **symlinks**; the script lists them with `Path.iterdir()` and does not skip links.
- Seed: 42 (CLI `--seed`). Multi-view subsets are deterministic (see below).
- Privacy (D-019 / D-030): public CSVs keep an allowlist of ids, class names, volumes and errors. Private Excel columns (`source`, `note`, home/cafeteria/provider details) are dropped. Image paths are used in memory and are not written to the public CSVs. No photos or masks are committed.

### Checkpoints (laptop paths, gitignored)
| Stage | File | Notes already verified on the laptop |
|---|---|---|
| Stage 1 PyTorch | `ml/runs/seg/job_b6a84f99db-from-weights/weights/best.pt` (5.8 MB) | Continuation of `job_b6a84f99db`: 82 original epochs + 18 weights-only epochs = 100. Best checkpoint is continuation epoch 18. **Validation** (not test) mask mAP50 = 0.99987, mask mAP50-95 = 0.9977. |
| Stage 1 ONNX | `ml/runs/seg/job_b6a84f99db-from-weights/weights/best.onnx` (11.0 MB, opset 18) | Exported 2026-12-21 01:19 Asia/Tehran. |
| Stage 2 PyTorch | `ml/runs/queue/jobs/job_bdea80829d/best.pt` (19 MB) | 60/60 epochs finished 2026-12-20 07:13 Asia/Tehran. Best **validation** checkpoint is epoch 30: val multi-view MAE = 31.675 mL, val single-view MAE = 32.107 mL. Backbone `mobilenetv3_large_100`, target `vol1_visual_ml`, `max_views: 4`. |
| Stage 2 ONNX | `ml/runs/queue/jobs/job_bdea80829d/volume_net.onnx` (18 MB) | Exported 2026-12-22 13:28 Asia/Tehran with `python -m nutrition_ml.export`. |

These validation numbers are **not** test-set results.

### Stage 2 ONNX parity already verified on dummy inputs (CPU)
Recorded on the laptop after export. These are dummy-tensor diffs, not test-dish diffs.

| shape | max \|dvolume\| |
|---|---|
| B=1 K=1 | 0.00e+00 mL |
| B=1 K=2 | 6.10e-05 mL |
| B=2 K=3 | 1.53e-05 mL |

Real test-dish PyTorch vs ONNX Runtime diffs will be written to `data/stage2_onnx_parity_real.csv` by the pending run.

## What the script measures
Command (from `ml/`, after `git pull` and with the laptop checkpoints and cache present):

```bash
cd ml
.venv/bin/python -m nutrition_ml.eval_baselines --charts --device auto
```

That single command writes CSVs under `data/`, logs under `logs/`, and (because of `--charts`) PNG 300 dpi + SVG under `figures/`. Charts can be redrawn later from the CSVs with:

```bash
cd ml/scripts/report
../../.venv/bin/python exp007_figures.py
```

### Stage 1
Ultralytics `model.val(..., split='test')` on `best.pt`, and on `best.onnx` when that file exists. Outputs: `data/stage1_test_summary.csv`, `data/stage1_test_per_class.csv`, `logs/stage1_eval.json`. Plots are disabled so validation does not write photos.

### Stage 2 oracle
Ground-truth masks and ground-truth food/plate ids from the manifest. Inputs are packed with `pilot.pipeline.pack_stage2_batch` (same crop and 14 geometry features as the pilot). Every test photo is scored at K=1. Each dish is also scored on deterministic multi-view subsets:

| `view_mode` | Rule |
|---|---|
| `k1` | every photo alone |
| `primary_evenly_spaced` | K = min(4, n) photos, evenly spaced on sorted `image_id` |
| `chunked_k4` | non-overlapping windows of 4 along sorted `image_id`, only when n > 4 |
| `seeded_random_k4` | seeded size-4 subsets, only when n > 4 (`--n-random-subsets`, default 5) |

Headline multi-view numbers use `primary_evenly_spaced`. The other modes measure how much the chosen photos change the dish prediction.

Outputs: `data/stage2_oracle_per_image.csv`, `data/stage2_oracle_per_dish.csv`, `data/stage2_oracle_per_food.csv`, `data/stage2_oracle_per_plate.csv`, `data/stage2_oracle_summary.csv` (MAE, RMSE, MAPE, %MAE = MAE / mean ground truth, signed bias, median AE, max AE, R², bootstrap 95% CI of MAE over dishes).

### End-to-end (Stage 1 + Stage 2)
Same 11 volume-test dishes. Stage 1 is `pilot.segment.YoloSegmenter`. Stage 2 packing is again `pack_stage2_batch`, so this path matches the pilot. A missed plate or food is recorded (`n_failed`, `failure_rate`, `failure_reason`) and does not abort the run. Multi-view subsets are the **same** `image_id` lists as the oracle, so oracle vs end-to-end is paired. `data/oracle_vs_e2e_summary.csv` reports oracle MAE (Stage 2 with perfect masks/classes), end-to-end MAE, and the delta (end-to-end minus oracle), which is the extra error from Stage 1.

### Speed
File sizes in `data/model_sizes.csv`. Latency after warmup, with `torch.cuda.synchronize()` on CUDA: Stage 1 at imgsz 640; Stage 2 at K=1 and K=4; PyTorch and ONNX; CPU, plus CUDA when available. Summaries (`mean_ms`, `std_ms`, `median_ms`, `p95_ms`, `min_ms`, `max_ms`) in `data/latency_summary.csv`; every timed iteration in `data/latency_raw.csv`. Dummy inputs are used for timing so the measurement does not depend on disk decode.

## Results
**Pending laptop run.** Do not quote a test MAE, test mAP, or latency from this README until the CSVs exist.

| Item | Value |
|---|---|
| Stage 1 test mask mAP50 / mAP50-95 | Pending laptop run (`data/stage1_test_summary.csv`) |
| Stage 2 oracle K=1 MAE (mL) | Pending laptop run (`data/stage2_oracle_summary.csv`, `view_mode=k1`) |
| Stage 2 oracle primary multi-view MAE (mL) | Pending laptop run (`view_mode=primary_evenly_spaced`) |
| End-to-end K=1 MAE (mL) and failure rate | Pending laptop run (`data/e2e_summary.csv`) |
| End-to-end primary multi-view MAE (mL) | Pending laptop run |
| Oracle vs end-to-end delta MAE (mL) | Pending laptop run (`data/oracle_vs_e2e_summary.csv`) |
| Stage 2 real-input ONNX max/mean abs diff (mL) | Pending laptop run (`data/stage2_onnx_parity_real.csv`) |
| Latency median / p95 (ms) | Pending laptop run (`data/latency_summary.csv`) |
| Model sizes (MB) | Pending laptop run (`data/model_sizes.csv`) |

## Figures
Generated only from the CSVs, and only when the source CSV exists and is non-empty:

| Figure | Source CSV |
|---|---|
| `figures/stage1_mask_map_per_class.{png,svg}` | `data/stage1_test_per_class.csv` |
| `figures/per_dish_true_vs_pred_vol1.{png,svg}` | `data/stage2_oracle_per_dish.csv`, `data/e2e_per_dish.csv` |
| `figures/per_food_mae_comparison.{png,svg}` | oracle/e2e per-image and per-food CSVs |
| `figures/bland_altman_vol1.{png,svg}` | per-dish oracle and e2e CSVs |
| `figures/latency_comparison.{png,svg}` | `data/latency_summary.csv` |

## Limitations
- Test volume metrics cover 11 dishes. That is a small grouped test set; bootstrap CIs will be wide.
- Two segmentation test dishes have no vol1 label.
- vol3 is not reported.
- Latency on this repository's CI machine is not measured; the laptop run is the measurement.
- Official speed numbers need governor `performance`. If the laptop run is on another governor, the CSVs still exist but must not be quoted as official benchmarks.

## Conclusion
Pending laptop run. After the command above finishes, copy the measured rows from the CSVs into this section. Do not fill the tables from memory.
