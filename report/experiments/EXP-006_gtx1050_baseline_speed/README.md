# EXP-006 - GTX 1050 baseline speed: Stage 1 YOLO11n-seg and Stage 2 volume net

**Question:** which Stage 1 and Stage 2 training settings make the v1 baseline finish faster on Ali's GTX 1050 4 GB laptop, without starting the full 100-epoch / 60-epoch baseline?
**Dates (Asia/Tehran):** Stage 1 sanity job `job_e73295e515` ran 2026-12-19 23:26:10-23:44:53. The micro-benchmarks and Stage 2 sanity job followed on the same laptop. This record was written 2026-12-20.
**This is a speed experiment.** Stage 2 MAE values after 2 epochs, and the Stage 2 sanity MAE values after 1 epoch, are not final accuracy results. No full baseline training was started for this record.

## Setup
- Hardware: Ali's VivoBook; NVIDIA GeForce GTX 1050, 4096 MiB VRAM, compute capability 6.1; driver 580.196.07; 8 CPU cores; CPU governor `performance`.
- Software: PyTorch 2.6.0+cu124, Ultralytics 8.4.225.
- The dashboard process held about 996 MiB of VRAM during the benchmarks, leaving about 3035 MiB free.
- Stage 1 micro-benchmarks used `fraction=0.05`, which is 134 train images and 504 val images. Per-epoch times in the Stage 1 table are extrapolated from that fraction. Full-run mosaic and plots, as in `job_e73295e515`, were slower than that extrapolation (17.8 min/epoch, about 29.7 h for 100 epochs).
- Stage 2 micro-benchmarks ran 2 epochs with `cache_in_ram=True` and about 23.4 s one-time RAM prep.
- Raw rows: `data/stage1_microbenchmark.csv`, `data/stage2_microbenchmark.csv`, `data/sanity_jobs.csv`, `data/stage1_sanity_diagnosis.csv`, `data/full_run_baseline_note.csv`.
- Figures: `ml/scripts/report/exp006_figures.py` reads those CSVs and writes `figures/stage1_estimated_full_epoch_min.{png,svg,csv}` and `figures/stage2_epoch2_s.{png,svg,csv}`.
- Provenance of this written record: `logs/recording_provenance.json`. The GTX 1050 timings were measured on Ali's laptop; they were not re-run on a machine without that GPU.

Missing from the supplied micro-benchmark record, and therefore not filled in: per-run repeats / standard deviation, `loadavg`, per-run GPU clocks, and the micro-benchmark random seed. Those items were recorded for the Stage 1 sanity job where noted below.

## Sanity checks
Data: `data/sanity_jobs.csv`.

| job | stage | outcome |
|---|---|---|
| `job_e73295e515` | Stage 1, 1 epoch | completed in 18 min 43 s (1,123 s); 671/671 steps; `final_loss` 5.8658342361450195 |
| `job_f5d476eec0` | Stage 2, first attempt | failed with `ValueError: Unknown scheme for proxy URL URL('socks://127.0.0.1:10808')` while downloading pretrained weights |
| `job_f5d476eec0` | Stage 2, retry | completed: 13/13 steps; `final_loss` 0.6707279429985926; multi-view MAE 74.66703796386719 mL; single-view MAE 72.36578369140625 mL; 58 s |

### Stage 1 sanity diagnosis (`job_e73295e515`)
Data: `data/stage1_sanity_diagnosis.csv`. Ran on `cuda:0`. Mid-run GPU utilization 99%, memory controller 88%, P0, 1759 MHz core, 3504 MHz memory, 63-74 C.

| part | recorded time |
|---|---|
| startup | 38 s |
| training | 1,049 s across 671 batches, about 1.56 s/batch |
| validation, plots and save | about 36 s |
| `results.csv` epoch 1 train+val | 1,070.52 s |
| wall clock | 1,123 s (23:26:10 to 23:44:53 UTC+3:30) |

`amp: false` was the largest bottleneck. `cache=ram` gave no speedup. Raising batch 4 to 8 in fp32 gave no speedup.

## Stage 1 results
Data: `data/stage1_microbenchmark.csv`. Figure: `figures/stage1_estimated_full_epoch_min.png`. Times below are the recorded values. Estimated full-epoch and 100-epoch columns were left empty for the two OOM rows.

| name | imgsz | batch | amp | workers | deterministic | other | train 5% (s) | extrapolated train/epoch (s) | val/epoch (s) | estimated full epoch | estimated 100 epochs | peak allocated/reserved (MiB) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_base | 640 | 4 | False | 2 | True | | 44.96 | 899.1 | 33.8 | 15.5 min | ~25.9 h | 1299/1588 | OK |
| s1_b8_w4 | 640 | 8 | False | 4 | True | | 45.89 | 917.7 | 33.0 | 15.8 min | ~26.4 h | 2476/2866 | OK |
| s1_b12_w4 | 640 | 12 | False | 4 | True | | 46.00 | 919.9 | 34.5 | — | — | 2857/2908 | OOM, auto-reduced to batch 6 |
| s1_b8_ram | 640 | 8 | False | 4 | True | cache=ram | 46.46 | 929.2 | 35.5 | 16.1 min | ~26.8 h | 2474/2836 | OK |
| s1_b8_nondet | 640 | 8 | False | 4 | False | | 33.88 | 677.6 | 34.7 | 11.9 min | ~19.8 h | 2476/2866 | OK |
| s1_b8_ovmask | 640 | 8 | False | 4 | False | overlap_mask=True | 34.02 | 680.4 | 34.5 | 11.9 min | ~19.9 h | 2474/2834 | OK |
| s1_512_b8 | 512 | 8 | False | 4 | True | | 29.85 | 597.1 | 27.1 | 10.4 min | ~17.3 h | 1615/2116 | OK |
| s1_512_b16 | 512 | 16 | False | 4 | True | | 30.06 | 601.3 | 26.5 | — | — | 2860/2894 | OOM, auto-reduced to batch 8 |
| s1_b8_amp | 640 | 8 | True | 4 | True | | 12.61 | 252.2 | 41.6 | 4.9 min | ~8.2 h | 1489/2044 | OK |
| s1_val_s1_b8_amp | 640 | 8 | True | 4 | True | val=True | 12.29 | 245.7 | 43.4 | 4.8 min | ~8.0 h | 1489/2146 | OK |
| s1_b8_amp_nondet | 640 | 8 | True | 4 | False | | 11.42 | 228.5 | 37.7 | 4.4 min | ~7.4 h | 1441/2102 | OK |
| s1_b12_amp | 640 | 12 | True | 4 | False | | 10.78 | 215.6 | 40.6 | 4.3 min | ~7.1 h | 2117/2566 | OK |
| s1_512_b8_amp | 512 | 8 | True | 4 | False | | 12.41 | 248.2 | 28.5 | 4.6 min | ~7.7 h | 945/1582 | OK |

Chosen Stage 1 row: `s1_b8_amp_nondet` (imgsz 640, batch 8, AMP, workers 4, deterministic false). `s1_b12_amp` was slightly faster and fitted, but batch 8 leaves more VRAM headroom while the dashboard is open.

## Stage 2 results
Data: `data/stage2_microbenchmark.csv`. Figure: `figures/stage2_epoch2_s.png`. MAE is **after only 2 epochs** and is not a final accuracy result.

| name | batch_size | amp | workers | epoch 1 (s) | epoch 2 (s) | estimated 60 epochs including prep | peak allocated/reserved (MiB) | epoch 2 multi-view MAE (mL), 2 epochs only | status |
|---|---|---|---|---|---|---|---|---|---|
| s2_b4_fp32_w2 baseline | 4 | False | 2 | 4.46 | 3.56 | ~4.0 min | 614/930 | 56.2 | OK |
| s2_b8_fp32_w2 | 8 | False | 2 | 3.41 | 3.06 | ~3.5 min | 1007/1462 | 62.4 | OK |
| s2_b8_fp32_w4 | 8 | False | 4 | 4.23 | 3.71 | ~4.1 min | 1009/1462 | 55.6 | OK |
| s2_b8_amp_w4 | 8 | True | 4 | 7.48 | 6.89 | ~7.3 min | 589/816 | 59.4 | OK |
| s2_b16_fp32_w4 | 16 | False | 4 | 4.49 | 3.60 | ~4.0 min | 1700/2726 | 75.8 | OK |
| s2_b16_amp_w4 | 16 | True | 4 | 7.30 | 7.10 | ~7.5 min | 960/1422 | 75.6 | OK |

## Interpretation
On this Pascal card, YOLO11n-seg AMP is much faster than fp32: `s1_base` extrapolated 15.5 min/epoch versus `s1_b8_amp_nondet` 4.4 min/epoch. That is the opposite of the Stage 2 / EXP-002 result, where fp16 autocast is slower. Deterministic=false also helped Stage 1. Cache in RAM and `overlap_mask=true` did not. imgsz 512 was faster, but the baseline keeps 640.

Stage 2 AMP roughly doubled epoch time (3.56 s to 6.89 s at the compared AMP rows). Larger Stage 2 batches did not give a useful win over the existing batch 4 / fp32 / workers 2 baseline, whose 60-epoch estimate is already about 4 minutes.

This revises the blanket "fp32 only on the GTX 1050" rule: it still holds for the Stage 2 volume net (D-009), and it does not hold for Stage 1 YOLO11n-seg (D-046).

## Decision
- Stage 1 `configs/baseline_seg_v1.yaml`: keep `imgsz: 640`, `epochs: 100`, `patience: 30`, `overlap_mask: false`, `cache: false`; set `amp: true`, `batch: 8`, `workers: 4`, `deterministic: false`.
- `enqueue-baseline` must use the Stage 1 config AMP value. `train_seg.train` must pass `deterministic` to Ultralytics.
- Stage 2 `configs/baseline_volume_v1.yaml`: keep `batch_size: 4`, `amp: false`, `num_workers: 2`, `cache_in_ram: true`.
- Decisions D-046 and D-047. Full baseline training was not started.

## Limitations
- Stage 1 per-epoch and 100-epoch times are extrapolated from `fraction=0.05`. The full sanity epoch with mosaic and plots was 17.8 min, versus 15.5 min extrapolated for the same fp32 batch-4 setting.
- Micro-benchmarks are single runs. Repeats and standard deviations were not recorded.
- The dashboard held about 996 MiB of the 4096 MiB card.
- Two Stage 1 settings OOMed and Ultralytics auto-reduced the batch; those rows have no estimated full-run times.
- Stage 2 MAE after 2 epochs is not a model-quality result.
- `deterministic: false` trades bitwise repeatability for speed; the training seed is still set.
- Proxy download of pretrained Stage 2 weights failed once with scheme `socks://` and succeeded on retry. That is an environment issue, not a training-speed result.
