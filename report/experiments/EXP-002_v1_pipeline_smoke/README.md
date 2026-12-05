# EXP-002 - v1 pipeline smoke test and performance measurements

**Question:** does the v1 scaffold (mask geometry -> multi-photo volume network -> ONNX) run end to end on the real sample photos, and how fast is it on the project hardware (GTX 1050 4 GB, 4C/8T laptop CPU)? Is fp16 mixed precision worthwhile on this GPU?
**This is NOT an accuracy experiment:** no model has been trained, weights are random (`pretrained=False`, seed 0) and no volume labels exist yet. Only correctness, speed and memory are measured.
**Dates (Asia/Tehran):**
- original smoke test 2026-12-02 ~19:00-19:22, CPU governor `performance` (Ali, cpupower-gui), result `logs/smoke_test_2026-12-02_original_run.json` (medians only; no per-iteration file);
- controlled re-measurement 2026-12-05 23:07-23:14, CPU governor `powersave` (not known at the time), wall 335.6 s, raw `data/*_raw_powersave.csv`, log `logs/measure_all.log`;
- controlled re-measurement 2026-12-05 23:42:52-23:45:33, CPU governor `performance` on all 8 CPUs (confirmed before/during/after; snapshots `logs/power_state_2026-12-05_performance_{before,after}.txt`), wall 161 s for train_step+latency, raw `data/*_raw_performance.csv`, log `logs/measure_train_step_latency_performance.log`.

**Code:** measurements `ml/scripts/report/exp002_measure.py` (writes raw CSVs tagged with `power_mode` and `cpu_governor`; aborts unless the governor is `performance`, unless `--allow-any-governor`); figures/summaries `ml/scripts/report/exp002_figures.py` (reads only the CSVs). Model code: `ml/src/nutrition_ml/`. Seed 0. Config: `ml/configs/v1.yaml`.

**Official condition going forward:** CPU governor `performance` (D-017). The tables in sections 2-3 below are from the 23:42 performance run. The powersave run is kept as a comparison (section 3b).

**Setup (both controlled runs, same protocol):** torch 4 threads, ONNX Runtime 4 threads (`intra_op=4`), OpenCV 1 thread (and 8 for geometry comparison); blocks run strictly sequentially, each waiting for 1-min load average <= 2.5 (training) / 3.5 (latency) for up to 90/30 s. Timing inputs are synthetic random uint8 (content does not change compute); real sample photos for geometry and for the real-input ONNX parity check. Machine state per block: `data/load_log_{power_mode}.csv` (combined `data/load_log.csv`); every raw row has `power_mode` and `cpu_governor`.

**Load at the official (performance) run:** 1-min load average 0.68 at start, 0.7-1.5 during training steps, 1.5-3.4 during latency (the later backbone blocks). AC power on. GPU clocks 139 MHz idle to 1,784 MHz (P0) during blocks. Frequency driver `acpi-cpufreq`; `energy_performance_preference` is not exposed. Observed `scaling_cur_freq` often exceeded the ACPI 2.30 GHz cap (AMD boost).

## 1. Geometry features from the two sample photos
Data: `data/geometry_features.csv`; figure `figures/geometry_features.png`; (private overlay with the photos: `report/private/...geometry_overlay_PRIVATE.png`, not committed).

| feature (dimensionless) | sample1 (oblique/side) | sample2 (top-down) |
|---|---|---|
| dish_aspect_ratio (dish bbox h/w) | **0.357** | **0.994** |
| dish_ellipse_ratio (minor/major axis) | 0.356 | 0.997 |
| food_area_ratio (food / dish area) | 0.412 | 0.380 |
| food_width_ratio | 0.586 | 0.616 |
| food_height_ratio | 0.712 | 0.642 |
| food_fill_ratio | 0.785 | 0.761 |
| dish_image_frac (dish area / image) | 0.328 | 0.125 |

All 14 features are in the CSV. **Check passed:** the top-down photo has aspect ~1 (0.994), the oblique one 0.357 (< 0.5) - the aspect ratio/ellipse ratio therefore encode camera elevation, as designed. Masks were cleaned (food inside dish in 100% of pixels for both samples, `datasets/v1_samples/data/mask_relation.csv`).

Pre-processing time per photo (median; p5-p95 in `data/geometry_timing_summary.csv`; 200 iterations after 10 warm-ups, 50 for disk-inclusive):

| stage | sample1, 1 thread | sample2, 1 thread | sample1, 8 threads | sample2, 8 threads |
|---|---|---|---|---|
| mask features only (target < 5 ms) | 2.13 ms | 2.09 ms | 2.22 ms | 1.80 ms |
| features + 5-channel 224 px crop | 6.30 ms | 5.21 ms | 5.14 ms | 4.60 ms |
| full `load_view` incl. JPEG decode of 3 files (HDD cache warm) | 31.9 ms | 29.7 ms | 31.6 ms | 29.8 ms |

Finding: mask-feature extraction meets the < 5 ms target; building the 5-channel crop adds ~3 ms; **JPEG decoding dominates (~25 ms)**, which is why the training dataset caches decoded crops in RAM (`train.cache_in_ram`). (An earlier, less loaded run on 2026-12-02 with 8 OpenCV threads gave 0.8-1.0 ms for features only and 2.1-2.3 ms for features + crop; today's busier machine is 2-2.5x slower with the same code.)
Figure: `figures/geometry_timing.png`.

## 2. Training step: fp32 vs fp16 autocast (GTX 1050)
Setup: full model (4.67 M parameters, MobileNetV3-L), one training step = forward + backward + AdamW update, 4 views per dish, batch of 2/4/8 dishes, 3 warm-up steps then **10 timed repeats per condition**, each condition in a fresh process, 2 precisions x cudnn.benchmark off/on. Official numbers are the **performance-governor** run. Raw: `data/train_step_raw_performance.csv` and `data/train_step_raw_powersave.csv` (combined `data/train_step_raw.csv`); summaries `data/train_step_summary.csv` (official) and `data/train_step_summary_by_power_mode.csv`; figures `figures/train_step_fp32_vs_fp16.png`, `figures/train_step_power_mode.png`.

| condition (batch 8 dishes x 4 views), governor = performance | step time, mean +/- std (ms) | steady-state peak VRAM (MiB) | peak VRAM during warm-up (MiB) |
|---|---|---|---|
| fp32, cudnn.benchmark=0 | 271.0 +/- 0.4 | 1,475.8 | 1,480.8 |
| fp32, cudnn.benchmark=1 | 263.8 +/- 0.7 | 1,484.2 | 2,018.7 |
| fp16 autocast, cudnn.benchmark=0 | 707.8 +/- 2.9 (**2.61x slower**) | 834.1 | 834.9 |
| fp16 autocast, cudnn.benchmark=1 | 697.1 +/- 1.4 (2.57x slower) | 838.1 | **3,610.6** |

The same four conditions under `powersave` were 276.6 / 268.3 / 719.8 / 703.7 ms: only about 2% slower. Training is GPU-bound, so the CPU governor barely matters here (see `figures/train_step_power_mode.png`). Same fp16/fp32 ratio at smaller batches (2.33x at B=2, 2.50x at B=4, performance). Memory std over repeats is 0 (deterministic allocator); VRAM is unchanged across governors.
**Conclusions.** (1) fp16 on Pascal (no tensor cores) is 2.3-2.6x *slower* -> train in fp32 (`amp: auto`). (2) fp16 does use ~43% less steady-state VRAM, but fp32 at the planned batch needs only ~1.5 GiB of 4 GiB. (3) **Correction of the 2026-12-02 note** that "fp16 uses more VRAM": that observation (3,610 MB vs 2,018 MB) was an artefact of `cudnn.benchmark=True`, whose autotuning briefly allocates a large workspace (see the warm-up column); steady-state memory favours fp16. (4) cudnn.benchmark changes speed by only ~3% here and can spike VRAM to 3.6 GiB of the 4 GiB card -> keep it off.

## 3. Inference latency (batch = 1 dish)
Backends: GPU fp32, GPU fp16 (autocast), CPU PyTorch (4 threads), CPU ONNX Runtime (4 threads, model exported with opset 17). K = number of photos of the dish. **Default backbone MobileNetV3-L: 20 warm-up + 100 timed iterations per cell**; alternative backbones (EfficientNet-B0, MobileNetV4-conv-small): 10 warm-up + 50 timed, K = 1, 2. GPU inputs are pre-loaded on the device (no host-to-device copy timed); pre-processing is excluded (section 1).

Raw per-iteration CSVs: `data/latency_raw_performance.csv`, `data/latency_raw_powersave.csv` (combined `data/latency_raw.csv`). Official (performance) summary: `data/latency_summary.csv`. Both modes: `data/latency_summary_by_power_mode.csv`. Tidy comparison including the 2026-12-02 smoke medians: `data/latency_power_mode_comparison.csv`. Figures: `figures/latency_boxplot.png`, `figures/latency_backbones_k1.png` (official / performance), `figures/latency_power_mode.png` (governor comparison).

### 3a. Official numbers (CPU governor = performance, 23:42 Asia/Tehran)

Median latency per dish, MobileNetV3-L (ms):

| backend | K=1 | K=2 | K=4 |
|---|---|---|---|
| GPU fp32 | **9.71** | 11.20 | 11.10 |
| GPU fp16 | 12.49 | 16.06 | 27.87 |
| CPU PyTorch | 27.93 | 44.22 | 77.26 |
| CPU ONNX Runtime | **7.82** | 14.12 | 27.55 |

Alternative backbones, K = 1 median (ms): EfficientNet-B0 - GPU fp32 12.01, CPU ORT 16.63, CPU torch 46.97; MobileNetV4-conv-small - GPU fp32 8.98, CPU ORT **7.00**, CPU torch 21.58.

**Findings (performance mode).** (1) GPU fp32 latency is roughly flat in K (9.7-11.2 ms). (2) fp16 is again slower than fp32; at K=4 the fp16 cost rises to 27.9 ms (unlike fp32), so this cell is less launch-bound and more compute-bound. (3) **CPU ONNX Runtime is ~3-4x faster than CPU PyTorch** and, for K=1, slightly faster than the GPU (7.8 vs 9.7 ms) -> a CPU/ONNX deployment is viable (K=1 ~8 ms, K=4 ~28 ms). (4) CPU cost grows roughly linearly with K. (5) MobileNetV4-conv-small remains the fastest of the three on CPU-ORT (7.00 vs 7.82 ms at K=1) and on the GPU (8.98 vs 9.71 ms); the gap is smaller than it looked under powersave (7.3 vs 13.9 ms). Accuracy is still untested.

### 3b. Effect of the CPU governor, and the 2026-12-02 discrepancy (resolved in part)

The 2026-12-05 powersave run and the 2026-12-02 smoke test disagreed: GPU fp32 K=1 was 22.6 ms vs 9.9 ms, while CPU-ORT was 13.9 ms vs 25.2 ms. Ali later identified that the 23:07 controlled run had been in cpupower-gui **powersave**, and the 12-02 smoke run in **performance**. The same protocol was therefore repeated at 23:42 in confirmed performance mode. Median, MobileNetV3-L, K=1 (ms):

| backend | 2026-12-05 powersave (exp002, n=100) | 2026-12-05 performance (exp002, n=100) | speedup vs powersave | 2026-12-02 smoke (performance, different protocol) |
|---|---|---|---|---|
| GPU fp32 | 22.59 | **9.71** | 2.33x | 9.91 (n=100) |
| GPU fp16 | 29.05 | 12.49 | 2.33x | 11.24 (n=100) |
| CPU PyTorch | 50.81 | 27.93 | 1.82x | 22.16 (n=30) |
| CPU ONNX Runtime | 13.91 | 7.82 | 1.78x | 25.22 (n=50) |

**What the governor explains.** Switching the same script from powersave to performance recovered the 2026-12-02 GPU numbers to within 0.2 ms (9.71 vs 9.91) and cut every official-protocol latency except one by 1.7-2.3x. That one exception is GPU fp16 K=4 (30.17 -> 27.87 ms, only 1.08x), which is consistent with a more compute-bound kernel. Training-step time changed by only ~2% (section 2). The earlier hypothesis that GPU inference is launch/CPU-bound at small batch is supported by how strongly the governor affects it.

**What it does not explain.** The 2026-12-02 CPU-ORT median (25.2 ms) is still slower than both controlled runs (13.9 powersave, 7.8 performance). The most likely remaining reasons, in order: (1) **background load** on 12-02 was 4.7-5.9 vs 0.7-3.4 today, which hits CPU inference harder than a short GPU kernel; (2) **ORT thread settings**: the smoke test created a session with default threads (no `intra_op=4`), so it could oversubscribe the 4C/8T CPU together with PyTorch and the desktop; (3) **protocol differences** — the smoke test timed real sample tensors, used only 5 warmup + 50 ORT / 30 CPU-torch iterations, and did not save per-iteration values, so its medians are less comparable. CPU PyTorch is closer (27.9 vs 22.2 ms) but not identical; the same three factors apply, plus n=30 on 12-02.

**Conclusion:** quote the **performance, exp002 protocol** numbers as the official laptop figures. Do not mix governors. The script now records `cpu_governor` / `power_mode` on every row and refuses to run official benchmarks unless the governor is `performance`.

## 4. ONNX export, parity and model size
Data: `data/onnx_parity_random_inputs.csv` (4 shapes x 5 random seeds x 4 outputs, including a padded/absent photo), `data/onnx_parity_real_samples.csv` (real photos K=1 and K=2), `data/model_params_onnx.csv`; summary `data/onnx_parity_summary.csv`; figures `figures/onnx_parity.png`, `figures/model_size.png`.
- Exported once with **dynamic batch size and dynamic number of photos K**; normalisation is inside the graph.
- **Max |PyTorch - ONNX Runtime|** over all random cases: volume 3.1e-5 mL, view attention 6.0e-8, food logits 7.7e-7, plate logits 6.0e-7 (tolerance 1e-3). Real samples: volume diff 1.5e-5 mL (K=1) and 3.1e-5 mL (K=2). **Parity passes.**
- Parity was also checked with a padded (absent) photo slot (K=2,4 cases mask the last photo of the first dish), so one graph serves K = 1..4.

| backbone | total parameters | of which backbone | ONNX size (MiB) |
|---|---|---|---|
| MobileNetV3-Large (default) | 4,672,412 | 4,202,320 | 17.78 |
| EfficientNet-B0 | 4,478,216 | 4,008,124 | 16.99 |
| MobileNetV4-conv-small | 2,963,692 | 2,493,600 | 11.27 |

(All share 470,092 parameters in the geometry MLP, class embeddings, attention pooling and heads.)

## Limitations
No trained weights or accuracy; synthetic inputs; one machine; the performance re-run still had residual desktop load (load average up to 3.4 in later latency blocks); latency of YOLO stage 1 is not included here (a 1-epoch 320 px smoke run on 2026-12-02 measured 13.5 ms/img inference for YOLO11n-seg, console output only, not saved - treat as anecdotal). Geometry timings in section 1 are from the powersave session and have not been re-measured under performance.
