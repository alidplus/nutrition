# EXP-002 - v1 pipeline smoke test and performance measurements

**Question:** does the v1 scaffold (mask geometry -> multi-photo volume network -> ONNX) run end to end on the real sample photos, and how fast is it on the project hardware (GTX 1050 4 GB, 4C/8T laptop CPU)? Is fp16 mixed precision worthwhile on this GPU?
**This is NOT an accuracy experiment:** no model has been trained, weights are random (`pretrained=False`, seed 0) and no volume labels exist yet. Only correctness, speed and memory are measured.
**Dates:** original smoke test 2026-12-02 (~19:00-19:22 Asia/Tehran, raw result `logs/smoke_test_2026-12-02_original_run.json`); controlled re-measurement 2026-12-05 23:07-23:14 (Asia/Tehran), wall time 335.6 s.
**Code:** measurements `ml/scripts/report/exp002_measure.py` (writes raw CSVs); figures/summaries `ml/scripts/report/exp002_figures.py` (reads only the CSVs). Model code: `ml/src/nutrition_ml/` at commit `42af6da`. Seed 0. Config: `ml/configs/v1.yaml`.
**Setup:** torch 4 threads, ONNX Runtime 4 threads, OpenCV 1 thread (and 8 for comparison); benchmark blocks run strictly sequentially, each waiting for 1-min load average <= 2.5 (training) / 3.5 (latency) for up to 90/30 s. Input images are synthetic random uint8 for timing (content does not change compute); real sample photos for geometry and for the real-input ONNX parity check. Machine state per block: `data/load_log.csv`; provenance `logs/measure_all_provenance.json`, full console log `logs/measure_all.log`.
**Load at measurement time (caveat):** 1-min load average was 1.7-3.7 (Docker Desktop VM, browsers running), CPU governor `powersave`, AC power on, GPU clocks varied 139 MHz (idle) to 1,771 MHz during blocks. Treat absolute milliseconds as "typical on a busy laptop"; ratios between conditions measured back-to-back are more reliable.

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
Setup: full model (4.67 M parameters, MobileNetV3-L), one training step = forward + backward + AdamW update, 4 views per dish, batch of 2/4/8 dishes, 3 warm-up steps then **10 timed repeats per condition**, each condition in a fresh process, 2 precisions x cudnn.benchmark off/on. Raw per-repeat values: `data/train_step_raw.csv`; mean/std/ratios: `data/train_step_summary.csv`; figure `figures/train_step_fp32_vs_fp16.png`.

| condition (batch 8 dishes x 4 views) | step time, mean +/- std (ms) | steady-state peak VRAM (MiB) | peak VRAM during warm-up (MiB) |
|---|---|---|---|
| fp32, cudnn.benchmark=0 | 276.6 +/- 0.7 | 1,475.8 | 1,480.8 |
| fp32, cudnn.benchmark=1 | 268.3 +/- 0.3 | 1,484.2 | 2,018.7 |
| fp16 autocast, cudnn.benchmark=0 | 719.8 +/- 2.0 (**2.60x slower**) | 834.1 | 834.9 |
| fp16 autocast, cudnn.benchmark=1 | 703.7 +/- 2.9 (2.54x slower) | 838.1 | **3,610.6** |

Same ratio at smaller batches (fp16/fp32 time: 2.07x at B=2, 2.48x at B=4). Memory std over repeats is 0 (deterministic allocator).
**Conclusions.** (1) fp16 on Pascal (no tensor cores) is 2.0-2.6x *slower* -> train in fp32 (`amp: auto`). (2) fp16 does use ~43% less steady-state VRAM, but fp32 at the planned batch needs only ~1.5 GiB of 4 GiB. (3) **Correction of the 2026-12-02 note** that "fp16 uses more VRAM": that observation (3,610 MB vs 2,018 MB) was an artefact of `cudnn.benchmark=True`, whose autotuning briefly allocates a large workspace (see the warm-up column); steady-state memory favours fp16. (4) cudnn.benchmark changes speed by only ~3% here and can spike VRAM to 3.6 GiB of the 4 GiB card -> keep it off.

## 3. Inference latency (batch = 1 dish)
Backends: GPU fp32, GPU fp16 (autocast), CPU PyTorch (4 threads), CPU ONNX Runtime (4 threads, model exported with opset 17). K = number of photos of the dish. **Default backbone MobileNetV3-L: 20 warm-up + 100 timed iterations per cell**; alternative backbones (EfficientNet-B0, MobileNetV4-conv-small): 10 warm-up + 50 timed, K = 1, 2. GPU inputs are pre-loaded on the device (no host-to-device copy timed); pre-processing is excluded (section 1). Raw: `data/latency_raw.csv` (every iteration); summary incl. load average at block start: `data/latency_summary.csv`; figures `figures/latency_boxplot.png`, `figures/latency_backbones_k1.png`.

Median latency per dish, MobileNetV3-L (ms) [mean +/- std in the CSV]:

| backend | K=1 | K=2 | K=4 |
|---|---|---|---|
| GPU fp32 | 22.6 | 24.3 | 22.8 |
| GPU fp16 | 29.1 | 30.4 | 30.2 |
| CPU PyTorch | 50.8 | 76.2 | 129.4 |
| CPU ONNX Runtime | **13.9** | 25.0 | 47.1 |

Alternative backbones, K = 1 median (ms): EfficientNet-B0 - GPU fp32 29.0, CPU ORT 28.2, CPU torch 81.3; MobileNetV4-conv-small - GPU fp32 18.7, CPU ORT **7.3**, CPU torch 37.5.
**Findings.** (1) GPU latency is flat in K (22-24 ms) and fp16 is again slower: at batch 1 the tiny network is limited by kernel-launch/CPU overhead, not GPU compute (hypothesis, not isolated here). (2) **CPU ONNX Runtime is 2-4x faster than CPU PyTorch** and, for K=1, faster than the GPU on this machine -> a CPU/ONNX deployment is viable (K=1 ~14 ms, K=4 ~47 ms). (3) CPU cost grows ~linearly with K (each photo goes through the backbone). (4) **Conditions matter a lot:** the 2026-12-02 smoke run (random weights, single run, load average 4.7-5.9, CPU governor read as `performance` at 19:08 that day; `logs/smoke_test_2026-12-02_original_run.json`) gave GPU fp32 9.9 ms and CPU-ORT 25 ms (K=1), versus 22.6 ms and 13.9 ms today (load 1.9-3.3, governor `powersave`). GPU latency doubled and CPU-ORT halved, so it is **not** explained by load alone; a CPU frequency-governor difference (GPU latency here is launch/CPU-bound) and different thread settings are plausible but untested. We will repeat latency tests on the target server hardware instead of relying on these numbers.
The discrepancy between the two runs is reported, not resolved (open issue, see journal).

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
No trained weights or accuracy; synthetic inputs; one machine; heavily loaded laptop; latency of YOLO stage 1 not included here (a 1-epoch 320 px smoke run on 2026-12-02 measured 13.5 ms/img inference for YOLO11n-seg, console output only, not saved - treat as anecdotal).
