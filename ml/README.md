# nutrition-ml (v1) - the `ml/` part of the nutrition-ai repo

Food detection + volume (mL) estimation for 4 Iranian dishes — پلو `polo`, قورمه `ghormeh`, قیمه `gheymeh`,
استانبولی `estamboli` — on 6 plate types, from **one or more photos** of a dish. Training plus a local pilot inference API/UI for testing.

## Pipeline
1. **Stage 1 – YOLO11n-seg** (`src/nutrition_ml/train_seg.py`): segments the food (4 classes) and the plate (6 classes).
2. **Geometry** (`src/nutrition_ml/geometry.py`): ~1 ms/photo; 14 scale-free features from the plate + food masks
   (area ratios, plate aspect ≈ camera angle, offsets, solidity…) and a square 5-channel crop `[R,G,B,food,plate]`.
3. **Stage 2 – FastMultiViewVolumeNet** (`src/nutrition_ml/models/volume_net.py`): MobileNetV3 per view + geometry MLP +
   class embeddings, gated attention pooling over K ≥ 1 views → volume (mL). Exports to a single ONNX graph with
   dynamic batch and view count; pixel / feature normalisation is inside the graph.

## Data
Bulk data stays on the HDD (`/run/media/ali/STORAGE/nutrition`, see `configs/v1.yaml`). The training manifest is a CSV,
one row per photo:

| dish_id | image_path | dish_mask_path | food_mask_path | food_class | plate_type | volume_ml |
|---|---|---|---|---|---|---|

Photos of the same dish share `dish_id`; splits are made per dish (no leakage). `food_class` accepts English ids or Persian names.

## Commands
```bash
uv sync                                                    # env: Python 3.12, torch 2.6.0+cu124 (supports the GTX 1050, sm_61)
uv run python scripts/smoke_test.py                        # end-to-end check on the sample triplets
uv run python scripts/bench_latency.py                     # inference latency only
uv run python -m nutrition_ml.train_seg convert            # masks -> YOLO polygons (uses paths.manifest)
uv run python -m nutrition_ml.train_seg train              # stage 1
uv run python -m nutrition_ml.train_volume                 # stage 2 (+ test metrics, K=1 vs K>=2)
uv run python -m nutrition_ml.export --ckpt runs/volume/<run>/best.pt --out runs/volume/<run>/volume_net.onnx
uv run python -m nutrition_ml.train_seg export --weights runs/seg/v1/weights/best.pt
uv run python -m nutrition_ml.queue worker             # one job at a time; recovers a dead run from the last checkpoint
uv run python -m nutrition_ml.dashboard                # local API on 127.0.0.1:8765 (see ../scripts/dev_dashboard.sh)
# ../scripts/dev_dashboard.sh --demo                   # simulated jobs on runs/queue/demo.sqlite
uv run python -m nutrition_ml.pilot                    # local pilot API + UI on 127.0.0.1:8766 (testing only)
# ../scripts/dev_pilot.sh                              # same, from the repo root; default device CPU
uv run python -m nutrition_ml.eval_baselines --charts --device auto   # EXP-007 test eval + latency (laptop checkpoints)
```

Pilot inference defaults to Stage 2 `runs/queue/jobs/job_bdea80829d/best.pt`. Override with `--volume-weights` and `--seg-weights`. Real volume (vol3) is not computed.
`eval_baselines` scores the held-out test split (oracle masks and end-to-end) and writes CSVs under `../report/experiments/EXP-007_baseline_test_eval/`. Test metrics are produced only when that command runs on the laptop.
Override any config value with `--set key.sub=value` (e.g. `--set volume.backbone=efficientnet_b0`).

Note: on the GTX 1050 (Pascal) Stage 2 fp16 AMP is slower than fp32 (EXP-002, EXP-006), so the volume baseline keeps `amp: false`.
Stage 1 YOLO11n-seg AMP was faster than fp32 on the same card (EXP-006), so `baseline_seg_v1.yaml` sets `amp: true`.
`amp: auto` in `configs/v1.yaml` still turns AMP on only for sm_70+ GPUs. Measurements: `report/experiments/EXP-002_v1_pipeline_smoke` and `report/experiments/EXP-006_gtx1050_baseline_speed`.
