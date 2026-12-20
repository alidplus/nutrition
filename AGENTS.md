# AGENTS.md - nutrition-ai

Guidance for any AI assistant or person working in this repository. Read it fully before changing anything.
(`CLAUDE.md` just points here. `ml/AGENTS.md` adds code-level conventions.)

## 1. What this project is
An **academic** machine-learning project: estimate **what food is on a plate and how much of it there is (volume in mL)**
from one or several photos, fast enough to serve online. The owner (Ali) is a software engineer, not an ML researcher or
nutritionist; the final deliverable is an organised set of records plus a report that ML and nutrition experts will read.

**v1 scope (current)**
- 4 Iranian foods: `polo` (پلو), `ghormeh` (قورمه), `gheymeh` (قیمه), `estamboli` (استانبولی).
- 6 physical containers: stew `stew_gray_plate`, `stew_pink_plate`, `stew_black_bowl` and rice `rice_gray_plate`, `rice_pink_plate`, `rice_black_plate` (verified dimensions in `ml/data_manifest/containers.csv`).
- Input: **1 photo (K=1) or several photos (K>=2) of the same dish**; the model must work for both.
- Output: detected food class + estimated **volume in mL**.
- Data: Ali's own dataset (>3,000 photos with measured volume, food names, dish and food masks) - **not received yet**.
  Until then only 2 sample triplets exist, and Nutrition5k (public, CC BY 4.0) is used for audits / optional pre-training.
- Runtime goal: **fast inference** (lightweight, ONNX-exportable models).
- Later versions: add weight and nutrition (calories/macros). Nothing for these is built yet.
- **Out of scope for now:** the product server, the product client, DevOps. Do not start them unless Ali asks.
  The local training dashboard (`dashboard/` + `python -m nutrition_ml.dashboard`) is a demo-day screen for the queue, not that product.
  The local **pilot inference** tool (`python -m nutrition_ml.pilot`, `scripts/dev_pilot.sh`, UI at `http://127.0.0.1:8766`) is for testing the trained model on photos. It is not the product server.

## 2. Folder map
```
nutrition-ai/                 repo root (git, public: github.com/alidplus/nutrition)
  AGENTS.md  CLAUDE.md        this guide
  ml/                         ALL machine-learning code (uv project) - see ml/AGENTS.md
    configs/v1.yaml           classes, paths, hyper-parameters
    src/nutrition_ml/         geometry, dataset, models, training, export, queue, dashboard API, pilot inference
    scripts/                  smoke_test.py, bench_latency.py
    scripts/report/           scripts that generate every report CSV/figure
  dashboard/                  local React + Vite screen for the queue (no auth)
  scripts/dev_dashboard.sh    one command: API on :8765 and Vite on :5173
  report/                     the academic record (see report/README.md)
    journal.md decisions.md references.md  literature/  datasets/  experiments/  figures/  tables/  workbook.xlsx
    private/                  GITIGNORED: figures containing Ali's own photos
/run/media/ali/STORAGE/nutrition/   DATA (HDD, outside git)
    nutrition5k/              downloaded subset of Nutrition5k (+ processed/ manifests)
    samples/                  Ali's 2 sample triplets (private; never commit)
    labeled/                  Ali's v1 dataset as delivered (READ-ONLY; see report/datasets/v1_labeled.md)
    v1/                       (not used) the organised v1 manifest lives in the repo instead: ml/data_manifest/
```
**Organised v1 dataset (built 2026-12-15, EXP-005; no training yet):**
- Manifest (tracked in git): `ml/data_manifest/` - `containers.csv` (6 physical containers), `dishes.csv` (one row per dish), `images.csv.gz` (one row per photo; the plain
  `images.csv` is written too but gitignored because it is about 6 MB), `overrides.csv`, `splits.csv` (5-fold CV + fixed train/val/test,
  grouped by `batch_group`), `leave_one_container_out.csv`, `aux_photos.csv`, `ignored_files.csv`, `mask_pairing_log.csv`.
- SSD cache (gitignored, rebuildable): `ml/cache/v1_1024/` and `ml/cache/v1_640/` (annotated images + masks, EXIF-rotated), plus
  `ml/cache/v1_probe_cache.csv` (SHA-1 / decode cache).
- Rebuild (HDD must be mounted; originals are only read):
  ```bash
  cd ml
  nice -n 19 ionice -c3 .venv/bin/python -m nutrition_ml.data.build_v1 manifest   # first run ~30 min (SHA-1 + full decode), rebuild ~10 s
  .venv/bin/python -m nutrition_ml.data.build_v1 splits
  nice -n 19 ionice -c3 .venv/bin/python -m nutrition_ml.data.build_v1 cache --sizes 1024 640   # resumable, skips finished files
  .venv/bin/python -m nutrition_ml.data.build_v1 validate
  zcat data_manifest/images.csv.gz > data_manifest/images.csv    # if only the .gz is present after a fresh clone
  ```
- Container dimensions are verified (Ali, 2026-12-19): millimetre columns in `containers.csv` and `dishes.csv`; `container_dimensions_status=verified`.

**Data location and limits:** the HDD partition is **vfat/FAT32**: max **4 GB per file**, **no symlinks**, no Unix permissions.
Keep checkpoints and archives < 4 GB there (checkpoints normally live in `ml/runs/` on the SSD). It must be mounted
(`udisksctl mount -b /dev/sda3`) before use. Never modify or delete anything under it except via the project's own scripts;
other folders on that disk are unrelated personal files - do not read them.

## 3. Set up and run
```bash
cd ml
~/.local/bin/uv sync                       # creates ml/.venv (Python 3.12, torch 2.6.0+cu124)
.venv/bin/python scripts/smoke_test.py     # end-to-end check on the sample triplets
.venv/bin/python scripts/report/exp000_environment.py   # example: regenerate a report record
.venv/bin/python -m nutrition_ml.queue worker          # one GPU job at a time (SQLite in runs/queue/)
```
Use only `uv` and the project `.venv`; do not `pip install` into the system.

**Training queue and dashboard** (design: `report/design/training_engine_and_dashboard.md`)

The queue is SQLite (`ml/runs/queue/queue.sqlite`, or `NUTRITION_QUEUE_DB`). One worker claims one job. Pause writes a checkpoint and resume continues that job; fine-tune is a different job type (weights only, new optimizer). Stage 1 pause must keep an Ultralytics-resumable `last.pt` (epoch and optimizer). Resume uses `cache/yolo_seg_v1_640/data.yaml` and refuses a stripped checkpoint instead of starting over. A stripped Stage 1 checkpoint can continue remaining epochs from weights only (`python -m nutrition_ml.queue continue-from-weights <job_id> --confirm-real`); that is not an exact resume. A manifest job is refused unless `confirm_real` is set. Simulated jobs draw labeled curves and do not train.

```bash
cd ml && ~/.local/bin/uv sync --all-groups          # once; adds the API packages
cd ../dashboard && npm install                      # once
cd .. && scripts/dev_dashboard.sh                   # real queue: API :8765, Vite :5173
# scripts/dev_dashboard.sh --demo                  # simulated jobs on ml/runs/queue/demo.sqlite
```

Open `http://127.0.0.1:5173`. Without `--demo` the dashboard uses `ml/runs/queue/queue.sqlite`. `--demo` seeds simulated jobs only when the demo database is empty. On the laptop, leave `train.amp` at `auto` (fp32 on the GTX 1050). The queue records the CPU governor and still trains if it is not `performance`; do not quote those timings as official benchmarks (rule 10). Submit a real manifest job only when training is supposed to start.

**Pilot inference (testing only)** — design: `report/design/pilot_inference.md`

```bash
cd ml && ~/.local/bin/uv sync --all-groups     # once
cd .. && scripts/dev_pilot.sh                  # API + UI on 127.0.0.1:8766, default device CPU
```

Open `http://127.0.0.1:8766`. This process does not start the training worker. Default Stage 2 checkpoint: `ml/runs/queue/jobs/job_bdea80829d/best.pt`. Stage 1 weights are configurable; after the `job_b6a84f99db` continuation finishes, point `--seg-weights` at `ml/runs/seg/job_b6a84f99db-from-weights/weights/best.pt`. The dashboard Pilot tab talks to port 8766.

**GPU notes (important)**
- GPU = NVIDIA **GTX 1050, 4 GB, Pascal sm_61**. Newer PyTorch CUDA 12.8+ wheels dropped Pascal -> **stay on torch 2.6.0 + cu124**
  (pinned in `pyproject.toml`). After any dependency change, verify a real CUDA matmul works.
- Precision is stage-specific on this card. Stage 2 volume training stays **fp32**: EXP-002 measured fp16 autocast ~2.5x slower for that net, and EXP-006 remeasured AMP ~2x slower. Stage 1 YOLO11n-seg uses **AMP** (`baseline_seg_v1.yaml` `amp: true`): EXP-006 measured it several times faster than fp32. `amp: auto` still means fp16 only on sm_70+ for configs that leave it on auto.
  Also note `torch.backends.cudnn.benchmark=True` makes the first steps allocate up to ~3.6 GiB of autotuning workspace on this 4 GB card; leave it off or expect a transient spike.
- The **AMD Radeon iGPU drives the desktop**; the NVIDIA GPU is compute-only. Keep 4 GB VRAM in mind (batch 8 dishes x 4 views fits in fp32).
- Laptop CPU is a Ryzen 7 3700U (4C/8T) with 28 GB RAM. Ali switches power mode with **cpupower-gui**. **Official benchmarks must run with the CPU governor set to `performance`** (all 8 CPUs; confirm `/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` before starting). `powersave` made GPU inference 2.3x slower (EXP-002). The measure script logs the governor and aborts if it is not performance.
- **Keep load reasonable**: run heavy jobs one at a time, limit threads (torch 4, DataLoader workers <= 4), no long benchmarks while Ali is working, check `/proc/loadavg` first.

## 4. Hard rules
1. **Academic logging.** Every experiment, analysis or decision leaves a record in `report/`:
   a dated entry in `report/journal.md` (Asia/Tehran time), an `report/experiments/EXP-NNN_<slug>/` folder (README, `data/*.csv`,
   `figures/*.png` 300 dpi + `.svg`, `logs/`), a row in `report/decisions.md` if a design choice was made, and an update of `report/README.md`.
2. **Every chart has a CSV behind it** (tidy, units in column names) and is **generated by a script** (kept in `ml/scripts/report/`)
   that reads that CSV. Never hand-draw or hand-type numbers.
3. **No fabricated numbers, charts or citations.** If you do not have a measurement, measure it or say it is missing.
   Record negative results and failed attempts too.
4. **Record provenance**: random seed, git commit, dataset version + split, hyper-parameters, hardware, library versions, wall time, machine load, **CPU governor / power mode** (and frequency if available). Official speed or memory benchmarks are invalid unless the governor was `performance` and that fact is in the log.
5. **No leakage:** train/val/test splits are **grouped by `dish_id`** (all photos of one dish in the same split). Test data is never used for tuning.
6. **Services only in Docker** (`/usr/local/bin/docker`); never install databases/MinIO/MLflow etc. on the host. None is needed yet.
7. **Do not touch** server, client or DevOps work yet.
8. **Privacy / public repo:** Ali's own photos, masks and dataset must never be committed (see `.gitignore`). Figures that show them
   go to `report/private/`. No secrets, tokens, model weights (`*.pt`, `*.onnx`, `*.pth`) or files > 5 MB in git.
9. Never push, force-push, send or post anything without Ali's explicit instruction.
10. **Benchmark power mode.** Before a timed run, confirm every CPU is on the `performance` governor (cpupower-gui). Log `cpu_governor`, `power_mode`, `/proc/loadavg` and GPU clocks with the raw results. Do not quote powersave timings as official figures.

## 5. Conventions
- **Names:** food ids `polo|ghormeh|gheymeh|estamboli` (Persian names accepted in manifests); `dish_id` = one physical plate;
  experiments `EXP-NNN_<slug>` (zero-padded, never renumbered); figure/CSV pairs share a name.
- **Units in column names:** `volume_ml`, `mass_g`, `latency_ms`, `peak_mem_mib`, `calories_kcal`, `*_px`. Ratios are dimensionless and named `*_ratio`.
- **Metrics:** MAE (mL) and %MAE (= MAE / mean ground truth, as in Nutrition5k), per-food MAE, K=1 vs K>=2; report mean +/- std over repeats/seeds when possible.
- **Charts:** labelled axes with units, title, legend, consistent colours (`scripts/report/_common.py`), PNG 300 dpi + SVG.
- **ONNX export must be parity-checked** against PyTorch (`ml/src/nutrition_ml/export.py: check_parity`) with dynamic batch and view count K; record the diffs.
- **Time zone:** journal and reports use Asia/Tehran (UTC+3:30) with the zone named.
- Explain jargon briefly in records - the reader of the owner's summaries is a software engineer, the reader of the final report is an expert.
