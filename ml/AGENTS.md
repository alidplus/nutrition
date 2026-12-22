# ml/AGENTS.md - code-level conventions

Project-wide rules are in [../AGENTS.md](../AGENTS.md). This file only covers the code in `ml/`.

- **Layout:** package `src/nutrition_ml/` (`config.py`, `geometry.py`, `data/dataset.py`, `models/volume_net.py`, `train_seg.py`,
  `train_volume.py`, `export.py`, `queue/`, `dashboard/`, `pilot/`). Entry points are `python -m nutrition_ml.<module>`; one-off scripts live in `scripts/`,
  report-generating scripts in `scripts/report/` (they import `_common.py`). The queue and the dashboard API are documented in
  `report/design/training_engine_and_dashboard.md`. Start both from the repo root with `scripts/dev_dashboard.sh`.
  Local pilot inference (testing only) is `python -m nutrition_ml.pilot` / `scripts/dev_pilot.sh`; design: `report/design/pilot_inference.md`.
  Held-out baseline evaluation and latency: `python -m nutrition_ml.eval_baselines` (EXP-007). Test metrics come from the laptop run; do not invent them.
- **Config:** everything tunable is in `configs/v1.yaml`; override from the CLI with `--set a.b=value`. Do not hard-code paths
  (use `paths.*`; relative paths resolve against `ml/`). No absolute `~/www/...` paths in code or docs.
- **Organised v1 data:** built by `src/nutrition_ml/data/build_v1.py` (CLI `python -m nutrition_ml.data.build_v1 manifest|splits|loco|cache|validate|all`,
  seed 42). Manifest: `data_manifest/` (tracked; `containers.csv` holds the 6 physical containers; `images.csv.gz` is the committed copy of `images.csv`). Cache: `cache/v1_<size>/` (gitignored).
  Paths in the manifest are relative to `/run/media/ali/STORAGE/nutrition/labeled`; masks inside zips use `<zip rel path>!<entry>`.
  Splits are grouped by `batch_group` (a/b = same batch). Never write under `labeled/`. See `../AGENTS.md` and report EXP-005.
- **Manifest schema** (one row per photo; the older training schema): `dish_id, image_path, dish_mask_path, food_mask_path, food_class, plate_type, volume_ml`.
  Validate with `data.dataset.load_manifest`; split with `split_by_dish` (never by photo).
  Real v1 training loads `data_manifest/` + `cache/v1_640/` through `data.v1_manifest.load_training_manifest`. YOLO labels: `python -m nutrition_ml.data.export_yolo_seg`.
  Baseline jobs: `python -m nutrition_ml.queue enqueue-baseline --confirm-real` (`--sanity-check` for 1 epoch). Configs: `configs/baseline_seg_v1.yaml`, `configs/baseline_volume_v1.yaml`.
  Stage 1 resume needs a checkpoint with epoch and optimizer state, and always trains on `yolo_data` (`cache/yolo_seg_v1_640/data.yaml`). If pause/`final_eval` stripped the optimizer, do not retry as resume; use `continue-from-weights` for the remaining epochs and record that it is weights-only.
- **Masks** are JPEG-compressed: always threshold `> 127` (`geometry.binarize`). Geometry features are scale-free ratios.
- **Model I/O contract** (also the ONNX contract): inputs `images[B,V,5,224,224]` (0..255; R,G,B,food,dish), `geo[B,V,14]`,
  `food_idx[B,V]`, `plate_idx[B,V]` (index n = unknown), `view_mask[B,V]`; outputs `volume_ml, view_attn, food_logits, plate_logits`.
  Normalisation lives inside the model. If you change the contract, update `export.py`, the parity check and the smoke test.
- **Precision:** Stage 2 stays fp32 on this GPU. Stage 1 YOLO11n-seg baseline uses AMP after the EXP-006 GTX 1050 measurement. Do not change either setting without a new measurement.
- **Determinism / provenance:** seed via `cfg.seed`; training saves `config.yaml`, `manifest_with_splits.csv`, `metrics.json`, `best.pt`
  under `runs/` (gitignored). Copy the metrics and CSVs you need into `report/experiments/EXP-NNN_*`.
- **Style:** type hints, short docstrings that state shapes/units, no dead code, keep functions small and fast (pre-processing target < 5 ms/photo).
- **Tests:** `scripts/smoke_test.py` must pass after any change to geometry, dataset, model or export.
- **Dependencies:** add with `uv add <pkg>` (commits `pyproject.toml` + `uv.lock`); keep `torch==2.6.0` / `torchvision==0.21.0` from the cu124 index.

## Benchmarks
Official latency and training-step timings must run with the CPU governor set to `performance` (cpupower-gui). `ml/scripts/report/exp002_measure.py` logs `cpu_governor` / `power_mode` on every row and exits if the governor is not performance (override: `--allow-any-governor`). Raw files are tagged `*_raw_<power_mode>.csv` so one mode never overwrites the other.
