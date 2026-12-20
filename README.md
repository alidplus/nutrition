# nutrition (nutrition-ai)

Food detection and **volume (mL)** estimation from one or several photos, with later versions adding weight and nutrition. v1 targets four Iranian foods (polo, ghormeh, gheymeh, estamboli) on six known plate types, and exports a single fast ONNX graph.

Status: research prototype. Infrastructure, a Nutrition5k audit and pipeline smoke tests are done. **No model has been trained yet**, and the project's own v1 dataset (private) has not been received.

- `ml/` - training and export code (Python, uv), including the local job queue. See `ml/README.md`.
- `dashboard/` - local React screen for that queue. `scripts/dev_dashboard.sh` starts the real queue; pass `--demo` for simulated jobs on a separate database.
- Pilot testing: `scripts/dev_pilot.sh` starts a local API and UI on `http://127.0.0.1:8766` so photos can be run through Stage 1 + Stage 2. Testing only; not the product server. See `report/design/pilot_inference.md`.
- `report/` - the academic research record: journal, design decisions, dataset cards, experiments with raw CSVs, figures and a workbook. Start at [`report/README.md`](report/README.md).
- `AGENTS.md` - project rules and conventions (for humans and coding agents).

Not in this repository: the private v1 photos/masks, datasets (stored outside git), model weights, and figures that show private photos.

Data credit: [Nutrition5k](https://github.com/google-research-datasets/nutrition5k) (Thames et al., CVPR 2021), CC BY 4.0; the derived tables and charts in `report/` are computed from it. Code licence: MIT (see LICENSE); note the AGPL-3.0 terms of Ultralytics YOLO11 discussed in `report/decisions.md` (D-015).
