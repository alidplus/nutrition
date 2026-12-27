# nutrition (nutrition-ai)

Food detection and **volume (mL)** estimation from one or several photos, with later versions adding weight and nutrition. v1 targets four Iranian foods (polo, ghormeh, gheymeh, estamboli) on six known plate types, and exports a single fast ONNX graph.

Status: research prototype. The v1 dataset (private) was received and organized, and the Stage 1 segmentation and Stage 2 volume models are trained, evaluated on a held-out test set and exported to ONNX. The current best single model for visual volume is the neural Stage 2 model with plate-ruler and depth features (EXP-011, test primary MAE 24.82 mL, R² 0.917). Later experiments tested a neural + Ridge blend (EXP-012: untuned 50/50 blend 21.39 mL on 11 test dishes, not significant, so not adopted as the new best) and found that one photo per dish is enough (EXP-013). EXP-014 tested stronger depth models: Depth Anything V2 Base depth lowers the Ridge test dish primary MAE from 25.40 mL (Small) to 23.07 mL, while 1024 px inputs give no measurable gain. EXP-015 tested a stronger Stage 2 backbone (ConvNeXt-Tiny) with 512 px crops: test dish primary MAE 32.19 mL, worse than EXP-011, so it was not adopted. See [`report/README.md`](report/README.md) for the dated status history and every experiment.

- `ml/` - training and export code (Python, uv), including the local job queue. See `ml/README.md`.
- `dashboard/` - local React screen for that queue. `scripts/dev_dashboard.sh` starts the real queue; pass `--demo` for simulated jobs on a separate database.
- Pilot testing: `scripts/dev_pilot.sh` starts a local API and UI on `http://127.0.0.1:8766` so photos can be run through Stage 1 + Stage 2. Testing only; not the product server. See `report/design/pilot_inference.md`.
- `report/` - the academic research record: journal, design decisions, dataset cards, experiments with raw CSVs, figures and a workbook. Start at [`report/README.md`](report/README.md).
- `AGENTS.md` - project rules and conventions (for humans and coding agents).

Not in this repository: the private v1 photos/masks, datasets (stored outside git), model weights, and figures that show private photos.

Data credit: [Nutrition5k](https://github.com/google-research-datasets/nutrition5k) (Thames et al., CVPR 2021), CC BY 4.0; the derived tables and charts in `report/` are computed from it. Code licence: MIT (see LICENSE); note the AGPL-3.0 terms of Ultralytics YOLO11 discussed in `report/decisions.md` (D-015).
