# Local pilot inference (testing only)

**Date:** 2026-12-20 (Asia/Tehran). **Status:** implemented for laptop testing. Not a product server.

Ali asked on 2026-12-20 for a pilot-scale way to use the trained model, preferring an API and UI over the command line. Earlier he had kept the product server, client and DevOps out of scope. This tool is a local testing surface only: it binds to `127.0.0.1`, has no authentication, and is not hosted.

## What it does
1. Accept 1 to 4 photos of the same dish (`volume.max_views` is 4).
2. Decode each photo with EXIF transpose, then RGB, matching the training cache.
3. Run Stage 1 YOLO11n-seg to get food and plate masks, class names and confidences.
4. Build Stage 2 inputs with `geometry.prepare_view`: `[R, G, B, food_mask, dish_mask]` crop, 14 geometric features, food index, plate index, view mask.
5. Run Stage 2 `FastMultiViewVolumeNet` in fp32 and return visual volume (`vol1_visual_ml`).
6. Return JSON plus a PNG overlay of each photo with the predicted masks.

Real volume (`vol3`) is **not** computed. Decision D-024 says real volume = class-dependent ratio × visual volume, but the repository has no inference conversion that applies those ratios. The API therefore returns `real_volume_ml: null` and a note. EXP-004 class ratios are analysis results, not a deployed converter.

## Processes and ports
| Piece | Bind | Role |
|---|---|---|
| Pilot API + UI | `127.0.0.1:8766` | `python -m nutrition_ml.pilot` |
| Training queue API | `127.0.0.1:8765` | unchanged; still started by `scripts/dev_dashboard.sh` |
| Dashboard Vite UI | `127.0.0.1:5173` | Queue / History / Pilot tabs |

The pilot process does **not** start the training worker and does **not** open the queue database. Default device is **CPU**, so a Stage 1 continuation that is using the GTX 1050 can keep the GPU. `--device cuda` is available when the GPU is free.

## Default checkpoints
- Stage 2: `ml/runs/queue/jobs/job_bdea80829d/best.pt` (epoch 30 of the 60-epoch run). Override with `--volume-weights`.
- Stage 1: first existing file among
  1. `ml/runs/seg/job_b6a84f99db-from-weights/weights/best.pt` (continuation from weights)
  2. `ml/runs/seg/job_b6a84f99db/weights/best.pt`
  3. `ml/runs/queue/jobs/job_b6a84f99db/best.pt`
  Override with `--seg-weights`.

After the continuation run finishes, either restart the pilot (it will prefer the continuation `best.pt` if that file exists) or start it with:

```bash
scripts/dev_pilot.sh --seg-weights runs/seg/job_b6a84f99db-from-weights/weights/best.pt
```

The path is relative to `ml/` when passed through the module CLI after `cd ml`. From the repo root, `scripts/dev_pilot.sh` already `cd`s into `ml/`.

## Start on the laptop
```bash
cd ml && ~/.local/bin/uv sync --all-groups    # once; includes python-multipart
cd .. && scripts/dev_pilot.sh                # CPU, port 8766
```

Open `http://127.0.0.1:8766/`. API docs: `http://127.0.0.1:8766/api/docs`.

Optional dashboard tab (training dashboard must already be running, or start Vite separately):

```bash
scripts/dev_dashboard.sh          # queue UI on :5173, API on :8765
# in another terminal:
scripts/dev_pilot.sh              # pilot API on :8766
```

Then open `http://127.0.0.1:5173` and the **Pilot** tab. Starting the training dashboard starts the queue worker; do not do that if a training job is already running unless that is intended.

GPU, if the card is free:

```bash
scripts/dev_pilot.sh --device cuda
```

## API examples
```bash
curl -s http://127.0.0.1:8766/api/health

curl -s -X POST http://127.0.0.1:8766/api/predict \
  -F "files=@view1.jpg" \
  -F "files=@view2.jpg"
```

Successful JSON includes `food_class`, `plate_type`, confidences, `visual_volume_ml`, `volume_ml` (same visual value), `real_volume_ml` (`null`), `n_views`, `inference_ms`, `checkpoints`, and per-view `overlay_png_base64`.

Errors:
- `400` invalid file or more than 4 views
- `422` no food or no plate detected
- `503` missing Stage 1 or Stage 2 checkpoint

## Limitations
- Needs the local `.pt` files; they are gitignored and were not present in the cloud environment used to build this tool.
- Stage 1 continuation `job_b6a84f99db` was still running when this was written; the default Stage 1 path may still be the earlier `best.pt` until the continuation writes its own.
- Inference time in the JSON is a wall-clock measurement of that request on whatever device and governor the laptop is using. It is not an official benchmark (those require the `performance` governor).
- No authentication, no remote bind by default, no persistence of uploaded photos.
