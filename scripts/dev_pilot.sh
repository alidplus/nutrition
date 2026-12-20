#!/usr/bin/env bash
# Start the local pilot inference API and UI. Testing only.
# Binds to 127.0.0.1. Does not start the training queue worker and does not open the training database.
#
#   scripts/dev_pilot.sh
#   scripts/dev_pilot.sh --device cuda
#   scripts/dev_pilot.sh --seg-weights ml/runs/seg/job_b6a84f99db-from-weights/weights/best.pt
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="127.0.0.1"
PORT="${PILOT_PORT:-8766}"

if [[ ! -x "$ROOT/ml/.venv/bin/python" ]]; then
  echo "Missing ml/.venv. From ml/: ~/.local/bin/uv sync --all-groups" >&2
  exit 1
fi

cd "$ROOT/ml"
echo "Pilot UI   http://${HOST}:${PORT}/"
echo "API docs   http://${HOST}:${PORT}/api/docs"
echo "Default device is CPU so a running training job can keep the GPU."
exec .venv/bin/python -m nutrition_ml.pilot --host "$HOST" --port "$PORT" "$@"
