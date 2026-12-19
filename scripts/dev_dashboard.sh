#!/usr/bin/env bash
# Start the local training API (with the worker) and the Vite UI.
# Binds to 127.0.0.1 only. Does not train on the real dataset.
#
#   scripts/dev_dashboard.sh           real queue: ml/runs/queue/queue.sqlite
#   scripts/dev_dashboard.sh --demo    simulated jobs on ml/runs/queue/demo.sqlite
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
API_PORT="${API_PORT:-8765}"
UI_PORT="${UI_PORT:-5173}"
DEMO=0

for arg in "$@"; do
  if [[ "$arg" == "--demo" ]]; then
    DEMO=1
  else
    echo "Unknown argument: $arg" >&2
    echo "Usage: scripts/dev_dashboard.sh [--demo]" >&2
    exit 1
  fi
done

if [[ ! -x "$ROOT/ml/.venv/bin/python" ]]; then
  echo "Missing ml/.venv. From ml/: ~/.local/bin/uv sync --all-groups" >&2
  exit 1
fi
if [[ ! -d "$ROOT/dashboard/node_modules" ]]; then
  echo "Missing dashboard/node_modules. From dashboard/: npm install" >&2
  exit 1
fi

cleanup() {
  if [[ -n "${API_PID:-}" ]]; then
    kill "$API_PID" 2>/dev/null || true
    wait "$API_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cd "$ROOT/ml"
mkdir -p runs/queue
if [[ "$DEMO" -eq 1 ]]; then
  echo "Dashboard mode: demo (simulated jobs, database runs/queue/demo.sqlite)"
  .venv/bin/python -m nutrition_ml.dashboard --demo --db runs/queue/demo.sqlite --host 127.0.0.1 --port "$API_PORT" &
else
  echo "Dashboard mode: real queue (database runs/queue/queue.sqlite)"
  .venv/bin/python -m nutrition_ml.dashboard --db runs/queue/queue.sqlite --host 127.0.0.1 --port "$API_PORT" &
fi
API_PID=$!

for _ in $(seq 1 50); do
  if curl -sf "http://127.0.0.1:${API_PORT}/api/health" >/dev/null; then
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "The API exited before it became ready." >&2
    exit 1
  fi
  sleep 0.2
done

echo "API  http://127.0.0.1:${API_PORT}"
echo "UI   http://127.0.0.1:${UI_PORT}"
cd "$ROOT/dashboard"
npm run dev -- --host 127.0.0.1 --port "$UI_PORT" --strictPort
