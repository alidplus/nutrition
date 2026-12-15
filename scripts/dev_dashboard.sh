#!/usr/bin/env bash
# Start the local training API (with the worker and demo jobs) and the Vite UI.
# Binds to 127.0.0.1 only. Does not train on the real dataset.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
API_PORT="${API_PORT:-8765}"
UI_PORT="${UI_PORT:-5173}"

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
.venv/bin/python -m nutrition_ml.dashboard --demo --host 127.0.0.1 --port "$API_PORT" &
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
