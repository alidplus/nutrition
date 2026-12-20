# Training dashboard

Local screen for the training queue. It talks to the FastAPI process in `ml/` (`python -m nutrition_ml.dashboard`). There is no login and it binds to `127.0.0.1`.

```bash
cd dashboard && npm install    # once
# from the repo root, with ml/.venv already created:
scripts/dev_dashboard.sh           # real queue at ml/runs/queue/queue.sqlite
scripts/dev_dashboard.sh --demo    # simulated jobs at ml/runs/queue/demo.sqlite
```

Open `http://127.0.0.1:5173`. The default script starts one worker against the real queue and does not seed demo jobs. `--demo` uses a separate database and seeds simulated jobs when that database is empty. Simulated curves and plate drawings are labeled **SIMULATED**. They are not measurements.

`npm run build` typechecks and writes `dist/` (gitignored). The dev server proxies `/api` to port 8765 and `/pilot-api` to the pilot API on port 8766.

The **Pilot** tab uploads photos to that local testing API. Start it separately with `scripts/dev_pilot.sh`. The standalone pilot UI is `http://127.0.0.1:8766` and does not need this dashboard.
