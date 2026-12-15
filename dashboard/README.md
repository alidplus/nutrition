# Training dashboard

Local screen for the training queue. It talks to the FastAPI process in `ml/` (`python -m nutrition_ml.dashboard`). There is no login and it binds to `127.0.0.1`.

```bash
cd dashboard && npm install    # once
# from the repo root, with ml/.venv already created:
scripts/dev_dashboard.sh
```

Open `http://127.0.0.1:5173`. The script seeds simulated jobs when the queue database is empty and starts one worker. Simulated curves and plate drawings are labeled **SIMULATED**. They are not measurements.

`npm run build` typechecks and writes `dist/` (gitignored). The dev server proxies `/api` to port 8765.
