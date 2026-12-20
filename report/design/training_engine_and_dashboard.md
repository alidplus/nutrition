# Training queue and live dashboard

Design for a local, resumable training queue and a demo-day dashboard. This is the plan the code in `ml/src/nutrition_ml/queue/`, `ml/src/nutrition_ml/dashboard/` and `dashboard/` follows. It does not start training on the real dataset.

Readers: Ali (software engineer) operates the queue; the academic record only needs the definitions below so later experiment logs are interpretable.

## What problem this solves

Stage 1 (YOLO11n-seg) and stage 2 (the multi-view volume net) already have training entry points, `train_seg.train` and `train_volume`. They run one launch at a time and, if the laptop sleeps or the process dies, stage 2 starts over. Demo day also needs a screen that shows the queue, progress and a few predictions without pretending that unlabeled photos are "done".

Two programs share one SQLite file:

1. A **worker** runs a single job on the GPU (or CPU, for tests and the simulated demo).
2. A **dashboard** reads and controls the queue. It does not train by itself.

```mermaid
flowchart TB
  subgraph browser [Browser on localhost]
    UI["dashboard/ React + Vite"]
  end
  subgraph ml [ml Python process]
    API["FastAPI 127.0.0.1:8765"]
    Worker["one worker thread"]
  end
  DB[("SQLite runs/queue/queue.sqlite")]
  Files["runs/queue/jobs/job_id/ metrics.csv events.jsonl resume.pt"]
  UI -->|"REST + SSE"| API
  API --> DB
  Worker --> DB
  Worker --> Files
  Worker --> Vol["train_volume.fit"]
  Worker --> Seg["train_seg.train + Ultralytics callbacks"]
  Worker --> Sim["simulated runner"]
```

Nothing here is a hosted service. SQLite is in-process. The API binds to `127.0.0.1` only. There is no login.

## Job

A job is one planned run. The row stores:

| Field | Meaning |
|---|---|
| `model` | `volume` or `seg` |
| `job_type` | `from_scratch`, `finetune`, or `simulated` |
| `seed` | Integer passed to `seed_everything` / the simulator |
| `dataset_label` | `simulated`, `synthetic`, or `manifest` |
| `config` | JSON: epochs, batch size, learning rate, optional `overrides` (`train.epochs=…` style), optional manifest path, YOLO `data.yaml` path |
| `priority` | Integer. Larger is claimed first |
| `position` | Tie-break among the same priority. Reorder changes this |
| `init_checkpoint` | Fine-tune only: weights to load. Optimizer is new |
| `last_checkpoint` | Full resume file written by this job |

`finetune` is not the same action as pause/resume.

- **Resume** continues the same job. Volume jobs restore the model, AdamW, the learning-rate schedule, the grad scaler, Python/NumPy/torch RNG, the epoch, the batch cursor and the sampler permutation.
- **Fine-tune** is a new job. It copies model weights from `init_checkpoint` onto whatever dataset the new job names, then builds a fresh optimizer and starts at epoch 1. Use this when the dataset grows. The engine rejects a resume whose dataset length, batch size or seed does not match the checkpoint, and the error tells you to submit a fine-tune instead.

`simulated` does not run a model. It writes a seeded curve (loss, MAE in mL, learning rate) and abstract plate drawings. Every metric row has `simulated=1`. The UI prints **SIMULATED**.

`synthetic` is a real optimizer on an in-memory tiny net and random tensors (`TinyVolumeNet`, 16×16). It is for tests and for exercising the loop without the HDD. The UI prints **SYNTHETIC**. Those numbers are not experiment results.

A manifest job (`dataset_label=manifest`) calls the existing data loader and `build_model`. The dashboard will not submit one unless `confirm_real` is set, so a mis-click cannot start the real data.

## Queue rules

Statuses: `queued`, `running`, `paused`, `cancelled`, `completed`, `failed`.

Claim is one SQLite transaction: the highest `priority`, then the lowest `position`, then the oldest `created_at`, among `queued` rows. A second worker can claim a different job, so **run one worker**. The dashboard starts that one worker in-process.

Controls:

- **Pause** a queued job: it leaves the claim set (`paused`) and will not start.
- **Pause** a running job: the worker finishes the current optimizer step, writes a checkpoint, then marks `paused`. A Stage-1 YOLO job waits until the end of the current epoch. While `pause_requested` is set, the API reports `phase: "pausing"` and the dashboard disables Pause (`Pausing…`, or `Pausing after epoch…` for YOLO).
- **Resume**: `paused` returns to `queued` and keeps `last_checkpoint`.
- **Cancel** a queued or paused job: `cancelled` immediately. Cancel a running job: the worker stops after the current step and does not stay resumable. While `cancel_requested` is set, the API reports `phase: "cancelling"`.
- **Retry** a `failed` job: it returns to `queued`. `error`, `finished_at`, `pause_requested`, `cancel_requested` and `worker_pid` are cleared, and a `retried` event is logged. If the job never wrote `last_checkpoint`, step/epoch/progress counters reset to 0 and the next claim starts fresh. If a checkpoint exists, it stays resumable and the progress counters are kept. Retry of any other status is rejected.
- **Reorder / priority**: queued and paused jobs only.

If the process dies or the power fails, the row can stay `running`. The next worker start runs `recover_interrupted`: those rows go back to `queued` and the next claim passes `last_checkpoint` into `fit`. If no checkpoint exists yet, the job starts over and an event says so. Checkpoint writes go to `resume.pt.tmp` and then `os.replace`, so a half-written file does not replace a good one.

## Volume-net resume

`train_volume.fit` is the training loop. `main()` and the queue both call it. The math (smooth-L1 on volume / 250 mL, auxiliary classification loss, AdamW param groups, warmup + cosine, grad clip, AMP scaler) is the loop that was already in `train_volume.main`.

What changed inside that loop:

- The sampler is a permutation from a **private** `torch.Generator` seeded by `(seed, epoch)`. It does not draw from the global RNG, so restoring the global RNG does not reshuffle the epoch.
- The checkpoint stores that permutation and how many batches of it are already done. Resume slices the same list; it does not build a new shuffle and skip.
- After every completed step the checkpoint can store Python `random`, NumPy, and torch RNG (and CUDA RNG when the run is on CUDA). The real dataset's view sampling and flips use Python `random`. Dropout uses torch.
- `cudnn.benchmark` stays off (decision D-009). Autotune workspace on the 4 GB card is the problem that decision recorded. `amp: auto` is unchanged: fp16 only on compute capability 7.0+, so the GTX 1050 stays fp32.

Exact bitwise continuation is guaranteed when `num_workers=0`, which is the test setting and the right setting when you need a pause to be bit-exact. With `num_workers>0` the batch index, weights and optimizer still resume, but augmentation runs inside DataLoader workers and those RNGs are not the process we snapshot. The job log states which mode was used.

YOLO is not put through this checkpoint. Ultralytics owns its loop.

## Stage 1 (YOLO) limits

`train_seg.train` now accepts `callbacks` and `resume_from`. The queue registers Ultralytics callbacks:

- `on_train_batch_end` logs the batch loss and step progress. It does **not** stop the trainer. Stopping mid-epoch is the wrong granularity for Ultralytics: `resume=True` continues at `ckpt["epoch"] + 1`, i.e. the next epoch, not the next batch.
- `on_train_epoch_end` logs epoch metrics. If pause or cancel was requested, it sets `trainer.stop = True`.
- `on_model_save` records `weights/last.pt` as `last_checkpoint` and, while that file still has epoch and optimizer state, copies it to `weights/last.resume.pt`.

So a seg pause waits until the end of the current epoch. The dashboard says that while `pause_requested` is set. After the trainer returns from a pause, the sidecar is copied back over `last.pt`, because Ultralytics `final_eval()` calls `strip_optimizer` (epoch `-1`, optimizer `None`). Resume then calls `YOLO(last.pt).train(resume=True, data=<project data.yaml>)`. If the checkpoint is not resumable, the job fails with that reason and does not start new training or download `coco8-seg.yaml`. Batches inside an unfinished epoch are repeated. That is an Ultralytics limitation, not something the queue hides.

Retry of a failed Stage 1 job is refused when `last_checkpoint` is not resumable. Remaining epochs can be queued with `continue-from-weights`: that loads the saved weights, builds a new optimizer, and trains only the leftover epoch count on the project dataset. Logs and the job event say this is not an exact resume.

Fine-tune of a seg job is `YOLO(init_weights).train(resume=False, …)` with the new epoch count. It is a new run from those weights.

A synthetic seg job is rejected. There is no tiny YOLO loop. Use `job_type=simulated` and `model=seg` for the demo, or point `yolo_data` at a real `data.yaml` when training is actually wanted.

Checked against Ultralytics 8.4.225 (`ultralytics/engine/trainer.py` in the project venv). `on_train_epoch_end` runs before validation and before `save_model`. The checkpoint stores the 0-based epoch that just finished, and `resume_training` sets `start_epoch = epoch + 1`. Setting `trainer.stop` in that callback still lets the epoch's `last.pt` be written, then the loop breaks. Setting it from `on_train_batch_end` would also save that epoch index and the leftover batches would be skipped, so the queue does not stop mid-batch. The batch index is a loop variable, not a trainer attribute; the callback counts batches itself. A pause requested on the final epoch completes the job instead of pausing, because there is no later epoch to resume.

## Progress, without a fake "photos finished" bar

Three different quantities, stored on the job and returned by the API:

| Quantity | Definition | Used as the bar? |
|---|---|---|
| `pct_complete` | `global_step / steps_planned`. One step is one optimizer update | Yes |
| `samples_seen` | Sum of batch sizes. Each count is one **presentation** of a dish. The same dish counts again in later epochs | No |
| `dataset_coverage_ratio` | Distinct dishes in **this epoch** / dishes in the training split. Resets every epoch | No |

`samples_planned` is how many presentations the plan contains, not how many photos exist on disk. The API field `progress_basis` is `optimizer_steps`, and `progress_note` is the sentence the UI shows above the figures. ETA is the mean of the last 20 step durations times the remaining steps. It is absent until one step has finished.

Per-run files (under `runs/queue/jobs/<id>/`, gitignored with the rest of `runs/`):

- `config.yaml`, `provenance.json` (git commit, seed, torch version, device, amp, CPU governor, load average)
- `metrics.csv` — tidy: `ts,epoch,step,split,name,value,unit,simulated`
- `events.jsonl`
- `resume.pt` for volume jobs
- `previews/` for prediction images (simulated drawings, or synthetic tensors). Not Ali's photos. The API only serves a file that stays inside that job's preview directory.

The same rows are inserted into SQLite (`metrics`, `events`) so the dashboard does not parse files.

Governor: the queue **records** `cpu_governor` and does not refuse to train when it is not `performance`. Official latency numbers still require `performance` (D-017). Do not quote a queue log as a benchmark.

## Dashboard

`dashboard/` is a Vite + React + TypeScript app. Data fetching is TanStack Query. The queue and the history comparison are TanStack Table. Dialogs, menus, tabs and the theme switch are Headless UI. Charts are an inline SVG component so a chart cannot get out of sync with a second chart library's theme.

The API is `python -m nutrition_ml.dashboard` (FastAPI + uvicorn + the worker thread). Live updates are Server-Sent Events at `GET /api/stream` (a snapshot of jobs and the GPU about twice a second). Metrics for the open run are a normal query that refetches. `pause_requested` and `cancel_requested` are JSON booleans. A failed job shows its `error` string in the queue, the history table and a callout at the top of the run view; the latest `traceback` event is in a collapsible block under that callout.

GPU: `nvidia-smi` query for name, utilization, VRAM used/total (MiB) and temperature (°C). If the binary is missing or fails, the panel says the GPU reading is unavailable and the rest of the UI keeps working. No NVML Python package is required.

Themes: dark and light, stored in `localStorage`. The dark theme is the default because the demo is a projector in a dim room; the switch is in the header.

Visual tone: a bench instrument, not a marketing page. Newsreader for the title, Source Sans 3 for the UI (self-hosted via fontsource). Brass on charcoal in the dark theme, ink on warm paper in the light theme. Simulated runs get a full-width SIMULATED band. Numbers that are measurements use tabular figures.

## Tests

Pytest, CPU only, no dataset download:

- Pause at a mid-epoch step, resume in a new `fit` call, and match an uninterrupted run's per-step loss, learning rate and weights. The toy dataset consumes Python `random` and NumPy, and the tiny net uses dropout, so a missed RNG restore fails the test.
- Fine-tune loads weights and starts Adam moments from zero; it is not a resume.
- Queue claim order, reorder, priority, cancel, crash recovery (`running` → `queued`).
- Simulated series is deterministic across pause/resume and every row is flagged.
- Progress math: after one step, percent-complete and dataset coverage are different numbers, and the progress note does not say photos are finished.
- GPU reader returns `available: false` when `nvidia-smi` cannot be run.
- Seg callbacks do not stop mid-batch; they stop at epoch end. `train_seg.train` registers the callbacks on the YOLO object.
- FastAPI: create a job, list it, reject a manifest job without `confirm_real`. Pause serializes `pause_requested` / `cancel_requested` as booleans. Retry requeues a failed job and returns 409 for any other status.
- Retry of a failed job with no checkpoint resets progress counters; retry with `last_checkpoint` keeps the checkpoint and the counters. A synthetic volume job pauses after the current step and keeps `resume.pt`.

Frontend: `npm run build` runs `tsc --noEmit` and Vite.

## How to run

From the repo root, one process group:

```bash
scripts/dev_dashboard.sh
```

That syncs nothing by itself. It expects `ml/.venv` and `dashboard/node_modules`. By default it starts the API on `127.0.0.1:8765` against `ml/runs/queue/queue.sqlite` and Vite on `127.0.0.1:5173`. Pass `--demo` to seed simulated jobs on the separate file `ml/runs/queue/demo.sqlite`.

On the laptop, later, with the real GPU: install the existing uv env (`cd ml && ~/.local/bin/uv sync --all-groups`), `cd dashboard && npm install`, then the same script. Submit a manifest job only when training is supposed to start, with `confirm_real`, `train.device=cuda` and `train.amp=auto`. fp16 stays off on the GTX 1050. Set the CPU governor to `performance` before any run whose timings you will publish.

## Decisions

Recorded in `report/decisions.md` as D-033 onward: SQLite rather than a server-side broker, resume versus fine-tune, what the progress bar means, YOLO epoch granularity, and a local dashboard with an explicit simulated mode.
