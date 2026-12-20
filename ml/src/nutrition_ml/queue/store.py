"""SQLite job queue. One connection per call, WAL mode, so the API and the worker can share the file."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ..config import resolve_path
from .progress import PROGRESS_NOTE

TEHRAN = ZoneInfo("Asia/Tehran")
MODELS = ("volume", "seg")
JOB_TYPES = ("from_scratch", "finetune", "simulated")
TERMINAL = ("cancelled", "completed", "failed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    model TEXT NOT NULL,
    job_type TEXT NOT NULL,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    position INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    dataset_label TEXT NOT NULL,
    split_label TEXT NOT NULL DEFAULT '',
    config_json TEXT NOT NULL,
    init_checkpoint TEXT,
    last_checkpoint TEXT,
    error TEXT,
    pause_requested INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    simulated INTEGER NOT NULL DEFAULT 0,
    synthetic INTEGER NOT NULL DEFAULT 0,
    epoch INTEGER NOT NULL DEFAULT 0,
    epochs_planned INTEGER NOT NULL DEFAULT 0,
    step INTEGER NOT NULL DEFAULT 0,
    steps_planned INTEGER NOT NULL DEFAULT 0,
    samples_seen INTEGER NOT NULL DEFAULT 0,
    samples_planned INTEGER NOT NULL DEFAULT 0,
    unique_dishes_seen INTEGER NOT NULL DEFAULT 0,
    unique_dishes_total INTEGER NOT NULL DEFAULT 0,
    dataset_coverage_ratio REAL NOT NULL DEFAULT 0,
    pct_complete REAL NOT NULL DEFAULT 0,
    eta_sec REAL,
    progress_note TEXT NOT NULL DEFAULT '',
    final_loss REAL,
    final_mae_ml REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    worker_pid INTEGER
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    level TEXT NOT NULL,
    kind TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT,
    FOREIGN KEY(job_id) REFERENCES jobs(id)
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    epoch INTEGER,
    step INTEGER,
    split TEXT NOT NULL,
    name TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY(job_id) REFERENCES jobs(id)
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    dish_id TEXT NOT NULL,
    food_class TEXT NOT NULL,
    gt_volume_ml REAL NOT NULL,
    pred_volume_ml REAL NOT NULL,
    n_views INTEGER NOT NULL,
    image_name TEXT,
    simulated INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY(job_id) REFERENCES jobs(id)
);
CREATE INDEX IF NOT EXISTS idx_jobs_claim ON jobs(status, priority, position, created_at);
CREATE INDEX IF NOT EXISTS idx_metrics_job ON metrics(job_id, step);
CREATE INDEX IF NOT EXISTS idx_events_job ON events(job_id, id);
"""


def now_iso() -> str:
    return datetime.now(TEHRAN).isoformat(timespec="seconds")


def default_db_path() -> Path:
    env = os.environ.get("NUTRITION_QUEUE_DB")
    if env:
        return Path(env)
    return resolve_path("runs") / "queue" / "queue.sqlite"


def job_run_dir(job_id: str) -> Path:
    return resolve_path("runs") / "queue" / "jobs" / job_id


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._session() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _session(self):
        store = self

        class _Session:
            def __enter__(self):
                self.conn = store._connect()
                return self.conn

            def __exit__(self, exc_type, exc, tb):
                try:
                    if exc_type is not None:
                        self.conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                self.conn.close()

        return _Session()

    def submit(self, *, name: str, model: str, job_type: str, seed: int, dataset_label: str,
               config: dict, priority: int = 0, split_label: str = "",
               init_checkpoint: str | None = None) -> str:
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        if job_type not in JOB_TYPES:
            raise ValueError(f"job_type must be one of {JOB_TYPES}")
        if job_type == "finetune" and not init_checkpoint:
            raise ValueError("finetune requires init_checkpoint")
        simulated = int(job_type == "simulated")
        synthetic = int(dataset_label == "synthetic")
        job_id = "job_" + uuid.uuid4().hex[:10]
        ts = now_iso()
        with self._lock, self._session() as conn:
            position = conn.execute("SELECT COALESCE(MAX(position), -1) + 1 AS p FROM jobs").fetchone()["p"]
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """INSERT INTO jobs (
                        id, name, model, job_type, status, priority, position, seed, dataset_label,
                        split_label, config_json, init_checkpoint, pause_requested, cancel_requested,
                        simulated, synthetic, progress_note, created_at, updated_at
                    ) VALUES (?,?,?,?, 'queued', ?,?,?,?,?,?,?, 0, 0, ?,?,?,?,?)""",
                    (job_id, name, model, job_type, int(priority), int(position), int(seed), dataset_label,
                     split_label, json.dumps(config), init_checkpoint, simulated, synthetic, PROGRESS_NOTE, ts, ts),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self.add_event(job_id, "submitted", f"Queued {job_type} {model} job", payload={"dataset_label": dataset_label})
        return job_id

    def get(self, job_id: str) -> dict | None:
        with self._lock, self._session() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return _job(row) if row else None

    def list_jobs(self) -> list[dict]:
        with self._lock, self._session() as conn:
            rows = conn.execute(
                """SELECT * FROM jobs ORDER BY
                   CASE status WHEN 'running' THEN 0 WHEN 'queued' THEN 1 WHEN 'paused' THEN 2 ELSE 3 END,
                   priority DESC, position ASC, created_at ASC"""
            ).fetchall()
        return [_job(r) for r in rows]

    def run_dir(self, job_id: str) -> Path:
        path = self.path.parent / "jobs" / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def count(self) -> int:
        with self._lock, self._session() as conn:
            return int(conn.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()["n"])

    def claim_next(self) -> dict | None:
        with self._lock, self._session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    """SELECT id FROM jobs WHERE status='queued'
                       ORDER BY priority DESC, position ASC, created_at ASC LIMIT 1"""
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                ts = now_iso()
                cur = conn.execute(
                    """UPDATE jobs SET status='running', started_at=COALESCE(started_at, ?),
                       updated_at=?, worker_pid=?, pause_requested=0
                       WHERE id=? AND status='queued'""",
                    (ts, ts, os.getpid(), row["id"]),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            if cur.rowcount != 1:
                return None
            job_id = row["id"]
        self.add_event(job_id, "claimed", "Worker claimed this job")
        return self.get(job_id)

    def request_pause(self, job_id: str) -> dict:
        job = self._require(job_id)
        if job["status"] == "running":
            self._update(job_id, pause_requested=1)
            if job["model"] == "seg" and not job["simulated"]:
                message = "Pause requested; YOLO stops at the end of the current epoch"
            else:
                message = "Pause requested; the worker stops after the current step"
            self.add_event(job_id, "pause_requested", message)
        elif job["status"] == "queued":
            self._update(job_id, status="paused", pause_requested=0)
            self.add_event(job_id, "paused", "Held before start")
        elif job["status"] == "paused":
            pass
        else:
            raise RuntimeError(f"cannot pause a {job['status']} job")
        return self._require(job_id)

    def resume(self, job_id: str) -> dict:
        job = self._require(job_id)
        if job["status"] != "paused":
            raise RuntimeError(f"cannot resume a {job['status']} job")
        self._update(job_id, status="queued", pause_requested=0, cancel_requested=0)
        self.add_event(job_id, "resumed", "Returned to the queue")
        return self._require(job_id)

    def retry(self, job_id: str) -> dict:
        """Put a failed job back on the queue. Resume from last_checkpoint when one exists."""
        job = self._require(job_id)
        if job["status"] != "failed":
            raise RuntimeError(f"cannot retry a {job['status']} job")
        if job["model"] == "seg" and not job["simulated"] and job.get("last_checkpoint"):
            from .seg_job import retry_seg_checkpoint_or_raise
            retry_seg_checkpoint_or_raise(job)
        checkpoint = job.get("last_checkpoint")
        fields = {
            "status": "queued",
            "error": None,
            "finished_at": None,
            "pause_requested": 0,
            "cancel_requested": 0,
            "worker_pid": None,
            "started_at": None,
        }
        if checkpoint:
            note = "Returned to the queue from the last checkpoint"
        else:
            fields.update({
                "last_checkpoint": None,
                "epoch": 0,
                "epochs_planned": 0,
                "step": 0,
                "steps_planned": 0,
                "samples_seen": 0,
                "samples_planned": 0,
                "unique_dishes_seen": 0,
                "unique_dishes_total": 0,
                "dataset_coverage_ratio": 0,
                "pct_complete": 0,
                "eta_sec": None,
                "progress_note": PROGRESS_NOTE,
                "final_loss": None,
                "final_mae_ml": None,
            })
            note = "Returned to the queue from the start (no checkpoint)"
        self._update(job_id, **fields)
        self.add_event(job_id, "retried", note, payload={"last_checkpoint": checkpoint})
        return self._require(job_id)

    def requeue_continue_from_weights(self, job_id: str, config: dict, *, checkpoint: str,
                                      remaining: int, completed: int) -> dict:
        """Queue a failed or paused Stage-1 job to continue from weights only. Does not train."""
        job = self._require(job_id)
        if job["status"] not in ("failed", "paused"):
            raise RuntimeError(f"cannot continue a {job['status']} job from weights")
        self._update(
            job_id,
            status="queued",
            error=None,
            finished_at=None,
            pause_requested=0,
            cancel_requested=0,
            worker_pid=None,
            started_at=None,
            last_checkpoint=checkpoint,
            config_json=json.dumps(config),
        )
        self.add_event(
            job_id, "queued_continue_from_weights",
            f"Queued continuation from weights only after {completed} epochs; {remaining} epochs remain. "
            "This is not an exact resume.",
            payload={"last_checkpoint": checkpoint, "remaining_epochs": remaining,
                     "completed_epochs": completed, "exact_resume": False},
        )
        return self._require(job_id)

    def request_cancel(self, job_id: str) -> dict:
        job = self._require(job_id)
        if job["status"] in ("queued", "paused"):
            self._update(job_id, status="cancelled", cancel_requested=0, pause_requested=0, finished_at=now_iso())
            self.add_event(job_id, "cancelled", "Cancelled before the worker finishes it")
        elif job["status"] == "running":
            self._update(job_id, cancel_requested=1)
            self.add_event(job_id, "cancel_requested", "Cancel requested; the worker stops after the current step")
        elif job["status"] == "cancelled":
            pass
        else:
            raise RuntimeError(f"cannot cancel a {job['status']} job")
        return self._require(job_id)

    def set_priority(self, job_id: str, priority: int) -> dict:
        job = self._require(job_id)
        if job["status"] in TERMINAL:
            raise RuntimeError(f"cannot change priority of a {job['status']} job")
        self._update(job_id, priority=int(priority))
        self.add_event(job_id, "priority", f"Priority set to {int(priority)}")
        return self._require(job_id)

    def move(self, job_id: str, direction: str) -> dict:
        if direction not in ("up", "down"):
            raise ValueError("direction must be up or down")
        with self._lock, self._session() as conn:
            rows = conn.execute(
                """SELECT id FROM jobs WHERE status IN ('queued', 'paused')
                   ORDER BY priority DESC, position ASC, created_at ASC"""
            ).fetchall()
        ids = [r["id"] for r in rows]
        if job_id not in ids:
            raise RuntimeError("only a queued or paused job can be reordered")
        index = ids.index(job_id)
        swap = index - 1 if direction == "up" else index + 1
        if 0 <= swap < len(ids):
            ids[index], ids[swap] = ids[swap], ids[index]
            self.reorder(ids)
        return self._require(job_id)

    def reorder(self, ordered_ids: list[str]) -> None:
        ts = now_iso()
        with self._lock, self._session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for position, job_id in enumerate(ordered_ids):
                    conn.execute(
                        "UPDATE jobs SET position=?, updated_at=? WHERE id=? AND status IN ('queued', 'paused')",
                        (position, ts, job_id),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_paused(self, job_id: str) -> None:
        self._update(job_id, status="paused", pause_requested=0)
        self.add_event(job_id, "paused", "Paused; resume continues from the last checkpoint")

    def mark_cancelled(self, job_id: str) -> None:
        self._update(job_id, status="cancelled", cancel_requested=0, pause_requested=0, finished_at=now_iso())
        self.add_event(job_id, "cancelled", "Cancelled")

    def mark_completed(self, job_id: str) -> None:
        self._update(job_id, status="completed", pct_complete=1.0, eta_sec=None, finished_at=now_iso(),
                     pause_requested=0, cancel_requested=0)
        self.add_event(job_id, "completed", "Finished the planned steps")

    def fail(self, job_id: str, message: str) -> None:
        self._update(job_id, status="failed", error=message[:2000], finished_at=now_iso(),
                     pause_requested=0, cancel_requested=0)
        self.add_event(job_id, "failed", message[:2000], level="error")

    def recover_interrupted(self) -> int:
        """Jobs left `running` by a dead process go back to `queued` and keep their checkpoint."""
        with self._lock, self._session() as conn:
            rows = conn.execute("SELECT id, last_checkpoint FROM jobs WHERE status='running'").fetchall()
        for row in rows:
            note = "last checkpoint" if row["last_checkpoint"] else "the start (no checkpoint yet)"
            self._update(row["id"], status="queued", pause_requested=0, worker_pid=None)
            self.add_event(row["id"], "recovered", f"Worker disappeared; requeued from {note}")
        return len(rows)

    def wants_pause(self, job_id: str) -> bool:
        job = self.get(job_id)
        return bool(job and job["pause_requested"])

    def wants_cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        return bool(job and job["cancel_requested"])

    def update_progress(self, job_id: str, progress: dict) -> None:
        fields = {
            "epoch": int(progress.get("epoch") or 0),
            "epochs_planned": int(progress.get("epochs_planned") or 0),
            "step": int(progress.get("global_step") if "global_step" in progress else progress.get("step") or 0),
            "steps_planned": int(progress.get("steps_planned") or 0),
            "samples_seen": int(progress.get("samples_seen") or 0),
            "samples_planned": int(progress.get("samples_planned") or 0),
            "unique_dishes_seen": int(progress.get("unique_dishes_seen") or 0),
            "unique_dishes_total": int(progress.get("unique_dishes_total") or 0),
            "dataset_coverage_ratio": float(progress.get("dataset_coverage_ratio") or 0),
            "pct_complete": float(progress.get("pct_complete") or 0),
            "eta_sec": progress.get("eta_sec"),
            "progress_note": progress.get("progress_note") or PROGRESS_NOTE,
        }
        self._update(job_id, **fields)

    def set_checkpoint(self, job_id: str, path: str) -> None:
        self._update(job_id, last_checkpoint=path)

    def set_finals(self, job_id: str, *, loss: float | None, mae_ml: float | None) -> None:
        self._update(job_id, final_loss=loss, final_mae_ml=mae_ml)

    def add_event(self, job_id: str, kind: str, message: str, *, level: str = "info",
                  payload: dict | None = None) -> dict:
        ts = now_iso()
        blob = json.dumps(payload, ensure_ascii=False) if payload is not None else None
        with self._lock, self._session() as conn:
            cur = conn.execute(
                "INSERT INTO events (job_id, ts, level, kind, message, payload_json) VALUES (?,?,?,?,?,?)",
                (job_id, ts, level, kind, message, blob),
            )
            event_id = cur.lastrowid
        return {"id": event_id, "job_id": job_id, "ts": ts, "level": level, "kind": kind,
                "message": message, "payload": payload}

    def events(self, job_id: str, limit: int = 200) -> list[dict]:
        with self._lock, self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE job_id=? ORDER BY id DESC LIMIT ?", (job_id, int(limit))
            ).fetchall()
        out = []
        for row in reversed(rows):
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json")) if item.get("payload_json") else None
            out.append(item)
        return out

    def add_metric(self, job_id: str, *, epoch: int, step: int, split: str, name: str, value: float,
                   unit: str, simulated: bool) -> None:
        with self._lock, self._session() as conn:
            conn.execute(
                """INSERT INTO metrics (job_id, ts, epoch, step, split, name, value, unit, simulated)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (job_id, now_iso(), int(epoch), int(step), split, name, float(value), unit, int(simulated)),
            )

    def metrics(self, job_id: str, name: str | None = None) -> list[dict]:
        sql = "SELECT ts, epoch, step, split, name, value, unit, simulated FROM metrics WHERE job_id=?"
        args: list = [job_id]
        if name:
            sql += " AND name=?"
            args.append(name)
        sql += " ORDER BY step ASC, id ASC"
        with self._lock, self._session() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [dict(r) | {"simulated": bool(r["simulated"])} for r in rows]

    def add_prediction(self, job_id: str, *, dish_id: str, food_class: str, gt_volume_ml: float,
                       pred_volume_ml: float, n_views: int, image_name: str | None, simulated: bool) -> None:
        with self._lock, self._session() as conn:
            conn.execute(
                """INSERT INTO predictions (
                       job_id, ts, dish_id, food_class, gt_volume_ml, pred_volume_ml, n_views, image_name, simulated
                   ) VALUES (?,?,?,?,?,?,?,?,?)""",
                (job_id, now_iso(), dish_id, food_class, float(gt_volume_ml), float(pred_volume_ml),
                 int(n_views), image_name, int(simulated)),
            )

    def predictions(self, job_id: str, limit: int = 8) -> list[dict]:
        with self._lock, self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions WHERE job_id=? ORDER BY id DESC LIMIT ?", (job_id, int(limit))
            ).fetchall()
        return [dict(r) | {"simulated": bool(r["simulated"])} for r in reversed(rows)]

    def _require(self, job_id: str) -> dict:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def _update(self, job_id: str, **fields) -> None:
        fields["updated_at"] = now_iso()
        keys = list(fields)
        sql = "UPDATE jobs SET " + ", ".join(f"{k}=?" for k in keys) + " WHERE id=?"
        with self._lock, self._session() as conn:
            conn.execute(sql, [fields[k] for k in keys] + [job_id])


def _job(row: sqlite3.Row) -> dict:
    data = dict(row)
    data["config"] = json.loads(data.pop("config_json"))
    for key in ("pause_requested", "cancel_requested", "simulated", "synthetic"):
        data[key] = bool(data[key])
    if data["status"] == "running" and data["pause_requested"]:
        data["phase"] = "pausing"
    elif data["status"] == "running" and data["cancel_requested"]:
        data["phase"] = "cancelling"
    else:
        data["phase"] = data["status"]
    data["progress_basis"] = "optimizer_steps"
    data["samples_seen_meaning"] = "example_presentations_with_replacement_across_epochs"
    if data["simulated"]:
        data["record"] = "simulated"
    elif data["synthetic"]:
        data["record"] = "synthetic"
    else:
        data["record"] = "measured"
    return data
