"""FastAPI surface over the training queue. Localhost only; the process also hosts the worker."""
from __future__ import annotations

import asyncio
import json
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..queue.gpu import read_gpu
from ..queue.store import Store
from ..queue.worker import run_worker

_OVERLAY = {
    "plate": {"cx": 0.50, "cy": 0.50, "rx": 0.38, "ry": 0.32},
    "food": {"cx": 0.48, "cy": 0.48, "rx": 0.22, "ry": 0.16},
}


class JobIn(BaseModel):
    name: str = "untitled"
    model: str
    job_type: str
    priority: int = 0
    seed: int = 42
    epochs: int = 2
    batch_size: int = 4
    lr: float = 3e-4
    dataset_label: str = "simulated"
    split_label: str = ""
    init_checkpoint: str | None = None
    confirm_real: bool = False
    manifest: str | None = None
    yolo_data: str | None = None
    sim: dict = Field(default_factory=dict)
    synthetic: dict = Field(default_factory=dict)
    overrides: dict = Field(default_factory=dict)


class PriorityIn(BaseModel):
    priority: int


class MoveIn(BaseModel):
    direction: str


class ReorderIn(BaseModel):
    ordered_ids: list[str]


def create_app(store: Store, *, start_worker: bool = False) -> FastAPI:
    app = FastAPI(title="nutrition-ai training queue", docs_url="/api/docs", redoc_url=None)
    app.state.store = store
    app.state.gpu_cache = {"at": 0.0, "value": None}
    if start_worker:
        threading.Thread(
            target=run_worker, kwargs={"store": store, "poll_s": 0.3}, name="queue-worker", daemon=True,
        ).start()

    def _gpu() -> dict:
        now = time.monotonic()
        cached = app.state.gpu_cache
        if cached["value"] is None or now - cached["at"] > 2.0:
            cached["value"] = read_gpu()
            cached["at"] = now
        return cached["value"]

    @app.get("/api/health")
    def health():
        return {"ok": True, "jobs": store.count()}

    @app.get("/api/jobs")
    def list_jobs():
        return store.list_jobs()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        return _job_or_404(store, job_id)

    @app.post("/api/jobs")
    def create_job(body: JobIn):
        if body.dataset_label == "manifest" and not body.confirm_real:
            raise HTTPException(400, "A manifest job needs confirm_real. Simulated and synthetic jobs do not.")
        if body.job_type == "finetune" and not body.init_checkpoint:
            raise HTTPException(400, "Fine-tune needs init_checkpoint (a previous resume.pt or best.pt).")
        config = {
            "epochs": body.epochs,
            "batch_size": body.batch_size,
            "lr": body.lr,
            "manifest": body.manifest,
            "yolo_data": body.yolo_data,
            "confirm_real": body.confirm_real,
            "overrides": {str(k): str(v) for k, v in body.overrides.items()},
            "sim": body.sim,
            "synthetic": body.synthetic,
        }
        try:
            job_id = store.submit(
                name=body.name, model=body.model, job_type=body.job_type, seed=body.seed,
                dataset_label=body.dataset_label, split_label=body.split_label or body.dataset_label,
                config=config, priority=body.priority, init_checkpoint=body.init_checkpoint,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return store.get(job_id)

    @app.post("/api/jobs/{job_id}/pause")
    def pause(job_id: str):
        return _act(store, job_id, store.request_pause)

    @app.post("/api/jobs/{job_id}/resume")
    def resume(job_id: str):
        return _act(store, job_id, store.resume)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        return _act(store, job_id, store.request_cancel)

    @app.post("/api/jobs/{job_id}/retry")
    def retry(job_id: str):
        return _act(store, job_id, store.retry)

    @app.post("/api/jobs/{job_id}/continue-from-weights")
    def continue_from_weights(job_id: str):
        from ..queue.seg_job import queue_continue_from_weights
        try:
            return queue_continue_from_weights(store, job_id, confirm_real=True)
        except KeyError as exc:
            raise HTTPException(404, "unknown job") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/jobs/{job_id}/priority")
    def priority(job_id: str, body: PriorityIn):
        return _act(store, job_id, lambda jid: store.set_priority(jid, body.priority))

    @app.post("/api/jobs/{job_id}/move")
    def move(job_id: str, body: MoveIn):
        return _act(store, job_id, lambda jid: store.move(jid, body.direction))

    @app.post("/api/jobs/reorder")
    def reorder(body: ReorderIn):
        store.reorder(body.ordered_ids)
        return store.list_jobs()

    @app.get("/api/jobs/{job_id}/metrics")
    def metrics(job_id: str, name: str | None = None):
        _job_or_404(store, job_id)
        return store.metrics(job_id, name)

    @app.get("/api/jobs/{job_id}/events")
    def events(job_id: str):
        _job_or_404(store, job_id)
        return store.events(job_id)

    @app.get("/api/jobs/{job_id}/predictions")
    def predictions(job_id: str):
        _job_or_404(store, job_id)
        return [_prediction(row) for row in store.predictions(job_id)]

    @app.get("/api/jobs/{job_id}/previews/{name}")
    def preview(job_id: str, name: str):
        _job_or_404(store, job_id)
        if "/" in name or "\\" in name or name.startswith("."):
            raise HTTPException(400, "preview name must be a file name")
        root = (store.run_dir(job_id) / "previews").resolve()
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "preview not found")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/gpu")
    def gpu():
        return _gpu()

    @app.get("/api/stream")
    async def stream():
        async def gen():
            while True:
                payload = await asyncio.to_thread(_snapshot, store, _gpu)
                yield "data: " + json.dumps(payload) + "\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(gen(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        })

    return app


def _snapshot(store: Store, gpu) -> dict:
    return {"jobs": store.list_jobs(), "gpu": gpu()}


def _job_or_404(store: Store, job_id: str) -> dict:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    return job


def _act(store: Store, job_id: str, fn):
    try:
        return fn(job_id)
    except KeyError as exc:
        raise HTTPException(404, "no such job") from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc


def _prediction(row: dict) -> dict:
    out = dict(row)
    name = out.get("image_name")
    out["image_url"] = f"/api/jobs/{out['job_id']}/previews/{name}" if name else None
    out["overlay"] = _OVERLAY
    return out


def main(argv=None) -> None:
    import argparse

    import uvicorn

    from ..queue.simulate import seed_demo
    from ..queue.store import default_db_path

    ap = argparse.ArgumentParser(description="Local training dashboard API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default=None)
    ap.add_argument("--demo", action="store_true", help="seed simulated jobs when the queue is empty")
    ap.add_argument("--no-worker", action="store_true")
    ap.add_argument("--allow-remote", action="store_true", help="bind a non-loopback address (no authentication)")
    args = ap.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote:
        raise SystemExit("Refusing to bind a non-loopback address. This API has no authentication.")
    store = Store(args.db or default_db_path())
    if args.demo:
        seeded = seed_demo(store)
        if seeded:
            print("seeded demo jobs:", " ".join(seeded))
    uvicorn.run(create_app(store, start_worker=not args.no_worker), host=args.host, port=args.port, log_level="info")


__all__ = ["create_app", "main"]
