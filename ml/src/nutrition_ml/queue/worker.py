"""Single worker. Call recover on startup so a dead process does not leave a job stuck `running`."""
from __future__ import annotations

import traceback

from .seg_job import run_seg_job
from .simulate import run_simulated
from .store import Store
from .volume_job import run_volume_job


def execute(store: Store, job: dict) -> str:
    run_dir = store.run_dir(job["id"])
    try:
        if job["job_type"] == "simulated":
            return run_simulated(store, job, run_dir)
        if job["model"] == "volume":
            return run_volume_job(store, job, run_dir)
        if job["model"] == "seg":
            return run_seg_job(store, job, run_dir)
        raise RuntimeError(f"unknown model {job['model']}")
    except Exception as exc:
        store.fail(job["id"], f"{type(exc).__name__}: {exc}")
        store.add_event(job["id"], "traceback", traceback.format_exc()[-4000:], level="error")
        return "failed"


def run_worker(store: Store, *, once: bool = False, stop_when=None, poll_s: float = 0.4,
               recover: bool = True) -> None:
    if recover:
        store.recover_interrupted()
    while True:
        if stop_when and stop_when():
            return
        job = store.claim_next()
        if job is None:
            if once:
                return
            import time
            time.sleep(poll_s)
            continue
        execute(store, job)
        if once:
            return
