"""Queue controls, simulated series, progress wording, GPU fallback, YOLO pause granularity."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from nutrition_ml.queue.gpu import read_gpu
from nutrition_ml.queue.progress import PROGRESS_NOTE, estimate_eta_sec, pct_complete
from nutrition_ml.queue.seg_job import run_seg_job
from nutrition_ml.queue.simulate import sim_value
from nutrition_ml.queue.store import Store
from nutrition_ml.queue.volume_job import run_volume_job
from nutrition_ml.queue.worker import run_worker


def _sim_config(steps=6, step_ms=0):
    return {"epochs": 1, "batch_size": 4, "sim": {"steps": steps, "step_ms": step_ms, "n_dishes": 12,
                                                   "steps_per_epoch": 12}}


def test_claim_order_priority_reorder_and_cancel(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    low = store.submit(name="low", model="volume", job_type="simulated", seed=1, dataset_label="simulated",
                       config=_sim_config(), priority=0)
    mid = store.submit(name="mid", model="volume", job_type="simulated", seed=1, dataset_label="simulated",
                       config=_sim_config(), priority=0)
    high = store.submit(name="high", model="seg", job_type="simulated", seed=1, dataset_label="simulated",
                        config=_sim_config(), priority=5)
    store.move(mid, "up")
    first = store.claim_next()
    assert first["id"] == high
    second = store.claim_next()
    assert second["id"] == mid  # moved ahead of `low`
    store.request_cancel(low)
    assert store.claim_next() is None
    assert store.get(low)["status"] == "cancelled"
    later = store.submit(name="later", model="volume", job_type="simulated", seed=1, dataset_label="simulated",
                         config=_sim_config(), priority=0)
    sooner = store.submit(name="sooner", model="volume", job_type="simulated", seed=1, dataset_label="simulated",
                          config=_sim_config(), priority=0)
    store.request_pause(later)
    store.move(sooner, "up")
    assert store.claim_next()["id"] == sooner
    store.resume(later)
    assert store.claim_next()["id"] == later


def test_recover_requeues_a_running_job(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(name="x", model="volume", job_type="simulated", seed=1, dataset_label="simulated",
                          config=_sim_config())
    assert store.claim_next()["id"] == job_id
    store.set_checkpoint(job_id, str(tmp_path / "resume.pt"))
    assert store.recover_interrupted() == 1
    job = store.get(job_id)
    assert job["status"] == "queued"
    assert job["last_checkpoint"].endswith("resume.pt")
    kinds = [e["kind"] for e in store.events(job_id)]
    assert "recovered" in kinds


def test_simulated_pause_resume_replays_the_same_series(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(name="live", model="volume", job_type="simulated", seed=7, dataset_label="simulated",
                          config=_sim_config(steps=8, step_ms=30), priority=1)
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, kwargs={"store": store, "stop_when": stop.is_set, "poll_s": 0.01,
                                                        "recover": False}, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while time.time() < deadline and (store.get(job_id)["step"] or 0) < 3:
        time.sleep(0.02)
    store.request_pause(job_id)
    while time.time() < deadline and store.get(job_id)["status"] != "paused":
        time.sleep(0.02)
    paused_at = store.get(job_id)["step"]
    assert store.get(job_id)["status"] == "paused"
    assert paused_at >= 3
    store.resume(job_id)
    while time.time() < deadline and store.get(job_id)["status"] != "completed":
        time.sleep(0.02)
    stop.set()
    thread.join(timeout=5)
    assert store.get(job_id)["status"] == "completed"
    losses = [row["value"] for row in store.metrics(job_id, "loss")]
    assert losses == pytest.approx([sim_value(7, step, 8, "loss") for step in range(1, 9)])
    assert all(row["simulated"] for row in store.metrics(job_id))
    assert store.get(job_id)["record"] == "simulated"


def test_progress_is_steps_not_finished_photos(tmp_path):
    from nutrition_ml.config import load_config
    from nutrition_ml.queue.synthetic import SyntheticDishDataset, TinyVolumeNet
    from nutrition_ml.train_volume import FitHooks, fit, seed_everything
    import torch

    assert "not a count of photos finished" in PROGRESS_NOTE
    assert "samples trained" not in PROGRESS_NOTE.lower()
    assert pct_complete(1, 8) == pytest.approx(0.125)
    assert estimate_eta_sec([0.5, 0.5], 2, 8) == pytest.approx(3.0)
    assert estimate_eta_sec([], 0, 8) is None

    cfg = load_config(overrides=["seed=1", "train.epochs=2", "train.batch_size=2", "train.num_workers=0",
                                 "train.device=cpu", "train.amp=false", "train.lr=0.01", "train.warmup_epochs=0"])
    captured = {}
    seen = {"n": 0}
    seed_everything(1)
    fit(TinyVolumeNet(), SyntheticDishDataset(8, seed=1), cfg=cfg, device=torch.device("cpu"),
        run_dir=tmp_path / "p", amp=False,
        hooks=FitHooks(on_step=lambda p: captured.update(p),
                       should_pause=lambda: seen.__setitem__("n", seen["n"] + 1) or seen["n"] >= 1))
    assert captured["progress_basis"] == "optimizer_steps"
    assert captured["pct_complete"] == pytest.approx(1 / 8)
    assert captured["dataset_coverage_ratio"] == pytest.approx(2 / 8)
    assert captured["pct_complete"] != captured["dataset_coverage_ratio"]
    assert captured["samples_seen"] == 2


def test_real_manifest_is_refused_without_confirm(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("prepare_run should not be called")

    monkeypatch.setattr("nutrition_ml.queue.volume_job.prepare_run", boom)
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(name="real", model="volume", job_type="from_scratch", seed=1, dataset_label="manifest",
                          config={"epochs": 1, "batch_size": 2, "confirm_real": False, "manifest": "/tmp/nope.csv"})
    job = store.get(job_id)
    with pytest.raises(RuntimeError, match="confirm_real"):
        run_volume_job(store, job, tmp_path / "run")


def test_gpu_fallback_when_nvidia_smi_missing():
    def explode():
        raise FileNotFoundError("nvidia-smi")

    reading = read_gpu(runner=explode)
    assert reading["available"] is False
    assert "nvidia-smi" in reading["reason"]


def test_retry_failed_job_without_checkpoint_starts_fresh(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(name="x", model="volume", job_type="simulated", seed=1, dataset_label="simulated",
                          config=_sim_config())
    store.claim_next()
    store.update_progress(job_id, {"epoch": 1, "global_step": 4, "pct_complete": 0.5, "samples_seen": 16})
    store.fail(job_id, "RuntimeError: boom")
    failed = store.get(job_id)
    assert failed["status"] == "failed"
    assert failed["error"] == "RuntimeError: boom"
    retried = store.retry(job_id)
    assert retried["status"] == "queued"
    assert retried["error"] is None
    assert retried["finished_at"] is None
    assert retried["pause_requested"] is False
    assert retried["cancel_requested"] is False
    assert retried["worker_pid"] is None
    assert retried["last_checkpoint"] is None
    assert retried["step"] == 0
    assert retried["epoch"] == 0
    assert retried["pct_complete"] == 0
    assert retried["samples_seen"] == 0
    kinds = [e["kind"] for e in store.events(job_id)]
    assert "retried" in kinds
    claimed = store.claim_next()
    assert claimed["id"] == job_id
    assert claimed["status"] == "running"


def test_retry_failed_job_with_checkpoint_stays_resumable(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(name="x", model="volume", job_type="simulated", seed=1, dataset_label="simulated",
                          config=_sim_config())
    store.claim_next()
    ckpt = str(tmp_path / "resume.pt")
    store.set_checkpoint(job_id, ckpt)
    store.update_progress(job_id, {"epoch": 2, "global_step": 7, "pct_complete": 0.7, "samples_seen": 28})
    store.fail(job_id, "CUDA out of memory")
    retried = store.retry(job_id)
    assert retried["status"] == "queued"
    assert retried["error"] is None
    assert retried["last_checkpoint"] == ckpt
    assert retried["step"] == 7
    assert retried["epoch"] == 2
    assert retried["pct_complete"] == pytest.approx(0.7)
    events = store.events(job_id)
    retried_event = next(e for e in events if e["kind"] == "retried")
    assert retried_event["payload"]["last_checkpoint"] == ckpt


def test_retry_rejects_jobs_that_are_not_failed(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    queued = store.submit(name="q", model="volume", job_type="simulated", seed=1, dataset_label="simulated",
                          config=_sim_config())
    with pytest.raises(RuntimeError, match="cannot retry a queued job"):
        store.retry(queued)
    store.claim_next()
    with pytest.raises(RuntimeError, match="cannot retry a running job"):
        store.retry(queued)
    store.mark_paused(queued)
    with pytest.raises(RuntimeError, match="cannot retry a paused job"):
        store.retry(queued)
    store.mark_completed(queued)
    with pytest.raises(RuntimeError, match="cannot retry a completed job"):
        store.retry(queued)


def test_pause_and_cancel_flags_serialize_as_booleans(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(name="x", model="seg", job_type="simulated", seed=1, dataset_label="simulated",
                          config=_sim_config())
    store.claim_next()
    paused = store.request_pause(job_id)
    assert paused["pause_requested"] is True
    assert paused["cancel_requested"] is False
    assert paused["phase"] == "pausing"
    cancelled = store.request_cancel(job_id)
    assert cancelled["cancel_requested"] is True
    assert isinstance(cancelled["pause_requested"], bool)
    assert isinstance(cancelled["cancel_requested"], bool)


def test_cli_retry_requeues_a_failed_job(tmp_path, capsys):
    from nutrition_ml.queue.__main__ import main

    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(name="x", model="volume", job_type="simulated", seed=1, dataset_label="simulated",
                          config=_sim_config())
    store.fail(job_id, "failed on purpose")
    main(["--db", str(tmp_path / "q.sqlite"), "retry", job_id])
    assert capsys.readouterr().out.strip() == "queued"
    assert store.get(job_id)["status"] == "queued"


def test_synthetic_volume_job_honors_pause(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(
        name="syn", model="volume", job_type="from_scratch", seed=1, dataset_label="synthetic",
        config={"epochs": 2, "batch_size": 2, "synthetic": {"n_dishes": 8, "img_size": 16},
                "overrides": {"train.device": "cpu", "train.amp": "false", "train.num_workers": "0",
                              "train.checkpoint_every": "1"}},
    )
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, kwargs={"store": store, "stop_when": stop.is_set, "poll_s": 0.01,
                                                        "recover": False}, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while time.time() < deadline and (store.get(job_id)["step"] or 0) < 1:
        time.sleep(0.02)
    store.request_pause(job_id)
    while time.time() < deadline and store.get(job_id)["status"] != "paused":
        time.sleep(0.02)
    stop.set()
    thread.join(timeout=5)
    job = store.get(job_id)
    assert job["status"] == "paused"
    assert job["pause_requested"] is False
    assert job["last_checkpoint"]
    assert job["step"] >= 1


def test_seg_pause_waits_for_epoch_end(tmp_path, monkeypatch):
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(
        name="seg", model="seg", job_type="from_scratch", seed=1, dataset_label="manifest",
        config={"epochs": 2, "batch_size": 2, "confirm_real": True, "yolo_data": str(tmp_path / "data.yaml")},
    )
    (tmp_path / "data.yaml").write_text("path: .\n", encoding="utf-8")
    store._update(job_id, pause_requested=1)
    calls = {}

    def fake_train(cfg, data_yaml, name="v1", callbacks=None, resume_from=None, **overrides):
        calls["callbacks"] = set(callbacks)
        calls["resume_from"] = resume_from
        trainer = SimpleNamespace(epoch=0, epochs=2, batch=0, loss=SimpleNamespace(item=lambda: 0.4),
                                  metrics={"metrics/mAP50(M)": 0.25}, save_dir=str(tmp_path), stop=False,
                                  train_loader=[0, 1])
        callbacks["on_train_batch_end"](trainer)
        assert trainer.stop is False
        callbacks["on_train_epoch_end"](trainer)
        assert trainer.stop is True

    monkeypatch.setattr("nutrition_ml.queue.seg_job.train", fake_train)
    status = run_seg_job(store, store.get(job_id), tmp_path / "run")
    assert status == "paused"
    assert "on_train_epoch_end" in calls["callbacks"]
    assert any(e["kind"] == "pause_deferred" for e in store.events(job_id))


def test_train_seg_registers_callbacks(monkeypatch):
    registered = []
    trained = {}

    class FakeYOLO:
        def __init__(self, weights):
            self.weights = weights

        def add_callback(self, event, fn):
            registered.append(event)

        def train(self, **kwargs):
            trained.update(kwargs)
            return kwargs

    import sys
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYOLO))
    from nutrition_ml.config import load_config
    from nutrition_ml.train_seg import train

    cfg = load_config(overrides=["train.device=cpu", "seg.epochs=1", "seg.batch=1", "seg.workers=0"])
    from pathlib import Path
    data_yaml = Path(__file__).resolve().parent / "_unused_data.yaml"
    data_yaml.write_text("path: .\n", encoding="utf-8")
    try:
        train(cfg, str(data_yaml), name="t", callbacks={"on_train_epoch_end": lambda trainer: None}, resume_from=None)
    finally:
        data_yaml.unlink(missing_ok=True)
    assert registered == ["on_train_epoch_end"]
    assert trained["name"] == "t"
    assert "resume" not in trained
    assert trained["data"] == str(data_yaml)
