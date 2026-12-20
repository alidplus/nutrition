"""Stage-1 pause must keep a resumable checkpoint; resume must use the project dataset."""
from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nutrition_ml.config import load_config
from nutrition_ml.queue.seg_job import queue_continue_from_weights, run_seg_job
from nutrition_ml.queue.store import Store
from nutrition_ml.seg_checkpoint import (
    SegCheckpointError,
    inspect_seg_checkpoint,
    sidecar_path,
)
from nutrition_ml.train_seg import train

PROJECT_DATA_NAME = "yolo_seg_v1_640/data.yaml"


def _write_yaml(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("path: .\ntrain: images/train\nval: images/val\n", encoding="utf-8")
    return path


def _write_ckpt(path: Path, *, epoch: int, optimizer, data: str, completed: int, planned: int = 100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "optimizer": optimizer,
            "ema": {"w": torch.tensor([1.0])} if optimizer is not None else None,
            "scaler": {"scale": 1.0} if optimizer is not None else None,
            "model": {"w": torch.tensor([2.0])},
            "train_args": {"data": data, "epochs": planned, "amp": True, "resume": False},
            "train_results": {"epoch": list(range(1, completed + 1))},
        },
        path,
    )
    return path


def _strip(path: Path) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ckpt["epoch"] = -1
    ckpt["optimizer"] = None
    ckpt["ema"] = None
    ckpt["scaler"] = None
    torch.save(ckpt, path)


def _fake_yolo(monkeypatch, captured: dict):
    class FakeYOLO:
        def __init__(self, weights):
            captured["weights"] = weights
            self.weights = weights
            self.ckpt = None
            self.ckpt_path = weights
            try:
                self.ckpt = torch.load(weights, map_location="cpu", weights_only=False)
            except Exception:
                self.ckpt = None

        def add_callback(self, *_args, **_kwargs):
            return None

        def train(self, **kwargs):
            captured["train_kwargs"] = dict(kwargs)
            captured["calls"] = captured.get("calls", 0) + 1
            # Mirror Ultralytics 8.4.225: a non-resumable checkpoint would start new training.
            if kwargs.get("resume") is True:
                ckpt = self.ckpt or {}
                if not (ckpt.get("epoch", -1) >= 0 and ckpt.get("optimizer") is not None):
                    captured["silent_restart"] = True
                    kwargs = dict(kwargs)
                    kwargs["resume"] = False
                    kwargs.setdefault("data", "coco8-seg.yaml")
            data = str(kwargs.get("data") or "")
            if "coco8-seg" in data:
                raise AssertionError("training tried to use coco8-seg.yaml")
            return kwargs

    fake = types.ModuleType("ultralytics")
    fake.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    return FakeYOLO


def test_resume_uses_project_dataset_and_does_not_restart(monkeypatch, tmp_path):
    data_yaml = _write_yaml(tmp_path / "cache" / PROJECT_DATA_NAME)
    ckpt = _write_ckpt(
        tmp_path / "weights" / "last.pt",
        epoch=81, optimizer={"state": {0: {"exp_avg": torch.tensor([0.1])}}},
        data=str(data_yaml), completed=82,
    )
    captured: dict = {}
    _fake_yolo(monkeypatch, captured)
    cfg = load_config("configs/baseline_seg_v1.yaml", [f"paths.runs_dir={tmp_path}", "train.device=cpu"])

    train(cfg, data_yaml, name="resume-unit", resume_from=ckpt)

    kwargs = captured["train_kwargs"]
    assert captured["weights"] == str(ckpt)
    assert kwargs["resume"] is True
    assert kwargs["data"] == str(data_yaml)
    assert "coco8-seg" not in kwargs["data"]
    assert captured.get("silent_restart") is not True
    info = inspect_seg_checkpoint(ckpt)
    assert info["resumable"] is True
    assert info["epoch"] == 81
    # Checkpoint epoch is 0-based. After 82 finished epochs the stored epoch is 81;
    # Ultralytics resume continues at the next epoch, not at epoch 1.
    assert info["completed_epochs"] == 82


def test_resume_refuses_stripped_checkpoint_and_does_not_train(monkeypatch, tmp_path):
    data_yaml = _write_yaml(tmp_path / "cache" / PROJECT_DATA_NAME)
    ckpt = _write_ckpt(
        tmp_path / "weights" / "last.pt",
        epoch=81, optimizer={"state": {}}, data=str(data_yaml), completed=82,
    )
    _strip(ckpt)
    captured: dict = {}
    _fake_yolo(monkeypatch, captured)
    cfg = load_config("configs/baseline_seg_v1.yaml", [f"paths.runs_dir={tmp_path}", "train.device=cpu"])

    with pytest.raises(SegCheckpointError, match="not resumable"):
        train(cfg, data_yaml, name="resume-unit", resume_from=ckpt)
    assert captured.get("calls") is None
    assert "coco8-seg" not in str(captured)


def test_resume_refuses_coco8_dataset(monkeypatch, tmp_path):
    coco = tmp_path / "coco8-seg.yaml"
    coco.write_text("path: coco8-seg\n", encoding="utf-8")
    ckpt = _write_ckpt(
        tmp_path / "last.pt", epoch=1, optimizer={"state": {}}, data=str(coco), completed=2,
    )
    captured: dict = {}
    _fake_yolo(monkeypatch, captured)
    cfg = load_config(overrides=["train.device=cpu", "seg.epochs=2"])
    with pytest.raises(SegCheckpointError, match="coco8-seg"):
        train(cfg, coco, resume_from=ckpt)
    assert captured.get("calls") is None


def test_pause_keeps_checkpoint_resumable(tmp_path, monkeypatch):
    data_yaml = _write_yaml(tmp_path / "data.yaml")
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(
        name="seg", model="seg", job_type="from_scratch", seed=1, dataset_label="manifest",
        config={"epochs": 100, "batch_size": 8, "confirm_real": True, "yolo_data": str(data_yaml)},
    )
    store._update(job_id, pause_requested=1)
    weights = tmp_path / "weights"
    last = weights / "last.pt"

    def fake_train(cfg, data_yaml_arg, name="v1", callbacks=None, resume_from=None, **overrides):
        assert Path(data_yaml_arg) == data_yaml
        trainer = SimpleNamespace(
            epoch=81, epochs=100, batch=0, loss=SimpleNamespace(item=lambda: 0.4),
            metrics={"metrics/mAP50(M)": 0.25}, save_dir=str(tmp_path), stop=False,
            train_loader=[0, 1],
        )
        callbacks["on_train_batch_end"](trainer)
        callbacks["on_train_epoch_end"](trainer)
        assert trainer.stop is True
        _write_ckpt(last, epoch=81, optimizer={"state": {0: {"step": 1}}},
                    data=str(data_yaml), completed=82)
        callbacks["on_model_save"](trainer)
        _strip(last)  # Ultralytics final_eval() / strip_optimizer
        assert inspect_seg_checkpoint(last)["resumable"] is False
        return None

    monkeypatch.setattr("nutrition_ml.queue.seg_job.train", fake_train)
    status = run_seg_job(store, store.get(job_id), tmp_path / "run")
    assert status == "paused"
    restored = inspect_seg_checkpoint(store.get(job_id)["last_checkpoint"])
    assert restored["resumable"] is True
    assert restored["epoch"] == 81
    assert restored["optimizer_present"] is True
    assert sidecar_path(last).is_file()
    assert inspect_seg_checkpoint(last)["resumable"] is True


def test_seg_job_resume_passes_project_dataset(tmp_path, monkeypatch):
    data_yaml = _write_yaml(tmp_path / "cache" / PROJECT_DATA_NAME)
    ckpt = _write_ckpt(
        tmp_path / "weights" / "last.pt",
        epoch=81, optimizer={"state": {0: {"exp_avg": torch.ones(1)}}},
        data=str(data_yaml), completed=82,
    )
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(
        name="baseline-seg-v1", model="seg", job_type="from_scratch", seed=42, dataset_label="manifest",
        config={"epochs": 100, "batch_size": 8, "confirm_real": True, "yolo_data": str(data_yaml)},
    )
    store.set_checkpoint(job_id, str(ckpt))
    store.update_progress(job_id, {"epoch": 82, "epochs_planned": 100, "global_step": 27552})
    captured: dict = {}

    def fake_train(cfg, data_yaml_arg, name="v1", callbacks=None, resume_from=None, **overrides):
        captured["data"] = str(data_yaml_arg)
        captured["resume_from"] = resume_from
        captured["continue_from_weights"] = overrides.get("continue_from_weights")
        captured["name"] = name
        return None

    monkeypatch.setattr("nutrition_ml.queue.seg_job.train", fake_train)
    status = run_seg_job(store, store.get(job_id), tmp_path / "run")
    assert status == "completed"
    assert captured["resume_from"] == str(ckpt)
    assert captured["data"] == str(data_yaml)
    assert "yolo_seg_v1_640/data.yaml" in captured["data"]
    assert "coco8-seg" not in captured["data"]
    assert captured["continue_from_weights"] is None
    events = store.events(job_id)
    assert any(e["kind"] == "resume" and "after epoch 82" in e["message"] for e in events)


def test_seg_job_refuses_non_resumable_checkpoint(tmp_path, monkeypatch):
    data_yaml = _write_yaml(tmp_path / "data.yaml")
    ckpt = _write_ckpt(
        tmp_path / "last.pt", epoch=81, optimizer={"state": {}}, data=str(data_yaml), completed=82,
    )
    _strip(ckpt)
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(
        name="seg", model="seg", job_type="from_scratch", seed=1, dataset_label="manifest",
        config={"epochs": 100, "batch_size": 8, "confirm_real": True, "yolo_data": str(data_yaml)},
    )
    store.set_checkpoint(job_id, str(ckpt))
    called = {"train": False}

    def boom(*_a, **_k):
        called["train"] = True
        raise AssertionError("train must not start from a non-resumable checkpoint")

    monkeypatch.setattr("nutrition_ml.queue.seg_job.train", boom)
    with pytest.raises(SegCheckpointError, match="not resumable"):
        run_seg_job(store, store.get(job_id), tmp_path / "run")
    assert called["train"] is False


def test_retry_refuses_stripped_seg_checkpoint(tmp_path):
    data_yaml = _write_yaml(tmp_path / "data.yaml")
    ckpt = _write_ckpt(
        tmp_path / "last.pt", epoch=81, optimizer={"state": {}}, data=str(data_yaml), completed=82,
    )
    _strip(ckpt)
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(
        name="baseline-seg-v1", model="seg", job_type="from_scratch", seed=42, dataset_label="manifest",
        config={"epochs": 100, "batch_size": 8, "confirm_real": True, "yolo_data": str(data_yaml)},
    )
    store.claim_next()
    store.set_checkpoint(job_id, str(ckpt))
    store.update_progress(job_id, {"epoch": 82, "epochs_planned": 100, "global_step": 27552})
    store.fail(job_id, "RuntimeError: Dataset 'coco8-seg.yaml' error")
    with pytest.raises(SegCheckpointError, match="Retry will not start new training"):
        store.retry(job_id)
    job = store.get(job_id)
    assert job["status"] == "failed"
    assert job["last_checkpoint"] == str(ckpt)
    assert job["epoch"] == 82


def test_retry_allows_resumable_seg_checkpoint(tmp_path):
    data_yaml = _write_yaml(tmp_path / "data.yaml")
    ckpt = _write_ckpt(
        tmp_path / "last.pt", epoch=81, optimizer={"state": {0: {}}}, data=str(data_yaml), completed=82,
    )
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(
        name="seg", model="seg", job_type="from_scratch", seed=1, dataset_label="manifest",
        config={"epochs": 100, "batch_size": 8, "confirm_real": True, "yolo_data": str(data_yaml)},
    )
    store.claim_next()
    store.set_checkpoint(job_id, str(ckpt))
    store.fail(job_id, "temporary error")
    retried = store.retry(job_id)
    assert retried["status"] == "queued"
    assert retried["last_checkpoint"] == str(ckpt)


def test_continue_from_weights_queues_remaining_epochs_without_training(tmp_path, monkeypatch):
    data_yaml = _write_yaml(tmp_path / "cache" / PROJECT_DATA_NAME)
    ckpt = _write_ckpt(
        tmp_path / "weights" / "last.pt",
        epoch=81, optimizer={"state": {}}, data=str(data_yaml), completed=82, planned=100,
    )
    _strip(ckpt)
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(
        name="baseline-seg-v1", model="seg", job_type="from_scratch", seed=42, dataset_label="manifest",
        config={"epochs": 100, "batch_size": 8, "confirm_real": True, "yolo_data": str(data_yaml)},
    )
    store.claim_next()
    store.set_checkpoint(job_id, str(ckpt))
    store.update_progress(job_id, {"epoch": 82, "epochs_planned": 100, "global_step": 27552})
    store.fail(job_id, "resume failed")

    queued = queue_continue_from_weights(store, job_id, confirm_real=True)
    assert queued["status"] == "queued"
    assert queued["config"]["continue_from_weights"] is True
    assert queued["config"]["continue_epochs"] == 18
    assert queued["config"]["continue_completed_epochs"] == 82
    events = store.events(job_id)
    note = next(e for e in events if e["kind"] == "continue_from_weights")
    assert "not identical to uninterrupted training" in note["message"]
    assert note["payload"]["exact_resume"] is False

    captured: dict = {}

    def fake_train(cfg, data_yaml_arg, name="v1", callbacks=None, resume_from=None,
                   continue_from_weights=None, continue_epochs=None, **overrides):
        captured.update({
            "data": str(data_yaml_arg),
            "resume_from": resume_from,
            "continue_from_weights": continue_from_weights,
            "continue_epochs": continue_epochs,
            "name": name,
        })
        return None

    monkeypatch.setattr("nutrition_ml.queue.seg_job.train", fake_train)
    claimed = store.claim_next()
    status = run_seg_job(store, claimed, tmp_path / "run")
    assert status == "completed"
    assert captured["resume_from"] is None
    assert captured["continue_from_weights"] == str(ckpt)
    assert captured["continue_epochs"] == 18
    assert captured["data"] == str(data_yaml)
    assert captured["name"].endswith("-from-weights")
    assert "coco8-seg" not in captured["data"]


def test_continue_from_weights_train_call_is_not_resume(monkeypatch, tmp_path, capsys):
    data_yaml = _write_yaml(tmp_path / "cache" / PROJECT_DATA_NAME)
    ckpt = _write_ckpt(
        tmp_path / "last.pt", epoch=81, optimizer={"state": {}}, data=str(data_yaml), completed=82,
    )
    _strip(ckpt)
    captured: dict = {}
    _fake_yolo(monkeypatch, captured)
    cfg = load_config("configs/baseline_seg_v1.yaml", [f"paths.runs_dir={tmp_path}", "train.device=cpu"])
    train(cfg, data_yaml, name="from-weights", continue_from_weights=ckpt, continue_epochs=18)
    kwargs = captured["train_kwargs"]
    assert kwargs["resume"] is False
    assert kwargs["epochs"] == 18
    assert kwargs["data"] == str(data_yaml)
    assert "coco8-seg" not in kwargs["data"]
    out = capsys.readouterr().out
    assert "Continuation from weights only" in out
    assert "not an exact resume" in out


def test_cli_continue_from_weights_requires_confirm(tmp_path):
    from nutrition_ml.queue.__main__ import main

    data_yaml = _write_yaml(tmp_path / "data.yaml")
    ckpt = _write_ckpt(tmp_path / "last.pt", epoch=-1, optimizer=None, data=str(data_yaml), completed=82)
    store = Store(tmp_path / "q.sqlite")
    job_id = store.submit(
        name="seg", model="seg", job_type="from_scratch", seed=1, dataset_label="manifest",
        config={"epochs": 100, "batch_size": 8, "confirm_real": True, "yolo_data": str(data_yaml)},
    )
    store.set_checkpoint(job_id, str(ckpt))
    store.update_progress(job_id, {"epoch": 82, "epochs_planned": 100})
    store.fail(job_id, "stripped")
    with pytest.raises(SystemExit, match="confirm_real"):
        main(["--db", str(tmp_path / "q.sqlite"), "continue-from-weights", job_id])
    assert store.get(job_id)["status"] == "failed"
