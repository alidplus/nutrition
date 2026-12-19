"""REST controls. The worker is not started."""
from __future__ import annotations

from fastapi.testclient import TestClient

from nutrition_ml.dashboard.app import create_app
from nutrition_ml.queue.store import Store


def test_create_list_and_reject_manifest(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    client = TestClient(create_app(store, start_worker=False))
    created = client.post("/api/jobs", json={
        "name": "demo", "model": "volume", "job_type": "simulated", "seed": 3,
        "dataset_label": "simulated", "epochs": 2, "sim": {"steps": 4, "step_ms": 0, "n_dishes": 12,
                                                            "steps_per_epoch": 4},
    })
    assert created.status_code == 200
    body = created.json()
    assert body["record"] == "simulated"
    assert "not a count of photos finished" in body["progress_note"]
    listed = client.get("/api/jobs")
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    refused = client.post("/api/jobs", json={
        "name": "real", "model": "volume", "job_type": "from_scratch", "dataset_label": "manifest",
        "confirm_real": False, "manifest": "/tmp/manifest.csv",
    })
    assert refused.status_code == 400
    missing = client.post(f"/api/jobs/{body['id']}/resume")
    assert missing.status_code == 409


def test_pause_request_serializes_boolean_flags(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    client = TestClient(create_app(store, start_worker=False))
    created = client.post("/api/jobs", json={
        "name": "demo", "model": "seg", "job_type": "simulated", "seed": 3,
        "dataset_label": "simulated", "epochs": 2, "sim": {"steps": 4, "step_ms": 0, "n_dishes": 12,
                                                            "steps_per_epoch": 4},
    })
    job_id = created.json()["id"]
    store.claim_next()
    paused = client.post(f"/api/jobs/{job_id}/pause")
    assert paused.status_code == 200
    body = paused.json()
    assert body["pause_requested"] is True
    assert body["cancel_requested"] is False
    assert body["phase"] == "pausing"
    listed = client.get("/api/jobs").json()[0]
    assert listed["pause_requested"] is True
    assert isinstance(listed["pause_requested"], bool)
    cancelled = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancelled.json()["cancel_requested"] is True
    assert isinstance(cancelled.json()["cancel_requested"], bool)


def test_retry_failed_job_and_reject_other_states(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    client = TestClient(create_app(store, start_worker=False))
    created = client.post("/api/jobs", json={
        "name": "demo", "model": "volume", "job_type": "simulated", "seed": 3,
        "dataset_label": "simulated", "epochs": 2, "sim": {"steps": 4, "step_ms": 0, "n_dishes": 12,
                                                            "steps_per_epoch": 4},
    })
    job_id = created.json()["id"]
    refused = client.post(f"/api/jobs/{job_id}/retry")
    assert refused.status_code == 409
    assert "cannot retry a queued job" in refused.json()["detail"]
    store.claim_next()
    store.update_progress(job_id, {"epoch": 1, "global_step": 3, "pct_complete": 0.75, "samples_seen": 12})
    store.fail(job_id, "RuntimeError: exploded")
    store.add_event(job_id, "traceback", "Traceback (most recent call last):\nRuntimeError: exploded", level="error")
    failed = client.get(f"/api/jobs/{job_id}").json()
    assert failed["status"] == "failed"
    assert failed["error"] == "RuntimeError: exploded"
    events = client.get(f"/api/jobs/{job_id}/events").json()
    assert any(event["kind"] == "traceback" and "exploded" in event["message"] for event in events)
    retried = client.post(f"/api/jobs/{job_id}/retry")
    assert retried.status_code == 200
    body = retried.json()
    assert body["status"] == "queued"
    assert body["error"] is None
    assert body["step"] == 0
    store.set_checkpoint(job_id, str(tmp_path / "resume.pt"))
    store.claim_next()
    store.update_progress(job_id, {"epoch": 1, "global_step": 2, "pct_complete": 0.5})
    store.fail(job_id, "second failure")
    again = client.post(f"/api/jobs/{job_id}/retry").json()
    assert again["status"] == "queued"
    assert again["last_checkpoint"].endswith("resume.pt")
    assert again["step"] == 2
    missing = client.post("/api/jobs/job_missing/retry")
    assert missing.status_code == 404
