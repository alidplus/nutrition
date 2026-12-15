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
