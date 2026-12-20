"""scripts/dev_pilot.sh starts the local pilot API and UI without the training worker."""
from __future__ import annotations

from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dev_pilot.sh"


def test_dev_pilot_script_binds_localhost_and_does_not_start_the_queue_worker():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "nutrition_ml.pilot" in text
    assert "127.0.0.1" in text
    assert "8766" in text
    assert "nutrition_ml.dashboard" not in text
    assert "queue.sqlite" not in text
