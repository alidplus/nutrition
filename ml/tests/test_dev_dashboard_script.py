"""scripts/dev_dashboard.sh must not seed demo jobs unless --demo is passed."""
from __future__ import annotations

from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dev_dashboard.sh"


def test_dev_dashboard_forwards_demo_only_when_requested():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "queue.sqlite" in text
    assert "demo.sqlite" in text
    # The API launch must not hard-code --demo on the default path.
    default_launch = [
        line for line in text.splitlines()
        if "nutrition_ml.dashboard" in line and "--demo" not in line
    ]
    demo_launch = [
        line for line in text.splitlines()
        if "nutrition_ml.dashboard" in line and "--demo" in line
    ]
    assert default_launch, "expected a real-queue dashboard launch without --demo"
    assert demo_launch, "expected a --demo launch behind the flag"
    assert 'if [[ "$DEMO" -eq 1 ]]' in text
