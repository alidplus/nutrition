"""Per-run files next to the SQLite rows. `runs/` is gitignored."""
from __future__ import annotations

import csv
import json
from pathlib import Path


class RunLog:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "previews").mkdir(exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.csv"
        self.events_path = self.run_dir / "events.jsonl"
        self._metrics_ready = self.metrics_path.exists()

    def append_metric(self, row: dict) -> None:
        fields = ["ts", "epoch", "step", "split", "name", "value", "unit", "simulated"]
        with self.metrics_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            if not self._metrics_ready:
                writer.writeheader()
                self._metrics_ready = True
            writer.writerow({k: row.get(k, "") for k in fields})

    def append_event(self, event: dict) -> None:
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def write_json(self, name: str, payload: dict) -> None:
        (self.run_dir / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
