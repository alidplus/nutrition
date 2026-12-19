"""Stage-1 trainer forwards configured Ultralytics arguments."""
from __future__ import annotations

import sys
import types

from nutrition_ml.config import load_config
from nutrition_ml.train_seg import train


def test_train_seg_passes_amp_and_deterministic(monkeypatch, tmp_path):
    captured: dict = {}

    class FakeYOLO:
        def __init__(self, weights):
            self.weights = weights

        def add_callback(self, *_args, **_kwargs):
            return None

        def train(self, **kwargs):
            captured.update(kwargs)
            return kwargs

    fake = types.ModuleType("ultralytics")
    fake.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake)

    cfg = load_config("configs/baseline_seg_v1.yaml", [f"paths.runs_dir={tmp_path}"])
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\n", encoding="utf-8")
    train(cfg, data_yaml, name="unit")

    assert captured["amp"] is True
    assert captured["deterministic"] is False
    assert captured["batch"] == 8
    assert captured["workers"] == 4
    assert captured["imgsz"] == 640
    assert captured["overlap_mask"] is False
    assert captured["cache"] is False
