"""enqueue-baseline validation, confirm_real guard, and dry-run."""
from __future__ import annotations

import json

import pytest

from nutrition_ml.queue.__main__ import main
from nutrition_ml.queue.baseline import BaselineError, enqueue_baseline, plan_baseline_jobs
from nutrition_ml.queue.store import Store
from nutrition_ml.queue.volume_job import config_from_job


def test_enqueue_baseline_requires_confirm_real():
    with pytest.raises(BaselineError, match="confirm-real"):
        plan_baseline_jobs(confirm_real=False)


def test_cli_refuses_without_confirm_real(tmp_path):
    with pytest.raises(SystemExit, match="confirm-real"):
        main(["--db", str(tmp_path / "q.sqlite"), "enqueue-baseline", "--dry-run"])


def test_dry_run_sanity_vs_full(capsys, tmp_path):
    main(["--db", str(tmp_path / "q.sqlite"), "enqueue-baseline", "--confirm-real",
          "--sanity-check", "--dry-run"])
    sanity = json.loads(capsys.readouterr().out)
    assert [j["model"] for j in sanity] == ["seg", "volume"]
    assert all(j["config"]["epochs"] == 1 for j in sanity)
    assert all(j["config"]["confirm_real"] is True for j in sanity)
    main(["--db", str(tmp_path / "q.sqlite"), "enqueue-baseline", "--confirm-real", "--dry-run"])
    full = json.loads(capsys.readouterr().out)
    assert full[0]["config"]["epochs"] == 100
    assert full[0]["config"]["batch_size"] == 8
    assert full[1]["config"]["epochs"] == 60
    assert full[1]["config"]["batch_size"] == 4
    store = Store(tmp_path / "q.sqlite")
    assert store.count() == 0


def test_enqueue_writes_queue_and_seg_epochs_override(tmp_path):
    store = Store(tmp_path / "q.sqlite")
    ids = enqueue_baseline(store, confirm_real=True, sanity_check=True, stages="both")
    assert len(ids) == 2
    seg = store.get(ids[0])
    vol = store.get(ids[1])
    assert seg["model"] == "seg" and vol["model"] == "volume"
    assert seg["config"]["confirm_real"] is True
    cfg = config_from_job(seg)
    assert int(cfg.seg.epochs) == 1
    assert cfg.seg.amp is True
    assert int(cfg.seg.batch) == 8
    assert int(cfg.seg.workers) == 4
    assert cfg.seg.deterministic is False
    assert "seg.amp" not in (seg["config"].get("overrides") or {})
    vcfg = config_from_job(vol)
    assert int(vcfg.train.epochs) == 1
    assert vcfg.train.amp is False
    assert int(vcfg.train.batch_size) == 4
    assert int(vcfg.train.num_workers) == 2
    assert vcfg.train.cache_in_ram is True
    assert vcfg.volume.target == "vol1_visual_ml"
