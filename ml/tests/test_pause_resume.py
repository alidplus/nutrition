"""Bitwise continuation: a paused volume fit matches an uninterrupted run on toy data."""
from __future__ import annotations

import copy

import pytest
import torch

from nutrition_ml.config import load_config
from nutrition_ml.queue.synthetic import SyntheticDishDataset, TinyVolumeNet
from nutrition_ml.train_volume import FitHooks, fit, load_resume, seed_everything


def _cfg():
    return load_config(overrides=[
        "seed=0",
        "train.epochs=2",
        "train.batch_size=2",
        "train.num_workers=0",
        "train.device=cpu",
        "train.amp=false",
        "train.lr=0.05",
        "train.warmup_epochs=0",
        "train.checkpoint_every=1",
        "train.weight_decay=0",
        "train.backbone_lr_mult=1",
        "volume.volume_scale_ml=250",
    ])


def _model():
    seed_everything(0)
    return TinyVolumeNet(dropout=0.3)


def test_pause_resume_matches_uninterrupted(tmp_path):
    cfg = _cfg()
    ds = SyntheticDishDataset(8, seed=0, consume_rng=True)
    full_model = _model()
    full = fit(full_model, ds, cfg=cfg, device=torch.device("cpu"), run_dir=tmp_path / "full", amp=False)

    seen = {"n": 0}

    def on_step(_progress):
        seen["n"] += 1

    partial_model = _model()
    partial = fit(
        partial_model, ds, cfg=cfg, device=torch.device("cpu"), run_dir=tmp_path / "partial", amp=False,
        hooks=FitHooks(should_pause=lambda: seen["n"] >= 3, on_step=on_step, checkpoint_every=1),
    )
    assert partial["status"] == "paused"
    assert partial["global_step"] == 3
    assert partial["samples_seen"] == 6  # 3 steps × batch 2

    resumed_model = _model()
    resumed = fit(
        resumed_model, ds, cfg=cfg, device=torch.device("cpu"), run_dir=tmp_path / "resume", amp=False,
        resume_from=partial["checkpoint"],
        hooks=FitHooks(checkpoint_every=1),
    )
    assert resumed["status"] == "completed"
    # The checkpoint keeps every step so far, and the resumed run appends the rest.
    assert resumed["step_losses"] == pytest.approx(full["step_losses"])
    assert resumed["step_lrs"] == pytest.approx(full["step_lrs"])
    assert resumed["step_losses"][:3] == pytest.approx(partial["step_losses"])
    for a, b in zip(full_model.state_dict().values(), resumed_model.state_dict().values()):
        assert torch.equal(a, b)


def test_finetune_is_not_a_resume(tmp_path):
    cfg = _cfg()
    ds = SyntheticDishDataset(8, seed=0, consume_rng=True)
    base = _model()
    trained = copy.deepcopy(base)
    first = fit(trained, ds, cfg=cfg, device=torch.device("cpu"), run_dir=tmp_path / "first", amp=False,
                hooks=FitHooks(should_pause=lambda: False, checkpoint_every=1))
    # Stop is not requested; run completes. Take the checkpoint from a 4-step prefix instead.
    seen = {"n": 0}
    prefix_model = _model()
    prefix = fit(prefix_model, ds, cfg=cfg, device=torch.device("cpu"), run_dir=tmp_path / "prefix", amp=False,
                 hooks=FitHooks(should_pause=lambda: seen["n"] >= 4, on_step=lambda _p: seen.__setitem__("n", seen["n"] + 1),
                                checkpoint_every=1))
    ckpt = load_resume(prefix["checkpoint"])
    moments = [v.abs().sum().item() for state in ckpt["optimizer"]["state"].values() for k, v in state.items()
               if torch.is_tensor(v) and k == "exp_avg"]
    assert moments and sum(moments) > 0

    continued = _model()
    cont = fit(continued, ds, cfg=cfg, device=torch.device("cpu"), run_dir=tmp_path / "cont", amp=False,
               resume_from=prefix["checkpoint"])
    fresh = _model()
    fresh.load_state_dict(ckpt["model"])
    tuned = fit(fresh, ds, cfg=cfg, device=torch.device("cpu"), run_dir=tmp_path / "tune", amp=False)
    assert cont["step_losses"] == pytest.approx(first["step_losses"])
    assert tuned["step_losses"] != pytest.approx(cont["step_losses"])
    # A fresh Adam has no moments until the first step; the loaded checkpoint did.
    assert "exp_avg" in next(iter(ckpt["optimizer"]["state"].values()))


def test_resume_rejects_a_changed_dataset(tmp_path):
    cfg = _cfg()
    model = _model()
    seen = {"n": 0}
    partial = fit(model, SyntheticDishDataset(8, seed=0), cfg=cfg, device=torch.device("cpu"),
                  run_dir=tmp_path / "p", amp=False,
                  hooks=FitHooks(should_pause=lambda: seen["n"] >= 1, on_step=lambda _p: seen.__setitem__("n", seen["n"] + 1)))
    other = _model()
    with pytest.raises(RuntimeError, match="finetune"):
        fit(other, SyntheticDishDataset(10, seed=0), cfg=cfg, device=torch.device("cpu"),
            run_dir=tmp_path / "q", amp=False, resume_from=partial["checkpoint"])
