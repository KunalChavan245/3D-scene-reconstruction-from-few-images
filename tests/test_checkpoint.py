"""Mid-run checkpointing: a run killed partway resumes from its last checkpoint and ends where
an uninterrupted run ends (CPU reference rasteriser, so the comparison is exact)."""

import json

import numpy as np
import pytest
import torch

import fewview3d.experiment as experiment
from fewview3d.experiment import CHECKPOINT_NAME, ExperimentConfig, run_experiment
from fewview3d.splits import make_split
from fewview3d.synthetic import make_synthetic_scene

# Densification runs inside the window (steps 20..90) so its state and the torch RNG it uses matter.
FAST = dict(max_steps=120, refine_start=20, refine_every=20, refine_stop_frac=0.75, reset_every=10_000,
            grow_grad2d=1e-6, init="random", n_random_points=300, with_lpips=False, save_renders=False,
            ckpt_every=30)


class GPULost(RuntimeError):
    pass


@pytest.fixture(scope="module")
def world():
    scene, _, _ = make_synthetic_scene()
    return scene, make_split(len(scene), 3)


def crash_after(monkeypatch, n_steps):
    """Make the training loop die at step ``n_steps``, as when a Kaggle session drops."""
    real = experiment.photometric_loss
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        if calls["n"] == n_steps:
            raise GPULost(f"simulated disconnect at step {n_steps}")
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(experiment, "photometric_loss", flaky)


def load_params(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def test_interrupted_run_resumes_and_matches_uninterrupted(world, tmp_path, monkeypatch):
    scene, split = world
    ref = run_experiment(scene, split, ExperimentConfig(**FAST), out_dir=tmp_path / "ref", log=None)

    out = tmp_path / "run"
    crash_after(monkeypatch, 75)
    with pytest.raises(GPULost):
        run_experiment(scene, split, ExperimentConfig(**FAST), out_dir=out, log=None)
    ckpt = torch.load(out / CHECKPOINT_NAME, weights_only=False)
    assert ckpt["step"] == 60  # last multiple of ckpt_every before the crash
    assert not (out / "results.json").exists()
    monkeypatch.undo()

    messages = []
    res = run_experiment(scene, split, ExperimentConfig(**FAST), out_dir=out, log=messages.append)
    assert any("resuming" in m and "step 60/120" in m for m in messages)
    assert res["stats"]["resumed_from_step"] == 60
    assert res["stats"]["n_gaussians"] == ref["stats"]["n_gaussians"]
    a, b = load_params(tmp_path / "ref" / "gaussians.pt"), load_params(out / "gaussians.pt")
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    assert res["metrics"]["psnr"] == pytest.approx(ref["metrics"]["psnr"], abs=1e-6)
    assert not (out / CHECKPOINT_NAME).exists()  # removed once results.json is written


def test_resume_with_pose_optimisation(world, tmp_path, monkeypatch):
    scene, split = world
    cfg = dict(FAST, optimize_train_poses=True, lr_pose=1e-3)
    ref = run_experiment(scene, split, ExperimentConfig(**cfg), out_dir=tmp_path / "ref", log=None)
    crash_after(monkeypatch, 40)
    with pytest.raises(GPULost):
        run_experiment(scene, split, ExperimentConfig(**cfg), out_dir=tmp_path / "run", log=None)
    monkeypatch.undo()
    run_experiment(scene, split, ExperimentConfig(**cfg), out_dir=tmp_path / "run", log=None)
    a, b = load_params(tmp_path / "ref" / "gaussians.pt"), load_params(tmp_path / "run" / "gaussians.pt")
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


def test_crash_during_evaluation_skips_training(world, tmp_path, monkeypatch):
    scene, split = world
    out = tmp_path / "run"

    def broken_eval(*args, **kwargs):
        raise GPULost("lost during evaluation")

    monkeypatch.setattr(experiment, "evaluate", broken_eval)
    with pytest.raises(GPULost):
        run_experiment(scene, split, ExperimentConfig(**FAST), out_dir=out, log=None)
    assert torch.load(out / CHECKPOINT_NAME, weights_only=False)["step"] == FAST["max_steps"]
    monkeypatch.undo()
    res = run_experiment(scene, split, ExperimentConfig(**FAST, keep_checkpoint=True), out_dir=out, log=None)
    assert res["stats"]["resumed_from_step"] == FAST["max_steps"]
    assert (out / CHECKPOINT_NAME).exists()
    assert json.loads((out / "results.json").read_text())["stats"]["resumed_from_step"] == FAST["max_steps"]


def test_changed_settings_refuse_to_resume(world, tmp_path, monkeypatch):
    scene, split = world
    out = tmp_path / "run"
    crash_after(monkeypatch, 35)
    with pytest.raises(GPULost):
        run_experiment(scene, split, ExperimentConfig(**FAST), out_dir=out, log=None)
    monkeypatch.undo()
    with pytest.raises(ValueError, match="lambda_dssim"):
        run_experiment(scene, split, ExperimentConfig(**FAST, lambda_dssim=0.5), out_dir=out, log=None)
    # evaluation-only settings may change freely, and --no-resume starts over
    res = run_experiment(scene, split, ExperimentConfig(**FAST, pose_refine_steps=5), out_dir=out, log=None)
    assert res["stats"]["resumed_from_step"] == 30
    res = run_experiment(scene, split, ExperimentConfig(**FAST, resume=False), out_dir=out, log=None)
    assert res["stats"]["resumed_from_step"] == 0


def test_checkpointing_off_and_without_out_dir(world, tmp_path):
    scene, split = world
    res = run_experiment(scene, split, ExperimentConfig(**{**FAST, "ckpt_every": 0}), out_dir=tmp_path / "off", log=None)
    assert res["stats"]["resumed_from_step"] == 0 and not (tmp_path / "off" / CHECKPOINT_NAME).exists()
    res = run_experiment(scene, split, ExperimentConfig(**{**FAST, "max_steps": 10}), log=None)
    assert np.isfinite(res["metrics"]["psnr"])
