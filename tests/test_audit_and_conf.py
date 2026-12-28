"""Split-image audit of test-pose refinement, confidence-weight controls, recipe and audit tables."""

import numpy as np
import pytest
import torch

from fewview3d.aggregate import collect, confidence_control_table, recipe_table, split_audit_table
from fewview3d.experiment import ExperimentConfig, run_experiment
from fewview3d.losses import confidence_weights
from fewview3d.priors import mv_prior_path, save_mv_prior
from fewview3d.splits import make_split
from fewview3d.synthetic import fake_multiview_prior, make_synthetic_scene

FAST = dict(max_steps=80, refine_start=40, refine_every=40, reset_every=10_000, with_lpips=False,
            save_renders=False, save_gaussians=False, pose_refine_steps=15, max_init_points=300,
            device="cpu", backend="torch")


@pytest.fixture(scope="module")
def world():
    scene, depth, _ = make_synthetic_scene()
    return scene, depth, make_split(len(scene), 3)


def test_confidence_controls_keep_the_mean_or_the_values():
    conf = torch.rand(20, 30) * 5 + 1
    like = torch.zeros(20, 30)
    soft = confidence_weights(conf, like, "soft")
    inv = confidence_weights(conf, like, "soft_inverted")
    shuf = confidence_weights(conf, like, "soft_shuffled")
    assert inv.mean().item() == pytest.approx(soft.mean().item(), rel=1e-5)
    assert torch.corrcoef(torch.stack([soft.flatten(), inv.flatten()]))[0, 1] < -0.99
    assert torch.equal(torch.sort(shuf.flatten()).values, torch.sort(soft.flatten()).values)
    assert abs(torch.corrcoef(torch.stack([soft.flatten(), shuf.flatten()]))[0, 1]) < 0.2
    assert torch.equal(shuf, confidence_weights(conf, like, "soft_shuffled"))  # deterministic
    assert ExperimentConfig(depth_prior="vggt_conf", conf_mode="soft_inverted").run_name().endswith("_conf-soft_inverted")
    assert "conf-" not in ExperimentConfig(depth_prior="vggt", conf_mode="soft_inverted").run_name()


def test_split_audit_and_tables(world, tmp_path):
    scene, depth, split = world
    pri = tmp_path / "priors"
    save_mv_prior(mv_prior_path(pri, 3), fake_multiview_prior(scene, depth, split["train"]))
    outs = tmp_path / "outputs" / "synthetic" / scene.name
    configs = [dict(pose_source="vggt", split_eval=True), dict(pose_source="colmap", init="prior"),
               dict(pose_source="vggt", depth_prior="vggt")]
    configs += [dict(pose_source="vggt", depth_prior="vggt_conf", conf_mode=m) for m in ("soft", "soft_inverted", "soft_shuffled")]
    configs += [dict(pose_source="vggt", depth_prior="vggt", lambda_depth=0.8, optimize_train_poses=True)]
    for kw in configs:
        cfg = ExperimentConfig(**FAST, **kw)
        res = run_experiment(scene, split, cfg, out_dir=outs / cfg.run_name(), prior_dir=pri, log=None)
        if kw.get("split_eval"):
            m = res["metrics"]
            for k in ("heldout", "seen", "none"):
                assert m[f"psnr_split_{k}"] is not None
            # refining on the scored half can only help that half (it is what the fit sees)
            assert m["psnr_split_seen"] >= m["psnr_split_none"] - 0.5
    rows = collect(tmp_path / "outputs")
    audit = split_audit_table(rows)
    assert audit.count("| synthetic |") == 1 and "VGGT poses, prior none" in audit
    conf = confidence_control_table(rows)
    assert conf.count("| synthetic |") == 4 and "confidence shuffled" in conf, conf
    rec = recipe_table(rows)
    assert "honest recipe" in rec and "honest plain" in rec and "leaky (COLMAP/reference poses, VGGT init)" in rec, rec
