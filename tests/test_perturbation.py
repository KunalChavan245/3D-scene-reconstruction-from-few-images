"""Controlled pose perturbation: known errors on COLMAP training poses."""

import numpy as np
import pytest

from fewview3d.aggregate import collect, perturbation_table
from fewview3d.experiment import ExperimentConfig, build_protocol, run_experiment
from fewview3d.geometry import camera_extent, invert_se3, perturb_cameras, pose_errors, rotation_error_deg
from fewview3d.priors import mv_prior_path, save_mv_prior
from fewview3d.splits import make_split
from fewview3d.synthetic import fake_multiview_prior, make_synthetic_scene

FAST = dict(max_steps=120, refine_start=50, refine_every=50, reset_every=10_000, with_lpips=False,
            save_renders=False, save_gaussians=False, pose_refine_steps=40, max_init_points=400)


@pytest.fixture(scope="module")
def world():
    scene, depth, _ = make_synthetic_scene()
    return scene, depth, make_split(len(scene), 3)


def test_perturb_cameras_has_exact_magnitudes():
    rng = np.random.default_rng(0)
    c2w = np.tile(np.eye(4), (6, 1, 1))
    c2w[:, :3, 3] = rng.normal(size=(6, 3))
    K = np.tile(np.diag([100.0, 100.0, 1.0]), (6, 1, 1))
    out, K2 = perturb_cameras(c2w, K, rot_deg=1.0, trans_rel=0.03, focal_rel=0.02, seed=3)
    np.testing.assert_allclose(rotation_error_deg(out[:, :3, :3], c2w[:, :3, :3]), 1.0, atol=1e-6)
    moved = np.linalg.norm(out[:, :3, 3] - c2w[:, :3, 3], axis=1)
    np.testing.assert_allclose(moved, 0.03 * camera_extent(c2w), rtol=1e-9)
    np.testing.assert_allclose(np.abs(K2[:, 0, 0] / 100 - 1), 0.02, atol=1e-12)
    # deterministic in the seed, and zero noise is the identity
    again, _ = perturb_cameras(c2w, K, rot_deg=1.0, trans_rel=0.03, focal_rel=0.02, seed=3)
    np.testing.assert_array_equal(out, again)
    same, Ks = perturb_cameras(c2w, K)
    np.testing.assert_allclose(same, c2w)
    np.testing.assert_allclose(Ks, K)


def test_noisy_colmap_protocol_maps_test_cameras_and_records_error(world, tmp_path):
    scene, depth, split = world
    tr, te = split["train"], split["test"]
    save_mv_prior(mv_prior_path(tmp_path, len(tr)), fake_multiview_prior(scene, depth, tr))
    cfg = ExperimentConfig(**FAST, init="prior", pose_noise_rot_deg=2.0, pose_noise_trans=0.05, device="cpu", backend="torch")
    assert cfg.run_name() == "pose-colmap_prior-none_3v_seed0_init-prior_noise-r2-t0.05"
    train, test, _, _, diag = build_protocol(scene, split, cfg, tmp_path, "cpu")
    err = diag["train_pose_error"]
    assert 0.5 < err["rot_err_deg_mean"] <= 2.0 + 1e-6  # Sim(3) alignment absorbs part of the error
    # The test cameras are expressed in the perturbed frame: their relation to the perturbed training
    # cameras matches the ground truth up to the same Sim(3) the honest protocol uses.
    est_tr = invert_se3(train.w2c.numpy().astype(np.float64))
    est_te = invert_se3(test.w2c.numpy().astype(np.float64))
    gt_tr, gt_te = invert_se3(scene.w2c[tr]), invert_se3(scene.w2c[te])
    joint = pose_errors(np.concatenate([est_tr, est_te]), np.concatenate([gt_tr, gt_te]))
    assert joint["rot_err_deg_mean"] < 2.5
    # zero noise gives exactly the COLMAP cameras
    clean = ExperimentConfig(**FAST, init="prior", device="cpu", backend="torch")
    train0, test0, _, _, diag0 = build_protocol(scene, split, clean, tmp_path, "cpu")
    np.testing.assert_allclose(train0.w2c.numpy(), scene.w2c[tr], atol=1e-5)
    assert "pose_noise" not in diag0


def test_noise_is_refused_for_estimated_poses(world, tmp_path):
    scene, depth, split = world
    save_mv_prior(mv_prior_path(tmp_path, 3), fake_multiview_prior(scene, depth, split["train"]))
    with pytest.raises(ValueError, match="only defined on top of COLMAP"):
        build_protocol(scene, split, ExperimentConfig(pose_source="vggt", pose_noise_rot_deg=1.0), tmp_path, "cpu")


def test_perturbation_table_compares_with_exact_poses(world, tmp_path):
    scene, depth, split = world
    pri = tmp_path / "priors"
    save_mv_prior(mv_prior_path(pri, 3), fake_multiview_prior(scene, depth, split["train"]))
    outs = tmp_path / "outputs" / "synthetic" / scene.name
    for kw in ({}, {"pose_noise_rot_deg": 3.0}, {"pose_noise_rot_deg": 3.0, "optimize_train_poses": True}):
        cfg = ExperimentConfig(**FAST, init="prior", device="cpu", backend="torch", **kw)
        run_experiment(scene, split, cfg, out_dir=outs / cfg.run_name(), prior_dir=pri, log=None)
    rows = collect(tmp_path / "outputs")
    table = perturbation_table(rows)
    lines = [ln for ln in table.splitlines() if ln.startswith("| synthetic")]
    assert len(lines) == 3, table
    assert "exact (COLMAP)" in lines[0] and "noise r3 |" in lines[1] and "refined during training" in lines[2]


def test_correlated_mode_keeps_error_size_but_agrees_between_neighbours():
    import importlib.util
    import sys
    from pathlib import Path

    from fewview3d.geometry import perturb_cameras, rotation_error_deg

    spec = importlib.util.spec_from_file_location("pose_consistency", Path(__file__).resolve().parents[1] / "scripts/pose_consistency.py")
    pc = importlib.util.module_from_spec(spec)
    sys.modules["pose_consistency"] = pc
    spec.loader.exec_module(pc)
    rng = np.random.default_rng(0)
    n = 12
    c2w = np.tile(np.eye(4), (n, 1, 1))
    c2w[:, 0, 3] = np.linspace(-1, 1, n)
    c2w[:, 2, 3] = 0.1 * rng.normal(size=n)
    K = np.tile(np.diag([500.0, 500.0, 1.0]), (n, 1, 1))
    zero = pc.consistency(c2w, K, c2w, K)
    assert zero["nb_rel_rot_deg"] < 1e-5 and zero["abs_rot_err_deg_mean"] < 1e-5
    res = {}
    for mode in ("random", "corr"):
        p, Kp = perturb_cameras(c2w, K, rot_deg=1.0, focal_rel=0.02, seed=1000, mode=mode)
        np.testing.assert_allclose(rotation_error_deg(p[:, :3, :3], c2w[:, :3, :3]), 1.0, atol=1e-9)
        res[mode] = pc.consistency(p, Kp, c2w, K)
    # same absolute size after alignment, far smaller neighbour inconsistency, one shared focal scale
    assert abs(res["corr"]["abs_rot_err_deg_mean"] - res["random"]["abs_rot_err_deg_mean"]) < 0.1
    assert res["corr"]["nb_rel_rot_deg"] < 0.6 * res["random"]["nb_rel_rot_deg"]
    assert res["corr"]["focal_spread"] < 1e-9 < res["random"]["focal_spread"]
    from fewview3d.experiment import ExperimentConfig

    name = ExperimentConfig(pose_noise_rot_deg=0.3, pose_noise_mode="corr", init="prior").run_name()
    assert name.endswith("_init-prior_noise-r0.3-corr")
    assert ExperimentConfig(pose_noise_rot_deg=0.3, init="prior").run_name().endswith("_noise-r0.3")


def test_pose_consistency_script_end_to_end(tmp_path, monkeypatch):
    import csv
    import importlib.util
    import json
    import sys
    from pathlib import Path

    from fewview3d.priors import mv_prior_path, save_mv_prior
    from fewview3d.registry import prior_dir, split_dir
    from fewview3d.splits import make_split, save_split, split_filename
    from fewview3d.synthetic import fake_multiview_prior, make_synthetic_scene

    spec = importlib.util.spec_from_file_location("pose_consistency", Path(__file__).resolve().parents[1] / "scripts/pose_consistency.py")
    pc = importlib.util.module_from_spec(spec)
    sys.modules["pose_consistency"] = pc
    spec.loader.exec_module(pc)
    scene, depth, _ = make_synthetic_scene()
    split = make_split(len(scene), 6)
    save_split(split_dir(tmp_path, "llff", "fern") / split_filename(6), scene.names, split)
    prior = fake_multiview_prior(scene, depth, split["train"], pose_noise=0.01)
    save_mv_prior(mv_prior_path(prior_dir(tmp_path, "llff", "fern"), 6), prior)
    monkeypatch.setattr(pc, "load_scene", lambda args, name: scene)
    monkeypatch.setattr(pc, "SETTINGS", [("llff", 6)])
    monkeypatch.setattr(sys, "argv", ["x", "--work-root", str(tmp_path), "--scenes", "fern", "--out", str(tmp_path / "pc")])
    pc.main()
    rows = list(csv.DictReader(open(tmp_path / "pc/pose_consistency.csv")))
    assert [r["poses"] for r in rows][:2] == ["vggt", "noise-r0.1"] and len(rows) == 1 + len(pc.NOISE)
    r1 = next(r for r in rows if r["poses"] == "noise-r1")
    assert abs(float(r1["abs_rot_err_deg_mean"]) - 1.0) < 0.2
    assert "llff/fern/6" in json.loads((tmp_path / "pc/cameras.json").read_text())


def test_consistent_init_follows_the_training_cameras(world, tmp_path):
    from fewview3d.experiment import _consistent_init
    from fewview3d.priors import load_mv_prior

    scene, depth, split = world
    tr = split["train"]
    save_mv_prior(mv_prior_path(tmp_path, len(tr)), fake_multiview_prior(scene, depth, tr))
    base = dict(**FAST, init="prior", device="cpu", backend="torch")
    # zero noise: unprojecting the (exact, model-frame) depth through the exact COLMAP cameras gives the
    # same cloud as moving the model's cloud with one Sim(3)
    fixed = build_protocol(scene, split, ExperimentConfig(**base), tmp_path, "cpu")[2][0]
    cfg_c = ExperimentConfig(**base, init_through="train")
    assert cfg_c.run_name() == "pose-colmap_prior-none_3v_seed0_init-prior_initvia-train"
    cons = build_protocol(scene, split, cfg_c, tmp_path, "cpu")[2][0]
    np.testing.assert_allclose(cons, fixed, atol=1e-6 * np.abs(fixed).max())
    # the cloud moves with the cameras: a rigid motion of all cameras moves it the same way
    mv = load_mv_prior(mv_prior_path(tmp_path, len(tr)), expected_names=[scene.names[i] for i in tr])
    c2w = invert_se3(scene.w2c[tr])
    G = np.eye(4)
    G[:3, :3] = perturb_cameras(np.eye(4)[None], np.eye(3)[None], rot_deg=7.0, seed=1)[0][0, :3, :3]
    G[:3, 3] = [0.3, -0.2, 0.5]
    a, _ = _consistent_init(mv, scene, tr, c2w, scene.K[tr], cfg_c)
    b, _ = _consistent_init(mv, scene, tr, G @ c2w, scene.K[tr], cfg_c)
    np.testing.assert_allclose(b, a @ G[:3, :3].T + G[:3, 3], atol=1e-9)
    # with noise the consistent cloud differs from the fixed one, and both runs see the same cameras
    noisy = dict(base, pose_noise_rot_deg=1.0)
    tf, _, (xf, _), _, _ = build_protocol(scene, split, ExperimentConfig(**noisy), tmp_path, "cpu")
    tc, _, (xc, _), _, dc = build_protocol(scene, split, ExperimentConfig(**noisy, init_through="train"),
                                          tmp_path, "cpu")
    np.testing.assert_allclose(tf.w2c.numpy(), tc.w2c.numpy())
    assert np.abs(xc - xf).max() > 1e-3 * np.abs(xf).max()
    with pytest.raises(ValueError):
        build_protocol(scene, split, ExperimentConfig(**dict(base, init="sfm_train"), init_through="train"),
                       tmp_path, "cpu")


def test_reverse_case_init_through_colmap_cameras(world, tmp_path):
    scene, depth, split = world
    tr = split["train"]
    base = dict(**FAST, pose_source="vggt", device="cpu", backend="torch")
    # exact model poses: unprojecting through the exact COLMAP cameras gives the model's own cloud
    save_mv_prior(mv_prior_path(tmp_path / "a", len(tr)), fake_multiview_prior(scene, depth, tr))
    own = build_protocol(scene, split, ExperimentConfig(**base), tmp_path / "a", "cpu")[2][0]
    cfg = ExperimentConfig(**base, init_through="colmap")
    assert cfg.run_name() == "pose-vggt_prior-none_3v_seed0_initvia-colmap"
    via = build_protocol(scene, split, cfg, tmp_path / "a", "cpu")[2][0]
    np.testing.assert_allclose(via, own, atol=1e-6 * np.abs(own).max())
    # noisy model poses: the clouds differ, the training cameras (the model's) do not
    save_mv_prior(mv_prior_path(tmp_path / "b", len(tr)), fake_multiview_prior(scene, depth, tr, pose_noise=0.02))
    t_own, _, (x_own, _), _, _ = build_protocol(scene, split, ExperimentConfig(**base), tmp_path / "b", "cpu")
    t_via, _, (x_via, _), _, _ = build_protocol(scene, split, cfg, tmp_path / "b", "cpu")
    np.testing.assert_allclose(t_own.w2c.numpy(), t_via.w2c.numpy())
    assert np.abs(x_via - x_own).max() > 1e-3 * np.abs(x_own).max()
    with pytest.raises(ValueError):
        build_protocol(scene, split, ExperimentConfig(**dict(base, pose_source="colmap", init="prior"), init_through="colmap"),
                       tmp_path / "a", "cpu")


def test_consistency_runs_end_to_end_and_table(world, tmp_path):
    import json

    from fewview3d.aggregate import consistency_table

    scene, depth, split = world
    tr = split["train"]
    save_mv_prior(mv_prior_path(tmp_path, len(tr)), fake_multiview_prior(scene, depth, tr, pose_noise=0.01))
    cfgs = [ExperimentConfig(**FAST, init="prior", device="cpu", backend="torch"),
            ExperimentConfig(**FAST, init="prior", init_through="train", device="cpu", backend="torch"),
            ExperimentConfig(**FAST, init="prior", pose_noise_rot_deg=1.0, device="cpu", backend="torch"),
            ExperimentConfig(**FAST, init="prior", pose_noise_rot_deg=1.0, init_through="train", device="cpu", backend="torch"),
            ExperimentConfig(**FAST, pose_source="vggt", device="cpu", backend="torch"),
            ExperimentConfig(**FAST, pose_source="vggt", init_through="colmap", device="cpu", backend="torch")]
    for c in cfgs:
        out = tmp_path / "outputs" / "synthetic" / scene.name / c.run_name()
        run_experiment(scene, split, c, prior_dir=tmp_path, out_dir=out)
        r = json.loads((out / "results.json").read_text())
        assert r["config"]["init_through"] == c.init_through
    rows = collect(tmp_path / "outputs")
    table = consistency_table(rows)
    assert "init via noisy training cameras" in table and "reverse" in table and "control" in table
