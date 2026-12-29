"""End-to-end tests on the synthetic scene with the CPU reference rasteriser."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fewview3d.experiment import (
    ExperimentConfig,
    build_protocol,
    opacity_reset_due,
    resolve_depth_align,
    run_experiment,
)
from fewview3d.geometry import invert_se3
from fewview3d.priors import load_mv_prior, mv_prior_path, save_mv_prior
from fewview3d.splits import make_split
from fewview3d.synthetic import fake_mono_disparity, fake_multiview_prior, make_synthetic_scene

FAST = dict(max_steps=150, refine_start=50, refine_every=50, reset_every=10_000, with_lpips=False,
            save_renders=False, pose_refine_steps=60, max_init_points=400)


@pytest.fixture(scope="module")
def world():
    scene, depth, _ = make_synthetic_scene()
    return scene, depth, make_split(len(scene), 3)


def write_priors(tmp_path, scene, depth, split, **kw):
    tr = split["train"]
    save_mv_prior(mv_prior_path(tmp_path, len(tr)), fake_multiview_prior(scene, depth, tr, **kw))
    (tmp_path / "mono").mkdir(exist_ok=True)
    for i in tr:
        np.save(tmp_path / "mono" / (scene.names[i].rsplit(".", 1)[0] + ".npy"), fake_mono_disparity(depth[i]))
    return tmp_path


def test_colmap_protocol_trains_and_writes_results(world, tmp_path):
    scene, _, split = world
    res = run_experiment(scene, split, ExperimentConfig(**FAST), out_dir=tmp_path / "run", log=None)
    assert res["metrics"]["psnr"] > 22
    assert res["pose_refined"] is True and res["diagnostics"]["init"] == "sfm_train"  # both protocols refine
    assert res["metrics"]["psnr_before_refine"] is not None
    assert res["diagnostics"]["n_init_points"] < res["diagnostics"]["sfm_points_total"]
    saved = json.loads((tmp_path / "run" / "results.json").read_text())
    assert saved["train_views"] == [scene.names[i] for i in split["train"]]
    assert len(saved["per_image"]) == len(split["test"])
    assert (tmp_path / "run" / "gaussians.pt").exists()


def test_training_improves_over_initialisation(world):
    scene, _, split = world
    short = run_experiment(scene, split, ExperimentConfig(**{**FAST, "max_steps": 1}), log=None)
    full = run_experiment(scene, split, ExperimentConfig(**FAST), log=None)
    assert full["metrics"]["psnr"] > short["metrics"]["psnr"] + 5


def test_densification_changes_the_number_of_gaussians(world):
    scene, _, split = world
    cfg = ExperimentConfig(**{**FAST, "grow_grad2d": 1e-6, "init": "random", "n_random_points": 300,
                              "refine_start": 20, "refine_every": 25, "refine_stop_frac": 0.9})
    res = run_experiment(scene, split, cfg, log=None)
    assert res["stats"]["n_gaussians"] != res["diagnostics"]["n_init_points"]


@pytest.mark.parametrize("prior", ["mono", "vggt", "vggt_conf"])
def test_depth_priors_with_colmap_poses(world, tmp_path, prior):
    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split)
    cfg = ExperimentConfig(depth_prior=prior, **FAST)
    assert resolve_depth_align(cfg) == "scale_shift"  # the prior is in another frame than COLMAP
    res = run_experiment(scene, split, cfg, prior_dir=pdir, log=None)
    assert res["stats"]["final_loss_depth"] is not None and res["stats"]["final_loss_depth"] < 0.2
    assert res["metrics"]["psnr"] > 22


def test_honest_protocol_end_to_end(world, tmp_path):
    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split, scale=0.37, proc_scale=0.75)
    cfg = ExperimentConfig(pose_source="vggt", depth_prior="vggt", **FAST)
    assert resolve_depth_align(cfg) == "none"
    res = run_experiment(scene, split, cfg, prior_dir=pdir, log=None)
    d = res["diagnostics"]
    # the simulated estimate is exact up to a similarity, so the diagnostics must say so
    assert d["train_pose_error"]["rot_err_deg_max"] < 1e-3
    assert d["train_pose_error"]["rel_centre_err_max"] < 1e-5
    assert d["train_pose_error"]["sim3_scale"] == pytest.approx(0.37, rel=1e-4)
    assert d["focal_rel_error"] < 1e-6 and d["init"] == "prior"
    assert res["pose_refined"] is True
    assert res["metrics"]["psnr"] > 22
    assert res["metrics"]["psnr"] >= res["metrics"]["psnr_before_refine"] - 0.5


def test_test_cameras_are_mapped_into_the_estimated_frame(world, tmp_path):
    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split, scale=2.0)
    cfg = ExperimentConfig(pose_source="vggt", **FAST)
    train, test, (xyz, _), _, _ = build_protocol(scene, split, cfg, pdir, torch.device("cpu"))
    # distances between cameras are doubled, and the initial points sit in front of the cameras
    c_gt = invert_se3(scene.w2c[split["test"]])[:, :3, 3]
    c_est = invert_se3(test.w2c.numpy())[:, :3, 3]
    assert np.linalg.norm(c_est[0] - c_est[1]) == pytest.approx(2 * np.linalg.norm(c_gt[0] - c_gt[1]), rel=1e-4)
    cam = xyz @ train.w2c[0, :3, :3].numpy().T + train.w2c[0, :3, 3].numpy()
    assert (cam[:, 2] > 0).mean() > 0.99


def test_pose_refinement_recovers_from_noisy_training_poses(world, tmp_path):
    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split, pose_noise=0.03)
    cfg = ExperimentConfig(pose_source="vggt", **{**FAST, "pose_refine_steps": 150})
    res = run_experiment(scene, split, cfg, prior_dir=pdir, log=None)
    assert res["diagnostics"]["train_pose_error"]["rel_centre_err_mean"] > 1e-3
    assert res["metrics"]["psnr"] > res["metrics"]["psnr_before_refine"]


def test_train_pose_optimisation_runs(world, tmp_path):
    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split, pose_noise=0.03)
    cfg = ExperimentConfig(pose_source="vggt", optimize_train_poses=True, **FAST)
    res = run_experiment(scene, split, cfg, prior_dir=pdir, log=None)
    assert "train_pose_error_after_opt" in res["diagnostics"]


def test_train_pose_optimisation_under_colmap_poses(world, tmp_path):
    # Refined COLMAP training cameras drift from the COLMAP test cameras, so those are re-anchored too.
    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split)
    cfg = ExperimentConfig(pose_source="colmap", init="prior", optimize_train_poses=True, lr_pose=1e-3, **FAST)
    res = run_experiment(scene, split, cfg, prior_dir=pdir, log=None)
    err = res["diagnostics"]["train_pose_error_after_opt"]
    assert 0.0 <= err["rot_err_deg_mean"] < 5.0
    assert res["run"].endswith("_init-prior_poseopt-lr0.001")


def test_honest_protocol_refuses_leaky_inputs(world, tmp_path):
    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split)
    # full-view SfM points are not allowed with estimated poses
    with pytest.raises(ValueError, match="leak"):
        run_experiment(scene, split, ExperimentConfig(pose_source="vggt", init="sfm_all", **FAST), prior_dir=pdir, log=None)
    # a prior computed from other views (here: it saw a test view) is rejected
    other = [split["train"][0], split["test"][1], split["train"][2]]
    save_mv_prior(mv_prior_path(pdir, 3), fake_multiview_prior(scene, depth, other))
    with pytest.raises(ValueError, match="Recompute"):
        run_experiment(scene, split, ExperimentConfig(pose_source="vggt", **FAST), prior_dir=pdir, log=None)


def test_prior_file_roundtrip(world, tmp_path):
    scene, depth, split = world
    p = fake_multiview_prior(scene, depth, split["train"])
    save_mv_prior(tmp_path / "p.npz", p)
    q = load_mv_prior(tmp_path / "p.npz", expected_names=p.names)
    assert q.names == p.names and np.allclose(q.w2c, p.w2c) and np.allclose(q.depth, p.depth)


def test_confidence_weighting_protects_against_a_bad_depth_region(world, tmp_path):
    """Mechanism check on synthetic data: a corrupted, low-confidence depth region should
    damage geometry when confidence is ignored and not when it is used."""
    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split, bad_region=True)
    base = dict(pose_source="vggt", depth_prior="vggt_conf", lambda_depth=1.0, **{**FAST, "max_steps": 300})
    losses = {}
    for mode in ("none", "threshold"):
        cfg = ExperimentConfig(conf_mode=mode, conf_lo_q=0.3, **base)
        losses[mode] = run_experiment(scene, split, cfg, prior_dir=pdir, log=None)["metrics"]["psnr"]
    assert losses["threshold"] > losses["none"]


def test_opacity_reset_schedule():
    due = [s for s in range(0, 16_000) if opacity_reset_due(s, 3000, 15_000)]
    assert due == [3000, 6000, 9000, 12_000]
    assert not any(opacity_reset_due(s, 0, 15_000) for s in range(10))


def test_installed_gsplat_strategy_alone_never_resets_opacity():
    """Documents why the training loop resets opacities itself (gsplat 1.5.3 precedence bug)."""
    import gsplat
    from gsplat import DefaultStrategy

    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.zeros(4, 3)), "scales": torch.nn.Parameter(torch.zeros(4, 3)),
        "quats": torch.nn.Parameter(torch.ones(4, 4)), "opacities": torch.nn.Parameter(torch.full((4,), 3.0)),
        "sh0": torch.nn.Parameter(torch.zeros(4, 1, 3)), "shN": torch.nn.Parameter(torch.zeros(4, 0, 3)),
    })
    opts = {k: torch.optim.Adam([{"params": v, "lr": 0.0, "name": k}]) for k, v in params.items()}
    strategy = DefaultStrategy(refine_start_iter=10**9, refine_stop_iter=10**9, reset_every=10)
    state = strategy.initialize_state()
    means2d = torch.zeros(1, 4, 2, requires_grad=True)
    means2d.sum().backward()
    info = {"means2d": means2d, "radii": torch.ones(1, 4, 2, dtype=torch.int32), "width": 8, "height": 8,
            "n_cameras": 1, "gaussian_ids": None}
    strategy.step_post_backward(params, opts, state, 10, info, packed=False)
    reset_by_gsplat = bool((params["opacities"] < 3.0).all())
    if gsplat.__version__ == "1.5.3":
        assert not reset_by_gsplat
    # Either way the loop's own reset gives the 3DGS behaviour (next test).


def test_training_loop_resets_opacity(world, tmp_path):
    scene, _, split = world
    # A reset on the very last step: the saved opacities must sit under the reset ceiling.
    cfg = ExperimentConfig(**{**FAST, "max_steps": 141, "reset_every": 70, "refine_stop_frac": 1.0})
    res = run_experiment(scene, split, cfg, out_dir=tmp_path / "run", log=None)
    assert res["stats"]["opacity_resets"] == 2  # steps 70 and 140
    opac = torch.sigmoid(torch.load(tmp_path / "run" / "gaussians.pt")["opacities"])
    assert opac.max() <= cfg.prune_opa * 2.0 + 1e-6


def test_plain_vggt_prior_ignores_confidence_and_unknown_names_fail(world, tmp_path):
    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split, bad_region=True)
    base = dict(pose_source="vggt", lambda_depth=1.0, conf_mode="threshold", conf_lo_q=0.3,
                **{**FAST, "max_steps": 100})
    plain = run_experiment(scene, split, ExperimentConfig(depth_prior="vggt", **base), prior_dir=pdir, log=None)
    flat = run_experiment(scene, split, ExperimentConfig(depth_prior="vggt_conf", **{**base, "conf_mode": "none"}),
                          prior_dir=pdir, log=None)
    assert plain["diagnostics"]["conf_mode_used"] == "none"
    assert plain["metrics"]["psnr"] == pytest.approx(flat["metrics"]["psnr"], abs=1e-4)
    with pytest.raises(ValueError, match="unknown depth_prior"):
        run_experiment(scene, split, ExperimentConfig(depth_prior="vggt-conf", **FAST), prior_dir=pdir, log=None)


def test_depth_losses_ignore_uncovered_pixels():
    from fewview3d.losses import confidence_depth_loss, pearson_depth_loss

    torch.manual_seed(0)
    prior = torch.rand(8, 8) + 1.0
    rendered = (2.0 * prior).clone()
    rendered[:2] = 0.0  # empty pixels: alpha-normalised depth is 0 there
    covered = torch.ones(8, 8)
    covered[:2] = 0.0
    assert confidence_depth_loss(rendered, prior, covered, "scale_shift").item() < 1e-5
    assert pearson_depth_loss(rendered, 1.0 / prior, mask=covered).item() < 1e-5
    assert pearson_depth_loss(rendered, 1.0 / prior).item() > 0.5


def test_colmap_poses_with_the_vggt_point_cloud_control(world, tmp_path):
    """init=prior under COLMAP poses: the VGGT points, moved into the COLMAP frame, land on the true surface."""
    from fewview3d.priors import MultiViewPrior
    from fewview3d.experiment import points_from_prior

    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split)
    cfg = ExperimentConfig(init="prior", **FAST)
    assert cfg.run_name() == "pose-colmap_prior-none_3v_seed0_init-prior"
    assert ExperimentConfig().run_name() == "pose-colmap_prior-none_3v_seed0"
    _, _, (xyz, _), _, diag = build_protocol(scene, split, cfg, pdir, torch.device("cpu"))
    tr = split["train"]
    fake = load_mv_prior(mv_prior_path(pdir, len(tr)))
    truth = MultiViewPrior(fake.names, scene.w2c[tr], fake.K, depth[tr].astype(np.float32), fake.conf)
    ref, _ = points_from_prior(truth, scene.images[tr], cfg)
    assert diag["init"] == "prior" and np.abs(xyz - ref).max() < 1e-4
    res = run_experiment(scene, split, cfg, prior_dir=pdir, log=None)
    assert res["metrics"]["psnr"] > 20


def test_reeval_saved_run_reproduces_and_tunes_focal(world, tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from reeval_saved import reeval_run

    scene, depth, split = world
    pdir = write_priors(tmp_path, scene, depth, split, pose_noise=0.03)
    cfg = ExperimentConfig(pose_source="vggt", **{**FAST, "pose_refine_steps": 60})
    out = tmp_path / "run"
    res = run_experiment(scene, split, cfg, out_dir=out, prior_dir=pdir, log=None)
    assert len(res["test_cameras"]["w2c"]) == len(split["test"])
    variants = {"none": (False, 0, False), "standard": (True, 60, False), "long+focal": (True, 120, True)}
    rec = reeval_run(out, scene, torch.device("cpu"), variants=variants, log=None)
    v = rec["variants"]
    assert abs(v["standard"]["psnr"] - res["metrics"]["psnr"]) < 1e-3  # same cameras, same steps: same score
    assert abs(v["none"]["psnr"] - res["metrics"]["psnr_before_refine"]) < 1e-3
    assert v["long+focal"]["psnr"] >= v["standard"]["psnr"] - 1e-3
    assert 0.8 < v["long+focal"]["focal_scale"] < 1.25
    assert (out / "reeval.json").exists()


@pytest.mark.parametrize("k_has_grad", [True, False])
def test_focal_refinement_recovers_a_wrong_focal(world, monkeypatch, k_has_grad):
    """k_has_grad=False mimics gsplat 1.5.3, whose backward returns no gradient for K: the
    first GPU re-score found focal scale exactly 1.0 everywhere because of that."""
    import fewview3d.pose_refine as pr
    from fewview3d.experiment import _to_views, train_gaussians
    from fewview3d.pose_refine import refine_camera_pose
    from fewview3d.render import render

    if not k_has_grad:
        monkeypatch.setattr(pr, "render", lambda p, v, K, *a, **kw: render(p, v, K.detach(), *a, **kw))

    scene, depth, split = world
    tr = split["train"]
    train = _to_views(scene.images[tr], scene.K[tr], scene.w2c[tr], [scene.names[i] for i in tr], "cpu")
    params, _, _ = train_gaussians(train, (scene.points, scene.points_rgb), ExperimentConfig(**FAST), log=None)
    i = split["test"][0]
    K = torch.as_tensor(scene.K[i], dtype=torch.float32)
    w2c = torch.as_tensor(scene.w2c[i], dtype=torch.float32)
    H, W = scene.images.shape[1:3]
    with torch.no_grad():
        target = render({k: v.detach() for k, v in params.items()}, w2c[None], K[None], W, H, sh_degree=0)[0][0]
    K_wrong = K.clone()
    K_wrong[0, 0] *= 1.04
    K_wrong[1, 1] *= 1.04
    _, info = refine_camera_pose(params, w2c, K_wrong, target, steps=150, lr=2e-3, refine_focal=True)
    assert abs(info["focal_scale"] * 1.04 - 1.0) < 0.015
    assert info["loss_after"] < info["loss_before"]


def test_scaling_view_axes_equals_scaling_focal(world):
    from fewview3d.experiment import _to_views, train_gaussians
    from fewview3d.render import render

    scene, depth, split = world
    tr = split["train"]
    train = _to_views(scene.images[tr], scene.K[tr], scene.w2c[tr], [scene.names[i] for i in tr], "cpu")
    params, _, _ = train_gaussians(train, (scene.points, scene.points_rgb), ExperimentConfig(**FAST), log=None)
    p = {k: v.detach() for k, v in params.items()}
    i = split["test"][0]
    K = torch.as_tensor(scene.K[i], dtype=torch.float32)
    w2c = torch.as_tensor(scene.w2c[i], dtype=torch.float32)
    H, W = scene.images.shape[1:3]
    f = 1.07
    K2 = K.clone()
    K2[0, 0] *= f
    K2[1, 1] *= f
    a = render(p, w2c[None], K2[None], W, H, sh_degree=0)[0]
    b = render(p, (torch.diag(torch.tensor([f, f, 1.0, 1.0])) @ w2c)[None], K[None], W, H, sh_degree=0)[0]
    assert torch.allclose(a, b, atol=1e-4)


def test_second_pose_estimator_da3(world, tmp_path):
    """pose_source=da3 reads da3_<n>views.npz (same format as VGGT's); names and mixing rules."""
    from fewview3d.experiment import resolve_mv_model

    scene, depth, split = world
    tr = split["train"]
    save_mv_prior(mv_prior_path(tmp_path, len(tr), model="da3"),
                  fake_multiview_prior(scene, depth, tr, scale=2.5, proc_scale=0.5))
    cfg = ExperimentConfig(pose_source="da3", **FAST)
    assert cfg.run_name() == "pose-da3_prior-none_3v_seed0" and resolve_mv_model(cfg) == "da3"
    res = run_experiment(scene, split, cfg, prior_dir=tmp_path, log=None)
    d = res["diagnostics"]
    assert d["mv_model"] == "da3" and d["init"] == "prior"
    assert d["train_pose_error"]["sim3_scale"] == pytest.approx(2.5, rel=1e-4)
    assert res["metrics"]["psnr"] > 20
    # the COLMAP-pose control can start from the DA3 point cloud; its name says which model
    ctrl = ExperimentConfig(init="prior", mv_model="da3", **FAST)
    assert ctrl.run_name() == "pose-colmap_prior-none_3v_seed0_init-prior_mv-da3"
    _, _, _, _, diag = build_protocol(scene, split, ctrl, tmp_path, torch.device("cpu"))
    assert diag["mv_model"] == "da3"
    # mv_model only matters (and only shows in the name) when a point cloud is read
    assert ExperimentConfig(mv_model="da3").run_name() == "pose-colmap_prior-none_3v_seed0"
    # no VGGT prior was written here, so a VGGT run must fail rather than read DA3's file
    with pytest.raises(FileNotFoundError):
        run_experiment(scene, split, ExperimentConfig(pose_source="vggt", **FAST), prior_dir=tmp_path, log=None)
    with pytest.raises(ValueError, match="VGGT depth"):
        resolve_mv_model(ExperimentConfig(pose_source="da3", depth_prior="vggt"))
    with pytest.raises(ValueError, match="unknown mv_model"):
        resolve_mv_model(ExperimentConfig(pose_source="da3", mv_model="nope"))


def test_lambda_depth_goes_into_the_run_name():
    assert ExperimentConfig(depth_prior="mono").run_name() == "pose-colmap_prior-mono_3v_seed0"
    assert ExperimentConfig(depth_prior="mono", lambda_depth=0.2).run_name() == "pose-colmap_prior-mono_3v_seed0_ld0.2"
    assert (ExperimentConfig(pose_source="vggt", depth_prior="vggt", lambda_depth=0.0125, init="random").run_name()
            == "pose-vggt_prior-vggt_3v_seed0_init-random_ld0.0125")
    # without a prior the weight does nothing, so it stays out of the name
    assert ExperimentConfig(lambda_depth=0.2).run_name() == "pose-colmap_prior-none_3v_seed0"


def test_third_pose_estimator_mast3r(world, tmp_path):
    """pose_source=mast3r reads mast3r_<n>views.npz, like da3; the COLMAP control names its point cloud."""
    scene, depth, split = world
    tr = split["train"]
    save_mv_prior(mv_prior_path(tmp_path, len(tr), model="mast3r"),
                  fake_multiview_prior(scene, depth, tr, scale=0.7, proc_scale=0.5))
    cfg = ExperimentConfig(pose_source="mast3r", **FAST)
    assert cfg.run_name() == "pose-mast3r_prior-none_3v_seed0"
    res = run_experiment(scene, split, cfg, prior_dir=tmp_path, log=None)
    assert res["diagnostics"]["mv_model"] == "mast3r"
    assert res["metrics"]["psnr"] > 20
    ctrl = ExperimentConfig(init="prior", mv_model="mast3r", **FAST)
    assert ctrl.run_name() == "pose-colmap_prior-none_3v_seed0_init-prior_mv-mast3r"


def test_colmaptrain_pose_source(world, tmp_path):
    """COLMAP-on-training-views poses + VGGT depth scaled into their frame (scripts/colmap_train_poses.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ctp", Path(__file__).resolve().parents[1] / "scripts" / "colmap_train_poses.py")
    ctp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctp)
    scene, depth, split = world
    tr = split["train"]
    vg = fake_multiview_prior(scene, depth, tr, scale=0.7, proc_scale=0.5)  # VGGT-like: other scale, other res
    H, W = scene.images.shape[1:3]
    prior, s = ctp.colmaptrain_prior(vg, scene.w2c[tr], scene.K[tr], (H, W))  # "COLMAP-train" = exact cameras
    assert abs(s - 1 / 0.7) < 1e-3
    assert np.allclose(prior.depth, vg.depth / 0.7, rtol=1e-3)
    assert np.allclose(prior.K[:, 0, 0], scene.K[tr][:, 0, 0] * vg.proc_hw[1] / W)
    save_mv_prior(mv_prior_path(tmp_path, len(tr), model="colmaptrain"), prior)
    cfg = ExperimentConfig(pose_source="colmaptrain", **FAST)
    assert cfg.run_name() == "pose-colmaptrain_prior-none_3v_seed0"
    res = run_experiment(scene, split, cfg, prior_dir=tmp_path, log=None)
    assert res["diagnostics"]["train_pose_error"]["rot_err_deg_mean"] < 1e-3
    assert res["metrics"]["psnr"] > 20
