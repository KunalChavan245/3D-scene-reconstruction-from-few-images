"""DTU: loader, fixed split, masked metrics, geometry points and the Chamfer evaluation."""

import dataclasses
import json

import numpy as np
import pytest

from fewview3d.dtu import (
    DTU_TEST,
    DTU_TRAIN,
    dtu_chamfer,
    dtu_split,
    load_dtu_scene,
    voxel_downsample,
)
from fewview3d.experiment import ExperimentConfig, run_experiment
from fewview3d.priors import mv_prior_path, save_mv_prior
from fewview3d.splits import make_split
from fewview3d.synthetic import fake_multiview_prior, make_synthetic_scene

FAST = dict(max_steps=100, refine_start=50, refine_every=50, reset_every=10_000, with_lpips=False,
            save_renders=False, save_gaussians=False, pose_refine_steps=30, max_init_points=400,
            device="cpu", backend="torch")


def test_dtu_split_is_the_regnerf_split():
    s = dtu_split(3)
    assert s["train"] == [25, 22, 28] and s["test"] == DTU_TEST
    assert not set(DTU_TRAIN) & set(DTU_TEST)
    with pytest.raises(ValueError):
        dtu_split(10)


def test_load_dtu_scene_recovers_cameras(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    K = np.array([[2892.0, 0, 823.0], [0, 2883.0, 619.0], [0, 0, 1.0]])
    scale_mat = np.diag([200.0, 200.0, 200.0, 1.0])
    scale_mat[:3, 3] = [10.0, -5.0, 600.0]
    (tmp_path / "image").mkdir()
    (tmp_path / "mask").mkdir()
    cams, c2ws = {}, []
    for i in range(4):
        a = rng.normal(size=3) * 0.2
        A = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + A + A @ A / 2
        R, _ = np.linalg.qr(R)
        R *= np.sign(np.linalg.det(R))
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = R, rng.normal(size=3) + [0, 0, -3]
        c2ws.append(c2w)
        # world_mat maps DTU mm points; the normalised point x maps to scale_mat @ x
        P_norm = np.eye(4)
        P_norm[:3, :4] = K @ np.linalg.inv(c2w)[:3, :4]
        cams[f"world_mat_{i}"] = P_norm @ np.linalg.inv(scale_mat)
        cams[f"scale_mat_{i}"] = scale_mat
        Image.fromarray(rng.integers(0, 255, (1200, 1600, 3), dtype=np.uint8)).save(tmp_path / "image" / f"{i:06d}.png")
    Image.fromarray((np.ones((1200, 1600)) * 255).astype(np.uint8)).save(tmp_path / "mask" / "001.png")
    np.savez(tmp_path / "cameras.npz", **cams)
    scene = load_dtu_scene(tmp_path, factor=4)
    assert scene.images.shape == (4, 300, 400, 3)
    np.testing.assert_allclose(scene.K[0][:2] * 4, K[:2], rtol=1e-6, atol=1e-6)
    for i in range(4):
        np.testing.assert_allclose(np.linalg.inv(scene.w2c[i]), c2ws[i], atol=1e-6)
    assert list(scene.extra["masks"]) == ["000001.png"] and scene.extra["masks"]["000001.png"].all()
    np.testing.assert_allclose(scene.extra["scale_mat"], scale_mat)


def _sphere(n, r=100.0, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return r * v / np.linalg.norm(v, axis=1, keepdims=True)


def test_chamfer_is_zero_for_the_ground_truth_and_grows_with_noise():
    stl = _sphere(60000)
    gt = {"stl": stl, "ObsMask": np.ones((60, 60, 60), bool), "BB": np.array([[-150.0] * 3, [150.0] * 3]),
          "Res": 5.0, "plane": np.array([0, 0, 1.0, 1000.0])}  # every point above the plane
    exact = dtu_chamfer(stl, gt)
    noisy = dtu_chamfer(stl + np.random.default_rng(1).normal(scale=2.0, size=stl.shape), gt)
    assert exact["chamfer"] < 0.5 < noisy["chamfer"]
    half = dtu_chamfer(stl[stl[:, 2] > 0], gt)  # missing half of the object: completeness suffers
    assert half["completeness"] > 5 * half["accuracy"]
    # no table plane (official data lacks it for scans 8 and 82): same numbers here, flagged
    no_plane = dtu_chamfer(stl[stl[:, 2] > 0], {**gt, "plane": None})
    assert not no_plane["plane"] and half["plane"]
    np.testing.assert_allclose(no_plane["chamfer"], half["chamfer"])


def test_load_gt_without_plane_and_table_keeps_it_out_of_means(tmp_path):
    from plyfile import PlyData, PlyElement
    from scipy.io import savemat

    from fewview3d.aggregate import geometry_table
    from fewview3d.dtu import load_gt

    v = np.array([tuple(p) for p in _sphere(100)], dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    PlyData([PlyElement.describe(v, "vertex")]).write(str(tmp_path / "stl082_total.ply"))
    savemat(tmp_path / "ObsMask82_10.mat", {"ObsMask": np.ones((4, 4, 4), np.uint8), "BB": np.zeros((2, 3)), "Res": 5.0})
    assert load_gt(tmp_path, 82)["plane"] is None
    base = dict(dataset="dtu", n_views=3, pose="vggt", prior="none", tag="", psnr=20.0, ssim=0.8, lpips=0.2,
                psnr_full=15.0, accuracy=1.0, completeness=1.0)
    rows = [dict(base, scene="scan8", chamfer=9.0, geo_plane=False), dict(base, scene="scan21", chamfer=1.0, geo_plane=True)]
    line = geometry_table(rows).splitlines()[-1]
    assert "| 1.00 | 2 | 1 |" in line  # Chamfer mean over the plane scan only; 2 scans, 1 geometry scan


def test_voxel_downsample():
    pts = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [1.6, 0, 0]])
    assert len(voxel_downsample(pts, 0.5)) == 2


def test_dtu_like_run_scores_masked_and_saves_geometry(tmp_path):
    scene, depth, _ = make_synthetic_scene()
    split = make_split(len(scene), 3)
    H, W = scene.height, scene.width
    mask = np.zeros((H, W), bool)
    mask[H // 4: 3 * H // 4, W // 4: 3 * W // 4] = True
    scene = dataclasses.replace(scene, extra={"dataset": "dtu", "scale_mat": np.diag([10.0, 10.0, 10.0, 1.0]),
                                              "masks": {scene.names[i]: mask for i in split["test"]}})
    save_mv_prior(mv_prior_path(tmp_path, 3), fake_multiview_prior(scene, depth, split["train"]))
    for pose in ("colmap", "vggt"):
        cfg = ExperimentConfig(**FAST, pose_source=pose, init="prior")
        out = tmp_path / pose
        res = run_experiment(scene, split, cfg, out_dir=out, prior_dir=tmp_path, log=None)
        m = res["metrics"]
        assert res["diagnostics"]["masked_metrics"] and m["psnr_full"] is not None
        assert m["psnr"] != pytest.approx(m["psnr_full"])
        pts = np.load(out / res["diagnostics"]["geometry_points"]["file"])
        assert pts.shape[1] == 3 and len(pts) > 100
        saved = json.loads((out / "results.json").read_text())
        assert "psnr_full" in saved["per_image"][0]
    # the geometry points of both pose sources land in the same (reference, mm) frame
    a, b = np.load(tmp_path / "colmap" / "geometry_points.npy"), np.load(tmp_path / "vggt" / "geometry_points.npy")
    assert np.linalg.norm(np.median(a, 0) - np.median(b, 0)) < 0.2 * np.linalg.norm(np.median(a, 0))


def test_bounded_cached_chamfer_matches_unbounded_reference():
    """distance_upper_bound + cached tree give exactly the DTUeval-python numbers (unbounded queries)."""
    from scipy.spatial import cKDTree

    from fewview3d.dtu import VOXEL_MM

    rng = np.random.default_rng(3)
    stl = _sphere(40000)
    data = np.r_[stl[:20000] + rng.normal(scale=1.0, size=(20000, 3)), rng.uniform(-400, 400, size=(5000, 3)),
                 stl[:3000] + rng.normal(scale=15.0, size=(3000, 3))]
    gt = {"stl": stl, "ObsMask": np.ones((60, 60, 60), bool), "BB": np.array([[-150.0] * 3, [150.0] * 3]),
          "Res": 5.0, "plane": np.array([0, 0, 1.0, 20.0])}
    # reference: the pre-cache implementation, unbounded queries
    d = voxel_downsample(data, VOXEL_MM)
    inb = np.all((d >= gt["BB"][:1] - 60) & (d < gt["BB"][1:] + 120), axis=1)
    d_in = d[inb]
    g = np.around((d_in - gt["BB"][:1]) / gt["Res"]).astype(np.int64)
    ok = np.all((g >= 0) & (g < 60), axis=1)
    d_obs = d_in[ok][gt["ObsMask"][g[ok, 0], g[ok, 1], g[ok, 2]]]
    above = stl[(np.c_[stl, np.ones(len(stl))] @ gt["plane"]) > 0]
    d2s, _ = cKDTree(stl).query(d_obs)
    s2d, _ = cKDTree(d_in).query(above)
    acc, comp = d2s[d2s < 20].mean(), s2d[s2d < 20].mean()
    g1 = dict(gt)
    for workers in (1, 2):  # second call reuses the cached tree
        r = dtu_chamfer(data, g1, workers=workers)
        assert r["accuracy"] == acc and r["completeness"] == comp and r["chamfer"] == (acc + comp) / 2
