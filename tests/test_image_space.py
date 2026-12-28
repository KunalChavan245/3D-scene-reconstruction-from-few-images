"""scripts/image_space_error.py: epipolar and reprojection errors vanish for exact cameras and grow with noise."""

import importlib.util
from pathlib import Path

import numpy as np

from fewview3d.geometry import invert_se3, perturb_cameras

spec = importlib.util.spec_from_file_location("ise", Path(__file__).resolve().parents[1] / "scripts" / "image_space_error.py")
ise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ise)


def _scene(n=4):
    rng = np.random.default_rng(0)
    X = rng.uniform([-1, -1, 4], [1, 1, 6], size=(400, 3))
    c2w = np.tile(np.eye(4), (n, 1, 1))
    c2w[:, 0, 3] = np.linspace(-0.5, 0.5, n)
    K = np.tile(np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]]), (n, 1, 1))
    seen = [np.arange(len(X))] * n
    return X, seen, invert_se3(c2w), K, c2w


def test_exact_cameras_give_zero_error_in_any_frame():
    X, seen, w2c, K, c2w = _scene()
    rng = np.random.default_rng(0)
    # a different world frame (scale, rotation, shift) must not matter
    th = 0.3
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    moved = c2w.copy()
    moved[:, :3, :3] = R @ c2w[:, :3, :3]
    moved[:, :3, 3] = 2.5 * c2w[:, :3, 3] @ R.T + np.array([1.0, -2.0, 0.5])
    assert ise.epipolar_px(X, seen, w2c, K, invert_se3(moved), K, rng) < 1e-6
    assert ise.reprojection_px(X, seen, w2c, K, invert_se3(moved), K, rng) < 1e-5


def test_errors_grow_with_rotation_noise():
    X, seen, w2c, K, c2w = _scene()
    vals = []
    for deg in (0.1, 0.3, 1.0):
        nc2w, nK = perturb_cameras(c2w, K, rot_deg=deg, seed=1000)
        vals.append(ise.epipolar_px(X, seen, w2c, K, invert_se3(nc2w), nK, np.random.default_rng(0)))
    assert 0 < vals[0] < vals[1] < vals[2]
