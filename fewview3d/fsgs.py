"""FSGS (Zhu et al., ECCV 2024) as a second reconstruction method, scored by our own evaluator.

FSGS (https://github.com/VITA-Group/FSGS, pinned in scripts/run_fsgs.py) is a few-view 3DGS
method with proximity-guided unpooling and a monocular-depth (MiDaS) loss on training and
synthesised pseudo views. To ask whether our pose findings hold beyond our own plain-3DGS
pipeline, we run FSGS's own code on exactly our inputs and score its Gaussians exactly like our
runs:

* inputs: our split's training images (the pixels our runs train on), the training cameras of
  the protocol under test (reference/COLMAP poses or VGGT poses, from ``build_protocol``) and the
  same initial point cloud (the VGGT cloud; for COLMAP poses moved into the COLMAP frame, the
  ``init-prior`` control). FSGS normally starts from a dense COLMAP MVS cloud of the training
  views; giving every method the same cloud keeps the comparison about the poses.
* the scene folder is written in COLMAP text format (PINHOLE cameras), with ``poses_bounds.npy``
  holding per-camera near/far depths (FSGS reads them to place pseudo views) and the initial
  cloud at ``<n>_views/dense/fused.ply``. FSGS is run without ``--eval`` so every exported camera
  is a training camera; our test views are never given to it.
* scoring: its ``point_cloud.ply`` is read into our layout (``read_inria_ply``) and passed to
  ``evaluate`` with the test cameras of the same protocol and the same test-pose refinement.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import rotmat_to_qvec

METHOD_TAG = "method-fsgs"
FSGS_COMMIT = "a536a64c5b366b1088be64eeadf9e791ca26897c"


def near_far(xyz: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    """Per-camera (near, far) depth of the initial points, LLFF ``poses_bounds`` style."""
    out = []
    homog = np.concatenate([xyz, np.ones((len(xyz), 1))], axis=1)
    for M in w2c:
        z = (homog @ M.T)[:, 2]
        z = z[z > 1e-6]
        if len(z) < 10:
            raise ValueError("fewer than 10 initial points in front of a training camera")
        out.append([np.percentile(z, 1) * 0.9, np.percentile(z, 99) * 1.1])
    return np.array(out)


def centre_principal_point(img: np.ndarray, K: np.ndarray) -> tuple[float, float]:
    """FSGS's rasteriser assumes the principal point at the image centre (it only uses the FoV)."""
    H, W = img.shape[:2]
    if abs(K[0, 2] - W / 2) < 1e-3 and abs(K[1, 2] - H / 2) < 1e-3:
        return float(K[0, 2]), float(K[1, 2])
    return W / 2, H / 2


def shift_image(img: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Translate the image so its principal point lands on the centre (equivalent camera, exact
    up to resampling; the uncovered border is black). DTU's principal point is ~6 px off centre at
    400x300, which FSGS would otherwise treat as misaligned training images."""
    import cv2

    H, W = img.shape[:2]
    M = np.float32([[1, 0, W / 2 - K[0, 2]], [0, 1, H / 2 - K[1, 2]]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def export_fsgs_scene(images: np.ndarray, K: np.ndarray, w2c: np.ndarray, xyz: np.ndarray, rgb: np.ndarray,
                      folder: str | Path, n_views: int) -> list[str]:
    """Write one FSGS scene folder. ``images`` uint8 (N, H, W, 3); ``rgb`` in [0, 1]."""
    from PIL import Image
    from plyfile import PlyData, PlyElement

    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    sparse = folder / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    n, H, W = images.shape[:3]
    names = [f"{k:03d}.png" for k in range(n)]  # sorted order = camera id order = split order
    cam_lines, img_lines = [], []
    for k in range(n):
        img, fx, fy = images[k], K[k][0, 0], K[k][1, 1]
        cx, cy = centre_principal_point(img, K[k])
        Image.fromarray(img if (cx, cy) == (K[k][0, 2], K[k][1, 2]) else shift_image(img, K[k])).save(
            folder / "images" / names[k])
        cam_lines.append(f"{k + 1} PINHOLE {W} {H} {fx:.10f} {fy:.10f} {cx:.10f} {cy:.10f}")
        q, t = rotmat_to_qvec(w2c[k][:3, :3]), w2c[k][:3, 3]
        img_lines.append(f"{k + 1} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} {q[3]:.12f} {t[0]:.12f} {t[1]:.12f} "
                         f"{t[2]:.12f} {k + 1} {names[k]}\n\n")
    (sparse / "cameras.txt").write_text("# Camera list\n" + "\n".join(cam_lines) + "\n")
    (sparse / "images.txt").write_text("# Image list\n" + "".join(img_lines))
    (sparse / "points3D.txt").write_text("# empty: FSGS reads its initial cloud from <n>_views/dense/fused.ply\n")
    bounds = np.zeros((n, 17))
    bounds[:, -2:] = near_far(xyz, w2c)
    np.save(folder / "poses_bounds.npy", bounds)
    cols = np.clip(np.round(np.asarray(rgb) * 255), 0, 255).astype(np.uint8)
    arr = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["nx"] = arr["ny"] = arr["nz"] = 0
    arr["red"], arr["green"], arr["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
    ply = folder / f"{n_views}_views" / "dense" / "fused.ply"
    ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(ply))
    return names


def fsgs_args(dataset: str, n_views: int, iterations: int = 10_000) -> list[str]:
    """FSGS's published training settings: 10k iterations; the 360 setting lowers the pseudo-depth weight."""
    args = ["--n_views", str(n_views), "--iterations", str(iterations), "-r", "1", "--images", "images",
            "--save_iterations", str(iterations), "--checkpoint_iterations", str(iterations + 1),
            "--test_iterations", str(iterations + 1), "--quiet"]
    if dataset == "mipnerf360":
        args += ["--depth_pseudo_weight", "0.03"]
    else:
        args += ["--sample_pseudo_interval", "1"]
    return args
