"""DTU for few-view synthesis and geometry: loader, the standard split, masks, and Chamfer distance.

Images, cameras and object masks come from the preprocessed DTU release that NeuS and the few-view
papers use (one folder per scan: ``image/000000.png ...`` at 1600x1200, ``cameras.npz`` with
``world_mat_i`` / ``scale_mat_i``, and ``mask/<idx>.png`` for the 25 test views of RegNeRF's
protocol). ``scripts/fetch_dtu.py`` downloads exactly that from a public Hugging Face mirror.

Poses: DTU's cameras come from the robot arm's calibration, not from SfM, so with
``pose_source=colmap`` a DTU run uses those *reference* poses (true calibration, not full-view
COLMAP). The honest protocol (VGGT/DA3 from the training views only) is unchanged.

Frame: we work in NeuS's normalised frame (``P = world_mat @ scale_mat``, object inside the unit
sphere), so learning rates behave like on the other datasets. ``scale_mat`` maps it back to DTU's
millimetre frame for the geometry evaluation.

Split (RegNeRF / FSGS / DNGaussian / CoR-GS): training views are the first n of
[25, 22, 28, 40, 44, 48, 0, 8, 13]; test views are the 25 listed in ``DTU_TEST``. Image metrics
are computed with the object masks applied to both render and ground truth (background set to
black), as in those papers; full-image metrics are stored too.

Geometry: the trained Gaussians are rendered (depth, opacity) from all 49 DTU cameras placed in
the run's frame by the same Sim(3) used for the test cameras; pixels with opacity above 0.5 are
back-projected, moved to DTU's millimetre frame and voxel-downsampled. ``dtu_chamfer`` follows the
official evaluation as re-implemented by DTUeval-python: accuracy over the points inside the
observation mask, completeness over the ground-truth points above the table plane, both clipped at
20 mm, Chamfer = their mean. We downsample at ``VOXEL_MM`` (0.5 mm) instead of 0.2 mm to keep the
saved point clouds small; this affects all methods the same way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import SceneData
from .geometry import scale_intrinsics

DTU_SCANS = ["scan8", "scan21", "scan30", "scan31", "scan34", "scan38", "scan40", "scan41", "scan45", "scan55",
             "scan63", "scan82", "scan103", "scan110", "scan114"]
DTU_TRAIN = [25, 22, 28, 40, 44, 48, 0, 8, 13]
DTU_TEST = [1, 2, 9, 10, 11, 12, 14, 15, 23, 24, 26, 27, 29, 30, 31, 32, 33, 34, 35, 41, 42, 43, 45, 46, 47]
VOXEL_MM = 0.5
MAX_DIST_MM = 20.0


def dtu_split(n_train: int) -> dict:
    if not 1 <= n_train <= len(DTU_TRAIN):
        raise ValueError(f"DTU's standard split has 1-{len(DTU_TRAIN)} training views, not {n_train}")
    return {"train": DTU_TRAIN[:n_train], "test": list(DTU_TEST)}


def _decompose(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """K and c2w from a 3x4 projection matrix (NeuS's load_K_Rt_from_P)."""
    import cv2

    K, R, t = cv2.decomposeProjectionMatrix(P[:3, :4])[:3]
    K = K / K[2, 2]
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = (t[:3] / t[3])[:, 0]
    return K, c2w


def load_dtu_scene(root: str | Path, factor: int = 4, name: str | None = None, log=print) -> SceneData:
    """Load one preprocessed DTU scan at 1/``factor`` resolution (factor 4 = 400x300, the standard)."""
    from PIL import Image

    root = Path(root)
    files = sorted((root / "image").glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no images in {root / 'image'}; run scripts/fetch_dtu.py")
    cams = np.load(root / "cameras.npz")
    images, Ks, w2cs, names = [], [], [], []
    scale_mat = None
    for i, path in enumerate(files):
        P = cams[f"world_mat_{i}"] @ cams[f"scale_mat_{i}"]
        scale_mat = cams[f"scale_mat_{i}"] if scale_mat is None else scale_mat
        K, c2w = _decompose(P)
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if factor > 1:
            img = img.resize((round(w / factor), round(h / factor)), Image.LANCZOS)
        Ks.append(scale_intrinsics(K, img.width / w, img.height / h))
        w2cs.append(np.linalg.inv(c2w))
        images.append(np.asarray(img, dtype=np.uint8))
        names.append(path.name)
    masks = {}
    H, W = images[0].shape[:2]
    for mpath in sorted((root / "mask").glob("*.png")):
        idx = int(mpath.stem)
        if idx < len(names):
            m = Image.open(mpath).convert("L").resize((W, H), Image.NEAREST)
            masks[names[idx]] = np.asarray(m) > 127
    return SceneData(
        name=name or root.name, names=names, images=np.stack(images), K=np.stack(Ks), w2c=np.stack(w2cs),
        image_paths=[str(p) for p in files],
        extra={"masks": masks, "scale_mat": np.asarray(scale_mat, dtype=np.float64), "dataset": "dtu"},
    )


def scan_id(scene_name: str) -> int:
    return int(scene_name.replace("scan", ""))


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """One point (the first) per occupied voxel."""
    if len(points) == 0:
        return points
    keys = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(idx)]


def gaussian_surface_points(params, scene: SceneData, w2c_all_run: np.ndarray, sim3_run_to_ref,
                            sh_degree: int, backend: str, alpha_min: float = 0.5, max_points: int = 2_000_000,
                            seed: int = 0) -> np.ndarray:
    """Back-project rendered depth from every scene camera; return points in DTU's millimetre frame.

    ``w2c_all_run``: every scene camera placed in the run's frame (N, 4, 4). ``sim3_run_to_ref``:
    (s, R, t) mapping the run's frame onto the reference (normalised) frame.
    """
    import torch

    from .geometry import unproject_depth
    from .render import render

    device = params["means"].device
    H, W = scene.height, scene.width
    s, R, t = sim3_run_to_ref
    S = scene.extra["scale_mat"]
    chunks = []
    for i in range(len(scene.names)):
        w2c = torch.as_tensor(w2c_all_run[i], dtype=torch.float32, device=device)[None]
        K = torch.as_tensor(scene.K[i], dtype=torch.float32, device=device)[None]
        with torch.no_grad():
            _, depth, alpha, _ = render(params, w2c, K, W, H, sh_degree=sh_degree, backend=backend)
        d, a = depth[0].cpu().numpy().astype(np.float64), alpha[0].cpu().numpy()
        pts = unproject_depth(d, scene.K[i], np.linalg.inv(w2c_all_run[i]))
        keep = (a > alpha_min) & (d > 0) & np.isfinite(d)
        p = pts[keep]
        p = s * p @ R.T + t  # run frame -> normalised reference frame
        p = p @ S[:3, :3].T + S[:3, 3]  # -> millimetres
        chunks.append(voxel_downsample(p, VOXEL_MM))
    pts = voxel_downsample(np.concatenate(chunks) if chunks else np.zeros((0, 3)), VOXEL_MM)
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_points, replace=False)]
    return pts.astype(np.float32)


def _find(gt_root: Path, *names: str) -> Path:
    for n in names:
        hits = list(gt_root.rglob(n))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"none of {names} under {gt_root}; run scripts/fetch_dtu.py --gt")


def load_gt(gt_root: str | Path, scan: int) -> dict:
    """Ground-truth points, observation mask and table plane of one scan (official DTU files)."""
    from plyfile import PlyData
    from scipy.io import loadmat

    gt_root = Path(gt_root)
    v = PlyData.read(str(_find(gt_root, f"stl{scan:03d}_total.ply"))).elements[0]
    stl = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    obs = loadmat(str(_find(gt_root, f"ObsMask{scan}_10.mat")))
    # The official SampleSet.zip has no Plane file for some scans (8 and 82 of our 15). Without the table
    # plane, completeness is computed against every ground-truth point (the table is not cut off), so such
    # scans are scored but flagged ("plane": False) and kept out of the headline means.
    try:
        plane = np.asarray(loadmat(str(_find(gt_root, f"Plane{scan}.mat")))["P"], dtype=np.float64).reshape(4)
    except FileNotFoundError:
        plane = None
    return {"stl": stl, "ObsMask": obs["ObsMask"].astype(bool), "BB": obs["BB"].astype(np.float64),
            "Res": float(np.asarray(obs["Res"]).reshape(-1)[0]), "plane": plane}


def dtu_chamfer(points_mm: np.ndarray, gt: dict, max_dist: float = MAX_DIST_MM, patch: float = 60.0,
                workers: int = 1) -> dict:
    """Accuracy, completeness and Chamfer distance (mm), following DTUeval-python.

    Only distances below ``max_dist`` enter the means, so the nearest-neighbour queries stop at
    ``max_dist`` (``distance_upper_bound``): the same numbers, much faster for points far from the
    surface. The ground-truth tree and the above-plane points are cached in ``gt`` (one scan is
    scored many times). ``workers`` is passed to cKDTree.query (threads).
    """
    from scipy.spatial import cKDTree

    data = voxel_downsample(np.asarray(points_mm, dtype=np.float64), VOXEL_MM)
    BB, Res, obs = gt["BB"], gt["Res"], gt["ObsMask"]
    inbound = np.all((data >= BB[:1] - patch) & (data < BB[1:] + patch * 2), axis=1)
    data_in = data[inbound]
    grid = np.around((data_in - BB[:1]) / Res).astype(np.int64)
    ok = np.all((grid >= 0) & (grid < np.array(obs.shape)[None]), axis=1)
    in_obs = obs[grid[ok, 0], grid[ok, 1], grid[ok, 2]]
    data_obs = data_in[ok][in_obs]
    if "_stl_tree" not in gt:
        stl = gt["stl"]
        gt["_stl_tree"] = cKDTree(stl)
        if gt.get("plane") is not None:
            gt["_stl_above"] = stl[(np.concatenate([stl, np.ones((len(stl), 1))], axis=1) @ gt["plane"]) > 0]
        else:
            gt["_stl_above"] = stl
    if len(data_obs) == 0 or len(data_in) == 0:
        return {"accuracy": None, "completeness": None, "chamfer": None, "n_points": int(len(data)),
                "plane": gt.get("plane") is not None}
    d2s, _ = gt["_stl_tree"].query(data_obs, k=1, distance_upper_bound=max_dist, workers=workers)
    s2d, _ = cKDTree(data_in).query(gt["_stl_above"], k=1, distance_upper_bound=max_dist, workers=workers)
    acc = float(d2s[d2s < max_dist].mean()) if (d2s < max_dist).any() else max_dist
    comp = float(s2d[s2d < max_dist].mean()) if (s2d < max_dist).any() else max_dist
    return {"accuracy": acc, "completeness": comp, "chamfer": (acc + comp) / 2, "n_points": int(len(data)),
            "n_points_in_obs": int(len(data_obs)), "plane": gt.get("plane") is not None}
