"""InstantSplat as an honest-pose baseline, scored by our own evaluator.

InstantSplat (Fan et al., 2024; code Apache 2.0, https://github.com/NVlabs/InstantSplat)
starts from MASt3R's points and cameras computed from the training views only, then
optimises the Gaussians and the training poses together. That is the same honest
setting as our VGGT/DA3 protocol, but with a different method, so it is the natural
published baseline. Its own evaluation uses other datasets and another view sampling,
so it is rerun here on our splits.

To score it exactly like every other row, nothing of InstantSplat's evaluation is
used. We give it our training images (the same pixels our runs train on, written by
``export_training_views``), run its geometry initialisation and training, then read
its Gaussians (``point_cloud.ply``, the Inria 3DGS layout) and optimised training
cameras back and call our ``evaluate`` with the same test-camera placement (a Sim(3)
from its training cameras onto the COLMAP training cameras, applied to the COLMAP
test cameras) and the same 200-step test-pose refinement as our honest runs.

File names are prefixed with the position in the split (``000_<name>.png``), so
InstantSplat's sorted order is the order of our split's training indices.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .colmap_io import read_cameras_bin, read_images_bin
from .dataset import SceneData
from .geometry import align_cameras_sim3, apply_sim3_to_c2w, invert_se3, pose_errors, qvec_to_rotmat

RUN_PREFIX = "pose-instantsplat_prior-none"


def run_name(n_views: int, seed: int = 0, iterations: int = 1000) -> str:
    """1,000 iterations (the paper's default, used in the reviewer runs) keeps the old name; others add ``_it<n>``."""
    return f"{RUN_PREFIX}_{n_views}v_seed{seed}" + ("" if iterations == 1000 else f"_it{iterations}")


def export_training_views(scene: SceneData, split: dict, folder: str | Path) -> list[str]:
    """Write the split's training images, exactly as our loader returns them, to ``folder/images``."""
    from PIL import Image

    img_dir = Path(folder) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for k, i in enumerate(split["train"]):
        name = f"{k:03d}_{Path(scene.names[i]).stem}.png"
        Image.fromarray(scene.images[i]).save(img_dir / name)
        names.append(name)
    (Path(folder) / "split.json").write_text(json.dumps({
        "train_names": [scene.names[i] for i in split["train"]], "exported": names,
        "width": scene.width, "height": scene.height}, indent=1))
    return names


def read_inria_ply(path: str | Path, sh_degree: int = 3) -> dict[str, torch.Tensor]:
    """Gaussians from a 3DGS ``point_cloud.ply`` in our parameter layout (log scales, logit opacities, wxyz quats)."""
    from plyfile import PlyData

    v = PlyData.read(str(path)).elements[0]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1)
    n = len(xyz)
    f_dc = np.stack([v[f"f_dc_{c}"] for c in range(3)], axis=1)
    n_rest = (sh_degree + 1) ** 2 - 1
    names = set(v.data.dtype.names)
    if all(f"f_rest_{j}" in names for j in range(3 * n_rest)):
        # stored channel-major: f_rest_{c * n_rest + k}
        f_rest = np.stack([v[f"f_rest_{j}"] for j in range(3 * n_rest)], axis=1).reshape(n, 3, n_rest)
        f_rest = f_rest.transpose(0, 2, 1)
    else:
        f_rest = np.zeros((n, n_rest, 3))
    out = {
        "means": xyz,
        "scales": np.stack([v[f"scale_{c}"] for c in range(3)], axis=1),
        "quats": np.stack([v[f"rot_{c}"] for c in range(4)], axis=1),
        "opacities": np.asarray(v["opacity"]),
        "sh0": f_dc[:, None, :],
        "shN": f_rest,
    }
    return {k: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32) for k, a in out.items()}


def write_inria_ply(path: str | Path, params: dict[str, torch.Tensor]) -> None:
    """The inverse of ``read_inria_ply`` (used by the tests)."""
    from plyfile import PlyData, PlyElement

    p = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in params.items()}
    n = len(p["means"])
    rest = p["shN"].transpose(0, 2, 1).reshape(n, -1)
    cols = ([("x", p["means"][:, 0]), ("y", p["means"][:, 1]), ("z", p["means"][:, 2])]
            + [(f"f_dc_{c}", p["sh0"][:, 0, c]) for c in range(3)]
            + [(f"f_rest_{j}", rest[:, j]) for j in range(rest.shape[1])]
            + [("opacity", p["opacities"].reshape(n))]
            + [(f"scale_{c}", p["scales"][:, c]) for c in range(3)]
            + [(f"rot_{c}", p["quats"][:, c]) for c in range(4)])
    arr = np.empty(n, dtype=[(name, "f4") for name, _ in cols])
    for name, a in cols:
        arr[name] = a
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))


def latest_iteration(model_dir: str | Path) -> int:
    its = [int(p.name.split("_")[-1]) for p in (Path(model_dir) / "point_cloud").glob("iteration_*")]
    if not its:
        raise FileNotFoundError(f"no point_cloud/iteration_* in {model_dir}; did InstantSplat's training finish?")
    return max(its)


def read_training_cameras(source_dir: str | Path, model_dir: str | Path, n_views: int,
                          iteration: int) -> tuple[np.ndarray, np.ndarray]:
    """InstantSplat's training cameras: optimised w2c (N, 4, 4) and K (N, 3, 3), in our split's order.

    The intrinsics come from its geometry step (``sparse_<n>/0/cameras.bin``, already
    scaled to the exported image size; principal point at the image centre). The poses
    are ``pose/ours_<iteration>/pose_optimized.npy`` (world-to-camera, ordered by COLMAP
    image id, which follows the sorted file names). Without pose optimisation they
    fall back to the geometry step's poses.
    """
    sparse = Path(source_dir) / f"sparse_{n_views}" / "0"
    cams, imgs = read_cameras_bin(sparse / "cameras.bin"), read_images_bin(sparse / "images.bin")
    order = sorted(imgs.values(), key=lambda im: im.name)
    if [im.id for im in order] != sorted(im.id for im in order):
        raise ValueError("InstantSplat image ids do not follow the file-name order")
    K = []
    for im in order:
        c = cams[im.camera_id]
        fx, fy, cx, cy = (c.params[0], c.params[1], c.params[2], c.params[3]) if c.model == "PINHOLE" else \
            (c.params[0], c.params[0], c.params[1], c.params[2])
        K.append(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
    pose_file = Path(model_dir) / "pose" / f"ours_{iteration}" / "pose_optimized.npy"
    if pose_file.exists():
        w2c = np.load(pose_file).astype(np.float64)
    else:
        w2c = np.tile(np.eye(4), (len(order), 1, 1))
        for k, im in enumerate(order):
            w2c[k, :3, :3] = qvec_to_rotmat(im.qvec)
            w2c[k, :3, 3] = im.tvec
    if len(w2c) != len(order):
        raise ValueError(f"{len(w2c)} optimised poses for {len(order)} training images")
    return w2c, np.stack(K)


def score_instantsplat(scene: SceneData, split: dict, source_dir: str | Path, model_dir: str | Path,
                       out_dir: str | Path | None, cfg=None, iteration: int | None = None,
                       iterations: int = 1000) -> dict:
    """Score a finished InstantSplat run with our test protocol and write ``results.json``."""
    from dataclasses import asdict, replace

    from .experiment import ExperimentConfig, _device, _to_views, evaluate, resolve_test_refine

    tr, te = split["train"], split["test"]
    n = len(tr)
    cfg = cfg or ExperimentConfig()
    cfg = replace(cfg, pose_source="instantsplat", depth_prior="none", n_views=n, init="auto")
    meta = json.loads((Path(source_dir) / "split.json").read_text())
    if meta["train_names"] != [scene.names[i] for i in tr]:
        raise ValueError(f"{source_dir} was exported from other training views than this split")
    if (meta["width"], meta["height"]) != (scene.width, scene.height):
        raise ValueError("InstantSplat ran on images of another size than the ones scored here")
    iteration = iteration or latest_iteration(model_dir)
    device = _device(cfg)
    params = read_inria_ply(Path(model_dir) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply",
                            cfg.sh_degree)
    params = {k: v.to(device) for k, v in params.items()}
    w2c_tr, K_tr = read_training_cameras(source_dir, model_dir, n, iteration)
    gt_c2w_tr, est_c2w_tr = invert_se3(scene.w2c[tr]), invert_se3(w2c_tr)
    s, R, t = align_cameras_sim3(gt_c2w_tr, est_c2w_tr)
    w2c_te = invert_se3(apply_sim3_to_c2w(invert_se3(scene.w2c[te]), s, R, t))
    K_te = np.tile(K_tr.mean(axis=0), (len(te), 1, 1))
    test = _to_views(scene.images[te], K_te, w2c_te, [scene.names[i] for i in te], device)
    out = Path(out_dir) if out_dir is not None else None
    metrics = evaluate(params, test, cfg, resolve_test_refine(cfg), out)
    gt_focal = float(scene.K[tr][:, [0, 1], [0, 1]].mean())
    diag = {
        "init": "instantsplat", "mv_model": "mast3r",
        "train_pose_error": pose_errors(est_c2w_tr, gt_c2w_tr),
        "focal_rel_error": float(abs(K_tr[:, [0, 1], [0, 1]].mean() - gt_focal) / gt_focal),
        "instantsplat_iteration": iteration,
    }
    result = {
        "scene": scene.name, "run": run_name(n, cfg.seed, iterations), "config": asdict(cfg),
        "train_views": [scene.names[i] for i in tr], "test_views": test.names,
        "resolution": [scene.width, scene.height], "diagnostics": diag,
        "stats": {"n_gaussians": int(params["means"].shape[0])},
        "metrics": metrics["mean"], "pose_refined": metrics["pose_refined"], "per_image": metrics["per_image"],
        "test_cameras": {"w2c": test.w2c.cpu().tolist(), "K": test.K.cpu().tolist()},
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(result, indent=2))
    return result
