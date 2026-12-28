"""MASt3R poses and depth from the training views only: a third, pairwise-matching pose estimator (added 2026-12-28).

VGGT and DA3 are both feed-forward multi-view transformers. MASt3R (Leroy et al., ECCV 2024) predicts
pointmaps for image pairs and its global alignment fits one set of cameras and depth maps to all pairs,
the DUSt3R/MASt3R-SfM family. This runner does what InstantSplat's ``init_geo.py`` does (complete pair
graph, 300 alignment steps, cosine schedule, lr 0.01, one shared focal length) using the dust3r/mast3r
code shipped inside an InstantSplat checkout, and stores the result in our prior format
(``mast3r_<n>views.npz``), so ``pose_source="mast3r"`` runs exactly like ``vggt`` and ``da3``.

Images are resized (never cropped) to a longest side of 512 with both sides multiples of 16, as in
``vggt_runner``, so the predicted intrinsics map back to the image by a pure rescale. MASt3R fits one
focal length (square pixels) on that slightly anisotropic image: a shared focal error below 1 %.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import MultiViewPrior

PATCH = 16
TARGET = 512
CHECKPOINT = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"


def mast3r_input_size(width: int, height: int, target: int = TARGET) -> tuple[int, int]:
    scale = target / max(width, height)
    return (max(PATCH, round(width * scale / PATCH) * PATCH), max(PATCH, round(height * scale / PATCH) * PATCH))


def add_code_path(instantsplat_dir: str | Path) -> None:
    """Make InstantSplat's bundled ``mast3r``, ``dust3r`` and ``croco`` importable."""
    d = str(Path(instantsplat_dir).resolve())
    if d not in sys.path:
        sys.path.insert(0, d)


def load_mast3r(instantsplat_dir: str | Path, checkpoint: str | None = None, device: str = "cuda"):
    add_code_path(instantsplat_dir)
    from mast3r.model import AsymmetricMASt3R

    local = Path(instantsplat_dir) / "mast3r" / "checkpoints" / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    ckpt = checkpoint or (str(local) if local.exists() else CHECKPOINT)
    return AsymmetricMASt3R.from_pretrained(ckpt).to(device).eval()


def run_mast3r(images: np.ndarray, names: list[str], model, device: str = "cuda", niter: int = 300,
               lr: float = 0.01, schedule: str = "cosine") -> MultiViewPrior:
    """Poses (w2c), intrinsics, depth and confidence for ``images`` (S, H, W, 3) uint8, in MASt3R's frame."""
    from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference

    S, H, W, _ = images.shape
    if S < 2:
        raise ValueError("MASt3R needs at least 2 views")
    w, h = mast3r_input_size(W, H)
    x = torch.as_tensor(images, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    x = F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    x = x * 2 - 1  # dust3r's ImgNorm: Normalize(0.5, 0.5)
    imgs = [dict(img=x[i:i + 1], true_shape=np.int32([[h, w]]), idx=i, instance=str(i)) for i in range(S)]
    pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
    with torch.no_grad():
        output = inference(pairs, model, device, batch_size=1, verbose=False)
    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)
    with torch.enable_grad():
        scene.compute_global_alignment(init="mst", niter=niter, schedule=schedule, lr=lr, focal_avg=True)
    c2w = scene.get_im_poses().detach().cpu().numpy().astype(np.float64)
    w2c = np.linalg.inv(c2w)
    K = scene.get_intrinsics().detach().cpu().numpy().astype(np.float64)
    depth = np.stack([d.detach().cpu().numpy() for d in scene.get_depthmaps()]).astype(np.float32)
    conf = np.stack([c.detach().cpu().numpy() for c in scene.im_conf]).astype(np.float32)
    if depth.shape[1:] != (h, w) or not (np.isfinite(w2c).all() and np.isfinite(depth).all()):
        raise RuntimeError(f"MASt3R returned depth of shape {depth.shape} or non-finite values")
    return MultiViewPrior(list(names), w2c, K, depth, conf)
