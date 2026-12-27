"""Run Depth Anything 3 on the training views only: a second honest pose estimator.

Depth Anything 3 (Lin et al., 2025, arXiv:2511.10647) predicts cameras, depth and
a depth confidence for a set of views in one forward pass, like VGGT, but it is a
different architecture (a plain DINOv2 transformer with a depth-ray head) trained
by a different group. Running the honest protocol with it as well shows whether
the honest-pose results depend on VGGT in particular.

The output goes into the same ``MultiViewPrior`` format as VGGT's, saved as
``da3_<n>views.npz``, so the rest of the pipeline treats both models alike.

Requires the ``depth_anything_3`` package, installed without its heavy pinned
dependencies (it pins ``numpy<2`` and pulls open3d, gradio and others that the
inference path never imports)::

    pip install --no-deps git+https://github.com/ByteDance-Seed/Depth-Anything-3
    pip install einops addict omegaconf huggingface_hub safetensors

Checkpoints (all ungated on Hugging Face): ``depth-anything/DA3-GIANT-1.1``
(1.15B parameters, CC BY-NC 4.0, the default: about VGGT-1B's size),
``depth-anything/DA3-LARGE-1.1`` (0.35B) and ``depth-anything/DA3-SMALL``
(0.08B, Apache 2.0, used for the CPU smoke test).
"""

from __future__ import annotations

import numpy as np
import torch

from . import MultiViewPrior
from .vggt_runner import predictions_to_prior

DEFAULT_CHECKPOINT = "depth-anything/DA3-GIANT-1.1"
PROCESS_RES = 504  # DA3's default: longest side 504, both sides resized (not cropped) to multiples of 14


def _torch_jit_shim() -> None:
    """DA3 decorates a few helpers with ``torch.jit.script``, which very recent PyTorch builds no
    longer have. Running those helpers as plain Python gives the same numbers."""
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn=None, *args, **kwargs: fn


def load_da3(checkpoint: str = DEFAULT_CHECKPOINT, device: str = "cuda"):
    _torch_jit_shim()
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3.from_pretrained(checkpoint).to(device).eval()


def _fp32_forward(model):
    """DA3's own forward always runs under autocast; this one runs the network in float32."""

    def forward(image, extrinsics=None, intrinsics=None, export_feat_layers=None, infer_gs=False,
                use_ray_pose=False, ref_view_strategy="saddle_balanced"):
        with torch.no_grad():
            return model.model(image, extrinsics, intrinsics, export_feat_layers, infer_gs, use_ray_pose,
                               ref_view_strategy)

    return forward


def _finite(pred) -> bool:
    return all(np.isfinite(np.asarray(getattr(pred, k))).all() for k in ("depth", "conf", "extrinsics", "intrinsics")
               if getattr(pred, k) is not None)


def run_da3(images: np.ndarray, names: list[str], model=None, device: str = "cuda",
            checkpoint: str = DEFAULT_CHECKPOINT, process_res: int = PROCESS_RES) -> MultiViewPrior:
    """Predict poses, intrinsics, depth and confidence for ``images`` (S, H, W, 3) uint8.

    Images go in as arrays, so DA3 resizes exactly the pixels we train on (no crop:
    ``upper_bound_resize`` keeps the whole frame), and its intrinsics come back at the
    processed resolution, which ``MultiViewPrior.proc_hw`` records. DA3 restores the
    input view order after choosing its reference view internally.
    """
    if model is None:
        model = load_da3(checkpoint, device)
    frames = [np.ascontiguousarray(im) for im in images]
    pred = model.inference(frames, process_res=process_res, process_res_method="upper_bound_resize")
    if not _finite(pred):
        # float16 autocast (GPUs without bfloat16, e.g. a T4) can overflow; a few views fit in float32.
        print("DA3: non-finite output under autocast, recomputing in float32")
        model.forward = _fp32_forward(model)
        try:
            pred = model.inference(frames, process_res=process_res, process_res_method="upper_bound_resize")
        finally:
            del model.forward  # back to the class's own forward
    if not _finite(pred):
        raise RuntimeError("DA3 returned non-finite poses or depth")
    if pred.conf is None:
        raise RuntimeError("DA3 returned no depth confidence; use a multi-view checkpoint (not DA3MONO/DA3METRIC)")
    extr = np.asarray(pred.extrinsics, dtype=np.float64)[:, :3, :4]
    if extr.shape[0] != len(names):
        raise ValueError("DA3 returned a different number of views than requested")
    depth = np.asarray(pred.depth, dtype=np.float32)
    if depth.shape[1:] != pred.processed_images.shape[1:3]:
        raise ValueError(f"DA3 depth {depth.shape[1:]} does not match its processed images "
                         f"{pred.processed_images.shape[1:3]}")
    return predictions_to_prior(names, extr, np.asarray(pred.intrinsics), depth, np.asarray(pred.conf))
