"""AnySplat (Jiang et al., 2025; code and weights MIT, https://github.com/OpenRobotLab/AnySplat) as a
feed-forward, pose-free baseline, scored by our own evaluator.

AnySplat predicts Gaussians and the training cameras from the training images in one forward pass
(no per-scene optimisation). Like InstantSplat it is an honest method: it sees only the training
views. We read its Gaussians and cameras back and score them with ``evaluate`` and the same test
protocol as our honest runs: test cameras placed by a Sim(3) from its training cameras onto the
reference training cameras, then the same 200-step test-pose refinement (scores before refinement
are stored too).

Input size: AnySplat's own loader resizes to a 448-pixel short side and centre-crops a 448x448
square. A square crop would leave the sides of our (4:3 or 3:2) test images without Gaussians, so
the main mode (``aspect``) keeps the aspect ratio: short side 448, long side rounded to a multiple
of 14 (VGGT's patch size; AnySplat's backbone is VGGT). The official square crop is available as
mode ``crop``; there, metrics are computed on the central square of each test image (the part the
crop covers) and full-image metrics are stored as ``*_full``.

Conversion: AnySplat stores world-space covariances (its ``rotations`` field is not rotated into
world space, as a comment in its gaussian adapter says), so scales and rotations are recovered by
an eigendecomposition of the covariance. Colours: degree-0..3 spherical harmonics are kept (AnySplat
predicts degree 4; the degree-4 band is dropped), opacities are converted to logits.
"""

from __future__ import annotations

import math

import numpy as np
import torch

RUN_PREFIX = "pose-anysplat_prior-none"
PATCH = 14
SHORT = 448


def run_name(n_views: int, seed: int = 0, mode: str = "aspect", background: str = "black") -> str:
    return (f"{RUN_PREFIX}_{n_views}v_seed{seed}" + ("" if mode == "aspect" else f"_{mode}")
            + ("" if background == "black" else f"_bg{background}"))


def input_size(width: int, height: int, mode: str = "aspect") -> tuple[int, int, float]:
    """(W_in, H_in, scale): the size AnySplat sees and the resize factor from our images."""
    if mode == "crop":
        s = SHORT / min(width, height)
        return SHORT, SHORT, s
    s = SHORT / min(width, height)
    w, h = width * s, height * s
    w, h = (max(PATCH, round(w / PATCH) * PATCH), SHORT) if width >= height else (SHORT, max(PATCH, round(h / PATCH) * PATCH))
    return int(w), int(h), s


def preprocess(images: np.ndarray, mode: str = "aspect") -> tuple[torch.Tensor, dict]:
    """uint8 (N, H, W, 3) -> float [0, 1] tensor (1, N, 3, H_in, W_in) and the geometry of the resize."""
    from PIL import Image

    H, W = images.shape[1:3]
    w_in, h_in, s = input_size(W, H, mode)
    out = []
    for img in images:
        pil = Image.fromarray(img)
        if mode == "crop":
            rw, rh = round(W * s), round(H * s)
            pil = pil.resize((rw, rh), Image.BICUBIC)
            left, top = (rw - SHORT) // 2, (rh - SHORT) // 2
            pil = pil.crop((left, top, left + SHORT, top + SHORT))
        else:
            pil = pil.resize((w_in, h_in), Image.BICUBIC)
        out.append(torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1))
    # For mode aspect, x and y scale slightly differently after rounding to the patch size.
    sx = w_in / W if mode == "aspect" else s
    sy = h_in / H if mode == "aspect" else s
    return torch.stack(out)[None], {"w_in": w_in, "h_in": h_in, "sx": sx, "sy": sy, "mode": mode}


def intrinsics_to_ours(K_norm: np.ndarray, geo: dict, width: int, height: int) -> np.ndarray:
    """AnySplat's normalised intrinsics (fx/w_in, fy/h_in, cx/w_in, cy/h_in) -> pixels at our size."""
    K = np.array(K_norm, dtype=np.float64, copy=True)
    K[..., 0, :] *= geo["w_in"]
    K[..., 1, :] *= geo["h_in"]
    out = K.copy()
    out[..., 0, 0] = K[..., 0, 0] / geo["sx"]
    out[..., 1, 1] = K[..., 1, 1] / geo["sy"]
    out[..., 0, 2] = width / 2.0
    out[..., 1, 2] = height / 2.0
    return out


def covariance_to_scale_quat(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(G, 3, 3) symmetric PSD -> log scales (G, 3) and unit quaternions (G, 4, wxyz)."""
    device = cov.device
    # On the CPU, in chunks: CUDA's batched eigh (cusolver) fails on AnySplat's ~650k matrices
    # (CUSOLVER_STATUS_INVALID_VALUE); 3x3 eigh on the CPU takes about a second for that many.
    cov = cov.detach().double().cpu()
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    bad = ~torch.isfinite(cov).flatten(1).all(dim=1)
    if bad.any():
        cov[bad] = torch.eye(3, dtype=cov.dtype) * 1e-12
    parts = [torch.linalg.eigh(c) for c in cov.split(200_000)]
    evals = torch.cat([e for e, _ in parts]).to(device)
    evecs = torch.cat([v for _, v in parts]).to(device)
    evals = evals.clamp(min=1e-20)
    det = torch.linalg.det(evecs)
    evecs[..., :, 0] *= torch.sign(det)[..., None]  # proper rotation
    R = evecs
    # rotation matrix -> quaternion (w, x, y, z), numerically stable branch per element
    m = R
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    q = torch.zeros(R.shape[:-2] + (4,), dtype=R.dtype, device=R.device)
    c0 = t > 0
    s = torch.sqrt((t[c0] + 1.0).clamp(min=1e-12)) * 2
    q[c0, 0] = 0.25 * s
    q[c0, 1] = (m[c0, 2, 1] - m[c0, 1, 2]) / s
    q[c0, 2] = (m[c0, 0, 2] - m[c0, 2, 0]) / s
    q[c0, 3] = (m[c0, 1, 0] - m[c0, 0, 1]) / s
    rest = ~c0
    c1 = rest & (m[..., 0, 0] >= m[..., 1, 1]) & (m[..., 0, 0] >= m[..., 2, 2])
    s = torch.sqrt((1.0 + m[c1, 0, 0] - m[c1, 1, 1] - m[c1, 2, 2]).clamp(min=1e-12)) * 2
    q[c1, 0] = (m[c1, 2, 1] - m[c1, 1, 2]) / s
    q[c1, 1] = 0.25 * s
    q[c1, 2] = (m[c1, 0, 1] + m[c1, 1, 0]) / s
    q[c1, 3] = (m[c1, 0, 2] + m[c1, 2, 0]) / s
    c2 = rest & ~c1 & (m[..., 1, 1] >= m[..., 2, 2])
    s = torch.sqrt((1.0 + m[c2, 1, 1] - m[c2, 0, 0] - m[c2, 2, 2]).clamp(min=1e-12)) * 2
    q[c2, 0] = (m[c2, 0, 2] - m[c2, 2, 0]) / s
    q[c2, 1] = (m[c2, 0, 1] + m[c2, 1, 0]) / s
    q[c2, 2] = 0.25 * s
    q[c2, 3] = (m[c2, 1, 2] + m[c2, 2, 1]) / s
    c3 = rest & ~c1 & ~c2
    s = torch.sqrt((1.0 + m[c3, 2, 2] - m[c3, 0, 0] - m[c3, 1, 1]).clamp(min=1e-12)) * 2
    q[c3, 0] = (m[c3, 1, 0] - m[c3, 0, 1]) / s
    q[c3, 1] = (m[c3, 0, 2] + m[c3, 2, 0]) / s
    q[c3, 2] = (m[c3, 1, 2] + m[c3, 2, 1]) / s
    q[c3, 3] = 0.25 * s
    q = q / q.norm(dim=-1, keepdim=True)
    return (0.5 * torch.log(evals)).float(), q.float()


def _xyzw_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """AnySplat's quaternion convention (x, y, z, w; its build_covariance) -> rotation matrices."""
    q = q / q.norm(dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def scale_quat_matches_covariance(scales, rotations, covariances, n: int = 4096, rtol: float = 1e-3) -> bool:
    """True if AnySplat's own scales and (x, y, z, w) rotations rebuild its covariances (checked on a sample)."""
    idx = torch.linspace(0, scales.shape[0] - 1, min(n, scales.shape[0]), device=scales.device).long()
    s, R, C = scales[idx].double(), _xyzw_to_matrix(rotations[idx].double()), covariances[idx].double()
    rebuilt = R @ torch.diag_embed(s * s) @ R.transpose(-1, -2)
    ok = torch.isfinite(C).all() and torch.isfinite(rebuilt).all()
    return bool(ok and ((rebuilt - C).abs().amax(dim=(-1, -2)) <= rtol * C.abs().amax(dim=(-1, -2)) + 1e-12).all())


def gaussians_to_params(means, covariances, harmonics, opacities, sh_degree: int = 3,
                        scales=None, rotations=None) -> dict[str, torch.Tensor]:
    """AnySplat's (single-batch) Gaussians -> our raw parameter layout.

    AnySplat renders from ``covariances``. If its ``scales`` / ``rotations`` (x, y, z, w) rebuild them, they are
    used directly (exact, no eigendecomposition); otherwise the covariances are decomposed."""
    if scales is not None and rotations is not None and scale_quat_matches_covariance(scales, rotations, covariances):
        log_scales = torch.log(scales.double().clamp(min=1e-30)).float()
        q = rotations / rotations.norm(dim=-1, keepdim=True)
        quats = torch.cat([q[..., 3:], q[..., :3]], dim=-1).float()  # -> (w, x, y, z), gsplat's order
    else:
        log_scales, quats = covariance_to_scale_quat(covariances)
    d_sh = harmonics.shape[-1]
    n_keep = min(d_sh, (sh_degree + 1) ** 2)
    sh = harmonics[..., :n_keep].transpose(-1, -2)  # (G, n_keep, 3)
    shN = torch.zeros(sh.shape[0], (sh_degree + 1) ** 2 - 1, 3, dtype=sh.dtype, device=sh.device)
    shN[:, : n_keep - 1] = sh[:, 1:]
    op = opacities.clamp(1e-6, 1 - 1e-6)
    return {"means": means.float(), "scales": log_scales, "quats": quats, "opacities": torch.logit(op).float(),
            "sh0": sh[:, :1].float().contiguous(), "shN": shN.float().contiguous()}


def centre_square_masks(n: int, height: int, width: int, device=None) -> torch.Tensor:
    """The part of each test image a centre square crop covers (mode ``crop``)."""
    s = min(height, width)
    m = torch.zeros(n, height, width, dtype=torch.bool, device=device)
    top, left = (height - s) // 2, (width - s) // 2
    m[:, top: top + s, left: left + s] = True
    return m


def install_shims() -> list[str]:
    """Pure-PyTorch stand-ins for the two compiled dependencies AnySplat imports, used only if missing:
    ``torch_scatter`` (scatter_add / scatter_max along dim 0) and ``xformers.ops.memory_efficient_attention``
    (exact attention via scaled_dot_product_attention). Returns the names of the shims installed."""
    import sys
    import types

    installed = []
    try:
        import torch_scatter  # noqa: F401
    except ImportError:
        mod = types.ModuleType("torch_scatter")

        def _index(index, src):
            return index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)

        def scatter_add(src, index, dim=0, dim_size=None):
            assert dim == 0
            size = int(index.max()) + 1 if dim_size is None else dim_size
            out = torch.zeros((size, *src.shape[1:]), dtype=src.dtype, device=src.device)
            return out.scatter_add_(0, _index(index, src), src)

        def scatter_max(src, index, dim=0, dim_size=None):
            assert dim == 0
            size = int(index.max()) + 1 if dim_size is None else dim_size
            out = torch.full((size, *src.shape[1:]), -math.inf, dtype=src.dtype, device=src.device)
            out = out.scatter_reduce(0, _index(index, src), src, reduce="amax", include_self=True)
            return out, None

        mod.scatter_add, mod.scatter_max = scatter_add, scatter_max
        sys.modules["torch_scatter"] = mod
        installed.append("torch_scatter")
    try:
        import xformers.ops  # noqa: F401
    except ImportError:
        xf, ops = types.ModuleType("xformers"), types.ModuleType("xformers.ops")

        def memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, op=None, **_):
            # xformers layout (B, N, H, D) -> SDPA layout (B, H, N, D)
            out = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=p)
            return out.transpose(1, 2)

        flash = types.SimpleNamespace(FwOp=None, BwOp=None)
        ops.memory_efficient_attention = memory_efficient_attention
        ops.fmha = types.SimpleNamespace(flash=flash)
        xf.ops = ops
        sys.modules["xformers"], sys.modules["xformers.ops"] = xf, ops
        installed.append("xformers")
    return installed
