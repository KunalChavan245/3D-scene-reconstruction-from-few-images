"""AnySplat adapter: input sizes, intrinsics, covariance conversion, shims."""

import numpy as np
import torch

from fewview3d.anysplat import (
    centre_square_masks,
    covariance_to_scale_quat,
    gaussians_to_params,
    input_size,
    install_shims,
    intrinsics_to_ours,
    preprocess,
)
from fewview3d.render import quat_to_rotmat


def test_input_size_keeps_aspect_on_the_patch_grid():
    w, h, _ = input_size(504, 378)
    assert h == 448 and w % 14 == 0 and abs(w / h - 504 / 378) < 0.02
    assert input_size(504, 378, "crop")[:2] == (448, 448)
    imgs = np.zeros((2, 378, 504, 3), np.uint8)
    t, geo = preprocess(imgs)
    assert t.shape == (1, 2, 3, 448, w) and geo["sx"] == w / 504


def test_intrinsics_round_trip():
    geo = {"w_in": 602, "h_in": 448, "sx": 602 / 400, "sy": 448 / 300}
    K_norm = np.array([[0.9, 0, 0.5], [0, 1.2, 0.5], [0, 0, 1]])
    K = intrinsics_to_ours(K_norm, geo, 400, 300)
    assert np.isclose(K[0, 0], 0.9 * 602 / (602 / 400)) and K[0, 2] == 200 and K[1, 2] == 150


def test_covariance_conversion_reproduces_the_covariance():
    g = torch.Generator().manual_seed(0)
    A = torch.randn(500, 3, 3, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    s = torch.rand(500, 3, generator=g, dtype=torch.float64) * 0.5 + 0.01
    cov = Q @ torch.diag_embed(s ** 2) @ Q.transpose(-1, -2)
    log_s, q = covariance_to_scale_quat(cov)
    R = quat_to_rotmat(q.double())
    rec = R @ torch.diag_embed(torch.exp(log_s.double()) ** 2) @ R.transpose(-1, -2)
    assert torch.allclose(rec, cov, atol=1e-5)
    p = gaussians_to_params(torch.zeros(500, 3), cov.float(), torch.randn(500, 3, 25), torch.rand(500))
    assert p["sh0"].shape == (500, 1, 3) and p["shN"].shape == (500, 15, 3)


def test_masks_and_shims():
    m = centre_square_masks(2, 300, 400)
    assert m.sum() == 2 * 300 * 300 and not m[0, :, :50].any()
    install_shims()
    import torch_scatter
    import xformers.ops as xops

    src = torch.tensor([[1.0], [2.0], [5.0]])
    idx = torch.tensor([0, 0, 1])
    assert torch.equal(torch_scatter.scatter_add(src, idx, dim=0), torch.tensor([[3.0], [5.0]]))
    assert torch.equal(torch_scatter.scatter_max(src, idx, dim=0)[0], torch.tensor([[2.0], [5.0]]))
    q = torch.randn(1, 7, 2, 4)
    out = xops.memory_efficient_attention(q, q, q)
    ref = torch.softmax(torch.einsum("bnhd,bmhd->bhnm", q, q) / 2.0, -1)
    assert torch.allclose(out, torch.einsum("bhnm,bmhd->bnhd", ref, q), atol=1e-5)


def _anysplat_quaternion_to_matrix(q):
    """Copy of AnySplat's quaternion_to_matrix at 5f5e208 (x, y, z, w order) for the convention test."""
    i, j, k, r = torch.unbind(q, dim=-1)
    two_s = 2 / ((q * q).sum(dim=-1) + 1e-8)
    o = torch.stack((1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
                     two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
                     two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)), -1)
    return o.view(*q.shape[:-1], 3, 3)


def test_anysplat_scales_rotations_used_directly_and_eigh_fallback_is_robust():
    g = torch.Generator().manual_seed(1)
    n = 3000
    rot = torch.randn(n, 4, generator=g)
    rot = rot / rot.norm(dim=-1, keepdim=True)
    scales = 0.001 * torch.nn.functional.softplus(torch.randn(n, 3, generator=g) * 3)
    scales[0] = torch.tensor([3e-16, 1e-3, 2e-3])  # tiny scales as in real AnySplat output
    R = _anysplat_quaternion_to_matrix(rot.double())
    cov = (R @ torch.diag_embed(scales.double() ** 2) @ R.transpose(-1, -2)).float()
    args = (torch.zeros(n, 3), cov, torch.randn(n, 3, 25, generator=g), torch.rand(n, generator=g))
    p = gaussians_to_params(*args, scales=scales, rotations=rot)
    Rq = quat_to_rotmat(p["quats"].double())
    rec = Rq @ torch.diag_embed(torch.exp(p["scales"].double()) ** 2) @ Rq.transpose(-1, -2)
    assert torch.allclose(rec, cov.double(), atol=1e-9, rtol=1e-4)
    assert torch.allclose(p["scales"], torch.log(scales.double()).float())  # direct path, not eigh
    # wrong convention (w, x, y, z) is detected and falls back to decomposing the covariance
    p2 = gaussians_to_params(*args, scales=scales, rotations=rot[:, [3, 0, 1, 2]])
    Rq2 = quat_to_rotmat(p2["quats"].double())
    rec2 = Rq2 @ torch.diag_embed(torch.exp(p2["scales"].double()) ** 2) @ Rq2.transpose(-1, -2)
    assert torch.allclose(rec2, cov.double(), atol=1e-6)
    # a non-finite covariance does not break the fallback
    bad = cov.clone()
    bad[5] = float("nan")
    log_s, q = covariance_to_scale_quat(bad)
    assert torch.isfinite(log_s).all() and torch.isfinite(q).all()


def test_white_background_reaches_evaluate_renders():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import fewview3d.experiment as E
    import run_anysplat

    orig = E.render
    try:
        run_anysplat.use_background(torch.ones(1, 3))
        params = {"means": torch.tensor([[0.0, 0.0, 5.0]]), "scales": torch.full((1, 3), -3.0),
                  "quats": torch.tensor([[1.0, 0, 0, 0]]), "opacities": torch.tensor([5.0]),
                  "sh0": torch.zeros(1, 1, 3), "shN": torch.zeros(1, 15, 3)}
        K = torch.tensor([[[20.0, 0, 16], [0, 20.0, 16], [0, 0, 1]]])
        rgb, _, _, _ = E.render(params, torch.eye(4)[None], K, 32, 32, sh_degree=0, backend="torch")
        assert rgb[0, 0, 0].allclose(torch.ones(3), atol=1e-4)  # empty corner is white
        assert rgb[0, 16, 16].max() < 0.9  # the (dark) Gaussian is still drawn
    finally:
        E.render = orig
