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
