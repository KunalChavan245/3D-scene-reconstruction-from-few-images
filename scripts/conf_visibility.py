"""Confidence-weighting diagnostic, the correlational half (CPU): does VGGT's confidence track how
many other training views see a pixel?

    python scripts/conf_visibility.py --work-root ~/mc/runI --dataset llff --views 3 [--out conf_visibility.md]

For every training view and pixel (at VGGT's resolution): back-project with VGGT's depth and camera,
project into every other training view, and count the views where the point lands inside the
image, in front of the camera, and agrees with that view's VGGT depth within 5 % (visible, not
occluded). Pixels are binned by confidence quintile within their image (the same per-image
quantiles the soft weights use; quintile 1 gets weight 0, quintile 5 weight 1). If the
least-confident pixels are mostly those no other view sees, confidence weighting removes depth
supervision exactly where photometric supervision is also missing, which is the hypothesis for
why it hurts. The causal half is the training runs with inverted and shuffled weights.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fewview3d.geometry import invert_se3, unproject_depth  # noqa: E402
from fewview3d.priors import load_mv_prior, mv_prior_path  # noqa: E402

REL_TOL = 0.05


def visibility_counts(prior) -> np.ndarray:
    """(S, h, w) number of *other* views that see each pixel's point unoccluded."""
    S, h, w = prior.depth.shape
    counts = np.zeros((S, h, w), dtype=np.int32)
    for i in range(S):
        pts = unproject_depth(prior.depth[i].astype(np.float64), prior.K[i], invert_se3(prior.w2c[i]))
        P = pts.reshape(-1, 3)
        for j in range(S):
            if j == i:
                continue
            cam = P @ prior.w2c[j][:3, :3].T + prior.w2c[j][:3, 3]
            z = cam[:, 2]
            uv = cam[:, :2] / np.clip(z[:, None], 1e-9, None) @ prior.K[j][:2, :2].T + prior.K[j][:2, 2]
            u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
            inside = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            ok = np.zeros(len(P), bool)
            dj = prior.depth[j][v[inside], u[inside]]
            ok[inside] = np.abs(dj - z[inside]) <= REL_TOL * z[inside]
            counts[i] += ok.reshape(h, w)
    return counts


def scene_bins(prior) -> np.ndarray:
    """(5, 3): per confidence quintile: mean #other views seeing the pixel, fraction seen by none, pixels."""
    vis = visibility_counts(prior)
    out = np.zeros((5, 3))
    for i in range(len(prior.names)):
        c = prior.conf[i].reshape(-1)
        q = np.quantile(c, [0.2, 0.4, 0.6, 0.8])
        b = np.searchsorted(q, c, side="right")
        v = vis[i].reshape(-1)
        for k in range(5):
            sel = b == k
            out[k, 0] += v[sel].sum()
            out[k, 1] += (v[sel] == 0).sum()
            out[k, 2] += sel.sum()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work-root", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--views", type=int, nargs="+", required=True)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    lines = ["| Dataset | Views | Confidence quintile | Soft weight | Mean other views seeing the pixel | Seen by no other view | Scenes |",
             "|---|---|---|---|---|---|---|"]
    for n in a.views:
        total, scenes = np.zeros((5, 3)), 0
        for pdir in sorted((Path(a.work_root) / "priors" / a.dataset).iterdir()):
            path = mv_prior_path(pdir, n)
            if not path.exists():
                continue
            total += scene_bins(load_mv_prior(path))
            scenes += 1
        if not scenes:
            continue
        for k in range(5):
            wt = ["0 (dropped)", "ramp 0-0.33", "ramp 0.33-0.67", "ramp 0.67-1", "1"][k]
            label = f"{k + 1}" + (" (lowest)" if k == 0 else " (highest)" if k == 4 else "")
            npx = total[k, 2]
            mean = f"{total[k, 0] / npx:.2f}" if npx else "n/a"
            none = f"{total[k, 1] / npx:.0%}" if npx else "n/a"
            lines.append(f"| {a.dataset} | {n} | {label} | {wt} | {mean} | {none} | {scenes} |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text("# VGGT confidence vs multi-view visibility\n\n" + text + "\n")


if __name__ == "__main__":
    main()
