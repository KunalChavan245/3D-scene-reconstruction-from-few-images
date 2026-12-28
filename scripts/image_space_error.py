"""Post-hoc, CPU only: does image-space camera error predict the PSNR cost of pose errors? (added 2026-12-28)

    python scripts/image_space_error.py --sparse-root /path/to/sparse_dirs \\
        --cameras docs/results/raw/iccv/cameras.json --results docs/results/raw/iccv/results.csv \\
        --out docs/results/raw/iccv/image_space

Exploratory and post hoc: the question came after part ``why`` rejected pose-geometry consistency. The
criterion was written down before this was run (docs/results/2026-12-28_iccv_runs.md, "Post hoc").

For every training-camera set with a known cost (seed 0; the noise and corr sets, rebuilt exactly with
``perturb_cameras``, and VGGT's own cameras from ``pose_consistency.py``'s cameras.json) it computes:

* ``rot_deg`` / ``centre``: rotation and centre error after Sim(3) alignment (as in the noise table);
* ``epi_px`` (primary): symmetric epipolar distance, in pixels, of COLMAP tracks. For each pair of training
  views, the COLMAP points observed in both are projected with the exact cameras, and their distance to
  the epipolar lines of the fundamental matrix built from the estimated cameras is averaged. It is
  gauge-free, so rotation and translation errors can cancel, and it includes focal errors;
* ``reproj_px`` (secondary): reprojection error, in pixels, of the tracks seen by each view under the
  estimated cameras after Sim(3) alignment, with the geometry held at COLMAP's points.

It then checks the pre-set criterion: Spearman correlation with cost per setting, and how well a line fitted
on the noise sets alone predicts VGGT's cost. ``--sparse-root`` holds
``<dataset>/<scene>/sparse/0/{images,points3D}.bin`` with dataset ``llff`` or ``mipnerf360`` (LLFF and Mip-NeRF 360
both have a scene called room); only these two files are needed, not the images.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fewview3d import colmap_io  # noqa: E402
from fewview3d.geometry import (  # noqa: E402
    align_cameras_sim3, apply_sim3_to_c2w, invert_se3, perturb_cameras, pose_errors, qvec_to_rotmat,
)

NOISE = [("noise-r0.1", dict(rot_deg=0.1)), ("noise-r0.3", dict(rot_deg=0.3)), ("noise-r1", dict(rot_deg=1.0)),
         ("noise-t0.01", dict(trans_rel=0.01)), ("noise-t0.03", dict(trans_rel=0.03)), ("noise-f0.02", dict(focal_rel=0.02)),
         ("noise-r0.3-corr", dict(rot_deg=0.3, mode="corr")), ("noise-r1-corr", dict(rot_deg=1.0, mode="corr")),
         ("noise-f0.02-corr", dict(focal_rel=0.02, mode="corr"))]
PREDICTORS = ["rot_deg", "centre", "epi_px", "reproj_px"]
MAX_POINTS = 3000


def find_sparse(root: Path, scene: str) -> Path:
    for p in (root / scene / "sparse" / "0", root / "nerf_llff_data" / scene / "sparse" / "0", root / scene / "sparse"):
        if (p / "images.bin").exists():
            return p
    raise FileNotFoundError(f"no sparse model for {scene} under {root}")


def tracks_for(sparse: Path, ref_w2c: np.ndarray):
    """COLMAP points and, per training camera, the ids of the points it observed (cameras matched by pose)."""
    ims = sorted(colmap_io.read_images_bin(sparse / "images.bin").values(), key=lambda im: im.name)
    ids, xyz, _, _ = colmap_io.read_points3D_bin(sparse / "points3D.bin")
    row = {int(i): j for j, i in enumerate(ids)}
    poses = np.stack([np.concatenate([qvec_to_rotmat(im.qvec), im.tvec[:, None]], 1) for im in ims])
    seen = []
    for w2c in ref_w2c:
        d = np.abs(poses - w2c[:3]).reshape(len(poses), -1).max(1)
        k = int(np.argmin(d))
        if d[k] > 1e-6:
            raise ValueError(f"training camera not found in {sparse} (closest differs by {d[k]:.2e})")
        pid = ims[k].point3D_ids
        seen.append(np.unique([row[int(p)] for p in pid if int(p) in row]))
    return xyz, seen


def project(X, w2c, K):
    c = X @ w2c[:3, :3].T + w2c[:3, 3]
    uv = c @ K.T
    return uv[:, :2] / uv[:, 2:3], c[:, 2]


def epipolar_px(X, seen, ref_w2c, ref_K, est_w2c, est_K, rng):
    """Mean symmetric epipolar distance (px) of exact projections under the estimated cameras' F."""
    out = []
    n = len(ref_w2c)
    for i in range(n):
        for j in range(i + 1, n):
            common = np.intersect1d(seen[i], seen[j])
            if len(common) < 8:
                continue
            if len(common) > MAX_POINTS:
                common = rng.choice(common, MAX_POINTS, replace=False)
            xi, _ = project(X[common], ref_w2c[i], ref_K[i])
            xj, _ = project(X[common], ref_w2c[j], ref_K[j])
            R = est_w2c[j, :3, :3] @ est_w2c[i, :3, :3].T
            t = est_w2c[j, :3, 3] - R @ est_w2c[i, :3, 3]
            tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
            F = np.linalg.inv(est_K[j]).T @ tx @ R @ np.linalg.inv(est_K[i])
            hi = np.c_[xi, np.ones(len(xi))]
            hj = np.c_[xj, np.ones(len(xj))]
            lj = hi @ F.T  # lines in image j
            li = hj @ F  # lines in image i
            dj = np.abs((hj * lj).sum(1)) / np.linalg.norm(lj[:, :2], axis=1)
            di = np.abs((hi * li).sum(1)) / np.linalg.norm(li[:, :2], axis=1)
            out.append(0.5 * (dj.mean() + di.mean()))
    return float(np.mean(out)) if out else float("nan")


def reprojection_px(X, seen, ref_w2c, ref_K, est_w2c, est_K, rng):
    """Mean pixel distance between exact and estimated projections, points moved into the estimated frame."""
    s, R, t = align_cameras_sim3(invert_se3(ref_w2c), invert_se3(est_w2c))
    Xe = s * X @ R.T + t
    out = []
    for i in range(len(ref_w2c)):
        idx = seen[i]
        if len(idx) > MAX_POINTS:
            idx = rng.choice(idx, MAX_POINTS, replace=False)
        a, _ = project(X[idx], ref_w2c[i], ref_K[i])
        b, _ = project(Xe[idx], est_w2c[i], est_K[i])
        out.append(np.linalg.norm(a - b, axis=1).mean())
    return float(np.mean(out))


def costs_from_results(path: Path) -> dict:
    """{(dataset, views, scene): {camera-set tag: PSNR cost vs COLMAP poses + VGGT init}}, seed 0."""
    psnr = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["seed"] != "0" or r["prior"] != "none" or r["method"] not in ("", "ours"):
            continue
        key = (r["dataset"], int(r["n_views"]), r["scene"])
        if r["pose"] == "colmap" and r["tag"].startswith("init-prior"):
            tag = r["tag"][len("init-prior"):].lstrip("_")
            if tag == "" or (tag.startswith("noise-") and "_" not in tag):
                psnr[key][tag or "exact"] = float(r["psnr"])
        elif r["pose"] == "vggt" and r["tag"] == "":
            psnr[key]["vggt"] = float(r["psnr"])
    return {k: {t: v["exact"] - p for t, p in v.items() if t != "exact"} for k, v in psnr.items() if "exact" in v}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sparse-root", required=True, help="folder with LLFF and Mip-NeRF 360 sparse models")
    p.add_argument("--cameras", required=True, help="cameras.json from scripts/pose_consistency.py")
    p.add_argument("--results", required=True, help="results.csv from scripts/aggregate.py")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = json.loads(Path(a.cameras).read_text())
    costs = costs_from_results(Path(a.results))
    rows = []
    for key, cam in sorted(cams.items()):
        ds, scene, n = key.split("/")
        n = int(n)
        cost = costs.get((ds, n, scene))
        if not cost:
            continue
        ref_w2c, ref_K = np.array(cam["ref_w2c"]), np.array(cam["ref_K"])
        X, seen = tracks_for(find_sparse(Path(a.sparse_root) / ds, scene), ref_w2c)
        ref_c2w = invert_se3(ref_w2c)
        sets = [("vggt", np.array(cam["vggt_w2c"]), np.array(cam["vggt_K"]))]
        for tag, kw in NOISE:
            c2w, K = perturb_cameras(ref_c2w, ref_K, seed=1000, **kw)
            sets.append((tag, invert_se3(c2w), K))
        for tag, w2c, K in sets:
            if tag not in cost:
                continue
            rng = np.random.default_rng(0)
            pe = pose_errors(invert_se3(w2c), ref_c2w)
            rows.append(dict(dataset=ds, views=n, scene=scene, cameras=tag, cost_db=cost[tag],
                             rot_deg=pe["rot_err_deg_mean"], centre=pe["rel_centre_err_mean"],
                             epi_px=epipolar_px(X, seen, ref_w2c, ref_K, w2c, K, rng),
                             reproj_px=reprojection_px(X, seen, ref_w2c, ref_K, w2c, K, rng)))
        print(f"{ds} {n}v {scene}: {sum(1 for r in rows if r['scene'] == scene and r['views'] == n)} camera sets", flush=True)
    with open(out / "image_space_error.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (out / "IMAGE_SPACE.md").write_text(report(rows))
    print(report(rows))


def report(rows) -> str:
    groups = sorted({(r["dataset"], r["views"]) for r in rows})
    lines = ["# Post hoc: does image-space error predict the PSNR cost? (exploratory)", "",
             "Spearman rho of predictor vs cost over all (scene, camera set) points of a setting, and the mean "
             "absolute error (dB) of a line fitted on the noise sets alone when it predicts VGGT's cost.", "",
             "| Setting | " + " | ".join(f"rho {k}" for k in PREDICTORS) + " | "
             + " | ".join(f"VGGT MAE {k}" for k in PREDICTORS) + " | VGGT cost | VGGT epi px | noise r0.3 epi px |",
             "|---" * (2 * len(PREDICTORS) + 4) + "|"]
    verdict = {"rho_best": 0, "mae_half": 0, "mae_not_lower": 0}
    for g in groups:
        rs = [r for r in rows if (r["dataset"], r["views"]) == g]
        noise = [r for r in rs if r["cameras"] != "vggt"]
        vg = [r for r in rs if r["cameras"] == "vggt"]
        cost = np.array([r["cost_db"] for r in rs])
        rho = {k: spearman(np.array([r[k] for r in rs]), cost) for k in PREDICTORS}
        mae = {}
        for k in PREDICTORS:
            x = np.array([r[k] for r in noise])
            y = np.array([r["cost_db"] for r in noise])
            b, c = np.polyfit(x, y, 1)
            mae[k] = float(np.mean([abs(b * r[k] + c - r["cost_db"]) for r in vg]))
        verdict["rho_best"] += rho["epi_px"] > max(rho["rot_deg"], rho["centre"])
        verdict["mae_half"] += mae["epi_px"] <= 0.5 * mae["rot_deg"]
        verdict["mae_not_lower"] += mae["epi_px"] >= mae["rot_deg"]
        r03 = [r["epi_px"] for r in noise if r["cameras"] == "noise-r0.3"]
        lines.append(f"| {g[0]} {g[1]}v | " + " | ".join(f"{rho[k]:+.2f}" for k in PREDICTORS) + " | "
                     + " | ".join(f"{mae[k]:.2f}" for k in PREDICTORS)
                     + f" | {np.mean([r['cost_db'] for r in vg]):+.2f} | {np.mean([r['epi_px'] for r in vg]):.2f}"
                     f" | {np.mean(r03):.2f} |")
    n = len(groups)
    if verdict["rho_best"] >= 4 and verdict["mae_half"] >= 4:
        v = "SUPPORTED"
    elif verdict["mae_not_lower"] >= 3:
        v = "REJECTED"
    else:
        v = "PARTIAL"
    lines += ["", f"Image-space (epipolar) error has the highest rho in {verdict['rho_best']} of {n} settings; its VGGT "
              f"prediction error is at most half the rotation fit's in {verdict['mae_half']} of {n}, and not lower in "
              f"{verdict['mae_not_lower']} of {n}. Pre-set verdict: **{v}**."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
