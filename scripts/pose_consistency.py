"""How consistent are the training cameras with each other? (analysis added after the noise results)

    python scripts/pose_consistency.py --work-root ~/mc/runI --data-root data --out ~/mc/pose_consistency

For every setting (LLFF 3/6/9, Mip-NeRF 360 12/24) and scene, it compares the training cameras that a
run used with the full-view COLMAP cameras, for the honest VGGT poses and for every pose-noise level
of parts ``noise`` and ``corr`` (rebuilt exactly, from the same seed):

* absolute errors after the Sim(3) alignment (what the noise table reports): rotation (deg), centre
  (fraction of the camera spread), focal (mean relative error);
* consistency between neighbouring cameras (each camera with its nearest other camera): error of the
  relative rotation (deg), of the relative translation direction (deg) and of the baseline length
  (relative), and the spread of the focal errors across cameras.

Writes ``pose_consistency.csv`` (one row per setting, scene and pose source) and ``cameras.json`` (the
VGGT and reference training cameras, a few hundred KB, for any later analysis). CPU only, a few minutes.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import add_data_args, load_scene  # noqa: E402

from fewview3d.geometry import (  # noqa: E402
    align_cameras_sim3, apply_sim3_to_c2w, invert_se3, perturb_cameras, pose_errors, rotation_error_deg,
)
from fewview3d.priors import load_mv_prior, mv_prior_path  # noqa: E402
from fewview3d.registry import DATASETS, prior_dir, split_dir  # noqa: E402
from fewview3d.splits import load_split, split_filename  # noqa: E402

SETTINGS = [("llff", 3), ("llff", 6), ("llff", 9), ("mipnerf360", 12), ("mipnerf360", 24)]
NOISE = [("noise-r0.1", dict(rot_deg=0.1)), ("noise-r0.3", dict(rot_deg=0.3)), ("noise-r1", dict(rot_deg=1.0)),
         ("noise-t0.01", dict(trans_rel=0.01)), ("noise-t0.03", dict(trans_rel=0.03)), ("noise-f0.02", dict(focal_rel=0.02)),
         ("noise-r0.3-corr", dict(rot_deg=0.3, mode="corr")), ("noise-r1-corr", dict(rot_deg=1.0, mode="corr")),
         ("noise-f0.02-corr", dict(focal_rel=0.02, mode="corr"))]


def consistency(est_c2w, est_K, ref_c2w, ref_K) -> dict:
    """Absolute and neighbour-relative errors of ``est`` against ``ref`` (same cameras, any frames)."""
    out = {f"abs_{k}": v for k, v in pose_errors(est_c2w, ref_c2w).items()}
    s, R, t = align_cameras_sim3(ref_c2w, est_c2w)
    ref = apply_sim3_to_c2w(ref_c2w, s, R, t)
    fe = est_K[:, 0, 0] / ref_K[:, 0, 0]
    out["abs_focal_err"] = float(np.abs(fe - 1).mean())
    out["focal_spread"] = float(np.std(fe / fe.mean()))
    c_ref = ref[:, :3, 3]
    n = len(ref)
    rr, td, bl = [], [], []
    for i in range(n):
        d = np.linalg.norm(c_ref - c_ref[i], axis=1)
        d[i] = np.inf
        j = int(np.argmin(d))
        Re = est_c2w[i, :3, :3].T @ est_c2w[j, :3, :3]
        Rg = ref[i, :3, :3].T @ ref[j, :3, :3]
        rr.append(float(rotation_error_deg(Re, Rg)))
        te = est_c2w[i, :3, :3].T @ (est_c2w[j, :3, 3] - est_c2w[i, :3, 3])  # j's centre in i's camera frame
        tg = ref[i, :3, :3].T @ (ref[j, :3, 3] - ref[i, :3, 3])
        cos = te @ tg / max(np.linalg.norm(te) * np.linalg.norm(tg), 1e-12)
        td.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
        bl.append(float(abs(np.linalg.norm(te) - np.linalg.norm(tg)) / max(np.linalg.norm(tg), 1e-12)))
    out.update(nb_rel_rot_deg=float(np.mean(rr)), nb_trans_dir_deg=float(np.mean(td)), nb_baseline_err=float(np.mean(bl)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0, help="run seed of the noise runs (noise draws use 1000 + seed)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, cams = [], {}
    for ds, n in SETTINGS:
        a.dataset = ds
        for name in (a.scenes or DATASETS[ds]["scenes"]):
            sp = split_dir(a.work_root, ds, name) / split_filename(n)
            if not sp.exists():
                continue
            scene = load_scene(a, name)
            tr = load_split(sp, scene.names)["train"]
            ref_c2w, ref_K = invert_se3(scene.w2c[tr]), scene.K[tr]
            base = dict(dataset=ds, views=n, scene=name)
            pp = mv_prior_path(prior_dir(a.work_root, ds, name), n)
            if pp.exists():
                mv = load_mv_prior(pp)
                h, w = mv.proc_hw
                K = mv.K.copy()
                K[:, 0, :] *= scene.width / w
                K[:, 1, :] *= scene.height / h
                rows.append(dict(base, poses="vggt", **consistency(invert_se3(mv.w2c), K, ref_c2w, ref_K)))
                cams[f"{ds}/{name}/{n}"] = {"vggt_w2c": mv.w2c.tolist(), "vggt_K": K.tolist(),
                                            "ref_w2c": scene.w2c[tr].tolist(), "ref_K": ref_K.tolist()}
            for tag, kw in NOISE:
                c2w, K = perturb_cameras(ref_c2w, ref_K, seed=1000 + a.seed, **kw)
                rows.append(dict(base, poses=tag, **consistency(c2w, K, ref_c2w, ref_K)))
            print(f"{ds} {n}v {name}: done", flush=True)
    with open(out / "pose_consistency.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (out / "cameras.json").write_text(json.dumps(cams))
    print(f"{len(rows)} rows -> {out / 'pose_consistency.csv'}")


if __name__ == "__main__":
    main()
