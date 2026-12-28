"""honest-eval: score any trained 3DGS model with the honest few-view protocol, in one command.

    python scripts/honest_eval.py --ply point_cloud.ply --cameras train_cameras.json \
        --data-root data --dataset llff --scene fern --views 3 --work-root . --out eval_fern_3v

Inputs
  --ply        Gaussians in the standard 3DGS (Inria) layout: x y z, f_dc_*, f_rest_*, opacity
               (logit), scale_* (log), rot_* (wxyz). Any method that writes this file can be scored.
  --cameras    the method's training cameras, in the model's own frame, as JSON:
               {"names": [image names of the split's training views], "w2c": [N x 4x4],
                "K": [N x 3x3] at the dataset's evaluation resolution}. Omit it for a model trained on
               the dataset's reference poses (the cameras are then the reference ones).
  dataset / scene / views / work-root: which split to score (the split JSON written by make_splits.py).

What it does (the protocol of the paper)
  1. Sim(3) alignment of the reference training cameras onto the model's training cameras; the
     reference test cameras are mapped through it (initial guess only).
  2. Scores every test view before and after photometric test-pose refinement (200 steps, the
     Gaussians frozen), and, with --split-eval, the split-image audit (refine on one half, score
     the other).
  3. Writes <out>/results.json (same schema as our runs, so aggregate.py tabulates it) and prints
     the standard reporting row: PSNR/SSIM/LPIPS refined, PSNR unrefined, training-pose error
     against the reference, and (with --split-eval) the inflation of the refined score.

No GPU is required (a CPU fallback renderer exists but is very slow); with CUDA, gsplat is used.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from _common import add_data_args, load_scene

from fewview3d.experiment import ExperimentConfig, _device, _to_views, evaluate
from fewview3d.geometry import align_cameras_sim3, apply_sim3_to_c2w, invert_se3, pose_errors
from fewview3d.instantsplat import read_inria_ply
from fewview3d.registry import split_dir
from fewview3d.splits import load_split, split_filename


def honest_eval(scene, split, params, cams: dict | None, cfg: ExperimentConfig, out: Path | None) -> dict:
    tr, te = split["train"], split["test"]
    device = _device(cfg)
    ref_c2w = invert_se3(scene.w2c[tr])
    diag = {}
    if cams is None:
        s, R, t = 1.0, np.eye(3), np.zeros(3)
        K_te = scene.K[te]
    else:
        names = [scene.names[i] for i in tr]
        if list(cams["names"]) != names:
            raise ValueError(f"camera file names {cams['names']} do not match the split's training views {names}")
        est_c2w = invert_se3(np.asarray(cams["w2c"], dtype=np.float64))
        K_tr = np.asarray(cams["K"], dtype=np.float64)
        s, R, t = align_cameras_sim3(ref_c2w, est_c2w)
        K_te = np.tile(K_tr.mean(axis=0), (len(te), 1, 1))
        diag["train_pose_error"] = pose_errors(est_c2w, ref_c2w)
        gt_f = float(scene.K[tr][:, [0, 1], [0, 1]].mean())
        diag["focal_rel_error"] = float(abs(K_tr[:, [0, 1], [0, 1]].mean() - gt_f) / gt_f)
    w2c_te = invert_se3(apply_sim3_to_c2w(invert_se3(scene.w2c[te]), s, R, t))
    test = _to_views(scene.images[te], K_te, w2c_te, [scene.names[i] for i in te], device)
    masks = scene.extra.get("masks") or {}
    if masks and all(n in masks for n in test.names):
        test.masks = torch.as_tensor(np.stack([masks[n] for n in test.names]), device=device)
    params = {k: v.to(device) for k, v in params.items()}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    metrics = evaluate(params, test, cfg, True, out)
    return {"scene": scene.name, "run": "honest-eval", "method": "external", "config": asdict(cfg),
            "train_views": [scene.names[i] for i in tr], "test_views": test.names,
            "resolution": [scene.width, scene.height], "diagnostics": {**diag, "init": "external"},
            "stats": {"n_gaussians": int(params["means"].shape[0])}, "metrics": metrics["mean"],
            "pose_refined": True, "per_image": metrics["per_image"],
            "test_cameras": {"w2c": test.w2c.cpu().tolist(), "K": test.K.cpu().tolist()}}


def report_row(res: dict) -> str:
    m, d = res["metrics"], res["diagnostics"]
    f = lambda v, k=2: "n/a" if v is None else f"{v:.{k}f}"  # noqa: E731
    err = d.get("train_pose_error") or {}
    cols = [res["scene"], f(m.get("psnr")), f(m.get("ssim"), 3), f(m.get("lpips"), 3), f(m.get("psnr_before_refine")),
            f(err.get("rot_err_deg_mean")), f(err.get("rel_centre_err_mean"), 3)]
    head = "| Scene | PSNR refined | SSIM | LPIPS | PSNR not refined | Train rot err (deg) | Train centre err |"
    if m.get("psnr_split_heldout") is not None:
        head += " PSNR half seen | PSNR half held-out | Inflation |"
        cols += [f(m["psnr_split_seen"]), f(m["psnr_split_heldout"]), f(m["psnr_split_seen"] - m["psnr_split_heldout"])]
    sep = "|" + "---|" * (head.count("|") - 1)
    return "\n".join([head, sep, "| " + " | ".join(cols) + " |"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--scene", required=True)
    p.add_argument("--views", type=int, required=True)
    p.add_argument("--ply", required=True)
    p.add_argument("--cameras", default=None)
    p.add_argument("--sh-degree", type=int, default=3)
    p.add_argument("--pose-refine-steps", type=int, default=200)
    p.add_argument("--split-eval", action="store_true")
    p.add_argument("--no-with-lpips", dest="with_lpips", action="store_false")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    scene = load_scene(args, args.scene)
    split = load_split(split_dir(args.work_root, args.dataset, args.scene) / split_filename(args.views), scene.names)
    cams = json.loads(Path(args.cameras).read_text()) if args.cameras else None
    cfg = ExperimentConfig(n_views=args.views, sh_degree=args.sh_degree, pose_refine_steps=args.pose_refine_steps,
                           split_eval=args.split_eval, with_lpips=args.with_lpips, device=args.device,
                           save_renders=args.out is not None, pose_source="external")
    params = read_inria_ply(args.ply, args.sh_degree)
    out = Path(args.out) if args.out else None
    res = honest_eval(scene, split, params, cams, cfg, out)
    if out is not None:
        (out / "results.json").write_text(json.dumps(res, indent=2))
    print(report_row(res))


if __name__ == "__main__":
    main()
