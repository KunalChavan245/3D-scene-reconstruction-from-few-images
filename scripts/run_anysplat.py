"""AnySplat (feed-forward, pose-free) on our splits, scored with our evaluator (see fewview3d/anysplat.py).

    python scripts/run_anysplat.py --dataset llff --views 3 6 9 --work-root ~/mc/runA --data-root ~/mc/data \
        --anysplat-dir ~/AnySplat [--mode aspect|crop] [--self-check]

Writes ``outputs/<dataset>/<scene>/pose-anysplat_prior-none_<n>v_seed0[_crop]/results.json``. Weights are
``lhjiang/anysplat`` on Hugging Face (MIT). --self-check renders the converted Gaussians at AnySplat's
own training cameras with AnySplat's decoder and with ours and prints both PSNRs, to catch a
conversion error (they should agree to within a fraction of a dB).
"""

import argparse
import json
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from _common import add_data_args, load_scene, scenes_of

from fewview3d.anysplat import (
    centre_square_masks,
    gaussians_to_params,
    install_shims,
    intrinsics_to_ours,
    preprocess,
    run_name,
)
from fewview3d.experiment import ExperimentConfig, _device, _to_views, evaluate, resolve_test_refine, save_geometry_points
from fewview3d.geometry import align_cameras_sim3, apply_sim3_to_c2w, invert_se3, pose_errors
from fewview3d.registry import output_dir, split_dir
from fewview3d.splits import load_split, split_filename


def use_background(bg: torch.Tensor) -> None:
    """Make evaluate() (test-pose refinement and scoring) render on ``bg`` instead of black."""
    import fewview3d.experiment as E

    if getattr(E.render, "_bg_wrapped", False):
        return
    orig = E.render

    def render_bg(*a, **k):
        if k.get("background") is None:
            k["background"] = bg.expand(a[1].shape[0], 3) if len(a) > 1 else bg
        return orig(*a, **k)

    render_bg._bg_wrapped = True
    E.render = render_bg


def load_model(anysplat_dir: str, device):
    sys.path.insert(0, str(Path(anysplat_dir).resolve()))
    shims = install_shims()
    if shims:
        print(f"AnySplat: using pure-PyTorch stand-ins for {', '.join(shims)}", flush=True)
    from src.model.model.anysplat import AnySplat

    model = AnySplat.from_pretrained("lhjiang/anysplat").to(device).eval()
    for p_ in model.parameters():
        p_.requires_grad = False
    return model


def self_check(model, gaussians, pose, params, geo, device) -> tuple[float, float]:
    """PSNR between AnySplat's decoder render and ours at its first training camera (same Gaussians)."""
    from fewview3d.render import render

    h, w = geo["h_in"], geo["w_in"]
    ext, intr = pose["extrinsic"], pose["intrinsic"]
    v = ext.shape[1]
    out = model.decoder.forward(gaussians, ext, intr, torch.full((1, v), 0.01, device=device),
                                torch.full((1, v), 100.0, device=device), (h, w))
    ref = out.color[0, 0].permute(1, 2, 0).clamp(0, 1)
    K = intr[0, 0].clone()
    K[0] *= w
    K[1] *= h
    bg = getattr(model.decoder, "background_color", None)
    bg = None if bg is None else bg.to(device).view(1, 3)
    rgb, _, _, _ = render(params, torch.linalg.inv(ext[0, :1]), K[None], w, h, sh_degree=3, backend="gsplat",
                          background=bg)
    mse = ((rgb[0].clamp(0, 1) - ref) ** 2).mean()
    return float(-10 * torch.log10(mse.clamp(min=1e-12))), float(ref.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--views", type=int, nargs="+", required=True)
    p.add_argument("--anysplat-dir", required=True)
    p.add_argument("--mode", choices=["aspect", "crop"], default="aspect")
    p.add_argument("--pose-refine-steps", type=int, default=ExperimentConfig.pose_refine_steps)
    p.add_argument("--split-eval", action="store_true")
    p.add_argument("--self-check", action="store_true")
    p.add_argument("--background", choices=["black", "white"], default="black",
                   help="render background for scoring; AnySplat itself was trained and renders on white")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-with-lpips", dest="with_lpips", action="store_false")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()
    cfg0 = ExperimentConfig(pose_refine_steps=args.pose_refine_steps, device=args.device, with_lpips=args.with_lpips,
                            split_eval=args.split_eval, save_renders=False)
    device = _device(cfg0)
    if args.background == "white":
        use_background(torch.ones(1, 3, device=device))
    jobs = [(name, n) for n in args.views for name in scenes_of(args)][args.shard::args.num_shards]
    model, failures, done, ran = None, [], 0, 0
    for k, (name, n) in enumerate(jobs):
        out = output_dir(args.work_root, args.dataset, name, run_name(n, mode=args.mode, background=args.background))
        if (out / "results.json").exists():
            done += 1
            continue
        print(f"=== [{k + 1}/{len(jobs)}] AnySplat {args.dataset} {name} {n} views ({args.mode})", flush=True)
        t0 = time.time()
        try:
            model = model or load_model(args.anysplat_dir, device)
            scene = load_scene(args, name)
            split = load_split(split_dir(args.work_root, args.dataset, name) / split_filename(n), scene.names)
            tr, te = split["train"], split["test"]
            imgs, geo = preprocess(scene.images[tr], args.mode)
            with torch.no_grad():
                gaussians, pose = model.inference(imgs.to(device))
            params = gaussians_to_params(gaussians.means[0], gaussians.covariances[0], gaussians.harmonics[0],
                                         gaussians.opacities[0], scales=gaussians.scales[0],
                                         rotations=gaussians.rotations[0])
            diag = {"background": args.background, "init": "anysplat", "mv_model": "anysplat", "anysplat_mode": args.mode,
                    "anysplat_input": [geo["w_in"], geo["h_in"]], "n_gaussians_raw": int(params["means"].shape[0])}
            if args.self_check:
                psnr, mean = self_check(model, gaussians, pose, params, geo, device)
                diag["self_check_psnr"] = psnr
                print(f"    self-check: ours vs AnySplat decoder at a training camera: {psnr:.1f} dB (mean colour {mean:.2f})",
                      flush=True)
            est_c2w = pose["extrinsic"][0].double().cpu().numpy()
            K_tr = intrinsics_to_ours(pose["intrinsic"][0].double().cpu().numpy(), geo, scene.width, scene.height)
            gt_c2w = invert_se3(scene.w2c[tr])
            s, R, t = align_cameras_sim3(gt_c2w, est_c2w)
            w2c_te = invert_se3(apply_sim3_to_c2w(invert_se3(scene.w2c[te]), s, R, t))
            K_te = np.tile(K_tr.mean(axis=0), (len(te), 1, 1))
            test = _to_views(scene.images[te], K_te, w2c_te, [scene.names[i] for i in te], device)
            masks = scene.extra.get("masks") or {}
            obj = torch.as_tensor(np.stack([masks[nm] for nm in test.names]), device=device) if masks else None
            if args.mode == "crop":
                sq = centre_square_masks(len(te), scene.height, scene.width, device)
                obj = sq if obj is None else (obj & sq)
            test.masks = obj
            cfg = replace(cfg0, pose_source="anysplat", depth_prior="none", n_views=n, init="auto")
            params = {k2: v.to(device) for k2, v in params.items()}
            out.mkdir(parents=True, exist_ok=True)
            metrics = evaluate(params, test, cfg, resolve_test_refine(cfg), out)
            gt_focal = float(scene.K[tr][:, [0, 1], [0, 1]].mean())
            diag.update({"train_pose_error": pose_errors(est_c2w, gt_c2w),
                         "focal_rel_error": float(abs(K_tr[:, [0, 1], [0, 1]].mean() - gt_focal) / gt_focal),
                         "masked_metrics": obj is not None})
            if scene.extra.get("dataset") == "dtu":
                train_v = _to_views(scene.images[tr], K_tr, invert_se3(est_c2w), [scene.names[i] for i in tr], device)
                diag["geometry_points"] = save_geometry_points(params, scene, split, train_v, None, cfg, out)
            result = {"scene": scene.name, "run": run_name(n, mode=args.mode, background=args.background), "method": "anysplat", "config": asdict(cfg),
                      "train_views": [scene.names[i] for i in tr], "test_views": test.names,
                      "resolution": [scene.width, scene.height], "diagnostics": diag,
                      "stats": {"n_gaussians": int(params["means"].shape[0])}, "metrics": metrics["mean"],
                      "pose_refined": metrics["pose_refined"], "per_image": metrics["per_image"],
                      "test_cameras": {"w2c": test.w2c.cpu().tolist(), "K": test.K.cpu().tolist()}}
            (out / "results.json").write_text(json.dumps(result, indent=2))
            m = result["metrics"]
            print(f"    PSNR {m['psnr']:.2f} (not refined {m.get('psnr_before_refine', float('nan')):.2f}), "
                  f"rot err {diag['train_pose_error']['rot_err_deg_mean']:.2f} deg, {params['means'].shape[0]} Gaussians, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
            ran += 1
            del gaussians, params
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        except Exception:
            traceback.print_exc()
            failures.append(f"{args.dataset} {name} {n}v")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"\nanysplat: {len(jobs)} runs in total, {done} already done, {ran} run now, {len(failures)} failed")
    if failures:
        print("failed: " + "; ".join(failures))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
