"""Honest poses and multi-view depth: run VGGT (or DA3) on the training views of each split only.

    python scripts/estimate_vggt.py --dataset llff --views 3 6 9
    python scripts/estimate_vggt.py --model da3 --dataset llff --views 3    # second pose estimator

Writes priors/<dataset>/<scene>/<model>_<n>views.npz and, for each, a small
<model>_<n>views_pose_error.json (diagnostic only: distance of the estimated training
poses from full-view COLMAP). A prior that already exists for the same training
views is kept, so every run of a sweep that spans several sessions uses the same
prior; pass --overwrite to recompute. Needs a GPU and the vggt (or depth_anything_3) package.
"""

import argparse
import json

from _common import add_data_args, load_scene, scenes_of

from fewview3d.geometry import invert_se3, pose_errors
from fewview3d.priors import load_mv_prior, mv_prior_path, save_mv_prior
from fewview3d.registry import DATASETS, prior_dir, split_dir
from fewview3d.splits import load_split, split_filename


def load_model(args):
    if args.model == "vggt":
        from vggt.models.vggt import VGGT

        return VGGT.from_pretrained(args.checkpoint or "facebook/VGGT-1B").to(args.device).eval()
    if args.model == "mast3r":
        from fewview3d.priors.mast3r_runner import load_mast3r

        if not args.instantsplat_dir:
            raise SystemExit("--model mast3r needs --instantsplat-dir")
        return load_mast3r(args.instantsplat_dir, args.checkpoint, args.device)
    from fewview3d.priors.da3_runner import DEFAULT_CHECKPOINT, load_da3

    return load_da3(args.checkpoint or DEFAULT_CHECKPOINT, args.device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--views", type=int, nargs="*", default=None)
    p.add_argument("--model", choices=["vggt", "da3", "mast3r"], default="vggt", help="which multi-view model to run")
    p.add_argument("--instantsplat-dir", default=None, help="mast3r: InstantSplat checkout (its bundled mast3r/dust3r code)")
    p.add_argument("--checkpoint", default=None,
                   help="default: facebook/VGGT-1B for vggt, depth-anything/DA3-GIANT-1.1 for da3")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true", help="recompute priors that already exist")
    args = p.parse_args()

    model = None
    views = args.views if args.views is not None else DATASETS[args.dataset]["views"]
    for name in scenes_of(args):
        scene = load_scene(args, name)
        for n in views:
            split = load_split(split_dir(args.work_root, args.dataset, name) / split_filename(n), scene.names)
            tr = split["train"]
            names = [scene.names[i] for i in tr]
            path = mv_prior_path(prior_dir(args.work_root, args.dataset, name), len(tr), model=args.model)
            status = "computed"
            prior = None
            if path.exists() and not args.overwrite:
                try:
                    prior, status = load_mv_prior(path, expected_names=names), "kept existing"
                except ValueError as e:  # computed from other views: recompute
                    print(f"{path}: {e}")
            if prior is None:
                if args.model == "vggt":
                    from fewview3d.priors.vggt_runner import run_vggt as run
                elif args.model == "mast3r":
                    from fewview3d.priors.mast3r_runner import run_mast3r as run
                else:
                    from fewview3d.priors.da3_runner import run_da3 as run
                if model is None:
                    model = load_model(args)
                prior = run(scene.images[tr], names, model=model, device=args.device)
                save_mv_prior(path, prior)
            # Diagnostic only: how far are the estimated poses from full-view COLMAP?
            err = pose_errors(invert_se3(prior.w2c), invert_se3(scene.w2c[tr]))
            path.with_name(path.stem + "_pose_error.json").write_text(json.dumps(err, indent=2))
            print(f"{path} ({status}): rot err {err['rot_err_deg_mean']:.2f} deg, "
                  f"relative centre err {err['rel_centre_err_mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
