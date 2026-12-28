"""FSGS on our splits and both pose sources, scored with our evaluator (see fewview3d/fsgs.py).

    python scripts/run_fsgs.py --dataset llff --views 3 9 --poses colmap vggt \
        --work-root ~/mc/runF --data-root ~/mc/data --fsgs-dir ~/FSGS --fsgs-python ~/fsgs_env/bin/python

Needs the splits and VGGT priors of --work-root (same layout as run_sweep.py). Each run writes
``outputs/<dataset>/<scene>/<run>_method-fsgs/results.json``; finished runs are skipped, failures
are reported at the end (exit 1) so a wrapper can retry them. --shard/--num-shards split the jobs
across processes like run_sweep.py.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from _common import add_data_args, load_scene, scenes_of

from fewview3d.experiment import (
    ExperimentConfig,
    _to_views,
    build_protocol,
    evaluate,
    resolve_test_refine,
    save_geometry_points,
)
from fewview3d.fsgs import METHOD_TAG, export_fsgs_scene, fsgs_args
from fewview3d.instantsplat import latest_iteration, read_inria_ply
from fewview3d.registry import output_dir, prior_dir, split_dir
from fewview3d.splits import load_split, split_filename


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--views", type=int, nargs="+", required=True)
    p.add_argument("--poses", nargs="+", default=["colmap", "vggt"], choices=["colmap", "vggt"])
    p.add_argument("--fsgs-dir", required=True)
    p.add_argument("--fsgs-python", default=sys.executable)
    p.add_argument("--iterations", type=int, default=10_000)
    p.add_argument("--pose-refine-steps", type=int, default=ExperimentConfig.pose_refine_steps)
    p.add_argument("--max-init-points", type=int, default=ExperimentConfig.max_init_points)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-with-lpips", dest="with_lpips", action="store_false")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--time-budget-hours", type=float, default=0.0)
    args = p.parse_args()
    t0 = time.time()
    fsgs_dir = Path(args.fsgs_dir).resolve()
    jobs = [(pose, name, n) for pose in args.poses for n in args.views for name in scenes_of(args)]
    jobs = jobs[args.shard::args.num_shards]
    failures, done, ran = [], 0, 0
    scenes = {}
    for k, (pose, name, n) in enumerate(jobs):
        cfg = ExperimentConfig(pose_source=pose, init="prior" if pose == "colmap" else "auto", n_views=n,
                               device=args.device, with_lpips=args.with_lpips, save_gaussians=False,
                               pose_refine_steps=args.pose_refine_steps, max_init_points=args.max_init_points,
                               save_renders=False)
        run = f"{cfg.run_name()}_{METHOD_TAG}"
        out = output_dir(args.work_root, args.dataset, name, run)
        if (out / "results.json").exists():
            done += 1
            continue
        if args.time_budget_hours > 0 and (time.time() - t0) / 3600 >= args.time_budget_hours:
            print(f"time budget reached; {len(jobs) - k} run(s) not started")
            break
        print(f"=== [{k + 1}/{len(jobs)}] FSGS {args.dataset} {name} {n}v {pose}", flush=True)
        t_run = time.time()
        base = Path(args.work_root).resolve() / "fsgs" / args.dataset / name / f"{n}v_{pose}"
        src, model, log = base / "src", base / "model", base / "fsgs.log"
        try:
            if name not in scenes:
                scenes = {name: load_scene(args, name)}  # keep one scene in memory
            scene = scenes[name]
            split = load_split(split_dir(args.work_root, args.dataset, name) / split_filename(n), scene.names)
            train, test, (xyz, rgb), _, diag = build_protocol(scene, split, cfg, prior_dir(args.work_root, args.dataset, name), "cpu")
            shutil.rmtree(base, ignore_errors=True)
            export_fsgs_scene(scene.images[split["train"]], train.K.numpy().astype("float64"),
                              train.w2c.numpy().astype("float64"), xyz, rgb, src, n)
            model.mkdir(parents=True, exist_ok=True)
            cmd = [args.fsgs_python, "train.py", "-s", str(src), "-m", str(model), *fsgs_args(args.dataset, n, args.iterations)]
            with open(log, "w") as f:
                f.write("$ " + " ".join(cmd) + "\n")
                f.flush()
                rc = subprocess.run(cmd, cwd=fsgs_dir, stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
            if rc != 0:
                raise RuntimeError(f"FSGS train.py failed (exit {rc}); last lines of {log}:\n"
                                   + "".join(open(log).readlines()[-15:]))
            t_train = time.time() - t_run
            it = latest_iteration(model)
            import torch

            from fewview3d.experiment import _device

            dev = _device(cfg)
            params = {k2: v.to(dev) for k2, v in read_inria_ply(model / "point_cloud" / f"iteration_{it}" / "point_cloud.ply",
                                                               cfg.sh_degree).items()}
            test_d = _to_views(scene.images[split["test"]], test.K.numpy(), test.w2c.numpy(), test.names, dev)
            test_d.masks = None if test.masks is None else test.masks.to(dev)
            out.mkdir(parents=True, exist_ok=True)
            metrics = evaluate(params, test_d, cfg, resolve_test_refine(cfg), out)
            diag.update({"method": "fsgs", "fsgs_iteration": it, "fsgs_train_minutes": t_train / 60})
            if scene.extra.get("dataset") == "dtu":
                train_d = _to_views(scene.images[split["train"]], train.K.numpy(), train.w2c.numpy(), train.names, dev)
                diag["geometry_points"] = save_geometry_points(params, scene, split, train_d, None, cfg, out)
            result = {
                "scene": scene.name, "run": run, "method": "fsgs", "config": asdict(cfg),
                "train_views": train.names, "test_views": test.names, "resolution": [scene.width, scene.height],
                "diagnostics": diag, "stats": {"n_gaussians": int(params["means"].shape[0])},
                "metrics": metrics["mean"], "pose_refined": metrics["pose_refined"], "per_image": metrics["per_image"],
                "test_cameras": {"w2c": test.w2c.tolist(), "K": test.K.tolist()},
            }
            (out / "results.json").write_text(json.dumps(result, indent=2))
            m = result["metrics"]
            print(f"    PSNR {m['psnr']:.2f} (not refined {m.get('psnr_before_refine', float('nan')):.2f}), "
                  f"{params['means'].shape[0]} Gaussians, {(time.time() - t_run) / 60:.1f} min", flush=True)
            ran += 1
            shutil.rmtree(src, ignore_errors=True)  # keep the model (point_cloud) and log for re-scoring
            del params
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        except Exception:
            traceback.print_exc()
            failures.append(f"{args.dataset} {name} {n}v {pose}")
    print(f"\nfsgs: {len(jobs)} runs in total, {done} already done, {ran} run now, {len(failures)} failed")
    if failures:
        print("failed: " + "; ".join(failures))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
