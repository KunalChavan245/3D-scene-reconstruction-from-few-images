"""InstantSplat on our splits, scored with our evaluator (see fewview3d/instantsplat.py).

    python scripts/run_instantsplat.py --dataset llff --views 3 --work-root /kaggle/working/rev \
        --instantsplat-dir /kaggle/working/InstantSplat

For each scene and view count: export the split's training images, run InstantSplat's
geometry initialisation (MASt3R on the training views only) and its joint pose and
Gaussian training (``--iterations``, default 1000 as in the paper's "XL" setting, with
``--pp_optimizer --optim_pose``), then score the result with our test protocol into
``<work-root>/outputs/<dataset>/<scene>/pose-instantsplat_prior-none_<n>v_seed0/results.json``,
so ``aggregate.py`` tabulates it next to our runs. Finished scenes are skipped. A scene
that fails (for example out of GPU memory in MASt3R's alignment) is reported and the
loop goes on; ``--views`` order sets the priority.
"""

import argparse
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from _common import add_data_args, load_scene, scenes_of

from fewview3d.experiment import ExperimentConfig
from fewview3d.instantsplat import export_training_views, run_name, score_instantsplat
from fewview3d.registry import output_dir, split_dir
from fewview3d.splits import load_split, split_filename

HERE = Path(__file__).resolve().parent
MAST3R_FILE = "mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
MAST3R_HUB = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"  # same weights on Hugging Face


def run_logged(cmd, cwd, log_path) -> int:
    with open(log_path, "a") as log:
        log.write("$ " + " ".join(map(str, cmd)) + "\n")
        log.flush()
        return subprocess.run(list(map(str, cmd)), cwd=cwd, stdout=log, stderr=subprocess.STDOUT).returncode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--views", type=int, nargs="+", required=True)
    p.add_argument("--instantsplat-dir", required=True, help="InstantSplat checkout with the MASt3R checkpoint")
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--is-python", default=sys.executable,
                   help="Python for InstantSplat's own scripts (a separate environment); scoring runs in this one")
    p.add_argument("--pose-refine-steps", type=int, default=ExperimentConfig.pose_refine_steps)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-with-lpips", dest="with_lpips", action="store_false")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--time-budget-hours", type=float, default=0.0)
    p.add_argument("--keep-files", action="store_true", help="also keep InstantSplat's training checkpoints")
    p.add_argument("--score-only", action="store_true", help="only score finished InstantSplat runs")
    args = p.parse_args()
    t0 = time.time()
    isdir = Path(args.instantsplat_dir).resolve()
    ckpt = MAST3R_FILE if (isdir / MAST3R_FILE).exists() else MAST3R_HUB
    print(f"MASt3R checkpoint: {ckpt}")
    jobs = [(name, n) for n in args.views for name in scenes_of(args)][args.shard::args.num_shards]
    cfg = ExperimentConfig(pose_refine_steps=args.pose_refine_steps, device=args.device, with_lpips=args.with_lpips)
    failures, done, ran = [], 0, 0
    for k, (name, n) in enumerate(jobs):
        out = output_dir(args.work_root, args.dataset, name, run_name(n, iterations=args.iterations))
        if (out / "results.json").exists():
            done += 1
            continue
        if args.time_budget_hours > 0 and (time.time() - t0) / 3600 >= args.time_budget_hours:
            print(f"time budget reached; {len(jobs) - k} scene(s) not started")
            break
        base = Path(args.work_root).resolve() / "instantsplat" / args.dataset / name / (f"{n}v" + ("" if args.iterations == 1000 else f"_it{args.iterations}"))
        src, model, log = base / "src", base / "model", base / "instantsplat.log"
        print(f"=== [{k + 1}/{len(jobs)}] InstantSplat {args.dataset} {name} {n} views", flush=True)
        t_run = time.time()
        try:
            scene = load_scene(args, name)
            split = load_split(split_dir(args.work_root, args.dataset, name) / split_filename(n), scene.names)
            if not args.score_only:
                if src.exists():
                    shutil.rmtree(src)
                shutil.rmtree(model, ignore_errors=True)
                export_training_views(scene, split, src)
                model.mkdir(parents=True, exist_ok=True)
                rc = run_logged([args.is_python, "-W", "ignore", HERE / "_instantsplat_init_geo.py", "-s", src,
                                 "-m", model, "--n_views", n, "--focal_avg", "--co_vis_dsp", "--conf_aware_ranking",
                                 "--ckpt_path", ckpt],
                                isdir, log)
                if rc != 0:
                    raise RuntimeError(f"InstantSplat init_geo failed (exit {rc}); see {log}")
                t_geo = time.time() - t_run
                rc = run_logged([args.is_python, "train.py", "-s", src, "-m", model, "-r", 1, "--n_views", n,
                                 "--iterations", args.iterations, "--pp_optimizer", "--optim_pose"], isdir, log)
                if rc != 0:
                    raise RuntimeError(f"InstantSplat train.py failed (exit {rc}); see {log}")
                print(f"    InstantSplat took {(time.time() - t_run) / 60:.1f} min (geometry {t_geo / 60:.1f})", flush=True)
            res = score_instantsplat(scene, split, src, model, out, cfg, iterations=args.iterations)
            m = res["metrics"]
            print(f"    PSNR {m['psnr']:.2f} (before test-pose refinement {m.get('psnr_before_refine', float('nan')):.2f}), "
                  f"train rot err {res['diagnostics']['train_pose_error']['rot_err_deg_mean']:.2f} deg, "
                  f"{(time.time() - t_run) / 60:.1f} min in all", flush=True)
            ran += 1
            if not args.keep_files:  # keep the Gaussians (point_cloud/) and poses for re-scoring; drop the rest
                for ck in model.glob("chkpnt*.pth"):
                    ck.unlink()
        except Exception:
            traceback.print_exc()
            failures.append(f"{args.dataset} {name} {n}v")
    print(f"\ninstantsplat: {len(jobs)} scenes in total, {done} already done, {ran} run now, {len(failures)} failed")
    if failures:
        print("failed: " + "; ".join(failures))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
