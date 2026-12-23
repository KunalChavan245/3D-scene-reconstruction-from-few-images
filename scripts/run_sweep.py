"""Run the main experiment grid: (pose source, depth prior) cells x scenes x view counts x seeds.

    python scripts/run_sweep.py --dataset llff --views 3 --seeds 0 1 2

Runs go cell by cell, in the order given by --cells (default: the whole grid), so
that a session that stops early leaves whole cells finished rather than whole scenes.

Finished runs (those with a results.json) are skipped, and an unfinished run
continues from its checkpoint.pt, so the sweep can be interrupted and resumed,
which matters on Kaggle/Colab session limits. Keep --work-root on persistent storage.
With --time-budget-hours, no new run starts once that much time has passed; rerun
the same command in a new session to continue.

To use several GPUs (or several processes on one large GPU), start one process per
shard with the same arguments plus --shard i --num-shards N, each with its own
CUDA_VISIBLE_DEVICES. Shard i takes every N-th run of the job list, so shards never
touch the same run directory, and they share --work-root, so the results end up in
one place.
"""

import argparse
import json
import time
import traceback

from _common import add_config_args, add_data_args, config_from_args, load_scene, scenes_of

from fewview3d.experiment import DEPTH_PRIORS, POSE_SOURCES, resolve_test_refine, run_experiment
from fewview3d.registry import DATASETS, output_dir, prior_dir, split_dir
from fewview3d.splits import load_split, split_filename

INITS = ("auto", "sfm_all", "sfm_train", "random", "prior")
# (pose_source, depth_prior, init): the eight cells of the main table.
# init None means "use --init" (default auto).
GRID = [(pose, prior, None) for pose in POSE_SOURCES for prior in DEPTH_PRIORS]


def parse_cells(cells: list[str] | None) -> list[tuple[str, str, str]]:
    """``pose:prior`` or ``pose:prior:init`` (a control run with a non-default initialisation)."""
    if not cells:
        return list(GRID)
    out = []
    for c in cells:
        parts = c.split(":")
        if len(parts) == 2:
            parts.append(None)
        if len(parts) != 3 or parts[0] not in POSE_SOURCES or parts[1] not in DEPTH_PRIORS or parts[2] not in (*INITS, None):
            raise SystemExit(f"bad cell {c!r}: use pose:prior[:init] with pose in {POSE_SOURCES}, "
                             f"prior in {DEPTH_PRIORS}, init in {INITS}")
        out.append(tuple(parts))
    return out


def finished(out, cfg) -> bool:
    """A run counts as done if it has results scored the way this sweep scores them."""
    path = out / "results.json"
    if not path.exists():
        return False
    if json.loads(path.read_text()).get("pose_refined") != resolve_test_refine(cfg):
        print(f"rerun {out.name}: its results were scored with a different test-pose refinement setting")
        return False
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    add_config_args(p, skip=("pose_source", "depth_prior", "n_views", "seed"))
    p.add_argument("--views", type=int, nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--cells", nargs="*", default=None, help="subset of the grid, in run order, e.g. vggt:none vggt:vggt_conf")
    p.add_argument("--tag", default="")
    p.add_argument("--shard", type=int, default=0, help="this process's shard, 0 .. num-shards - 1")
    p.add_argument("--num-shards", type=int, default=1, help="split the runs across this many processes")
    p.add_argument("--time-budget-hours", type=float, default=0.0,
                   help="start no new run after this many hours (0 = no limit)")
    args = p.parse_args()
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit("--shard must be between 0 and --num-shards - 1")
    t_start = time.time()
    views = args.views if args.views is not None else DATASETS[args.dataset]["views"]
    grid = parse_cells(args.cells)
    scenes, splits = {}, {}
    for name in scenes_of(args):
        scenes[name] = load_scene(args, name)
        for n in views:
            splits[name, n] = load_split(split_dir(args.work_root, args.dataset, name) / split_filename(n),
                                         scenes[name].names)

    jobs = [(pose, prior, init, name, n, seed)
            for pose, prior, init in grid for name in scenes for n in views for seed in args.seeds]
    jobs = jobs[args.shard::args.num_shards]
    failures, done, skipped, ran = [], 0, 0, 0
    for k, (pose, prior, init, name, n, seed) in enumerate(jobs):
        cfg = config_from_args(args, pose_source=pose, depth_prior=prior, init=init or args.init, n_views=n, seed=seed)
        run = cfg.run_name() + (f"_{args.tag}" if args.tag else "")
        out = output_dir(args.work_root, args.dataset, name, run)
        if finished(out, cfg):
            done += 1
            continue
        hours = (time.time() - t_start) / 3600
        if args.time_budget_hours > 0 and hours >= args.time_budget_hours:
            skipped = len(jobs) - k
            break
        print(f"=== [{k + 1}/{len(jobs)}] {name} {run}  ({hours:.2f} h elapsed)", flush=True)
        t_run = time.time()
        try:
            run_experiment(scenes[name], splits[name, n], cfg, out, prior_dir(args.work_root, args.dataset, name))
            ran += 1
            print(f"    took {(time.time() - t_run) / 60:.1f} min", flush=True)
        except Exception:  # keep the sweep going, report at the end
            traceback.print_exc()
            failures.append(str(out))

    print(f"\nsweep: {len(jobs)} runs in total, {done} already done, {ran} run now, "
          f"{len(failures)} failed, {skipped} not started (time budget)")
    if skipped:
        print("Time budget reached. Rerun the same command (same --work-root) in a new session to continue.")
    if failures:
        print(f"\n{len(failures)} run(s) failed:")
        print("\n".join(failures))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
