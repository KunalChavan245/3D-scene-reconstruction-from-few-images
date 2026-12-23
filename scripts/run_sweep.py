"""Run the main experiment grid: (pose source, depth prior) cells x scenes x view counts x seeds.

    python scripts/run_sweep.py --dataset llff --views 3 --seeds 0 1 2

Runs go cell by cell, in the order given by --cells (default: the whole grid), so
that a session that stops early leaves whole cells finished rather than whole scenes.

Finished runs (those with a results.json) are skipped, and an unfinished run
continues from its checkpoint.pt, so the sweep can be interrupted and resumed,
which matters on Kaggle/Colab session limits. Keep --work-root on persistent storage.
With --time-budget-hours, no new run starts once that much time has passed; rerun
the same command in a new session to continue.
"""

import argparse
import time
import traceback

from _common import add_config_args, add_data_args, config_from_args, load_scene, scenes_of

from fewview3d.experiment import DEPTH_PRIORS, POSE_SOURCES, run_experiment
from fewview3d.registry import DATASETS, output_dir, prior_dir, split_dir
from fewview3d.splits import load_split, split_filename

# (pose_source, depth_prior): the eight cells of the main table.
GRID = [(pose, prior) for pose in POSE_SOURCES for prior in DEPTH_PRIORS]


def parse_cells(cells: list[str] | None) -> list[tuple[str, str]]:
    if not cells:
        return list(GRID)
    out = []
    for c in cells:
        pose, sep, prior = c.partition(":")
        if not sep or pose not in POSE_SOURCES or prior not in DEPTH_PRIORS:
            raise SystemExit(f"bad cell {c!r}: use pose:prior with pose in {POSE_SOURCES} and prior in {DEPTH_PRIORS}")
        out.append((pose, prior))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    add_config_args(p, skip=("pose_source", "depth_prior", "n_views", "seed"))
    p.add_argument("--views", type=int, nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--cells", nargs="*", default=None, help="subset of the grid, in run order, e.g. vggt:none vggt:vggt_conf")
    p.add_argument("--tag", default="")
    p.add_argument("--time-budget-hours", type=float, default=0.0,
                   help="start no new run after this many hours (0 = no limit)")
    args = p.parse_args()
    t_start = time.time()
    views = args.views if args.views is not None else DATASETS[args.dataset]["views"]
    grid = parse_cells(args.cells)
    scenes, splits = {}, {}
    for name in scenes_of(args):
        scenes[name] = load_scene(args, name)
        for n in views:
            splits[name, n] = load_split(split_dir(args.work_root, args.dataset, name) / split_filename(n),
                                         scenes[name].names)

    jobs = [(pose, prior, name, n, seed) for pose, prior in grid for name in scenes for n in views for seed in args.seeds]
    failures, done, skipped, ran = [], 0, 0, 0
    for k, (pose, prior, name, n, seed) in enumerate(jobs):
        cfg = config_from_args(args, pose_source=pose, depth_prior=prior, n_views=n, seed=seed)
        run = cfg.run_name() + (f"_{args.tag}" if args.tag else "")
        out = output_dir(args.work_root, args.dataset, name, run)
        if (out / "results.json").exists():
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
