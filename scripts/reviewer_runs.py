"""The runs reviewers asked for, on Kaggle's free T4 x2: one command per part, resumable.

    python scripts/reviewer_runs.py --part da3 --work-root /kaggle/working/rev --hours 10.5
    python scripts/reviewer_runs.py --part lambda --work-root /kaggle/working/rev --hours 10.5

``--part da3``: a second honest pose estimator. Depth Anything 3 (DA3-GIANT-1.1)
replaces VGGT in the two cells that measure the cost of honest poses with the same
starting point cloud: ``da3:none`` (DA3 poses + DA3 points) and the control
``colmap:none:prior`` with ``--mv-model da3`` (COLMAP poses + the same DA3 points,
moved into the COLMAP frame). No depth prior. Seed 0 only: in the VGGT runs the
seed-to-seed spread of a scene-averaged PSNR is about 0.04 dB, far below the gaps
measured. Stages, most important first: Mip-NeRF 360 at 12 and 24 views, then LLFF
at 3 and 9 views; with ``--extra``, LLFF 3 views at seeds 1 and 2. DA3 pose errors are also computed for every
view count (seconds each) and written to ``<work-root>/da3_pose_errors.txt``.

``--part lambda``: the depth-prior weight. LLFF 3 views, VGGT poses (the honest
protocol), mono and VGGT depth priors, lambda_depth 0.0125 and 0.2 (4x below and above
the 0.05 used everywhere else), seeds 0, 1, 2. First, a reproduction check: the same
two cells at the default 0.05, seed 0, so the new weights are compared on the same
hardware and the same priors as the old numbers. With ``--extra``, also 0.8.

``--part instantsplat``: the published honest-pose baseline. InstantSplat (MASt3R
geometry from the training views only, joint pose and Gaussian training) on our
splits, scored by our evaluator (scripts/run_instantsplat.py). Needs
``--instantsplat-dir``. Stages: Mip-NeRF 360 12 views, LLFF 3 views, then 360 at 24
views last, because MASt3R's all-pairs alignment (552 pairs) may not fit a T4.

Each part makes its splits and priors (kept if they exist), then runs its stages on
every visible GPU at once (one ``run_sweep.py`` shard per GPU), so on T4 x2 two runs
go in parallel. No new run starts after ``--hours``; rerun the same command in a new
session (with the previous output copied into the work root) and it continues where
it stopped. At the end (or at the time limit) it writes the tables to
``<work-root>/RESULTS_<part>.md``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DA3_CELLS = ["da3:none", "colmap:none:prior"]
LAMBDA_CELLS = ["vggt:mono", "vggt:vggt"]


def stages(part: str, extra: bool) -> list[dict]:
    """Each stage: dataset, views, seeds, cells and extra run_sweep flags, in run order."""
    if part == "da3":
        flags = ["--mv-model", "da3"]
        out = [dict(dataset="mipnerf360", views=[12], seeds=[0], cells=DA3_CELLS, flags=flags),
               dict(dataset="mipnerf360", views=[24], seeds=[0], cells=DA3_CELLS, flags=flags),
               dict(dataset="llff", views=[3], seeds=[0], cells=DA3_CELLS, flags=flags),
               dict(dataset="llff", views=[9], seeds=[0], cells=DA3_CELLS, flags=flags)]
        if extra:
            out.append(dict(dataset="llff", views=[3], seeds=[1, 2], cells=DA3_CELLS, flags=flags))
        return out
    if part == "lambda":
        lams = [0.0125, 0.2] + ([0.8] if extra else [])
        out = [dict(dataset="llff", views=[3], seeds=[0], cells=LAMBDA_CELLS, flags=[])]  # reproduction check
        for seeds in ([0], [1, 2]):  # every weight at seed 0 first, so a cut-short session is still usable
            for lam in lams:
                out.append(dict(dataset="llff", views=[3], seeds=seeds, cells=LAMBDA_CELLS,
                                flags=["--lambda-depth", str(lam)]))
        return out
    if part == "instantsplat":
        return [dict(dataset="mipnerf360", views=[12], kind="instantsplat"),
                dict(dataset="llff", views=[3], kind="instantsplat"),
                dict(dataset="mipnerf360", views=[24], kind="instantsplat")]
    raise SystemExit(f"unknown part {part!r}")


def prep_commands(part: str, data_root: str, work_root: str) -> list[list[str]]:
    """Splits and priors this part needs (each script keeps what already exists)."""
    py = [sys.executable]
    common = ["--data-root", data_root, "--work-root", work_root]
    cmds = []
    if part == "instantsplat":
        for ds, views in (("mipnerf360", ["12", "24"]), ("llff", ["3"])):
            cmds.append(py + [str(HERE / "make_splits.py"), *common, "--dataset", ds, "--views", *views])
    elif part == "da3":
        for ds, views in (("mipnerf360", ["12", "24"]), ("llff", ["3", "6", "9"])):
            cmds.append(py + [str(HERE / "make_splits.py"), *common, "--dataset", ds, "--views", *views])
            cmds.append(py + [str(HERE / "estimate_vggt.py"), *common, "--dataset", ds, "--views", *views,
                              "--model", "da3"])
    else:
        cmds.append(py + [str(HERE / "make_splits.py"), *common, "--dataset", "llff", "--views", "3"])
        cmds.append(py + [str(HERE / "estimate_vggt.py"), *common, "--dataset", "llff", "--views", "3"])
        cmds.append(py + [str(HERE / "precompute_mono_depth.py"), *common, "--dataset", "llff", "--views", "3"])
    return cmds


def sweep_command(stage: dict, data_root: str, work_root: str, shard: int, num_shards: int, hours_left: float,
                  sweep_args: list[str], instantsplat_dir: str | None = None) -> list[str]:
    if stage.get("kind") == "instantsplat":
        return [sys.executable, str(HERE / "run_instantsplat.py"), "--data-root", data_root, "--work-root", work_root,
                "--dataset", stage["dataset"], "--views", *map(str, stage["views"]),
                "--instantsplat-dir", str(instantsplat_dir), "--shard", str(shard), "--num-shards", str(num_shards),
                "--time-budget-hours", f"{max(hours_left, 1e-3):.3f}"]
    return [sys.executable, str(HERE / "run_sweep.py"), "--data-root", data_root, "--work-root", work_root,
            "--dataset", stage["dataset"], "--views", *map(str, stage["views"]),
            "--seeds", *map(str, stage["seeds"]), "--cells", *stage["cells"], *stage["flags"],
            "--shard", str(shard), "--num-shards", str(num_shards),
            "--time-budget-hours", f"{max(hours_left, 1e-3):.3f}", *sweep_args]


def gpu_count() -> int:
    try:
        import torch

        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


def run_logged(cmd: list[str], log, env=None) -> int:
    log.write("$ " + " ".join(cmd) + "\n")
    log.flush()
    return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True, choices=["da3", "lambda", "instantsplat"])
    p.add_argument("--instantsplat-dir", default=None, help="InstantSplat checkout (part instantsplat)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--work-root", required=True)
    p.add_argument("--hours", type=float, default=10.5, help="start no new run after this many hours in all")
    p.add_argument("--gpus", type=int, default=None, help="default: every visible GPU")
    p.add_argument("--per-gpu", type=int, default=1,
                   help="processes per GPU (2 on a 24 GB card; InstantSplat always uses 1)")
    p.add_argument("--extra", action="store_true", help="also the optional stage (da3: LLFF 3v seeds 1-2; lambda: 0.8)")
    p.add_argument("--skip-prep", action="store_true", help="splits and priors already exist")
    p.add_argument("--stages", type=int, nargs="*", default=None, help="only these stages (1-based, see --dry-run)")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.add_argument("sweep_args", nargs=argparse.REMAINDER,
                   help="after --, extra flags for run_sweep.py (e.g. -- --max-steps 20 --device cpu)")
    args = p.parse_args()
    sweep_args = [a for a in args.sweep_args if a != "--"]
    if args.part == "instantsplat" and not args.instantsplat_dir:
        raise SystemExit("--part instantsplat needs --instantsplat-dir")
    t0 = time.time()
    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    if args.part == "instantsplat":
        args.per_gpu = 1  # MASt3R's alignment wants a whole GPU
    plan = stages(args.part, args.extra)
    if args.stages:
        plan = [plan[k - 1] for k in args.stages]
    n_gpu = args.gpus or gpu_count()
    n_shards = n_gpu * args.per_gpu

    if args.dry_run:
        for c in ([] if args.skip_prep else prep_commands(args.part, args.data_root, args.work_root)):
            print(" ".join(c))
        for k, st in enumerate(plan, 1):
            print(f"stage {k}:", " ".join(sweep_command(st, args.data_root, args.work_root, 0, n_shards, args.hours,
                                                        sweep_args, args.instantsplat_dir)[2:]))
        return

    if not args.skip_prep:
        with open(work / f"prep_{args.part}.log", "a") as log:
            for c in prep_commands(args.part, args.data_root, args.work_root):
                print("prep:", " ".join(Path(x).name if x.endswith(".py") else x for x in c[1:]), flush=True)
                if run_logged(c, log) != 0:
                    raise SystemExit(f"preparation failed, see {work / f'prep_{args.part}.log'}")
        if args.part == "da3":
            errs = sorted(work.glob("priors/*/*/da3_*views_pose_error.json"))
            import json

            lines = []
            for e in errs:
                d = json.loads(e.read_text())
                lines.append(f"{e.parts[-3]} {e.parts[-2]} {e.stem.split('_')[1]}: rot err "
                             f"{d['rot_err_deg_mean']:.2f} deg, relative centre err {d['rel_centre_err_mean']:.3f}")
            (work / "da3_pose_errors.txt").write_text("\n".join(lines) + "\n")
            print("\n".join(lines), flush=True)

    import os

    def worker(i: int):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i % n_gpu)} if n_gpu > 1 else None
        with open(work / f"sweep_{args.part}_{i}.log", "a") as log:
            for st in plan:
                left = args.hours - (time.time() - t0) / 3600
                if left <= 0:
                    log.write("time budget reached\n")
                    break
                run_logged(sweep_command(st, args.data_root, args.work_root, i, n_shards, left, sweep_args,
                                         args.instantsplat_dir), log, env)

    print(f"{len(plan)} stages on {n_gpu} GPU(s), {n_shards} processes; logs: {work}/sweep_{args.part}_<n>.log",
          flush=True)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_shards)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    out = work / f"results_{args.part}"
    subprocess.run([sys.executable, str(HERE / "aggregate.py"), "--work-root", args.work_root, "--out", str(out)],
                   check=False)
    if (out / "RESULTS.md").exists():
        (work / f"RESULTS_{args.part}.md").write_text((out / "RESULTS.md").read_text())
    summary = []
    for i in range(n_shards):
        log = work / f"sweep_{args.part}_{i}.log"
        if log.exists():
            summary += [ln for ln in log.read_text().splitlines()
                        if ln.startswith(("sweep:", "instantsplat:", "failed:")) or "Traceback" in ln]
    print("\n".join(summary[-12:]))
    print(f"done after {(time.time() - t0) / 3600:.2f} h; tables in {work / f'RESULTS_{args.part}.md'}")


if __name__ == "__main__":
    main()
