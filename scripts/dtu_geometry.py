"""Chamfer distance of every finished DTU run against the official ground truth (CPU).

    python scripts/dtu_geometry.py --work-root ~/mc/runD --gt-root data/dtu_gt [--workers 16]

Reads ``geometry_points.npy`` (written by each DTU run, see fewview3d/dtu.py) and adds
``"geometry": {"accuracy", "completeness", "chamfer", ...}`` (millimetres) to the run's
results.json. Runs that already have a score are skipped unless --overwrite.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fewview3d.dtu import dtu_chamfer, load_gt, scan_id  # noqa: E402

def _score_one(res_path: str, gt: dict, overwrite: bool, threads: int):
    try:  # a run that is finishing right now may still be writing its results.json
        res = json.loads(Path(res_path).read_text())
    except (OSError, ValueError):
        return res_path, "unreadable (rerun later)", None
    if res.get("geometry", {}).get("chamfer") is not None and not overwrite:
        return res_path, "skip", None
    geo = res.get("diagnostics", {}).get("geometry_points")
    pts_path = Path(res_path).parent / (geo["file"] if geo else "geometry_points.npy")
    if not pts_path.exists():
        return res_path, "no points", None
    import numpy as np

    out = dtu_chamfer(np.load(pts_path), gt, workers=threads)
    res["geometry"] = out
    tmp = Path(res_path).with_suffix(".json.tmp")  # atomic: a reader never sees a half-written file
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, res_path)
    return res_path, "ok", out["chamfer"]


def score_scan(args):
    """All runs of one scan: the ground truth is read and its search tree built once (the slow part)."""
    sid, paths, gt_root, overwrite, threads = args
    todo = []
    for pth in paths:  # skip the GT load entirely when every run of the scan is already scored
        try:
            done = json.loads(Path(pth).read_text()).get("geometry", {}).get("chamfer") is not None
        except (OSError, ValueError):
            done = False
        todo.append(overwrite or not done)
    if not any(todo):
        return [(p, "skip", None) for p in paths]
    gt = load_gt(gt_root, sid)
    return [_score_one(p, gt, overwrite, threads) for p in paths]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work-root", required=True)
    p.add_argument("--gt-root", required=True)
    p.add_argument("--workers", type=int, default=8, help="processes; each scores one scan at a time")
    p.add_argument("--threads", type=int, default=0, help="query threads per process (0: cores / workers)")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    jobs = sorted(Path(a.work_root).glob("outputs/dtu/*/*/results.json"), key=lambda q: (q.parts[-3], q.parts[-2]))
    by_scan: dict[int, list[str]] = {}
    for j in jobs:
        by_scan.setdefault(scan_id(j.parts[-3]), []).append(str(j))
    workers = max(1, min(a.workers, len(by_scan)))
    threads = a.threads or max(1, (os.cpu_count() or 1) // workers)
    print(f"{len(jobs)} DTU runs in {len(by_scan)} scans; {workers} processes x {threads} threads", flush=True)
    counts: dict[str, int] = {}
    with ProcessPoolExecutor(workers) as ex:
        tasks = [(sid, paths, a.gt_root, a.overwrite, threads) for sid, paths in by_scan.items()]
        for results in ex.map(score_scan, tasks):
            for path, status, ch in results:
                counts[status] = counts.get(status, 0) + 1
                if status == "ok":
                    print(f"  {Path(path).parts[-3]} {Path(path).parts[-2]}: Chamfer {ch:.2f} mm", flush=True)
    print("dtu_geometry:", counts)


if __name__ == "__main__":
    main()
