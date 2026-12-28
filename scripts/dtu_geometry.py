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

_GT: dict = {}


def score(args):
    res_path, gt_root, overwrite = args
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

    sid = scan_id(res["scene"])
    if sid not in _GT:
        _GT.clear()  # keep one scan in memory per worker
        _GT[sid] = load_gt(gt_root, sid)
    out = dtu_chamfer(np.load(pts_path), _GT[sid])
    res["geometry"] = out
    tmp = Path(res_path).with_suffix(".json.tmp")  # atomic: a reader never sees a half-written file
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, res_path)
    return res_path, "ok", out["chamfer"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work-root", required=True)
    p.add_argument("--gt-root", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    # sorted by scene, so each worker mostly reuses the scan it has loaded
    jobs = sorted(Path(a.work_root).glob("outputs/dtu/*/*/results.json"), key=lambda q: (q.parts[-3], q.parts[-2]))
    print(f"{len(jobs)} DTU runs")
    counts: dict[str, int] = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for path, status, ch in ex.map(score, [(str(j), a.gt_root, a.overwrite) for j in jobs], chunksize=4):
            counts[status] = counts.get(status, 0) + 1
            if status == "ok":
                print(f"  {Path(path).parts[-3]} {Path(path).parts[-2]}: Chamfer {ch:.2f} mm", flush=True)
    print("dtu_geometry:", counts)


if __name__ == "__main__":
    main()
