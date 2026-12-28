"""Compare retrained seeds_dtu_fixed runs with the PSNRs of the first training (16:54 UTC zip, 28 Dec 2026).

    python scripts/check_dtu_seed_repro.py --work-root ~/mc/runI

Prints per cell (pose source x views x seed) the old and new mean masked PSNR over the scans present, the largest
per-run difference, and how many runs have a Chamfer score. Reproduced = every cell mean within 0.15 dB.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

REF = Path(__file__).resolve().parents[1] / "docs/results/raw/iccv/seeds_dtu_fixed_psnr_2026-12-28_1654.csv"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", required=True)
    p.add_argument("--ref", default=str(REF))
    p.add_argument("--tol", type=float, default=0.15)
    a = p.parse_args()
    ref = {(r["scene"], r["run"]): r for r in csv.DictReader(open(a.ref))}
    cells = defaultdict(list)
    n_chamfer = 0
    for (scene, run), r in ref.items():
        f = Path(a.work_root) / "outputs" / "dtu" / scene / run / "results.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        new = res["metrics"]["psnr"]
        n_chamfer += res.get("geometry", {}).get("chamfer") is not None
        cells[(r["pose"], r["n_views"], r["seed"])].append((float(r["psnr"]), new))
    ok = True
    print(f"{'cell':22s} {'runs':>4s} {'old':>7s} {'new':>7s} {'diff':>6s} {'max |run diff|':>15s}")
    for k in sorted(cells):
        v = cells[k]
        old = sum(x for x, _ in v) / len(v)
        new = sum(y for _, y in v) / len(v)
        mx = max(abs(x - y) for x, y in v)
        ok &= abs(new - old) <= a.tol
        print(f"{' '.join(k):22s} {len(v):4d} {old:7.2f} {new:7.2f} {new - old:+6.2f} {mx:15.2f}")
    n = sum(len(v) for v in cells.values())
    print(f"{n} of {len(ref)} runs retrained, {n_chamfer} with a Chamfer score")
    print("REPRODUCED (every cell mean within %.2f dB)" % a.tol if ok and n else "NOT REPRODUCED or nothing to compare")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
