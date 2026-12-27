"""Re-score saved runs with stronger test-pose refinement, to measure misregistration.

    python scripts/reeval_saved.py --dataset mipnerf360 --work-root run24 --match "_poseopt"

For every finished run under ``<work-root>/outputs/<dataset>/<scene>/`` that has a
``gaussians.pt`` and a ``results.json`` with ``test_cameras`` (written since this script was
added), the frozen Gaussians are rendered again from the same initial test cameras and scored
with stronger test-pose refinement:

  long        --steps steps (default 1000), rotation and translation only
  long+focal  --steps steps, rotation, translation and the focal length

next to the two scores the run already recorded (and that re-scoring reproduces exactly):

  none        no test-pose refinement (the camera placed from the training cameras alone)
  standard    the protocol's refinement: 200 steps, rotation and translation only

If honest poses lose PSNR mainly because the test camera is slightly misregistered (pose or
focal length) rather than because the reconstruction is worse, "long+focal" closes much of the
gap to COLMAP poses. The scene itself is never changed. Results go to ``<run>/reeval.json`` and
a summary table (mean over scenes, one row per run name without the scene) is printed and
written to ``<work-root>/REEVAL.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from _common import add_data_args, load_scene, scenes_of

from fewview3d.experiment import ExperimentConfig, _to_views, evaluate

VARIANTS = {  # name: (refine, steps, focal)
    "long": (True, 1000, False),
    "long+focal": (True, 1000, True),
}


def reeval_run(run_dir: Path, scene, device, variants=VARIANTS, log=print) -> dict | None:
    res = json.loads((run_dir / "results.json").read_text())
    gpath = run_dir / "gaussians.pt"
    if "test_cameras" not in res or not gpath.exists():
        return None
    fields = {f.name for f in dataclasses.fields(ExperimentConfig)}
    cfg = ExperimentConfig(**{k: v for k, v in res["config"].items() if k in fields})
    idx = [scene.names.index(n) for n in res["test_views"]]
    cams = res["test_cameras"]
    test = _to_views(scene.images[idx], np.asarray(cams["K"], np.float32), np.asarray(cams["w2c"], np.float32),
                     res["test_views"], device)
    params = {k: v.to(device) for k, v in torch.load(gpath, map_location=device).items()}
    out = {}
    for name, (refine, steps, focal) in variants.items():
        c = dataclasses.replace(cfg, pose_refine_steps=steps or cfg.pose_refine_steps, pose_refine_focal=focal,
                                with_lpips=False, save_renders=False)
        m = evaluate(params, test, c, refine, None)
        out[name] = {"psnr": m["mean"]["psnr"], "ssim": m["mean"]["ssim"], "focal_scale": m["mean"].get("focal_scale"),
                     "per_image": [{k: r.get(k) for k in ("name", "psnr", "ssim", "focal_scale")} for r in m["per_image"]]}
        if log:
            log(f"  {run_dir.parent.name}/{run_dir.name} {name}: PSNR {out[name]['psnr']:.2f}")
    record = {"scene": res["scene"], "run": res["run"], "variants": out,
              "recorded_psnr": res["metrics"]["psnr"], "recorded_psnr_before_refine": res["metrics"].get("psnr_before_refine"),
              "focal_rel_error": res["diagnostics"].get("focal_rel_error")}
    (run_dir / "reeval.json").write_text(json.dumps(record, indent=2))
    return record


def summary_table(records: list[dict]) -> str:
    """Mean over scenes for each run name (seeds stay separate: the run name holds the seed)."""
    groups = {}
    for r in records:
        groups.setdefault(re.sub(r"_seed\d+", "", r["run"]), []).append(r)
    names = list(dict.fromkeys(k for r in records for k in r["variants"]))
    head = ("| Run (all seeds) | Runs | PSNR, no test-pose refinement | PSNR, standard (200 steps) | "
            + " | ".join(f"PSNR, {v}" for v in names) + " | Focal scale found (mean) | Focal error of the estimate (mean) |")
    lines = [head, "|" + "---|" * (len(names) + 6)]
    for run, rs in sorted(groups.items()):
        def avg(vals):
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else None
        cells = [avg([r["variants"].get(v, {}).get("psnr") for r in rs]) for v in names]
        fs = avg([r["variants"].get("long+focal", {}).get("focal_scale") for r in rs])
        fe = avg([r["focal_rel_error"] for r in rs])
        rec = avg([r["recorded_psnr"] for r in rs])
        raw = avg([r.get("recorded_psnr_before_refine") for r in rs])
        lines.append(f"| {run} | {len(rs)} | {'—' if raw is None else f'{raw:.2f}'} | {rec:.2f} | " + " | ".join("—" if c is None else f"{c:.2f}" for c in cells)
                     + f" | {'—' if fs is None else f'{fs:.4f}'} | {'—' if fe is None else f'{fe:.4f}'} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--match", default="", help="regular expression a run name must contain")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1000, help="test-pose refinement steps for the re-scoring")
    p.add_argument("--redo", action="store_true", help="re-score runs that already have a reeval.json")
    p.add_argument("--time-budget-hours", type=float, default=0.0, help="start no new run after this long (0 = no limit)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()
    t0 = time.time()
    device = torch.device(args.device)
    records = []
    for name in scenes_of(args):
        root = Path(args.work_root) / "outputs" / args.dataset / name
        runs = sorted(d for d in root.glob("*") if (d / "results.json").exists() and re.search(args.match, d.name))
        if not runs:
            continue
        scene = None
        for d in runs:
            if (d / "reeval.json").exists() and not args.redo:
                records.append(json.loads((d / "reeval.json").read_text()))
                continue
            if zlib.crc32((name + d.name).encode()) % args.num_shards != args.shard:
                continue
            if args.time_budget_hours and (time.time() - t0) / 3600 >= args.time_budget_hours:
                print(f"time budget reached; rerun to continue ({d} not started)")
                continue
            scene = scene or load_scene(args, name)
            variants = {k: (r, args.steps, f) for k, (r, _, f) in VARIANTS.items()}
            rec = reeval_run(d, scene, device, variants=variants)
            if rec is None:
                print(f"skip {d}: needs gaussians.pt and test_cameras in results.json")
            else:
                records.append(rec)
    if not records:
        raise SystemExit("no run could be re-scored")
    table = summary_table(records)
    Path(args.work_root, "REEVAL.md").write_text("# Re-scored with stronger test-pose refinement\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
