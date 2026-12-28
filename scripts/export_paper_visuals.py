"""Export the raw files the paper's main-text figures need, from the rented machine (added 2026-12-28).

    python scripts/export_paper_visuals.py --work-root ~/mc/runI --data-root data --gt-root ~/mc/dtu_gt \\
        --out ~/mc/paper_visuals [--time-priors]

Renders and surface points exist only on the machine, so this copies a fixed, small set (about 50 MB):

A. DTU, mono prior vs none (higher PSNR, worse geometry). Scene rule, fixed before looking: the scan whose
   mono-prior PSNR gain at 3 views under VGGT poses is the median of the 15 (scan34 in our runs; the script
   recomputes the rule and says so if it differs, and then exports both). For the two runs
   pose-vggt_prior-{none,mono}_3v_seed0: the test view whose PSNR is closest to both runs' scan means (one
   view id for both), its render, rendered depth, ground truth and object mask; geometry_points.npy
   (subsampled to 500k) with each point's distance to the nearest ground-truth point (capped at 20 mm) and
   whether it lies in the observation mask (the points that count for accuracy); and the ground-truth points
   inside the observation mask, subsampled to 200k.
B. Error maps, COLMAP/reference vs honest poses at low and high view counts: the middle test view's render
   for colmap:none:prior and vggt:none (seed 0, test poses refined), plus ground truth, for llff/fern 3v and
   9v, mipnerf360/garden 12v and 24v and mipnerf360/stump 24v (largest gap).
C. Runtime: every run's training time (``stats.train_seconds``) to train_seconds.csv, and with
   ``--time-priors`` the wall time of VGGT and of the monocular depth model on one scene per setting (GPU,
   run only when the GPUs are free).

Writes ``manifest.json`` describing every file.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import add_data_args, load_scene  # noqa: E402

from fewview3d.registry import DATASETS, split_dir  # noqa: E402
from fewview3d.splits import load_split, split_filename  # noqa: E402

DTU_RUN = "pose-vggt_prior-{prior}_3v_seed0"
B_ITEMS = [("llff", "fern", 3), ("llff", "fern", 9), ("mipnerf360", "garden", 12), ("mipnerf360", "garden", 24),
           ("mipnerf360", "stump", 24)]
B_RUNS = {"colmap": "pose-colmap_prior-none_{n}v_seed0_init-prior", "vggt": "pose-vggt_prior-none_{n}v_seed0"}
TIMING = [("llff", "fern", 3), ("llff", "fern", 9), ("mipnerf360", "garden", 12), ("mipnerf360", "garden", 24),
          ("dtu", "scan34", 3), ("dtu", "scan34", 9)]


def res(work: Path, ds: str, scene: str, run: str) -> dict | None:
    p = work / "outputs" / ds / scene / run / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


def ns(a, ds):
    out = argparse.Namespace(**vars(a))
    out.dataset = ds
    return out


def save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def median_gain_scan(work: Path) -> tuple[str | None, list]:
    gains = []
    for s in DATASETS["dtu"]["scenes"]:
        a, b = res(work, "dtu", s, DTU_RUN.format(prior="none")), res(work, "dtu", s, DTU_RUN.format(prior="mono"))
        if a and b:
            gains.append((b["metrics"]["psnr"] - a["metrics"]["psnr"], s))
    gains.sort()
    return (gains[(len(gains) - 1) // 2][1] if gains else None), gains


def export_dtu(a, work: Path, out: Path, scan: str, man: dict) -> None:
    runs = {p: res(work, "dtu", scan, DTU_RUN.format(prior=p)) for p in ("none", "mono")}
    if not all(runs.values()):
        man["A"][scan] = "missing runs"
        return
    per = {p: {r["name"]: r["psnr"] for r in runs[p]["per_image"]} for p in runs}
    means = {p: runs[p]["metrics"]["psnr"] for p in runs}
    view = min(per["none"], key=lambda v: abs(per["none"][v] - means["none"]) + abs(per["mono"].get(v, 1e9) - means["mono"]))
    sc = load_scene(ns(a, "dtu"), scan)
    i = sc.names.index(view)
    d = out / "A_dtu" / scan
    save_png(sc.images[i], d / f"gt_{Path(view).stem}.png")
    mask = sc.extra.get("masks", {}).get(view)
    if mask is not None:
        save_png((mask * 255).astype(np.uint8), d / f"mask_{Path(view).stem}.png")
    entry = {"view": view, "rule_view": "test view closest to both runs' scan-mean PSNR", "runs": {}}
    gt = None
    if a.gt_root:
        from scipy.spatial import cKDTree

        from fewview3d.dtu import load_gt, scan_id
        gt = load_gt(a.gt_root, scan_id(scan))
        obs, BB, Res = gt["ObsMask"], gt["BB"], gt["Res"]

        def in_obs(p):
            g = np.around((p - BB[:1]) / Res).astype(np.int64)
            ok = np.all((g >= 0) & (g < np.array(obs.shape)[None]), axis=1)
            m = np.zeros(len(p), dtype=bool)
            m[ok] = obs[g[ok, 0], g[ok, 1], g[ok, 2]]
            return m

        stl = gt["stl"]
        keep = stl[in_obs(stl)]
        rng = np.random.default_rng(0)
        if len(keep) > 200_000:
            keep = keep[rng.choice(len(keep), 200_000, replace=False)]
        np.save(d / "gt_points_in_obsmask_200k.npy", keep.astype(np.float32))
        tree = cKDTree(stl)
    for p, r in runs.items():
        rd = work / "outputs" / "dtu" / scan / DTU_RUN.format(prior=p)
        stem = Path(view).stem
        for f in (f"{stem}.png", f"{stem}_depth.npy"):
            if (rd / "renders" / f).exists():
                shutil.copy2(rd / "renders" / f, d / f"{p}_{f}")
        info = {"psnr_mean": means[p], "psnr_view": per[p].get(view), "geometry": r.get("geometry")}
        pts_path = rd / "geometry_points.npy"
        if pts_path.exists():
            pts = np.load(pts_path).astype(np.float64)
            rng = np.random.default_rng(1)
            if len(pts) > 500_000:
                pts = pts[rng.choice(len(pts), 500_000, replace=False)]
            np.save(d / f"{p}_geometry_points_500k.npy", pts.astype(np.float32))
            if gt is not None:
                dist, _ = tree.query(pts, k=1, distance_upper_bound=20.0, workers=8)
                np.save(d / f"{p}_dist_to_gt_mm.npy", np.minimum(dist, 20.0).astype(np.float16))
                np.save(d / f"{p}_in_obsmask.npy", in_obs(pts))
        entry["runs"][p] = info
    man["A"][scan] = entry


def export_b(a, work: Path, out: Path, man: dict) -> None:
    for ds, scene, n in B_ITEMS:
        sc = load_scene(ns(a, ds), scene)
        te = load_split(split_dir(work, ds, scene) / split_filename(n), sc.names)["test"]
        i = te[len(te) // 2]
        stem = Path(sc.names[i]).stem
        d = out / "B_error_maps" / f"{ds}_{scene}_{n}v"
        save_png(sc.images[i], d / f"gt_{stem}.png")
        entry = {"view": sc.names[i], "rule": "middle test view"}
        for key, run in B_RUNS.items():
            r = res(work, ds, scene, run.format(n=n))
            src = work / "outputs" / ds / scene / run.format(n=n) / "renders" / f"{stem}.png"
            if src.exists():
                shutil.copy2(src, d / f"{key}_{stem}.png")
            entry[key] = {"run": run.format(n=n), "psnr_mean": r["metrics"]["psnr"] if r else None,
                          "psnr_view": next((x["psnr"] for x in (r or {}).get("per_image", []) if x["name"] == sc.names[i]), None),
                          "render_found": src.exists()}
        man["B"][f"{ds}/{scene}/{n}"] = entry


def train_seconds(work: Path, out: Path) -> int:
    rows = []
    for p in sorted((work / "outputs").glob("*/*/*/results.json")):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        st = r.get("stats", {})
        rows.append(dict(dataset=p.parts[-4], scene=p.parts[-3], run=p.parts[-2], train_seconds=st.get("train_seconds"),
                         n_gaussians=st.get("n_gaussians"), backend=st.get("backend")))
    with open(out / "C_runtime" / "train_seconds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["run"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def time_priors(a, out: Path) -> list[dict]:
    import torch

    from fewview3d.priors.mono_runner import load_pipeline, predict_disparity
    from fewview3d.priors.vggt_runner import run_vggt

    rows, model, pipe = [], None, None
    for ds, scene, n in TIMING:
        sc = load_scene(ns(a, ds), scene)
        tr = load_split(split_dir(a.work_root, ds, scene) / split_filename(n), sc.names)["train"]
        names = [sc.names[i] for i in tr]
        if model is None:
            from vggt.models.vggt import VGGT
            model = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()
            run_vggt(sc.images[tr], names, model=model, device="cuda")  # warm-up
        ts = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.time()
            run_vggt(sc.images[tr], names, model=model, device="cuda")
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
        peak = torch.cuda.max_memory_allocated() / 2**30
        if pipe is None:
            pipe = load_pipeline(device="cuda")
            predict_disparity(pipe, sc.images[tr[0]])
        t0 = time.time()
        for i in tr:
            predict_disparity(pipe, sc.images[i])
        torch.cuda.synchronize()
        rows.append(dict(dataset=ds, scene=scene, views=n, vggt_seconds_median=float(np.median(ts)),
                         vggt_peak_gb=round(peak, 2), mono_seconds_all_views=time.time() - t0,
                         gpu=torch.cuda.get_device_name(0)))
        print(rows[-1], flush=True)
    with open(out / "C_runtime" / "prior_seconds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--gt-root", default=None, help="DTU ground truth (stl*_total.ply, ObsMask*.mat, Plane*.mat)")
    p.add_argument("--out", required=True)
    p.add_argument("--dtu-scan", default="scan34", help="scan for part A (the fixed rule is checked against it)")
    p.add_argument("--time-priors", action="store_true", help="time VGGT and mono depth on one scene per setting (GPU)")
    a = p.parse_args()
    work, out = Path(a.work_root), Path(a.out)
    (out / "C_runtime").mkdir(parents=True, exist_ok=True)
    man = {"A": {}, "B": {}, "C": {}}
    rule_scan, gains = median_gain_scan(work)
    man["A_rule"] = {"rule": "median mono-prior PSNR gain at DTU 3v under VGGT poses", "picked": rule_scan,
                     "gains": [(s, round(g, 3)) for g, s in gains]}
    steps = [(f"A {scan}", lambda scan=scan: export_dtu(a, work, out, scan, man))
             for scan in dict.fromkeys([a.dtu_scan] + ([rule_scan] if rule_scan else []))]
    steps += [("B", lambda: export_b(a, work, out, man)),
              ("C train", lambda: man["C"].__setitem__("train_seconds_rows", train_seconds(work, out)))]
    if a.time_priors:
        steps.append(("C priors", lambda: man["C"].__setitem__("priors", time_priors(a, out))))
    man["errors"] = {}
    for name, fn in steps:  # one failing part must not lose the others
        try:
            fn()
            print(f"{name}: ok", flush=True)
        except Exception as e:  # noqa: BLE001
            man["errors"][name] = f"{type(e).__name__}: {e}"
            print(f"{name}: FAILED {e}", flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=2, default=str))
    print(json.dumps({k: (list(v) if isinstance(v, dict) else v) for k, v in man.items() if k != "A_rule"}, default=str))
    print("rule pick:", rule_scan)


if __name__ == "__main__":
    main()
