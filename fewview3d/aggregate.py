"""Collect results.json files into the tables the paper needs. Pure Python, no pandas."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .registry import SCENE_TYPES

METRICS = ("psnr", "ssim", "lpips")


def collect(outputs_root: str | Path) -> list[dict]:
    """Read every ``outputs/<dataset>/<scene>/<run>/results.json`` into a flat row."""
    rows = []
    for path in sorted(Path(outputs_root).glob("*/*/*/results.json")):
        res = json.loads(path.read_text())
        cfg = res["config"]
        row = {
            "dataset": path.parts[-4],
            "scene": res["scene"],
            "run": path.parts[-2],
            "n_views": cfg["n_views"],
            "pose": cfg["pose_source"],
            "prior": cfg["depth_prior"],
            "seed": cfg["seed"],
            "init": res["diagnostics"].get("init", cfg.get("init")),
            "pose_refined": res.get("pose_refined"),
            "n_gaussians": res["stats"]["n_gaussians"],
            "psnr_before_refine": res["metrics"].get("psnr_before_refine"),
        }
        row["tag"] = row["run"].split(f"seed{cfg['seed']}", 1)[-1].lstrip("_")
        for m in METRICS:
            row[m] = res["metrics"].get(m)
        err = res["diagnostics"].get("train_pose_error")
        row["pose_rot_err_deg"] = err["rot_err_deg_mean"] if err else None
        row["pose_centre_err"] = err["rel_centre_err_mean"] if err else None
        row["focal_rel_error"] = res["diagnostics"].get("focal_rel_error")
        after = res["diagnostics"].get("train_pose_error_after_opt")
        row["pose_rot_err_after_deg"] = after["rot_err_deg_mean"] if after else None
        row["pose_centre_err_after"] = after["rel_centre_err_mean"] if after else None
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: str | Path) -> None:
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _avg(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def seed_mean_std(rows: list[dict], metric: str) -> tuple[float | None, float | None, int]:
    """Average over scenes within each seed, then mean and std across seeds."""
    by_seed = defaultdict(list)
    for r in rows:
        if r[metric] is not None:
            by_seed[r["seed"]].append(r[metric])
    per_seed = [float(np.mean(v)) for v in by_seed.values()]
    if not per_seed:
        return None, None, 0
    return float(np.mean(per_seed)), float(np.std(per_seed)), len(per_seed)


def _fmt(mean, std=None, digits=2):
    if mean is None:
        return "n/a"
    return f"{mean:.{digits}f}" + (f" ± {std:.{digits}f}" if std is not None else "")


def group(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def main_table(rows: list[dict]) -> str:
    """Mean ± std over seeds for every (dataset, views, pose source, prior) cell."""
    lines = ["| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (ds, n, pose, prior), grp in sorted(group(rows, ("dataset", "n_views", "pose", "prior")).items()):
        cells = [_fmt(*seed_mean_std(grp, m)[:2], digits=2 if m == "psnr" else 3) for m in METRICS]
        seeds = seed_mean_std(grp, "psnr")[2]
        lines.append(f"| {ds} | {n} | {pose} | {prior} | " + " | ".join(cells)
                     + f" | {len({r['scene'] for r in grp})} | {seeds} |")
    return "\n".join(lines)


def scene_means(rows: list[dict], metric: str = "psnr") -> dict:
    """{(dataset, n_views, pose, prior, scene): mean over seeds}."""
    return {k: _avg([r[metric] for r in v])
            for k, v in group(rows, ("dataset", "n_views", "pose", "prior", "scene")).items()}


HONEST_MODELS = ("vggt", "da3", "instantsplat")  # honest pose sources (InstantSplat: a published baseline)
MODEL_LABELS = {"vggt": "VGGT", "da3": "DA3", "instantsplat": "InstantSplat"}


def _honest_models(rows) -> list[str]:
    present = {r["pose"] for r in rows}
    return [m for m in HONEST_MODELS if m in present]


def leakage_table(rows: list[dict], metric: str = "psnr") -> str:
    """How much each configuration loses when full-view COLMAP poses are replaced by honest ones."""
    sm = scene_means(rows, metric)
    lines = [f"| Dataset | Views | Depth prior | Honest poses from | {metric.upper()} COLMAP poses "
             f"| {metric.upper()} honest poses | Gap | Scenes |",
             "|---|---|---|---|---|---|---|---|"]
    keys = sorted({(d, n, p) for (d, n, _, p, _) in sm})
    for d, n, prior in keys:
        scenes = sorted({s for (dd, nn, _, pp, s) in sm if (dd, nn, pp) == (d, n, prior)})
        for model in _honest_models(rows):
            pairs = [(sm.get((d, n, "colmap", prior, s)), sm.get((d, n, model, prior, s))) for s in scenes]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                continue
            a, b = np.mean([x for x, _ in pairs]), np.mean([y for _, y in pairs])
            lines.append(f"| {d} | {n} | {prior} | {MODEL_LABELS[model]} | {a:.2f} | {b:.2f} | {a - b:+.2f} "
                         f"| {len(pairs)} |")
    return "\n".join(lines)


def prior_gain_rows(rows: list[dict], metric: str = "psnr") -> list[dict]:
    """Per scene: metric with a prior minus metric without, under the same poses and view count."""
    sm = scene_means(rows, metric)
    out = []
    for (d, n, pose, prior, scene), val in sorted(sm.items()):
        base = sm.get((d, n, pose, "none", scene))
        if prior == "none" or base is None or val is None:
            continue
        out.append({"dataset": d, "n_views": n, "pose": pose, "prior": prior, "scene": scene,
                    "gain": val - base, "types": SCENE_TYPES.get(d, {}).get(scene, [])})
    return out


def scene_type_table(rows: list[dict], metric: str = "psnr") -> str:
    """Average gain of each prior over no prior, broken down by scene type.

    ``hurt`` counts the scenes where adding the prior lowered the metric.
    """
    gains = prior_gain_rows(rows, metric)
    by = defaultdict(list)
    for g in gains:
        for t in g["types"] or ["untagged"]:
            by[(g["dataset"], g["n_views"], g["pose"], g["prior"], t)].append(g["gain"])
    lines = [f"| Dataset | Views | Poses | Depth prior | Scene type | Δ{metric.upper()} vs no prior | Scenes | Hurt |",
             "|---|---|---|---|---|---|---|---|"]
    for (d, n, pose, prior, t), vals in sorted(by.items()):
        lines.append(f"| {d} | {n} | {pose} | {prior} | {t} | {np.mean(vals):+.2f} | {len(vals)} | "
                     f"{sum(v < 0 for v in vals)} |")
    return "\n".join(lines)


def per_scene_table(rows: list[dict], metric: str = "psnr") -> str:
    lines = [f"| Dataset | Views | Poses | Depth prior | Scene | Δ{metric.upper()} vs no prior |", "|---|---|---|---|---|---|"]
    for g in prior_gain_rows(rows, metric):
        lines.append(f"| {g['dataset']} | {g['n_views']} | {g['pose']} | {g['prior']} | {g['scene']} | {g['gain']:+.2f} |")
    return "\n".join(lines)


def pose_error_table(rows: list[dict]) -> str:
    """Accuracy of the honest (estimated) training poses against full-view COLMAP, per scene."""
    lines = ["| Dataset | Views | Model | Scene | Rotation error (deg) | Centre error (rel. to camera spread) |",
             "|---|---|---|---|---|---|"]
    for (d, n, pose, scene), grp in sorted(group([r for r in rows if r["pose"] != "colmap"],
                                                 ("dataset", "n_views", "pose", "scene")).items()):
        rot, cen = _avg([r["pose_rot_err_deg"] for r in grp]), _avg([r["pose_centre_err"] for r in grp])
        if rot is not None:
            lines.append(f"| {d} | {n} | {MODEL_LABELS.get(pose, pose)} | {scene} | {rot:.2f} | {cen:.3f} |")
    return "\n".join(lines)


def leakage_control_table(all_rows: list[dict]) -> str:
    """Separate the pose source from the initialisation and the test-pose refinement.

    Compares, on the scenes where all three exist and without a depth prior:
    COLMAP poses + sparse SfM init, COLMAP poses + the model's point cloud (control run
    ``init-prior``, or ``init-prior_mv-da3`` for DA3), and the model's poses + its point
    cloud. Each with and without test-pose refinement. One block per multi-view model
    (VGGT, DA3), so the second pose estimator can be read against the first.
    """
    lines = ["| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |",
             "|---|---|---|---|---|---|"]
    rows = [r for r in all_rows if r["prior"] == "none"]
    for model in _honest_models(rows):
        lab = MODEL_LABELS[model]
        variants = [("COLMAP poses, SfM init", "colmap", ""),
                    (f"COLMAP poses, {lab} init", "colmap", "init-prior" + ("" if model == "vggt" else f"_mv-{model}")),
                    (f"{lab} poses, {lab} init", model, "")]
        for d, n in sorted({(r["dataset"], r["n_views"]) for r in rows}):
            per = {}
            for label, pose, tag in variants:
                grp = [r for r in rows if (r["dataset"], r["n_views"], r["pose"], r["tag"]) == (d, n, pose, tag)]
                per[label] = {s: grp_s for s, grp_s in group(grp, ("scene",)).items()}
            # The two cells that share the point cloud are required; the SfM-init baseline is shown
            # when it exists on the same scenes (a second-estimator session may not rerun it).
            common = set(per[variants[1][0]]) & set(per[variants[2][0]])
            if not common:
                continue
            for label, _, _ in variants:
                if not common <= set(per[label]):
                    continue
                ref = _avg([_avg([r["psnr"] for r in per[label][s] if r["pose_refined"]]) for s in common])
                raw = _avg([_avg([r["psnr_before_refine"] if r["pose_refined"] else r["psnr"] for r in per[label][s]])
                            for s in common])
                lines.append(f"| {d} | {n} | {label} | {_fmt(ref)} | {_fmt(raw)} | {len(common)} |")
    return "\n".join(lines)


def split_lambda_tag(tag: str) -> tuple[str, float | None]:
    """``init-prior_ld0.2`` -> (``init-prior``, 0.2); a tag without an ``ld`` part -> (tag, None)."""
    parts, lam = [], None
    for part in tag.split("_") if tag else []:
        if part.startswith("ld"):
            try:
                lam = float(part[2:])
                continue
            except ValueError:
                pass
        parts.append(part)
    return "_".join(parts), lam


def depth_weight_table(all_rows: list[dict], default: float = 0.05) -> str:
    """Depth-prior weight ablation: each prior at every lambda_depth that was run.

    Runs at the default weight carry no ``ld`` tag; the others end in ``_ld<value>``.
    Each setting (dataset, views, poses, base tag, prior) is compared on the scenes
    that exist at every weight, so the columns are like for like. ΔPSNR is against
    the same setting without a prior.
    """
    lines = ["| Dataset | Views | Poses | Depth prior | λ_depth | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for r in all_rows:
        base, lam = split_lambda_tag(r.get("tag") or "")
        rows.append({**r, "base_tag": base, "lam": lam if lam is not None else (default if r["prior"] != "none" else None)})
    ablated = {(r["dataset"], r["n_views"], r["pose"], r["base_tag"], r["prior"]) for r in rows
               if r["lam"] is not None and r["lam"] != default}
    order = {p: i for i, p in enumerate(("none", "mono", "vggt", "vggt_conf"))}
    for d, n, pose, base, prior in sorted(ablated, key=lambda k: (k[0], k[1], k[2], k[3], order.get(k[4], 99))):
        sel = [r for r in rows if (r["dataset"], r["n_views"], r["pose"], r["base_tag"], r["prior"]) == (d, n, pose, base, prior)]
        by_lam = group(sel, ("lam",))
        common = set.intersection(*({r["scene"] for r in g} for g in by_lam.values()))
        none = [r for r in rows if (r["dataset"], r["n_views"], r["pose"], r["base_tag"], r["prior"]) == (d, n, pose, base, "none")
                and r["scene"] in common]
        base_scene = {s: _avg([r["psnr"] for r in g]) for (s,), g in group(none, ("scene",)).items()}
        label = pose + (f" ({base})" if base else "")
        for (lam,), g in sorted(by_lam.items()):
            g = [r for r in g if r["scene"] in common]
            cells = [_fmt(*seed_mean_std(g, m)[:2], digits=2 if m == "psnr" else 3) for m in METRICS]
            per = {s: _avg([r["psnr"] for r in gs]) for (s,), gs in group(g, ("scene",)).items()}
            both = [s for s in per if base_scene.get(s) is not None and per[s] is not None]
            delta = f"{_avg([per[s] - base_scene[s] for s in both]):+.2f}" if both else "n/a"
            lines.append(f"| {d} | {n} | {label} | {prior} | {lam:g} | " + " | ".join(cells)
                         + f" | {delta} | {len(common)} | {seed_mean_std(g, 'psnr')[2]} |")
    return "\n".join(lines)


def matched_init_prior_table(all_rows: list[dict]) -> str:
    """Gain of each depth prior when both pose sources start from the same VGGT point cloud.

    Under COLMAP poses the main table starts from sparse SfM points, under VGGT poses from
    the dense VGGT cloud, so their prior gains mix the prior with the initialisation. This
    table uses the control runs (COLMAP poses, ``init-prior``) instead. ΔPSNR is averaged
    over the scenes that have both the prior and the no-prior run.
    """
    variants = [("COLMAP poses, VGGT init", "colmap", "init-prior"), ("VGGT poses, VGGT init", "vggt", "")]
    order = {p: i for i, p in enumerate(("none", "mono", "vggt", "vggt_conf"))}
    lines = ["| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for d, n in sorted({(r["dataset"], r["n_views"]) for r in all_rows}):
        for label, pose, tag in variants:
            sel = [r for r in all_rows if (r["dataset"], r["n_views"], r["pose"], r["tag"]) == (d, n, pose, tag)]
            by_prior = group(sel, ("prior",))
            base = {s: _avg([r["psnr"] for r in g]) for (s,), g in group(by_prior.get(("none",), []), ("scene",)).items()}
            for (prior,), grp in sorted(by_prior.items(), key=lambda kv: order.get(kv[0][0], 99)):
                cells = [_fmt(*seed_mean_std(grp, m)[:2], digits=2 if m == "psnr" else 3) for m in METRICS]
                per = {s: _avg([r["psnr"] for r in g]) for (s,), g in group(grp, ("scene",)).items()}
                common = [s for s in per if s in base and per[s] is not None and base[s] is not None]
                delta = "—" if prior == "none" else (f"{_avg([per[s] - base[s] for s in common]):+.2f}" if common else "n/a")
                lines.append(f"| {d} | {n} | {label} | {prior} | " + " | ".join(cells)
                             + f" | {delta} | {len(per)} | {seed_mean_std(grp, 'psnr')[2]} |")
    return "\n".join(lines)


def training_pose_table(all_rows: list[dict]) -> str:
    """Refining the training poses during optimisation (``poseopt`` runs) vs keeping them fixed.

    Each refined run is compared with the run that differs only in that flag (same pose
    source, initialisation, prior, scene and seed set), on the scenes where both exist.
    "Not refined" is the PSNR before test-pose refinement: the test cameras placed with
    the (refined) training cameras alone. Rotation error is the training cameras' mean
    error against full-view COLMAP, before and after the refinement.
    """
    bases = [("COLMAP poses, VGGT init", "colmap", "init-prior"), ("VGGT poses, VGGT init", "vggt", "")]
    order = {p: i for i, p in enumerate(("none", "mono", "vggt", "vggt_conf"))}
    lines = ["| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | "
             "PSNR, not refined | Rotation error (deg) | Scenes |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def unrefined(r):
        return r["psnr_before_refine"] if r["pose_refined"] else r["psnr"]

    for d, n in sorted({(r["dataset"], r["n_views"]) for r in all_rows}):
        for label, pose, base_tag in bases:
            sel = [r for r in all_rows if (r["dataset"], r["n_views"], r["pose"]) == (d, n, pose)]
            prefix = (base_tag + "_" if base_tag else "") + "poseopt"
            opt_tags = sorted({r["tag"] for r in sel if r["tag"] == prefix or r["tag"].startswith(prefix + "-")})
            for prior in sorted({r["prior"] for r in sel}, key=lambda p: order.get(p, 99)):
                fixed = group([r for r in sel if r["prior"] == prior and r["tag"] == base_tag], ("scene",))
                opts = {t: group([r for r in sel if r["prior"] == prior and r["tag"] == t], ("scene",)) for t in opt_tags}
                opts = {t: g for t, g in opts.items() if g}
                common = sorted(set(fixed).intersection(*opts.values())) if opts else []
                if not common:
                    continue
                variants = [("fixed", fixed)] + [
                    ("refined" + (f" (lr {t.split('poseopt-lr', 1)[1]})" if "poseopt-lr" in t else ""), g)
                    for t, g in opts.items()]
                base_psnr = None
                for name, g in variants:
                    ref = _avg([_avg([r["psnr"] for r in g[s]]) for s in common])
                    raw = _avg([_avg([unrefined(r) for r in g[s]]) for s in common])
                    key = "pose_rot_err_deg" if name == "fixed" else "pose_rot_err_after_deg"
                    rot = _avg([_avg([r[key] for r in g[s]]) for s in common])
                    if name == "fixed":
                        base_psnr, delta = ref, "—"
                    else:
                        delta = f"{ref - base_psnr:+.2f}" if ref is not None and base_psnr is not None else "n/a"
                    lines.append(f"| {d} | {n} | {label} | {prior} | {name} | {_fmt(ref)} | {delta} | {_fmt(raw)} "
                                 f"| {'—' if rot is None else f'{rot:.2f}'} | {len(common)} |")
    return "\n".join(lines)


def report(rows: list[dict]) -> str:
    all_rows = rows
    rows = [r for r in rows if not r.get("tag")]  # ablation runs are tabulated separately
    parts = [
        "# Results", f"{len(rows)} runs.",
        "## Main table", main_table(rows),
        "## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)", leakage_table(rows),
        "## Pose leakage controls: pose source vs initialisation vs refinement", leakage_control_table(all_rows),
        "## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)",
        matched_init_prior_table(all_rows),
        "## Refining the training poses during optimisation", training_pose_table(all_rows),
        "## Depth-prior weight (λ_depth) ablation", depth_weight_table(all_rows),
        "## Where does a prior help or hurt? (by scene type)", scene_type_table(rows),
        "## Per-scene gain of each prior", per_scene_table(rows),
        "## Honest pose accuracy (estimated training poses vs full-view COLMAP)", pose_error_table(rows),
    ]
    return "\n\n".join(parts) + "\n"
