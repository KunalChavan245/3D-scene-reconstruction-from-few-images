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
        row["noise_rot"] = cfg.get("pose_noise_rot_deg", 0.0)
        row["noise_trans"] = cfg.get("pose_noise_trans", 0.0)
        row["noise_focal"] = cfg.get("pose_noise_focal", 0.0)
        row["method"] = res.get("method", "ours")
        geo = res.get("geometry") or {}
        row["chamfer"] = geo.get("chamfer")
        row["accuracy"] = geo.get("accuracy")
        row["completeness"] = geo.get("completeness")
        row["geo_plane"] = geo.get("plane", True)
        row["psnr_full"] = res["metrics"].get("psnr_full")
        for k in ("heldout", "seen", "none"):
            for m in METRICS:
                row[f"{m}_split_{k}"] = res["metrics"].get(f"{m}_split_{k}")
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


HONEST_MODELS = ("vggt", "da3", "mast3r", "colmaptrain", "instantsplat", "anysplat")  # honest pose sources (InstantSplat, AnySplat: published baselines)
MODEL_LABELS = {"vggt": "VGGT", "da3": "DA3", "mast3r": "MASt3R", "colmaptrain": "COLMAP (training views)", "instantsplat": "InstantSplat", "anysplat": "AnySplat"}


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


def consistency_table(all_rows: list[dict]) -> str:
    """Pose-geometry consistency test (part ``why``), paired by scene and seed.

    For each noise level, the cost of the noise (Δ vs exact poses) when the VGGT init stays aligned to the
    exact cameras (``init via model``, as in the noise part) and when it is unprojected through the noisy
    training cameras (``init via train``, each against its own zero-noise control). Reverse case: VGGT poses
    with an init unprojected through the exact COLMAP cameras, against VGGT poses with VGGT's own init.
    """
    lines = ["| Dataset | Views | Case | PSNR | Δ, refined | Δ, not refined | Pairs |", "|---|---|---|---|---|---|---|"]

    def unrefined(r):
        return r["psnr_before_refine"] if r["pose_refined"] else r["psnr"]

    rows = [r for r in all_rows if r["prior"] == "none" and r.get("method", "ours") in ("ours", None)]
    idx = {(r["dataset"], r["n_views"], r["pose"], r["tag"], r["scene"], r["seed"]): r for r in rows}

    def delta(d, n, pose_a, tag_a, pose_b, tag_b):
        # only the (scene, seed) pairs the consistency runs have, so every row compares the same runs
        keep = {(r["scene"], r["seed"]) for r in rows if (r["dataset"], r["n_views"]) == (d, n) and "initvia-" in r["tag"]}
        pairs = [(idx[(d, n, pose_a, tag_a, s, k)], b) for (dd, nn, pb, tb, s, k), b in idx.items()
                 if (dd, nn, pb, tb) == (d, n, pose_b, tag_b) and (d, n, pose_a, tag_a, s, k) in idx and (s, k) in keep]
        if not pairs:
            return None
        return (_avg([b["psnr"] for _, b in pairs]), _avg([b["psnr"] - a["psnr"] for a, b in pairs]),
                _avg([unrefined(b) - unrefined(a) for a, b in pairs]), len(pairs))

    settings = sorted({(r["dataset"], r["n_views"]) for r in rows if "initvia-" in (r["tag"] or "")})
    for d, n in settings:
        levels = sorted({r["tag"].replace("init-prior_", "").replace("_initvia-train", "") for r in rows
                         if (r["dataset"], r["n_views"]) == (d, n) and r["tag"].endswith("_initvia-train") and "noise-" in r["tag"]})
        cases = []
        for lv in levels:
            cases.append((f"{lv.replace('noise-', 'noise ')}, init via model (aligned to exact poses)",
                          ("colmap", "init-prior"), ("colmap", f"init-prior_{lv}")))
            cases.append((f"{lv.replace('noise-', 'noise ')}, init via noisy training cameras",
                          ("colmap", "init-prior_initvia-train"), ("colmap", f"init-prior_{lv}_initvia-train")))
        cases.append(("control: exact poses, init via exact cameras vs via model", ("colmap", "init-prior"),
                      ("colmap", "init-prior_initvia-train")))
        cases.append(("reverse: VGGT poses, init via exact COLMAP cameras vs VGGT's own", ("vggt", ""), ("vggt", "initvia-colmap")))
        cases.append(("reference: VGGT poses (own init) vs exact poses (init via model)", ("colmap", "init-prior"), ("vggt", "")))
        for label, (pa, ta), (pb, tb) in cases:
            r = delta(d, n, pa, ta, pb, tb)
            if r:
                lines.append(f"| {d} | {n} | {label} | {_fmt(r[0])} | {r[1]:+.2f} | {r[2]:+.2f} | {r[3]} |")
    return "\n".join(lines)


def perturbation_table(all_rows: list[dict]) -> str:
    """Controlled pose perturbation: COLMAP poses + VGGT init with known training-pose errors.

    Every perturbed setting is compared with the unperturbed control (``init-prior``) on the scenes
    where both exist. The honest VGGT row (no perturbation; its error is whatever VGGT made) is shown
    for reference, so a reader can see which known error size reproduces the honest-pose cost.
    Rotation and centre errors are measured after Sim(3) alignment, like the honest poses' errors.
    """
    lines = ["| Dataset | Views | Training poses | Rotation error (deg) | Centre error | Focal error | "
             "PSNR, test poses refined | Δ vs exact poses | PSNR, not refined | Δ vs exact poses | Scenes |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]

    def unrefined(r):
        return r["psnr_before_refine"] if r["pose_refined"] else r["psnr"]

    rows = [r for r in all_rows if r["prior"] == "none"]
    for d, n in sorted({(r["dataset"], r["n_views"]) for r in rows if "noise-" in (r["tag"] or "")}):
        sel = [r for r in rows if (r["dataset"], r["n_views"]) == (d, n)]
        base = group([r for r in sel if r["pose"] == "colmap" and r["tag"] == "init-prior"], ("scene",))
        if not base:
            continue
        variants = []
        for tag in sorted({r["tag"] for r in sel if r["pose"] == "colmap" and "noise-" in r["tag"] and "initvia-" not in r["tag"]},
                          key=lambda t: (("poseopt" in t), t)):
            label = tag.replace("init-prior_", "").replace("noise-", "noise ").replace("_poseopt", ", refined during training").replace("-corr", ", correlated")
            variants.append((label, group([r for r in sel if r["pose"] == "colmap" and r["tag"] == tag], ("scene",)), True))
        honest = group([r for r in sel if r["pose"] == "vggt" and r["tag"] == ""], ("scene",))
        if honest:
            variants.append(("honest VGGT poses (reference)", honest, False))
        b_ref = {s: _avg([r["psnr"] for r in g]) for (s,), g in base.items()}
        b_raw = {s: _avg([unrefined(r) for r in g]) for (s,), g in base.items()}
        lines.append(f"| {d} | {n} | exact (COLMAP) | 0.00 | 0.000 | 0.000 | {_fmt(_avg(b_ref.values()))} | — "
                     f"| {_fmt(_avg(b_raw.values()))} | — | {len(base)} |")
        for label, g, _ in variants:
            common = [s for (s,) in g if (s,) in base]
            if not common:
                continue
            ref = _avg([_avg([r["psnr"] for r in g[(s,)]]) for s in common])
            raw = _avg([_avg([unrefined(r) for r in g[(s,)]]) for s in common])
            ref0 = _avg([b_ref[s] for s in common])
            raw0 = _avg([b_raw[s] for s in common])
            key_r = "pose_rot_err_after_deg" if "refined during" in label else "pose_rot_err_deg"
            key_c = "pose_centre_err_after" if "refined during" in label else "pose_centre_err"
            rot = _avg([_avg([r[key_r] for r in g[(s,)]]) for s in common])
            cen = _avg([_avg([r[key_c] for r in g[(s,)]]) for s in common])
            foc = _avg([_avg([r["focal_rel_error"] for r in g[(s,)]]) for s in common])
            f = lambda v, k=2: "—" if v is None else f"{v:.{k}f}"  # noqa: E731
            lines.append(f"| {d} | {n} | {label} | {f(rot)} | {f(cen, 3)} | {f(foc, 3)} | {_fmt(ref)} | {ref - ref0:+.2f} "
                         f"| {_fmt(raw)} | {raw - raw0:+.2f} | {len(common)} |")
    return "\n".join(lines)


def setting_label(r: dict) -> str:
    """Human-readable run setting: method, pose source, prior and tag."""
    pose = {"colmap": "reference poses", "vggt": "VGGT poses", "da3": "DA3 poses", "mast3r": "MASt3R poses", "colmaptrain": "COLMAP-train poses"}.get(r["pose"], r["pose"])
    tag = (r.get("tag") or "").replace("init-prior", "VGGT init").replace("_", ", ")
    tag = tag.replace("poseopt", "train-pose refinement").replace("method-", "method ")
    parts = [pose, f"prior {r['prior']}"] + ([tag] if tag else [])
    return ", ".join(parts)


def geometry_table(all_rows: list[dict]) -> str:
    """DTU: masked image metrics next to the Chamfer distance, so the two rankings can be compared.

    One row per (views, setting); means over the scans that have both numbers. Lower Chamfer is better.
    Geometry means use only scans with the official table plane (13 of 15: the official data has none for
    scans 8 and 82); their plane-free scores stay in results.json. "Geo scans" counts the scans averaged.
    """
    lines = ["| Views | Setting | PSNR (masked) ↑ | SSIM ↑ | LPIPS ↓ | PSNR (full image) | Accuracy (mm) ↓ "
             "| Completeness (mm) ↓ | Chamfer (mm) ↓ | Scans | Geo scans |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [r for r in all_rows if r["dataset"] == "dtu"]
    for (n, label), grp in sorted(group([{**r, "label": setting_label(r)} for r in rows], ("n_views", "label")).items()):
        f = lambda k, d=2: _fmt(_avg([r[k] for r in grp]), digits=d)  # noqa: E731
        scored = [r for r in grp if r["chamfer"] is not None and r.get("geo_plane", True)]
        g = lambda k: _fmt(_avg([r[k] for r in scored])) if scored else "n/a"  # noqa: E731
        lines.append(f"| {n} | {label} | {f('psnr')} | {f('ssim', 3)} | {f('lpips', 3)} | {f('psnr_full')} | "
                     f"{g('accuracy')} | {g('completeness')} | {g('chamfer')} | {len({r['scene'] for r in grp})} "
                     f"| {len({r['scene'] for r in scored})} |")
    return "\n".join(lines)


def method_table(all_rows: list[dict]) -> str:
    """Other reconstruction methods (tag ``method-<name>``) next to our pipeline, per pose source.

    Each method is compared with our run that shares pose source, initialisation and view count
    (COLMAP poses: the ``init-prior`` control; VGGT poses: the plain honest run), on common scenes.
    The honest-pose gap is reference/COLMAP minus VGGT for the same method.
    """
    lines = ["| Dataset | Views | Method | PSNR COLMAP poses | PSNR VGGT poses | Honest-pose gap | "
             "PSNR COLMAP, not refined | PSNR VGGT, not refined | Gap, not refined | Scenes |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def unrefined(r):
        return r["psnr_before_refine"] if r["pose_refined"] else r["psnr"]

    rows = [r for r in all_rows if r["prior"] == "none"]
    methods = sorted({r["tag"].split("method-", 1)[1].split("_")[0] for r in rows if "method-" in (r["tag"] or "")})
    for d, n in sorted({(r["dataset"], r["n_views"]) for r in rows if "method-" in (r["tag"] or "")}):
        for m in ["ours"] + methods:
            if m == "ours":
                col = [r for r in rows if (r["dataset"], r["n_views"], r["pose"], r["tag"]) == (d, n, "colmap", "init-prior")]
                vg = [r for r in rows if (r["dataset"], r["n_views"], r["pose"], r["tag"]) == (d, n, "vggt", "")]
            else:
                col = [r for r in rows if (r["dataset"], r["n_views"], r["pose"]) == (d, n, "colmap")
                       and r["tag"] in (f"init-prior_method-{m}", f"method-{m}")]
                vg = [r for r in rows if (r["dataset"], r["n_views"], r["pose"], r["tag"]) == (d, n, "vggt", f"method-{m}")]
            gc, gv = group(col, ("scene",)), group(vg, ("scene",))
            common = sorted(set(gc) & set(gv))
            if not common:
                continue
            a = _avg([_avg([r["psnr"] for r in gc[s]]) for s in common])
            b = _avg([_avg([r["psnr"] for r in gv[s]]) for s in common])
            a0 = _avg([_avg([unrefined(r) for r in gc[s]]) for s in common])
            b0 = _avg([_avg([unrefined(r) for r in gv[s]]) for s in common])
            name = "ours (3DGS, gsplat)" if m == "ours" else m.upper()
            lines.append(f"| {d} | {n} | {name} | {_fmt(a)} | {_fmt(b)} | {a - b:+.2f} | {_fmt(a0)} | {_fmt(b0)} "
                         f"| {a0 - b0:+.2f} | {len(common)} |")
    return "\n".join(lines)


def split_audit_table(all_rows: list[dict]) -> str:
    """Split-image audit of test-pose refinement (see experiment.split_image_audit).

    Per setting: the score of a test half when the camera was refined on the whole image (seen, the
    standard protocol), on the other half only (held-out), or not refined (none). "Inflation" =
    seen - held-out: how much of the refined score comes from fitting the scored pixels themselves.
    """
    lines = ["| Dataset | Views | Setting | PSNR seen | PSNR held-out | PSNR none | Inflation (dB) | "
             "Refinement gain kept | SSIM seen | SSIM held-out | Scenes |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [{**r, "label": setting_label(r)} for r in all_rows if r.get("psnr_split_heldout") is not None]
    for (d, n, label), grp in sorted(group(rows, ("dataset", "n_views", "label")).items()):
        seen, held, none = (_avg([r[f"psnr_split_{k}"] for r in grp]) for k in ("seen", "heldout", "none"))
        # a share of the gain only means something when refinement gained something (0.25 dB floor)
        kept = (held - none) / (seen - none) if seen - none > 0.25 else None
        lines.append(f"| {d} | {n} | {label} | {seen:.2f} | {held:.2f} | {none:.2f} | {seen - held:+.2f} | "
                     f"{'n/a (gain < 0.25 dB)' if kept is None else f'{kept:.0%}'} | {_fmt(_avg([r['ssim_split_seen'] for r in grp]), digits=3)} | "
                     f"{_fmt(_avg([r['ssim_split_heldout'] for r in grp]), digits=3)} | {len({r['scene'] for r in grp})} |")
    return "\n".join(lines)


def confidence_control_table(all_rows: list[dict]) -> str:
    """Confidence-weighting diagnostic: the VGGT depth loss with confidence weights, the same weights
    inverted or spatially shuffled (same mean / same values), and no weights, on common scenes."""
    lines = ["| Dataset | Views | Poses | Depth-loss weights | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Δ PSNR vs unweighted | Scenes | Seeds |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    variants = [("unweighted (vggt)", "vggt", ""), ("confidence (vggt_conf)", "vggt_conf", ""),
                ("confidence inverted", "vggt_conf", "conf-soft_inverted"),
                ("confidence shuffled", "vggt_conf", "conf-soft_shuffled")]
    for d, n, pose in sorted({(r["dataset"], r["n_views"], r["pose"]) for r in all_rows if "conf-soft" in (r["tag"] or "")}):
        base_tag = "init-prior" if pose == "colmap" else ""
        sel = {}
        for label, prior, tag in variants:
            full = "_".join(t for t in (base_tag, tag) if t)
            sel[label] = group([r for r in all_rows if (r["dataset"], r["n_views"], r["pose"], r["prior"], r["tag"])
                                == (d, n, pose, prior, full)], ("scene",))
        common = set.intersection(*(set(g) for g in sel.values())) if all(sel.values()) else set()
        if not common:
            continue
        base = _avg([_avg([r["psnr"] for r in sel[variants[0][0]][s]]) for s in common])
        for label, _, _ in variants:
            g = [r for s in common for r in sel[label][s]]
            cells = [_fmt(*seed_mean_std(g, m)[:2], digits=2 if m == "psnr" else 3) for m in METRICS]
            mean = _avg([_avg([r["psnr"] for r in sel[label][s]]) for s in common])
            lines.append(f"| {d} | {n} | {pose} | {label} | " + " | ".join(cells)
                         + f" | {mean - base:+.2f} | {len(common)} | {seed_mean_std(g, 'psnr')[2]} |")
    return "\n".join(lines)


def recipe_table(all_rows: list[dict]) -> str:
    """The honest baseline recipe (tag ``recipe``-style runs: VGGT poses + VGGT init + training-pose
    refinement + unweighted VGGT depth at a fixed weight) against plain honest and leaky runs."""
    lines = ["| Dataset | Views | Setting | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR not refined | Scenes | Seeds |",
             "|---|---|---|---|---|---|---|---|---|"]

    def unrefined(r):
        return r["psnr_before_refine"] if r["pose_refined"] else r["psnr"]

    recipe = [r for r in all_rows if r["pose"] == "vggt" and r["prior"] == "vggt" and "poseopt" in (r["tag"] or "")
              and "ld" in (r["tag"] or "")]
    for d, n in sorted({(r["dataset"], r["n_views"]) for r in recipe}):
        scenes = {r["scene"] for r in recipe if (r["dataset"], r["n_views"]) == (d, n)}
        cand = [("honest recipe (VGGT poses+init, train-pose refinement, VGGT depth)", recipe),
                ("honest plain (VGGT poses+init)", [r for r in all_rows if r["pose"] == "vggt" and r["prior"] == "none" and r["tag"] == ""]),
                ("leaky (COLMAP/reference poses, VGGT init)", [r for r in all_rows if r["pose"] == "colmap" and r["prior"] == "none" and r["tag"] == "init-prior"]),
                ("leaky (COLMAP poses, SfM init)", [r for r in all_rows if r["pose"] == "colmap" and r["prior"] == "none" and r["tag"] == ""])]
        for label, pool in cand:
            g = [r for r in pool if (r["dataset"], r["n_views"]) == (d, n) and r["scene"] in scenes]
            if not g:
                continue
            cells = [_fmt(*seed_mean_std(g, m)[:2], digits=2 if m == "psnr" else 3) for m in METRICS]
            lines.append(f"| {d} | {n} | {label} | " + " | ".join(cells) + f" | {_fmt(_avg([unrefined(r) for r in g]))} "
                         f"| {len({r['scene'] for r in g})} | {seed_mean_std(g, 'psnr')[2]} |")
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
        "## Controlled pose perturbation (COLMAP poses + VGGT init, known training-pose errors)", perturbation_table(all_rows),
        "## Why do VGGT's pose errors cost less? Pose-geometry consistency test", consistency_table(all_rows),
        "## Other reconstruction methods under both pose sources", method_table(all_rows),
        "## Split-image audit of test-pose refinement", split_audit_table(all_rows),
        "## Confidence-weighting diagnostic (inverted / shuffled weights at the same mean)", confidence_control_table(all_rows),
        "## Honest baseline recipe (settings fixed before the run)", recipe_table(all_rows),
        "## DTU: image quality and geometry (reference poses = robot-arm calibration)", geometry_table(all_rows),
        "## Where does a prior help or hurt? (by scene type)", scene_type_table(rows),
        "## Per-scene gain of each prior", per_scene_table(rows),
        "## Honest pose accuracy (estimated training poses vs full-view COLMAP)", pose_error_table(rows),
    ]
    return "\n\n".join(parts) + "\n"
