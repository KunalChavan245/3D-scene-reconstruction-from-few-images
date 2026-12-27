"""Charts from a RESULTS.md written by aggregate.py (no GPU, no run outputs needed).

    python scripts/plot_results.py results/RESULTS.md --out docs/results/figures --prefix llff_3v

Writes up to four PNGs (a chart whose table is missing is skipped):
  <prefix>_priors_psnr.png   PSNR (mean ± std over seeds) for every depth prior, one series per
                             pose/initialisation setting
  <prefix>_controls.png      the pose-leakage controls, PSNR with and without test-pose refinement
  <prefix>_pose_error.png    VGGT training-pose rotation error per scene
  <prefix>_poseopt.png       PSNR with the training poses fixed vs refined during optimisation

A RESULTS.md that holds several view counts (e.g. LLFF 6 and 9 views) needs --views to pick one.

Only rows present in RESULTS.md are drawn; nothing is interpolated.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

PRIORS = ["none", "mono", "vggt", "vggt_conf"]
PRIOR_LABELS = {"none": "no prior", "mono": "mono depth\n(Depth Anything V2)", "vggt": "VGGT depth",
                "vggt_conf": "VGGT depth,\nconfidence-weighted"}
SETTINGS = ["COLMAP poses, SfM init", "COLMAP poses, VGGT init", "VGGT poses, VGGT init"]
# Validated categorical slots 1-3 of the reference palette (light surface).
COLORS = {"series1": "#257de0", "series2": "#f47230", "series3": "#00b894"}
SETTING_COLORS = dict(zip(SETTINGS, COLORS.values()))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def tables(md: str) -> dict[str, list[list[str]]]:
    """{section heading: rows (cells as strings, header and separator removed)}."""
    out, current = {}, None
    for line in md.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            out[current] = []
        elif current and line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
            out[current].append([c.strip() for c in line.strip().strip("|").split("|")])
    return {k: v[1:] for k, v in out.items() if v}  # drop the header row


VIEWS: str | None = None  # set by --views: keep only rows of this view count


def section(tabs: dict, prefix: str) -> list[list[str]]:
    for k, v in tabs.items():
        if k.startswith(prefix):
            return [r for r in v if VIEWS is None or (len(r) > 1 and r[1] == VIEWS)]
    return []


def mean_std(cell: str) -> tuple[float | None, float | None]:
    m = re.match(r"^\s*([-+]?\d+\.?\d*)(?:\s*±\s*(\d+\.?\d*))?", cell)
    return (float(m.group(1)), float(m.group(2)) if m.group(2) else None) if m else (None, None)


def prior_points(tabs: dict) -> dict[tuple[str, str], tuple[float, float | None]]:
    """{(setting, prior): (psnr mean, std)} from the main table and the matched-initialisation table."""
    pts = {}
    for row in section(tabs, "Main table"):
        _, _, pose, prior, psnr = row[:5]
        if pose == "colmap":
            pts[("COLMAP poses, SfM init", prior)] = mean_std(psnr)
        elif pose == "vggt":
            pts[("VGGT poses, VGGT init", prior)] = mean_std(psnr)
        elif pose == "da3":
            pts[("DA3 poses, DA3 init", prior)] = mean_std(psnr)
    for row in section(tabs, "Depth priors with matched initialisation"):
        _, _, setting, prior, psnr = row[:5]
        pts[(setting, prior)] = mean_std(psnr)
    return {k: v for k, v in pts.items() if v[0] is not None}


def _style(ax, ylabel):
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, length=0)


def plot_priors(pts, title, path):
    import matplotlib.pyplot as plt

    settings = [s for s in SETTINGS if any((s, p) in pts for p in PRIORS)]
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=200)
    off = {s: (i - (len(settings) - 1) / 2) * 0.22 for i, s in enumerate(settings)}
    for s in settings:
        xs, ys, es = [], [], []
        for j, p in enumerate(PRIORS):
            if (s, p) in pts:
                m, sd = pts[(s, p)]
                xs.append(j + off[s]); ys.append(m); es.append(sd or 0.0)
        ax.errorbar(xs, ys, yerr=es, fmt="o", ms=8, color=SETTING_COLORS[s], ecolor=SETTING_COLORS[s],
                    elinewidth=2, capsize=0, markeredgecolor="white", markeredgewidth=2, label=s, zorder=3)
    for j, p in enumerate(PRIORS):  # mark cells that were not run, at the height of the others
        present = [pts[(s, p)][0] for s in settings if (s, p) in pts]
        for s in settings:
            if (s, p) not in pts and present:
                ax.annotate("not run", (j + off[s], sum(present) / len(present)), color=SETTING_COLORS[s],
                            fontsize=7, ha="center", va="center", rotation=90)
    ax.set_xticks(range(len(PRIORS)), [PRIOR_LABELS[p] for p in PRIORS], color=TEXT)
    _style(ax, "PSNR (dB), mean ± std over 3 seeds")
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_controls(tabs, title, path):
    import matplotlib.pyplot as plt

    rows = section(tabs, "Pose leakage controls")
    if not rows:
        return False
    seen = set()  # with several honest models, the COLMAP + SfM baseline repeats in each block
    rows = [r for r in rows if not (r[2] in seen or seen.add(r[2]))]
    labels = [r[2] for r in rows]
    ref = [mean_std(r[3])[0] for r in rows]
    raw = [mean_std(r[4])[0] for r in rows]
    fig, ax = plt.subplots(figsize=(8.4, 3.0), dpi=200)
    ys = list(range(len(rows)))[::-1]
    for y, a, b in zip(ys, raw, ref):
        ax.plot([a, b], [y, y], color="#bbbbbb", linewidth=2, zorder=1)
    ax.scatter(raw, ys, s=80, color=COLORS["series2"], edgecolor="white", linewidth=2, zorder=3,
               label="test poses not refined")
    ax.scatter(ref, ys, s=80, color=COLORS["series1"], edgecolor="white", linewidth=2, zorder=3,
               label="test poses refined")
    for y, a, b in zip(ys, raw, ref):
        ax.annotate(f"{b:.2f}", (b, y), xytext=(0, 9), textcoords="offset points", ha="center",
                    color=TEXT, fontsize=8)
        ax.annotate(f"{a:.2f}", (a, y), xytext=(0, -15), textcoords="offset points", ha="center",
                    color=TEXT2, fontsize=8)
    ax.set_yticks(ys, labels, color=TEXT)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2, length=0)
    ax.set_xlabel("PSNR (dB), no depth prior, mean over scenes and seeds", color=TEXT2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=9,
              labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def plot_pose_error(tabs, title, path, model="VGGT"):
    import matplotlib.pyplot as plt

    rows = section(tabs, "Honest pose accuracy")
    if rows and len(rows[0]) >= 6:  # newer tables carry a Model column (VGGT, DA3)
        rows = [[r[0], r[1], *r[3:]] for r in rows if r[2] == model]
    elif model != "VGGT":
        rows = []
    if not rows:
        return False
    scenes = [r[2] for r in rows]
    rot = [float(r[3]) for r in rows]
    fig, ax = plt.subplots(figsize=(8.4, 3.2), dpi=200)
    bars = ax.bar(scenes, rot, width=0.6, color=COLORS["series1"], zorder=3)
    for b, v in zip(bars, rot):
        ax.annotate(f"{v:.2f}°", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", color=TEXT, fontsize=8)
    ax.set_ylim(0, max(rot) * 1.18)
    _style(ax, "rotation error (deg)")
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def plot_poseopt(tabs, title, path):
    import matplotlib.pyplot as plt

    rows = section(tabs, "Refining the training poses")
    pairs = {}  # (setting, prior) -> {"fixed": psnr, "refined": psnr}
    for r in rows:
        setting, prior, variant, psnr = r[2], r[3], r[4], mean_std(r[5])[0]
        if variant in ("fixed", "refined") and psnr is not None:
            pairs.setdefault((setting, prior), {})[variant] = psnr
    pairs = {k: v for k, v in pairs.items() if len(v) == 2}
    if not pairs:
        return False
    keys = sorted(pairs, key=lambda k: (SETTINGS.index(k[0]) if k[0] in SETTINGS else 99,
                                        PRIORS.index(k[1]) if k[1] in PRIORS else 99))
    labels = [f"{s.split(',')[0]}, {PRIOR_LABELS.get(p, p).split(chr(10))[0]}" for s, p in keys]
    fixed = [pairs[k]["fixed"] for k in keys]
    refined = [pairs[k]["refined"] for k in keys]
    fig, ax = plt.subplots(figsize=(8.4, 1.0 + 0.6 * len(keys)), dpi=200)
    ys = list(range(len(keys)))[::-1]
    for y, a, b in zip(ys, fixed, refined):
        ax.plot([a, b], [y, y], color="#bbbbbb", linewidth=2, zorder=1)
    ax.scatter(fixed, ys, s=80, color=COLORS["series2"], edgecolor="white", linewidth=2, zorder=3,
               label="training poses fixed")
    ax.scatter(refined, ys, s=80, color=COLORS["series1"], edgecolor="white", linewidth=2, zorder=3,
               label="training poses refined during optimisation")
    for y, a, b in zip(ys, fixed, refined):
        hi, lo = (b, a) if b >= a else (a, b)
        ax.annotate(f"{hi:.2f}", (hi, y), xytext=(14, -3), textcoords="offset points", ha="left", color=TEXT, fontsize=8)
        ax.annotate(f"{lo:.2f}", (lo, y), xytext=(-14, -3), textcoords="offset points", ha="right", color=TEXT2,
                    fontsize=8)
    lo, hi = min(fixed + refined), max(fixed + refined)
    pad = max(hi - lo, 0.5) * 0.25
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_yticks(ys, labels, color=TEXT)
    ax.set_ylim(-0.7, len(keys) - 0.3)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT2, length=0)
    ax.set_xlabel("PSNR (dB), test poses refined, mean over scenes and seeds", color=TEXT2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11, pad=24)
    # legend between the title and the plot, so it never runs into the axis label however few rows
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=9, labelcolor=TEXT,
              borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_lambda(tabs, title, path):
    """PSNR (and SSIM) against λ_depth from the "Depth-prior weight" table, one line per prior."""
    rows = section(tabs, "Depth-prior weight")
    lines: dict[str, list[tuple[float, float, float | None, float]]] = {}
    for r in rows:
        if len(r) < 8:
            continue
        m, sd = mean_std(r[5])
        ss = mean_std(r[6])[0]
        if m is None or ss is None:
            continue
        lines.setdefault(f"{ {'vggt': 'VGGT', 'da3': 'DA3', 'colmap': 'COLMAP'}.get(r[2], r[2])} poses, {PRIOR_LABELS.get(r[3], r[3]).replace(chr(10), ' ')}", []).append(
            (float(r[4]), m, sd, ss))
    if not lines:
        return False
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=200)
    for (name, pts), col in zip(sorted(lines.items()), COLORS.values()):
        pts.sort()
        xs = [p[0] for p in pts]
        axes[0].errorbar(xs, [p[1] for p in pts], yerr=[p[2] or 0.0 for p in pts], fmt="-o", ms=6, color=col,
                         elinewidth=2, capsize=0, markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=3)
        axes[1].plot(xs, [p[3] for p in pts], "-o", ms=6, color=col, markeredgecolor="white",
                     markeredgewidth=1.5, label=name, zorder=3)
        for ax, k in ((axes[0], 1), (axes[1], 3)):
            ax.annotate(f"{pts[-1][k]:.2f}" if k == 1 else f"{pts[-1][k]:.3f}", (xs[-1], pts[-1][k]),
                        xytext=(6, 0), textcoords="offset points", va="center", color=col, fontsize=8)
    for ax, lab in ((axes[0], "PSNR (dB)"), (axes[1], "SSIM")):
        ax.set_xscale("log", base=2)
        allx = sorted({p[0] for v in lines.values() for p in v})
        ax.set_xticks(allx, [f"{v:g}" for v in allx], color=TEXT)
        ax.minorticks_off()
        ax.set_xlabel("λ_depth (log scale; default 0.05)", color=TEXT2)
        _style(ax, lab)
    axes[0].legend(frameon=False, loc="lower right", fontsize=9, labelcolor=TEXT)
    fig.suptitle(title, color=TEXT, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def main():
    global VIEWS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_md")
    p.add_argument("--out", default="results/figures")
    p.add_argument("--prefix", default="results")
    p.add_argument("--label", default="", help="dataset and views for the titles, e.g. 'LLFF, 3 views'")
    p.add_argument("--views", type=int, default=None, help="only rows with this view count")
    args = p.parse_args()
    VIEWS = None if args.views is None else str(args.views)
    tabs = tables(Path(args.results_md).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = f" ({args.label})" if args.label else ""
    written = []
    pts = prior_points(tabs)
    if pts:
        f = out / f"{args.prefix}_priors_psnr.png"
        plot_priors(pts, f"Depth priors by pose source and initialisation{lab}", f)
        written.append(f)
    f = out / f"{args.prefix}_controls.png"
    if plot_controls(tabs, f"Pose source vs initialisation vs test-pose refinement{lab}", f):
        written.append(f)
    f = out / f"{args.prefix}_pose_error.png"
    if plot_pose_error(tabs, f"VGGT training-pose rotation error vs full-view COLMAP{lab}", f):
        written.append(f)
    f = out / f"{args.prefix}_pose_error_da3.png"
    if plot_pose_error(tabs, f"DA3 training-pose rotation error vs full-view COLMAP{lab}", f, model="DA3"):
        written.append(f)
    f = out / f"{args.prefix}_poseopt.png"
    if plot_poseopt(tabs, f"Training poses fixed vs refined during optimisation{lab}", f):
        written.append(f)
    f = out / f"{args.prefix}_lambda.png"
    if plot_lambda(tabs, f"Depth-prior weight λ_depth{lab}", f):
        written.append(f)
    for f in written:
        print("wrote", f)


if __name__ == "__main__":
    main()
