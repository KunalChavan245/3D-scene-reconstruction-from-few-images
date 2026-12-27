"""How much the honest (VGGT or DA3, --model) poses cost against COLMAP poses, across datasets and view counts.

    python scripts/plot_pose_cost.py docs/results/raw/llff_3v_RESULTS.md docs/results/raw/llff_6v_9v_RESULTS.md \
        docs/results/raw/mipnerf360_12v_RESULTS.md docs/results/raw/mipnerf360_24v_RESULTS.md \
        --out docs/results/figures/pose_cost_vs_views.png

Reads the "Pose leakage controls" table of each RESULTS.md and plots, per dataset and view
count, PSNR(COLMAP poses, VGGT init) - PSNR(VGGT poses, VGGT init), no depth prior: same
starting point cloud, so the difference is the pose source. Drawn with and without
test-pose refinement. Nothing is plotted that is not in the tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from plot_results import COLORS, TEXT, TEXT2, _style, mean_std, tables

NAMES = {"llff": "LLFF", "mipnerf360": "Mip-NeRF 360"}


def gaps(paths, model: str = "VGGT"):
    out = {}
    for p in paths:
        rows = {}
        for k, v in tables(Path(p).read_text(encoding="utf-8")).items():
            if k.startswith("Pose leakage controls"):
                for r in v:
                    rows[(r[0], int(r[1]), r[2])] = (mean_std(r[3])[0], mean_std(r[4])[0])
        for (d, n, setting), (ref, raw) in rows.items():
            if setting == f"{model} poses, {model} init" and (d, n, f"COLMAP poses, {model} init") in rows:
                c_ref, c_raw = rows[(d, n, f"COLMAP poses, {model} init")]
                out[(d, n)] = (c_ref - ref, c_raw - raw)
    return dict(sorted(out.items(), key=lambda kv: (list(NAMES).index(kv[0][0]), kv[0][1])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_md", nargs="+")
    p.add_argument("--out", default="results/figures/pose_cost_vs_views.png")
    p.add_argument("--model", default="VGGT", choices=["VGGT", "DA3"], help="which honest pose estimator")
    p.add_argument("--compare", action="store_true",
                   help="one bar per estimator (VGGT and DA3) where both were run; test poses refined and not")
    args = p.parse_args()
    if args.compare:
        return compare(args)
    g = gaps(args.results_md, args.model)
    if not g:
        raise SystemExit("no pose leakage controls table found")
    import matplotlib.pyplot as plt

    labels = [f"{NAMES.get(d, d)}\n{n} views" for d, n in g]
    ref = [v[0] for v in g.values()]
    raw = [v[1] for v in g.values()]
    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=200)
    x = list(range(len(g)))
    w = 0.36
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], ref, w, color=COLORS["series1"], zorder=3,
                label="test poses refined (the usual protocol)")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], raw, w, color=COLORS["series2"], zorder=3,
                label="test poses not refined")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.annotate(f"{v:+.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3 if v >= 0 else -11),
                        textcoords="offset points", ha="center", color=TEXT, fontsize=8)
    ax.axhline(0, color="#bbbbbb", linewidth=1, zorder=2)
    ax.set_xticks(x, labels, color=TEXT)
    ax.set_ylim(min(0, min(ref + raw)) - 0.4, max(ref + raw) * 1.15)
    _style(ax, f"PSNR lost with {args.model} poses (dB)")
    ax.set_title(f"Cost of honest poses, same {args.model} start, no depth prior", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print("wrote", args.out)


def compare(args):
    gv, gd = gaps(args.results_md, "VGGT"), gaps(args.results_md, "DA3")
    keys = [k for k in gv if k in gd]
    if not keys:
        raise SystemExit("no dataset/view count has both VGGT and DA3 pose leakage controls")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), dpi=200, sharey=True)
    x = list(range(len(keys)))
    w = 0.36
    vals = [gv[k][i] for k in keys for i in (0, 1)] + [gd[k][i] for k in keys for i in (0, 1)]
    for ax, idx, title in ((axes[0], 0, "test poses refined (the usual protocol)"), (axes[1], 1, "test poses not refined")):
        for off, g, name, col in ((-w / 2 - 0.01, gv, "VGGT", COLORS["series1"]), (w / 2 + 0.01, gd, "DA3", COLORS["series3"])):
            bars = ax.bar([i + off for i in x], [g[k][idx] for k in keys], w, color=col, zorder=3, label=f"{name} poses")
            for b in bars:
                v = b.get_height()
                ax.annotate(f"{v:+.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3 if v >= 0 else -11),
                            textcoords="offset points", ha="center", color=TEXT, fontsize=7.5)
        ax.axhline(0, color="#bbbbbb", linewidth=1, zorder=2)
        ax.set_xticks(x, [f"{NAMES.get(d, d)}\n{n} views" for d, n in keys], color=TEXT, fontsize=8.5)
        _style(ax, "PSNR lost with honest poses (dB)" if idx == 0 else "")
        ax.set_title(title, color=TEXT, loc="left", fontsize=10)
    axes[0].set_ylim(min(0, min(vals)) - 0.5, max(vals) * 1.15)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9, labelcolor=TEXT)
    fig.suptitle("Cost of honest poses vs COLMAP poses, same start point cloud, no depth prior",
                 color=TEXT, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
