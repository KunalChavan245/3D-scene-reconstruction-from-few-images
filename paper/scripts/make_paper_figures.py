"""Make the figures used by the paper draft (paper/figures/*.pdf).

Every number plotted here is copied from the results pages under docs/results/
(see the comments next to each array); nothing is computed from raw runs.

    python paper/scripts/make_paper_figures.py

Needs matplotlib, numpy and Pillow. The render figure crops tiles out of the
comparison JPGs in docs/results/figures/ made by scripts/make_figures.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"
RES = ROOT / "docs" / "results" / "figures"

# Categorical slots 1-3 of the default validated palette (dataviz skill).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e7e7e7"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "pdf.fonttype": 42,
})


def pose_cost_figure() -> None:
    """Cost of honest poses (PSNR COLMAP poses - PSNR VGGT poses), same VGGT init, no prior.

    Sources: docs/results/2026-12-24_poseopt_and_views.md (headline table and training-pose
    refinement table) and docs/results/2026-12-27_mipnerf360_24v_poseopt.md.
    """
    panels = [
        ("LLFF (forward-facing)", [3, 6, 9],
         [0.60, 2.33, 2.93],      # test poses not refined
         [-0.37, 0.63, 0.93],     # test poses refined (standard protocol)
         {3: -0.30},              # training poses refined too: 17.10 - 17.40
         {3: 0.04, 9: 0.97}),     # Depth Anything 3 poses, test poses refined, seed 0
                                  # (docs/results/2026-12-27_reviewer_da3_lambda.md)
        ("Mip-NeRF 360 (360°)", [12, 24],
         [2.27, 4.72],
         [0.88, 1.82],
         {12: 0.29, 24: 0.53},    # 18.40 - 18.11 ; 22.25 - 21.72
         {12: 0.83, 24: 1.87}),   # Depth Anything 3 poses, seed 0
    ]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.05), sharey=True,
                             gridspec_kw={"width_ratios": [3, 2.2], "wspace": 0.08})
    for ax, (title, views, unref, ref, poseopt, da3) in zip(axes, panels):
        x = np.arange(len(views))
        ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=1)
        ax.plot(x, unref, color=ORANGE, lw=2, marker="o", ms=4.5, mec="white", mew=1, zorder=3,
                label="VGGT, test poses not refined")
        ax.plot(x, ref, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=1, zorder=3,
                label="VGGT, test poses refined")
        px = [views.index(v) for v in poseopt]
        ax.plot(px, list(poseopt.values()), color=AQUA, lw=0, marker="D", ms=4.5, mec="white", mew=1,
                zorder=4, label="VGGT, + training poses refined")
        dx = [views.index(v) for v in da3]
        ax.plot(dx, list(da3.values()), color=YELLOW, lw=0, marker="s", ms=4, mec="white", mew=1,
                zorder=4, label="DA3, test poses refined")
        ax.set_xticks(x, [f"{v}" for v in views])
        ax.set_xlim(-0.4, len(views) - 0.6)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("training views")
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("PSNR cost of honest poses (dB)")
    axes[0].set_ylim(-0.8, 5.2)
    axes[0].legend(loc="upper left", frameon=False, fontsize=6, handletextpad=0.4, borderaxespad=0.2)
    fig.savefig(OUT / "pose_cost.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def prior_gain_figure() -> None:
    """ΔPSNR of each prior over no prior, VGGT poses + VGGT init.

    Sources: LLFF 3v matched-init table (docs/results/2026-12-23_milestone_c_llff_3views.md),
    Mip-NeRF 360 12v matched-init table (2026-12-24_mipnerf360_12views.md),
    LLFF 6/9v and 360 24v Part B table (2026-12-24_poseopt_and_views.md).
    """
    settings = ["LLFF\n3", "LLFF\n6", "LLFF\n9", "360\n12", "360\n24"]
    mono = [0.67, 0.51, 0.31, 0.24, 0.17]
    vggt = [0.54, 0.43, 0.17, 0.09, 0.13]
    conf = [0.19, 0.12, 0.08, 0.03, 0.03]
    x = np.arange(len(settings))
    w = 0.26
    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    for i, (vals, col, lab) in enumerate([(mono, BLUE, "monocular (DA-V2)"),
                                          (vggt, ORANGE, "VGGT depth"),
                                          (conf, AQUA, "VGGT depth, conf.-weighted")]):
        ax.bar(x + (i - 1) * w, vals, w - 0.03, color=col, label=lab, zorder=3)
    ax.set_xticks(x, settings)
    ax.set_ylabel("ΔPSNR vs no prior (dB)")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.savefig(OUT / "prior_gain.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _tile_rows(img: np.ndarray, x0: int = 10, x1: int = 300) -> list[tuple[int, int]]:
    """Vertical extents of the image tiles in the left column of a comparison sheet."""
    col = img[:, x0:x1].astype(int)
    busy = (np.abs(col - 255).sum(axis=2) > 30).mean(axis=1) > 0.5
    runs, start = [], None
    for y, b in enumerate(busy):
        if b and start is None:
            start = y
        if not b and start is not None:
            if y - start > 100:
                runs.append((start, y))
            start = None
    return runs


def _tiles(path: Path) -> dict[str, np.ndarray]:
    """GT, COLMAP+VGGT-init (no prior) and VGGT-poses (no prior) tiles from one sheet."""
    img = np.asarray(Image.open(path).convert("RGB"))
    rows = _tile_rows(img)  # GT tiles: one per setting row (SfM, VGGT init, VGGT poses)
    assert len(rows) == 3, (path, rows)
    cols = [(6, 306), (312, 612)]
    (a, b), (c, d) = rows[1], rows[2]
    return {
        "gt": img[a:b, cols[0][0]:cols[0][1]],
        "colmap": img[a:b, cols[1][0]:cols[1][1]],
        "vggt": img[c:d, cols[1][0]:cols[1][1]],
    }


def renders_figure() -> None:
    """Two scenes: renders under COLMAP and VGGT poses, same VGGT init, no prior, seed 0.

    PSNRs are the per-image labels in the source sheets.
    """
    scenes = [
        ("mipnerf360_12v_bicycle_renders.jpg", "bicycle\n12 views", "18.01 dB", "16.46 dB"),
        ("mipnerf360_24v_garden_renders.jpg", "garden\n24 views", "27.24 dB", "25.05 dB"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(3.4, 1.62), gridspec_kw={"wspace": 0.03, "hspace": 0.04})
    heads = ["ground truth", "COLMAP poses", "VGGT poses (honest)"]
    for r, (fname, label, p_col, p_vggt) in enumerate(scenes):
        t = _tiles(RES / fname)
        for c, (key, txt) in enumerate([("gt", ""), ("colmap", p_col), ("vggt", p_vggt)]):
            ax = axes[r, c]
            ax.imshow(t[key])
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if txt:
                ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                        color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.6))
            if r == 0:
                ax.set_title(heads[c], fontsize=6.5, pad=2)
            if c == 0:
                ax.set_ylabel(label, fontsize=6.5)
    fig.savefig(OUT / "renders.pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
    plt.close(fig)


RAW = ROOT / "docs" / "results" / "raw"
SCENES = {
    "llff": ["fern", "flower", "fortress", "horns", "leaves", "orchids", "room", "trex"],
    "mipnerf360": ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"],
}


def per_scene_gains() -> dict:
    """{(dataset, views, poses, prior, scene): ΔPSNR} from the "Per-scene gain" tables in docs/results/raw."""
    gains = {}
    for name in ["llff_3v_RESULTS.md", "llff_6v_9v_RESULTS.md", "mipnerf360_12v_RESULTS.md",
                 "mipnerf360_24v_RESULTS.md"]:
        text = (RAW / name).read_text()
        sec = text[text.index("## Per-scene gain"):]
        end = sec.find("\n## ", 5)
        sec = sec if end < 0 else sec[:end]
        for line in sec.splitlines():
            p = [x.strip() for x in line.strip("|").split("|")]
            if len(p) == 6 and p[0] in SCENES:
                gains[(p[0], int(p[1]), p[2], p[3], p[4])] = float(p[5])
    return gains


def scene_map_figure() -> None:
    """Per-scene help/hurt map: ΔPSNR of each prior over no prior, per scene and view count."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    gains = per_scene_gains()
    cmap = LinearSegmentedColormap.from_list("div", ["#c43a3b", "#efefef", "#1f6fc8"])
    norm = TwoSlopeNorm(vmin=-0.6, vcenter=0.0, vmax=1.2)
    priors = [("mono", "mono"), ("vggt", "VGGT"), ("vggt_conf", "conf.")]
    blocks = [("vggt", "VGGT poses + VGGT init"), ("colmap", "COLMAP poses + SfM init")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.5), gridspec_kw={
        "height_ratios": [8, 7], "width_ratios": [9, 6], "hspace": 0.32, "wspace": 0.04})
    for col, (poses, ptitle) in enumerate(blocks):
        for row, (dset, views) in enumerate([("llff", [3, 6, 9]), ("mipnerf360", [12, 24])]):
            ax = axes[row, col]
            cols = [(pk, plab, v) for pk, plab in priors for v in views
                    if (dset, v, poses, pk, SCENES[dset][0]) in gains]
            M = np.array([[gains[(dset, v, poses, pk, s)] for (pk, _, v) in cols] for s in SCENES[dset]])
            ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    v = M[i, j]
                    ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=5,
                            color="white" if v > 0.8 or v < -0.4 else INK)
            ax.set_xticks(range(len(cols)), [f"{plab}\n{v}v" for pk, plab, v in cols], fontsize=5.5)
            ax.set_yticks(range(len(SCENES[dset])), SCENES[dset] if col == 0 else [], fontsize=6)
            ax.tick_params(length=0)
            # thin surface gaps between prior groups
            for k in range(1, len(priors)):
                ax.axvline(k * len(views) - 0.5, color="white", lw=2)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if row == 0:
                ax.set_title(ptitle, fontsize=7)
            if col == 0:
                ax.set_ylabel("LLFF" if dset == "llff" else "Mip-NeRF 360", fontsize=7)
    fig.savefig(OUT / "scene_map.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pose_cost_figure()
    prior_gain_figure()
    renders_figure()
    scene_map_figure()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
