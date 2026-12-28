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
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
# Sequential blue steps (palette ramp 250 / 450 / 650) for ordered noise levels.
MUTED_BLUE, DARK_BLUE = "#84b9f3", "#0f4a96"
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
    """Cost of honest poses (PSNR reference poses - PSNR VGGT poses), same VGGT init, no prior.

    Sources: docs/results/2026-12-24_poseopt_and_views.md (LLFF / Mip-NeRF 360 headline and
    training-pose refinement), docs/results/2026-12-27_mipnerf360_24v_poseopt.md,
    docs/results/2026-12-27_reviewer_da3_lambda.md (DA3) and docs/results/2026-12-28_iccv_runs.md
    (DTU rows of the controls table, FSGS table).
    """
    panels = [
        ("LLFF", [3, 6, 9],
         [0.60, 2.33, 2.93],      # test poses not refined
         [-0.37, 0.63, 0.93],     # test poses refined (standard protocol)
         {3: -0.30},              # training poses refined too: 17.10 - 17.40
         {3: 0.04, 9: 0.97},      # Depth Anything 3 poses, seed 0
         {3: 0.64, 9: 1.24}),     # FSGS, test poses refined, seed 0
        ("Mip-NeRF 360", [12, 24, 48],
         [2.27, 4.72, 6.83],      # 48 views: seed 0, docs/results/2026-12-28_iccv_runs.md (extra runs)
         [0.88, 1.82, 3.07],      # 48 views: 25.12 - 22.06 (seed 0)
         {12: 0.29, 24: 0.53, 48: 0.97},  # 18.40 - 18.11 ; 22.25 - 21.72 ; 25.10 - 24.13
         {12: 0.83, 24: 1.87},
         {12: 0.76, 24: 1.57}),
        ("DTU", [3, 6, 9],
         [0.62, 2.13, 4.10],      # three seeds: 19.69-19.07, 21.92-19.79, 25.43-21.33
         [-0.63, 0.74, 1.84],     # three seeds: 19.59-20.22, 21.93-21.19, 25.49-23.65
         {3: -0.67, 6: -0.30, 9: -0.32},  # both training poses refined, three seeds
         {},
         {3: -0.95}),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 2.15), sharey=True,
                             gridspec_kw={"width_ratios": [3, 3, 3], "wspace": 0.08})
    for ax, (title, views, unref, ref, poseopt, da3, fsgs) in zip(axes, panels):
        x = np.arange(len(views))
        ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=1)
        ax.plot(x, unref, color=ORANGE, lw=2, marker="o", ms=4.5, mec="white", mew=1, zorder=3,
                label="VGGT, test poses not refined")
        ax.plot(x, ref, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=1, zorder=3,
                label="VGGT, test poses refined")
        for pts, col, mk, ms, lab in [
            (poseopt, AQUA, "D", 4.5, "VGGT, + training poses refined"),
            (da3, YELLOW, "s", 4, "DA3, test poses refined"),
            (fsgs, MAGENTA, "^", 4.5, "FSGS, test poses refined"),
        ]:
            px = [views.index(v) for v in pts]
            ax.plot(px, list(pts.values()), color=col, lw=0, marker=mk, ms=ms, mec="white", mew=1,
                    zorder=4, label=lab)
        ax.set_xticks(x, [f"{v}" for v in views])
        ax.set_xlim(-0.4, len(views) - 0.6)
        ax.set_title(title, fontsize=8, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].set_xlabel("training views")
    axes[0].set_ylabel("PSNR cost of honest poses (dB)")
    axes[0].set_ylim(-1.2, 7.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=5.8,
               handletextpad=0.3, columnspacing=0.8, bbox_to_anchor=(0.5, -0.24))
    fig.savefig(OUT / "pose_cost.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def noise_figure() -> None:
    """Controlled rotation noise vs VGGT's real error (COLMAP poses + VGGT init, seed 0).

    Source: docs/results/raw/iccv/RESULTS.md, "Controlled pose perturbation" (delta vs exact poses,
    test poses refined; independent noise per camera).
    """
    settings = ["LLFF 3", "LLFF 6", "LLFF 9", "360 12", "360 24"]
    r01 = [0.06, -0.75, -1.19, -0.41, -1.22]
    r03 = [-0.38, -2.18, -2.82, -1.07, -2.60]
    r1 = [-1.65, -4.52, -5.72, -2.00, -4.34]
    vggt = [0.36, -0.59, -0.84, -0.88, -1.86]
    vggt_rot = ["0.20°", "0.25°", "0.23°", "0.77°", "0.64°"]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    groups = [[0, 1, 2], [3, 4]]
    xs = [0, 1, 2, 3.6, 4.6]
    for g in groups:
        gx = [xs[i] for i in g]
        for vals, col, mk, lab in [(r01, MUTED_BLUE, "o", "random rot. 0.1°"),
                                   (r03, BLUE, "o", "random rot. 0.3°"),
                                   (r1, DARK_BLUE, "o", "random rot. 1°"),
                                   (vggt, ORANGE, "D", "VGGT poses (real error)")]:
            ax.plot(gx, [vals[i] for i in g], color=col, lw=1.8, marker=mk, ms=4, mec="white", mew=0.8,
                    zorder=3, label=lab if g is groups[0] else None)
    for i, t in enumerate(vggt_rot):
        ax.annotate(t, (xs[i], vggt[i]), textcoords="offset points", xytext=(0, 5) if i != 3 else (-9, 4), ha="center",
                    fontsize=5.5, color=MUTED)
    ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=1)
    ax.set_xticks(xs, settings)
    ax.set_ylabel("PSNR change vs exact poses (dB)")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylim(-6.3, 1.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=5.8, ncol=2,
              handletextpad=0.3, columnspacing=0.8)
    ax.set_xlabel("dataset and training views", labelpad=1)
    fig.savefig(OUT / "noise.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# Per-scene cost of honest poses (reference poses + VGGT init minus VGGT poses, no prior, test poses
# refined), from docs/results/raw/iccv/results.csv (the last session's retrained audit/dtu cells:
# mean of three seeds at LLFF 3/9, Mip-NeRF 360 12/24 and DTU (queue-1 seeds), seed 0 at LLFF 6
# and Mip-NeRF 360 48 (results_iccv/results.csv of the final rerun zip).
PER_SCENE_COST = {"dtu": {"scan103": {"3": -0.77, "6": 0.41, "9": 0.78}, "scan110": {"3": 0.21, "6": 0.12, "9": 1.34}, "scan114": {"3": -0.2, "6": 1.08, "9": 2.07}, "scan21": {"3": -0.72, "6": 0.84, "9": 2.33}, "scan30": {"3": -1.8, "6": 1.97, "9": 2.18}, "scan31": {"3": 0.13, "6": 0.99, "9": 1.38}, "scan34": {"3": -0.22, "6": 1.19, "9": 1.83}, "scan38": {"3": -0.3, "6": 1.34, "9": 2.25}, "scan40": {"3": -2.46, "6": -0.66, "9": 1.45}, "scan41": {"3": -1.31, "6": 0.65, "9": 1.82}, "scan45": {"3": 1.09, "6": 1.57, "9": 2.89}, "scan55": {"3": -0.43, "6": 1.34, "9": 3.26}, "scan63": {"3": -1.27, "6": 0.8, "9": 1.65}, "scan8": {"3": -0.53, "6": 0.7, "9": 1.79}, "scan82": {"3": -0.95, "6": -1.17, "9": 0.54}}, "llff": {"fern": {"3": 0.24, "6": 1.45, "9": 2.1}, "flower": {"3": -0.41, "6": 1.01, "9": 1.12}, "fortress": {"3": 0.3, "6": 0.77, "9": 1.9}, "horns": {"3": 0.02, "6": 0.95, "9": 1.55}, "leaves": {"3": -1.51, "6": -0.91, "9": -1.31}, "orchids": {"3": -1.32, "6": -1.65, "9": -1.34}, "room": {"3": 0.2, "6": 1.88, "9": 0.86}, "trex": {"3": -0.42, "6": 1.23, "9": 1.83}}, "mipnerf360": {"bicycle": {"12": 1.21, "24": 2.27, "48": 4.17}, "bonsai": {"12": 0.09, "24": 0.46, "48": 1.92}, "counter": {"12": 0.36, "24": 1.47, "48": 2.34}, "garden": {"12": 0.96, "24": 1.78, "48": 2.8}, "kitchen": {"12": 1.31, "24": 2.36, "48": 3.39}, "room": {"12": 1.86, "24": 2.19, "48": 3.17}, "stump": {"12": 0.37, "24": 2.46, "48": 3.67}}}


def per_scene_cost_figure() -> None:
    """Small multiples: one thin line per scene, dataset mean in blue, two LLFF exceptions in aqua."""
    panels = [("LLFF", "llff", [3, 6, 9]), ("Mip-NeRF 360", "mipnerf360", [12, 24, 48]), ("DTU", "dtu", [3, 6, 9])]
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 1.75), sharey=True,
                             gridspec_kw={"width_ratios": [3, 3, 3], "wspace": 0.08})
    for ax, (title, key, views) in zip(axes, panels):
        x = np.arange(len(views))
        scenes = PER_SCENE_COST[key]
        ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=1)
        for s, v in scenes.items():
            y = [v[str(n)] if str(n) in v else v[n] for n in views]
            hi = key == "llff" and s in ("leaves", "orchids")
            ax.plot(x, y, color=AQUA if hi else "#b9b9b9", lw=1.1 if hi else 0.8, zorder=3 if hi else 2)
        if key == "llff":
            ax.text(1, -2.05, "leaves, orchids", fontsize=5.5, color=MUTED, ha="center", va="top")
        mean = [np.mean([v[str(n)] if str(n) in v else v[n] for v in scenes.values()]) for n in views]
        ax.plot(x, mean, color=BLUE, lw=2, marker="o", ms=3.5, mec="white", mew=0.8, zorder=4)
        ax.set_xticks(x, [str(n) for n in views])
        ax.set_xlim(-0.3, len(views) - 0.4)
        ax.set_title(title, fontsize=8, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[1].set_xlabel("training views")
    axes[0].set_ylabel("cost per scene (dB)")
    fig.savefig(OUT / "per_scene_cost.pdf", bbox_inches="tight", pad_inches=0.02)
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
    noise_figure()
    per_scene_cost_figure()
    prior_gain_figure()
    renders_figure()
    scene_map_figure()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
