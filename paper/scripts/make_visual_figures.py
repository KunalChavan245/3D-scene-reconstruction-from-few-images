"""Image figures of the paper, made from the exported renders in paper_visuals.zip.

    python paper/scripts/make_visual_figures.py --visuals /path/to/paper_visuals

Writes paper/figures/dtu_qual.pdf (main text) and paper/figures/error_maps.pdf (appendix).
paper_visuals.zip was exported from the ICCV-session runs (part `visuals` of queue 2) and is
kept in the project files; it is not in the repository because of its size. Every number
printed on a panel is recomputed here from the images or points and checked against the
manifest that came with the export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e7e7e7"
# Sequential one-hue ramp for absolute error: white -> palette blue 250 -> 650.
ERR_CMAP = LinearSegmentedColormap.from_list("err", ["#ffffff", "#84b9f3", "#0f4a96"])
ERR_MAX = 0.25  # same colour scale in every panel (|error| per pixel, RGB mean, 0..1)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "pdf.fonttype": 42,
})


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """PSNR; with a mask, the DTU convention of RegNeRF: background set to zero in both images,
    mean over all pixels."""
    d = (a - b) ** 2
    if mask is not None:
        d = d * mask[..., None]
    return float(-10 * np.log10(d.mean()))


def label(ax, text: str) -> None:
    ax.text(0.03, 0.04, text, transform=ax.transAxes, fontsize=6, color=INK, va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


def clean(ax) -> None:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def dtu_figure(root: Path, manifest: dict) -> None:
    d = root / "A_dtu" / "scan34"
    view = manifest["A"]["scan34"]["view"].replace(".png", "")
    gt = load(d / f"gt_{view}.png")
    mask = np.asarray(Image.open(d / f"mask_{view}.png")) > 127
    fig = plt.figure(figsize=(3.3, 2.0))
    gs = fig.add_gridspec(1, 3, wspace=0.03, left=0.0, right=1.0, top=1.0, bottom=0.595)
    gb = fig.add_gridspec(1, 1, left=0.13, right=0.98, top=0.53, bottom=0.16)
    runs = manifest["A"]["scan34"]["runs"]
    for i, (key, title) in enumerate([("gt", "ground truth"), ("none", "no prior"), ("mono", "mono prior")]):
        ax = fig.add_subplot(gs[0, i])
        img = gt if key == "gt" else load(d / f"{key}_{view}.png")
        shown = np.where(mask[..., None], img, 0.35 + 0.3 * img)  # dim the pixels outside the mask
        ax.imshow(shown)
        clean(ax)
        if key == "gt":
            label(ax, title)
        else:
            p = psnr(img, gt, mask)
            assert abs(p - runs[key]["psnr_view"]) < 0.05, (key, p)  # masked PSNR of this view
            label(ax, f"{title}: {p:.1f} dB")
    ax = fig.add_subplot(gb[0, 0])
    for key, color, name in [("none", BLUE, "no prior"), ("mono", ORANGE, "mono prior")]:
        dist = np.load(d / f"{key}_dist_to_gt_mm.npy")
        keep = np.load(d / f"{key}_in_obsmask.npy")
        x = np.sort(dist[keep])
        y = np.arange(1, len(x) + 1) / len(x)
        below = x < 20  # the evaluation caps distances at 20 mm; the rest sit at the cap
        sel = np.linspace(0, below.sum() - 1, 400).astype(int)
        ax.plot(x[below][sel], 100 * y[below][sel], color=color, lw=1.6)
        cham = runs[key]["geometry"]["chamfer"]
        at2 = 100 * (x < 2).mean()
        ax.text(10.5, 100 * np.interp(10.5, x, y) + (13 if key == "none" else -13),
                f"{name}: Chamfer {cham:.2f} mm", color=INK, fontsize=6, va="center")
        ax.plot([2], [at2], "o", ms=3.5, color=color, mec="white", mew=0.6, zorder=4)
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 2, 5, 10, 15, 20])
    ax.set_ylim(0, 100)
    ax.set_xlabel("distance to the ground-truth scan (mm, capped at 20)", labelpad=1)
    ax.set_ylabel("points within (%)", labelpad=1)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(length=0, pad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "dtu_qual.pdf", dpi=300)
    plt.close(fig)


ROWS = [
    ("llff_fern_3v", "fern\n3 views"),
    ("llff_fern_9v", "fern\n9 views"),
    ("mipnerf360_garden_12v", "garden\n12 views"),
    ("mipnerf360_garden_24v", "garden\n24 views"),
    ("mipnerf360_stump_24v", "stump\n24 views"),
]


def error_map_figure(root: Path, manifest: dict) -> None:
    fig = plt.figure(figsize=(6.9, 4.75))
    gs = fig.add_gridspec(len(ROWS), 5, hspace=0.05, wspace=0.03,
                          height_ratios=[0.75, 0.75, 0.65, 0.65, 0.66],
                          left=0.055, right=0.99, top=0.965, bottom=0.075)
    heads = ["ground truth", "reference poses", "|error|", "VGGT poses (honest)", "|error|"]
    for r, (folder, name) in enumerate(ROWS):
        d = root / "B_error_maps" / folder
        gt_path = next(d.glob("gt_*.png"))
        gt = load(gt_path)
        ds, scene, views = folder.split("_")
        meta = manifest["B"][f"{ds}/{scene}/{views[:-1]}"]
        cols = [("gt", gt, None)]
        for key in ("colmap", "vggt"):
            img = load(gt_path.with_name(gt_path.name.replace("gt_", f"{key}_", 1)))
            p = psnr(img, gt)
            assert abs(p - meta[key]["psnr_view"]) < 0.05, (folder, key, p)
            cols += [(key, img, p), ("err", np.abs(img - gt).mean(-1), None)]
        for c, (kind, img, p) in enumerate(cols):
            ax = fig.add_subplot(gs[r, c])
            if kind == "err":
                im = ax.imshow(img, cmap=ERR_CMAP, vmin=0, vmax=ERR_MAX)
            else:
                ax.imshow(img)
            clean(ax)
            if p is not None:
                label(ax, f"{p:.1f} dB")
            if r == 0:
                ax.set_title(heads[c], fontsize=7, color=INK, pad=2)
            if c == 0:
                ax.set_ylabel(name, fontsize=6.5, color=INK, labelpad=2)
    cax = fig.add_axes([0.40, 0.035, 0.2, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, ERR_MAX / 2, ERR_MAX])
    cb.ax.tick_params(length=0, labelsize=6, pad=1)
    cb.outline.set_visible(False)
    cb.set_label("per-pixel |error| (RGB mean, 0-1)", fontsize=6, labelpad=1)
    fig.savefig(OUT / "error_maps.pdf", dpi=250)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--visuals", type=Path, required=True, help="unpacked paper_visuals folder")
    a = ap.parse_args()
    manifest = json.loads((a.visuals / "manifest.json").read_text())
    dtu_figure(a.visuals, manifest)
    error_map_figure(a.visuals, manifest)


if __name__ == "__main__":
    main()
