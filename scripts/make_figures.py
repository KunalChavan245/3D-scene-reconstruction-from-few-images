"""Side-by-side render comparisons from finished runs (needs the run outputs, no GPU).

For each scene, one test view, one seed: a grid with the ground truth in the first column and
the renders of each depth prior in the next ones (no prior, mono, VGGT depth, VGGT depth with
confidence weighting), one row per pose/initialisation setting, each render followed by a row
with its rendered depth (inverse depth, colour-mapped) when the run saved it. Every tile is
labelled with that image's PSNR from the run's results.json.

    python scripts/make_figures.py --dataset llff --views 3 --work-root run1 --out results/figures

The test view defaults to the one in the middle of each scene's test list (``--view`` picks another
position). Renders are saved by every run (``renders/<name>.png`` and ``<name>_depth.npy``), with or
without ``--no-save-gaussians``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from _common import add_data_args, load_scene, scenes_of
from fewview3d.registry import split_dir

PRIORS = [("none", "no prior"), ("mono", "mono depth"), ("vggt", "VGGT depth"), ("vggt_conf", "VGGT depth, conf.")]
SETTINGS = [("COLMAP poses, SfM init", "colmap", ""), ("COLMAP poses, VGGT init", "colmap", "_init-prior"),
            ("VGGT poses, VGGT init", "vggt", "")]
TILE_W = 300
PAD, HEAD = 6, 22
BG, INK, INK2, EMPTY = (255, 255, 255), (25, 25, 25), (102, 102, 102), (238, 238, 238)
# Sequential single-hue-ish ramp (dark blue -> light) for inverse depth; near = light.
RAMP = np.array([[12, 35, 64], [24, 79, 140], [37, 125, 224], [120, 177, 240], [214, 232, 252]], dtype=np.float32)


def font(size):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def colorize_depth(depth: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    inv = np.where(depth > 0, 1.0 / np.maximum(depth, 1e-6), 0.0)
    v = inv[(depth > 0) if valid is None else valid]
    lo, hi = (np.percentile(v, 2), np.percentile(v, 98)) if v.size else (0.0, 1.0)
    t = np.clip((inv - lo) / max(hi - lo, 1e-8), 0, 1) * (len(RAMP) - 1)
    i = np.minimum(t.astype(int), len(RAMP) - 2)
    f = (t - i)[..., None]
    rgb = RAMP[i] * (1 - f) + RAMP[i + 1] * f
    rgb[depth <= 0] = EMPTY
    return rgb.astype(np.uint8)


def fit(img: Image.Image, w: int) -> Image.Image:
    return img.resize((w, max(1, round(img.height * w / img.width))), Image.LANCZOS)


def labelled(img: Image.Image | None, text: str, size: tuple[int, int]) -> Image.Image:
    tile = Image.new("RGB", (size[0], size[1] + HEAD), BG)
    d = ImageDraw.Draw(tile)
    if img is None:
        d.rectangle([0, HEAD, size[0] - 1, HEAD + size[1] - 1], fill=EMPTY)
        d.text((size[0] // 2, HEAD + size[1] // 2), "not run", fill=INK2, font=font(13), anchor="mm")
    else:
        tile.paste(img, (0, HEAD))
    d.text((2, HEAD // 2), text, fill=INK, font=font(13), anchor="lm")
    return tile


def run_dir(work_root: Path, dataset: str, scene: str, pose: str, prior: str, n: int, seed: int, tag: str) -> Path:
    return work_root / "outputs" / dataset / scene / f"pose-{pose}_prior-{prior}_{n}v_seed{seed}{tag}"


def scene_figure(args, scene_name: str) -> Path | None:
    work = Path(args.work_root)
    split = json.loads((split_dir(work, args.dataset, scene_name) / f"split_{args.views}views.json").read_text())
    scene = load_scene(args, scene_name)
    test = split["test"]
    idx = test[min(len(test) - 1, args.view if args.view is not None else len(test) // 2)]
    name = scene.names[idx]
    stem = Path(name).stem
    gt = Image.fromarray(scene.images[idx])
    size = fit(gt, TILE_W).size

    rows = []
    for label, pose, tag in SETTINGS:
        rgb_row, any_run = [labelled(fit(gt, TILE_W), f"ground truth ({stem})", size)], False
        depth_row = [Image.new("RGB", (size[0], size[1] + HEAD), BG)]  # blank under the ground truth
        for prior, plabel in PRIORS:
            d = run_dir(work, args.dataset, scene_name, pose, prior, args.views, args.seed, tag)
            png, dep, res = d / "renders" / f"{stem}.png", d / "renders" / f"{stem}_depth.npy", d / "results.json"
            if not png.exists():
                rgb_row.append(labelled(None, plabel, size))
                depth_row.append(labelled(None, "", size))
                continue
            any_run = True
            psnr = next((r.get("psnr") for r in json.loads(res.read_text()).get("per_image", [])
                         if r.get("name") == name), None) if res.exists() else None
            rgb_row.append(labelled(fit(Image.open(png).convert("RGB"), TILE_W),
                                    f"{plabel}" + (f"  {psnr:.2f} dB" if psnr is not None else ""), size))
            depth_row.append(labelled(fit(Image.fromarray(colorize_depth(np.load(dep))), TILE_W)
                                      if dep.exists() else None, "rendered inverse depth" if dep.exists() else "",
                                      size))
        if any_run:
            rows.append((label, rgb_row, depth_row if args.depth else None))
    if not rows:
        return None

    cols = 1 + len(PRIORS)
    tw, th = size[0], size[1] + HEAD
    row_h = [th * (2 if dr is not None else 1) + 28 for _, _, dr in rows]
    W = PAD + cols * (tw + PAD)
    H = 40 + sum(row_h) + PAD
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((PAD, 20), f"{args.dataset}, {args.views} views, {scene_name}, test image {stem}, seed {args.seed}",
           fill=INK, font=font(17), anchor="lm")
    y = 40
    for (label, rgb_row, depth_row), h in zip(rows, row_h):
        d.text((PAD, y + 14), label, fill=INK, font=font(15), anchor="lm")
        for c, tile in enumerate(rgb_row):
            canvas.paste(tile, (PAD + c * (tw + PAD), y + 28))
        if depth_row is not None:
            for c, tile in enumerate(depth_row):
                canvas.paste(tile, (PAD + c * (tw + PAD), y + 28 + th))
        y += h
    out = Path(args.out) / f"{args.dataset}_{args.views}v_{scene_name}_renders.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=90)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--views", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--view", type=int, default=None, help="position in the test list (default: the middle one)")
    p.add_argument("--no-depth", dest="depth", action="store_false", help="leave out the depth rows")
    p.add_argument("--out", default="results/figures")
    args = p.parse_args()
    for s in scenes_of(args):
        try:
            out = scene_figure(args, s)
        except FileNotFoundError as e:
            print(f"{s}: skipped ({e})")
            continue
        print(f"{s}: " + (f"wrote {out}" if out else "no finished runs"))


if __name__ == "__main__":
    main()
