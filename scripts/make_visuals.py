"""Visual examples from the pre-ICCV runs: render panels and fly-through videos (GPU for the videos).

    python scripts/make_visuals.py --work-root ~/mc/runI --data-root data --out ~/mc/visuals [--videos]
        [--noise-root ~/mc/runV]

Scenes are picked by a rule fixed before looking at any image, stated in captions.md:
for each dataset, at its largest view count (LLFF 9, Mip-NeRF 360 24, DTU 9), the scene with the
median honest-pose gap (PSNR with reference poses + VGGT init minus PSNR with VGGT poses, lower median
for an even count) and the scene with the largest gap. The test view is the middle one of the scene's
test list. Each selected scene is shown at every view count of its dataset.

Outputs (all small, for a zip of a few tens of MB):
* ``panels/<dataset>_<scene>_<n>v.jpg``: ground truth | reference-pose render | VGGT-pose render, with
  rendered inverse depth below each render and each tile's PSNR (from results.json, test pose refined);
* ``videos/<dataset>_<scene>_<n>v.mp4`` (``--videos``): the two runs' saved Gaussians side by side, along
  a smooth path through the scene's test cameras (each run in its own frame, so the same physical path);
* ``panels/noise_<dataset>_<scene>_<n>v.jpg`` (``--noise-root``): exact COLMAP poses | 0.3 deg | 1 deg
  rotation noise, from the extra runs in that work root;
* ``captions.md``: the rule, the chosen scenes with their gaps, and every tile's PSNR.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import add_data_args, load_scene  # noqa: E402

from fewview3d.registry import DATASETS, split_dir  # noqa: E402
from fewview3d.splits import load_split, split_filename  # noqa: E402

VIEWS = {"llff": [3, 6, 9], "mipnerf360": [12, 24], "dtu": [3, 6, 9]}
TILE_W, HEAD = 320, 20
COLMAP_RUN = "pose-colmap_prior-none_{n}v_seed0_init-prior"
VGGT_RUN = "pose-vggt_prior-none_{n}v_seed0"
REF_LABEL = {"llff": "COLMAP poses", "mipnerf360": "COLMAP poses", "dtu": "reference poses"}
RAMP = np.array([[12, 35, 64], [24, 79, 140], [37, 125, 224], [120, 177, 240], [214, 232, 252]], dtype=np.float32)


def result(work: Path, ds: str, scene: str, run: str) -> dict | None:
    p = work / "outputs" / ds / scene / run / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


def pick_scenes(work: Path, ds: str) -> list[tuple[str, float, str]]:
    """[(scene, gap, why)] by the fixed rule: median-gap scene and largest-gap scene at the top view count."""
    n = VIEWS[ds][-1]
    gaps = []
    for s in DATASETS[ds]["scenes"]:
        a, b = result(work, ds, s, COLMAP_RUN.format(n=n)), result(work, ds, s, VGGT_RUN.format(n=n))
        if a and b:
            gaps.append((a["metrics"]["psnr"] - b["metrics"]["psnr"], s))
    if not gaps:
        return []
    gaps.sort()
    med, top = gaps[(len(gaps) - 1) // 2], gaps[-1]
    out = [(med[1], med[0], f"median gap at {n} views")]
    if top[1] != med[1]:
        out.append((top[1], top[0], f"largest gap at {n} views"))
    return out


def colour_depth(depth: np.ndarray) -> np.ndarray:
    inv = np.where(depth > 0, 1.0 / np.maximum(depth, 1e-6), 0.0)
    v = inv[inv > 0]
    lo, hi = (np.percentile(v, 2), np.percentile(v, 98)) if v.size else (0.0, 1.0)
    t = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1) * (len(RAMP) - 1)
    i = np.minimum(t.astype(int), len(RAMP) - 2)
    f = (t - i)[..., None]
    return (RAMP[i] * (1 - f) + RAMP[i + 1] * f).astype(np.uint8)


def tile(img: np.ndarray | None, label: str) -> Image.Image:
    if img is None:
        im = Image.new("RGB", (TILE_W, int(TILE_W * 0.75)), (238, 238, 238))
    else:
        im = Image.fromarray(img)
        im = im.resize((TILE_W, round(im.height * TILE_W / im.width)), Image.BILINEAR)
    out = Image.new("RGB", (im.width, im.height + HEAD), (255, 255, 255))
    out.paste(im, (0, HEAD))
    ImageDraw.Draw(out).text((4, 4), label, fill=(25, 25, 25))
    return out


def grid(rows: list[list[Image.Image]], path: Path) -> None:
    w = max(sum(t.width for t in r) for r in rows) + 4 * (max(len(r) for r in rows) + 1)
    h = sum(max(t.height for t in r) for r in rows) + 4 * (len(rows) + 1)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    y = 4
    for r in rows:
        x = 4
        for t in r:
            canvas.paste(t, (x, y))
            x += t.width + 4
        y += max(t.height for t in r) + 4
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=88)


def render_tile(work: Path, ds: str, scene: str, run: str, stem: str, label: str):
    r = result(work, ds, scene, run)
    d = work / "outputs" / ds / scene / run / "renders"
    if r is None or not (d / f"{stem}.png").exists():
        return tile(None, f"{label}: missing"), tile(None, ""), None
    psnr = next((x["psnr"] for x in r["metrics"]["per_image"] if Path(x["name"]).stem == stem), None)
    img = np.asarray(Image.open(d / f"{stem}.png").convert("RGB"))
    dep = d / f"{stem}_depth.npy"
    lab = f"{label}  {psnr:.2f} dB" if psnr is not None else label
    return tile(img, lab), tile(colour_depth(np.load(dep)) if dep.exists() else None, "rendered inverse depth"), psnr


def as_uint8(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


def scene_args(a, ds: str):
    ns = argparse.Namespace(**vars(a))
    ns.dataset = ds
    return ns


def middle_test(a, ds, scene, n):
    sc = load_scene(scene_args(a, ds), scene)
    te = load_split(split_dir(a.work_root, ds, scene) / split_filename(n), sc.names)["test"]
    i = te[len(te) // 2]
    return sc, i, Path(sc.names[i]).stem


def path_cameras(w2c: np.ndarray, frames: int) -> np.ndarray:
    """Smooth camera path (w2c) through the given cameras, ordered along the main axis of their centres."""
    from scipy.spatial.transform import Rotation, Slerp

    c2w = np.linalg.inv(w2c)
    c = c2w[:, :3, 3]
    main = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][0]
    order = np.argsort((c - c.mean(0)) @ main)
    c2w = c2w[order]
    key = np.linspace(0, 1, len(c2w))
    t = np.linspace(0, 1, frames)
    rots = Slerp(key, Rotation.from_matrix(c2w[:, :3, :3]))(t).as_matrix()
    cen = np.stack([np.interp(t, key, c2w[:, k, 3]) for k in range(3)], axis=1)
    out = np.tile(np.eye(4), (frames, 1, 1))
    out[:, :3, :3], out[:, :3, 3] = rots, cen
    return np.linalg.inv(out)


FRAMES = 96  # 4 s at 24 fps


def video(work: Path, ds: str, scene: str, n: int, out: Path, frames: int | None = None, width: int = 400) -> str:
    import imageio.v2 as imageio
    import torch

    from fewview3d.render import render

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    frames = frames or FRAMES
    cols = []
    for run in (COLMAP_RUN.format(n=n), VGGT_RUN.format(n=n)):
        rd = work / "outputs" / ds / scene / run
        r = result(work, ds, scene, run)
        if r is None or not (rd / "gaussians.pt").exists():
            return f"{scene} {n}v: no saved Gaussians for {run}"
        g = {k: v.to(dev) for k, v in torch.load(rd / "gaussians.pt", map_location=dev).items()}
        cams = r["test_cameras"]
        w2c = path_cameras(np.array(cams["w2c"]), frames)
        K = np.array(cams["K"]).mean(0)
        W, H = r["resolution"]
        s = width / W
        Ks = K.copy()
        Ks[:2] *= s
        w, h = width, int(round(H * s)) // 2 * 2
        sh = int(round((g["shN"].shape[1] + 1) ** 0.5)) - 1  # (degree + 1)^2 - 1 rest coefficients
        imgs = []
        with torch.no_grad():
            for k in range(frames):
                rgb = render(g, torch.tensor(w2c[k:k + 1], dtype=torch.float32, device=dev),
                             torch.tensor(Ks[None], dtype=torch.float32, device=dev), w, h, sh_degree=sh)[0]
                imgs.append((rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        cols.append(imgs)
    lab_h = 18
    frames_out = []
    for a_img, b_img in zip(*cols):
        fr = np.full((a_img.shape[0] + lab_h, a_img.shape[1] * 2 + 6, 3), 255, np.uint8)
        fr[lab_h:, :a_img.shape[1]] = a_img
        fr[lab_h:, a_img.shape[1] + 6:] = b_img
        im = Image.fromarray(fr)
        d = ImageDraw.Draw(im)
        d.text((4, 3), f"{REF_LABEL[ds]} (leaky)", fill=(25, 25, 25))
        d.text((a_img.shape[1] + 10, 3), "VGGT poses (honest)", fill=(25, 25, 25))
        frames_out.append(np.asarray(im))
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out, frames_out, fps=24, quality=7, macro_block_size=2)
    return f"{out.name}: {frames} frames"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--videos", action="store_true")
    p.add_argument("--noise-root", default=None, help="work root of the extra 0.3/1 deg noise runs that saved renders")
    a = p.parse_args()
    work, out = Path(a.work_root), Path(a.out)
    cap = ["# Visual examples", "",
           "Scene rule (fixed before looking at any image): for each dataset, at its largest view count, the scene "
           "with the median honest-pose gap (reference/COLMAP poses + VGGT init minus VGGT poses, PSNR, test poses "
           "refined; lower median for an even count) and the scene with the largest gap. Test view: the middle of "
           "the scene's test list. PSNR per tile is that image's score from results.json.", ""]
    picks = {}
    for ds in VIEWS:
        picks[ds] = pick_scenes(work, ds)
        for scene, gap, why in picks[ds]:
            cap.append(f"## {ds} / {scene} ({why}: {gap:+.2f} dB)")
            for n in VIEWS[ds]:
                sc, i, stem = middle_test(a, ds, scene, n)
                gt = tile(as_uint8(sc.images[i]), f"ground truth ({n} views)")
                r1, d1, p1 = render_tile(work, ds, scene, COLMAP_RUN.format(n=n), stem, REF_LABEL[ds])
                r2, d2, p2 = render_tile(work, ds, scene, VGGT_RUN.format(n=n), stem, "VGGT poses")
                name = f"{ds}_{scene}_{n}v.jpg"
                grid([[gt, r1, r2], [tile(None, ""), d1, d2]], out / "panels" / name)
                fmt = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
                cap.append(f"- panels/{name}: view {stem}; {REF_LABEL[ds]} {fmt(p1)} dB, VGGT poses {fmt(p2)} dB")
                if a.videos and n == VIEWS[ds][-1]:
                    try:
                        msg = video(work, ds, scene, n, out / "videos" / f"{ds}_{scene}_{n}v.mp4")
                    except Exception as e:  # noqa: BLE001 - a failed video must not stop the panels
                        msg = f"video failed: {type(e).__name__}: {e}"
                    cap.append(f"- videos: {msg}")
                    print(msg, flush=True)
            cap.append("")
    if a.noise_root:
        nr = Path(a.noise_root)
        cap += ["## Pose noise examples (extra runs; same scene rule, median-gap scene only)", ""]
        for ds in ("llff", "mipnerf360"):
            if not picks.get(ds):
                continue
            scene, n = picks[ds][0][0], VIEWS[ds][-1]
            sc, i, stem = middle_test(a, ds, scene, n)
            base = COLMAP_RUN.format(n=n)
            row = [tile(as_uint8(sc.images[i]), "ground truth")]
            row.append(render_tile(work, ds, scene, base, stem, "exact COLMAP poses")[0])
            for deg in ("0.3", "1"):
                row.append(render_tile(nr, ds, scene, f"{base}_noise-r{deg}", stem, f"{deg} deg rotation noise")[0])
            grid([row], out / "panels" / f"noise_{ds}_{scene}_{n}v.jpg")
            cap.append(f"- panels/noise_{ds}_{scene}_{n}v.jpg: view {stem}, training poses with known rotation error")
    out.mkdir(parents=True, exist_ok=True)
    (out / "captions.md").write_text("\n".join(cap) + "\n")
    print("\n".join(cap))


if __name__ == "__main__":
    main()
