"""Re-evaluate a finished run from its gaussians.pt, on the training views as well as the test views.

    python scripts/eval_saved.py --dataset llff --run outputs/llff/fern/pose-colmap_prior-none_0v_seed0_fix1

Tells apart the two ways a low test PSNR happens:

* training views also score low  -> the optimisation itself is broken (data, cameras, loss, renderer);
* training views score high (30+ dB) but test views low -> the model overfits the training
  views (floaters, poor geometry), which is a densification / regularisation question.

It also prints how the Gaussians' opacities and sizes are distributed, and writes
side-by-side images (render | ground truth | 4x error) for every test view into
``<run>/diag/``. Only runs with COLMAP poses (``pose_source=colmap``) are supported.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from _common import add_data_args, load_scene

from fewview3d.experiment import ExperimentConfig, _to_views, evaluate
from fewview3d.render import pick_backend, render


def _side_by_side(path: Path, pred: torch.Tensor, gt: torch.Tensor) -> None:
    from PIL import Image

    err = ((pred - gt).abs() * 4).clamp(0, 1)
    row = torch.cat([pred.clamp(0, 1), gt, err], dim=1).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((row * 255).round().astype(np.uint8)).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--run", required=True, help="the run folder holding results.json and gaussians.pt")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    run = Path(args.run)
    res = json.loads((run / "results.json").read_text())
    fields = set(ExperimentConfig.__dataclass_fields__)
    cfg = ExperimentConfig(**{k: v for k, v in res["config"].items() if k in fields})
    if cfg.pose_source != "colmap":
        raise SystemExit("eval_saved.py supports pose_source=colmap runs only")
    cfg.with_lpips, cfg.save_renders = False, False
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if args.device != "auto":
        cfg.device = args.device
    cfg.backend = "auto"

    scene = load_scene(args, res["scene"])
    if [scene.width, scene.height] != res["resolution"]:
        raise SystemExit(f"scene loads at {scene.width}x{scene.height} but the run used {res['resolution']}; "
                         "pass the same --factor / --undistort as for training")
    idx = {n: i for i, n in enumerate(scene.names)}
    params = {k: v.to(device) for k, v in torch.load(run / "gaussians.pt", map_location="cpu").items()}
    if pick_backend("auto", device) == "torch":
        cfg.sh_degree = 0

    opac = torch.sigmoid(params["opacities"]).cpu()
    size = torch.exp(params["scales"]).max(dim=1).values.cpu()
    print(f"{len(opac)} gaussians, stats from training: {res['stats']}")
    print("opacity quantiles 10/50/90%:", [round(float(q), 4) for q in torch.quantile(opac, torch.tensor([.1, .5, .9]))],
          f" share below 0.05: {float((opac < 0.05).float().mean()):.3f}")
    print("max-axis scale quantiles 10/50/90/99%:",
          [round(float(q), 5) for q in torch.quantile(size, torch.tensor([.1, .5, .9, .99]))],
          f" scene_scale: {res['stats'].get('scene_scale')}")

    out = {}
    for split_name, key in (("train", "train_views"), ("test", "test_views")):
        ids = [idx[n] for n in res[key]]
        views = _to_views(scene.images[ids], scene.K[ids], scene.w2c[ids], res[key], device)
        m = evaluate(params, views, cfg, refine=False)
        out[split_name] = m["mean"]["psnr"]
        worst = sorted(m["per_image"], key=lambda r: r["psnr"])[:3]
        print(f"{split_name}: mean PSNR {m['mean']['psnr']:.2f}  SSIM {m['mean']['ssim']:.3f}  "
              f"worst: {[(r['name'], round(r['psnr'], 2)) for r in worst]}")
        if split_name == "test":
            H, W = views.images.shape[1:3]
            for i, name in enumerate(views.names):
                with torch.no_grad():
                    rgb, _, _, _ = render(params, views.w2c[i][None], views.K[i][None], W, H,
                                          sh_degree=cfg.sh_degree, backend=pick_backend("auto", device))
                _side_by_side(run / "diag" / f"{Path(name).stem}_render_gt_err.png", rgb[0], views.images[i])
    print(f"train - test PSNR gap: {out['train'] - out['test']:.2f} dB  (side-by-side images in {run / 'diag'})")


if __name__ == "__main__":
    main()
