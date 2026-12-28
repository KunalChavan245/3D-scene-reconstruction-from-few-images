"""GPU check: AnySplat decoder render vs ours for the same Gaussians (background, SH degree, conversion)."""
import sys, torch
sys.path[:0] = ["/root/mc/repo/scripts", "/root/mc/repo"]
import argparse
from gsplat import rasterization
from _common import add_data_args, load_scene
from fewview3d.anysplat import preprocess, gaussians_to_params
from fewview3d.registry import split_dir
from fewview3d.splits import load_split, split_filename
from run_anysplat import load_model
from fewview3d.render import render
p = argparse.ArgumentParser(); add_data_args(p)
a = p.parse_args(["--data-root", "/root/mc/repo/data", "--dataset", "llff"])
dev = torch.device("cuda"); model = load_model("/root/mc/AnySplat", dev)
for scene_name in ["fern", "room"]:
    sc = load_scene(a, scene_name)
    sp = load_split(split_dir("/root/mc/runI", "llff", scene_name) / split_filename(3), sc.names)
    imgs, geo = preprocess(sc.images[sp["train"]], "aspect")
    with torch.no_grad():
        g, pose = model.inference(imgs.to(dev))
        h, w = geo["h_in"], geo["w_in"]; ext, intr = pose["extrinsic"], pose["intrinsic"]; v = ext.shape[1]
        ref = model.decoder.forward(g, ext, intr, torch.full((1, v), .01, device=dev), torch.full((1, v), 100., device=dev), (h, w)).color[0, 0].permute(1, 2, 0)
        K = intr[0, 0].clone(); K[0] *= w; K[1] *= h; vm = torch.linalg.inv(ext[0, :1])
        psnr = lambda x: float(-10 * torch.log10(((x.clamp(0, 1) - ref) ** 2).mean()))
        res = {}
        for deg in (3, 4):
            P = gaussians_to_params(g.means[0], g.covariances[0], g.harmonics[0], g.opacities[0], sh_degree=deg)
            for bgname, bg in (("black", None), ("white", torch.ones(1, 3, device=dev))):
                rgb, _, al, _ = render(P, vm, K[None], w, h, sh_degree=deg, backend="gsplat", background=bg)
                res[f"ours deg{deg} {bgname}"] = psnr(rgb[0])
        feats = g.harmonics[0].permute(0, 2, 1).contiguous()
        out, alpha, _ = rasterization(g.means[0], g.rotations[0], g.scales[0], g.opacities[0], feats, vm, K[None], w, h, sh_degree=4,
                                      near_plane=1e-10, backgrounds=torch.ones(1, 3, device=dev), radius_clip=0.1, covars=g.covariances[0], rasterize_mode="classic")
        res["their call, our gsplat"] = psnr(out[0])
        print(scene_name, {k: round(x, 1) for k, x in res.items()}, "alpha mean %.3f, <0.99: %.1f%%" % (float(al.mean()), 100 * float((al < .99).float().mean())), flush=True)
