"""InstantSplat adapter: export, read back its outputs, and score them with our protocol (CPU, fake outputs)."""

import json

import numpy as np
import pytest
import torch

from fewview3d import colmap_io as cio
from fewview3d.experiment import ExperimentConfig, _to_views, evaluate
from fewview3d.geometry import apply_sim3_to_c2w, invert_se3, rotmat_to_qvec
from fewview3d.instantsplat import (export_training_views, read_inria_ply, read_training_cameras, run_name,
                                    score_instantsplat, write_inria_ply)
from fewview3d.splits import make_split
from fewview3d.synthetic import _gt_gaussians, make_synthetic_scene

pytest.importorskip("plyfile")

FAST = dict(with_lpips=False, save_renders=False, pose_refine_steps=40, device="cpu")


def _quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _fake_instantsplat_run(scene, split, gt, src, model, s, R, t, iteration=1000):
    """What InstantSplat would leave behind if it reconstructed the scene perfectly in its own frame."""
    tr = split["train"]
    q_R = torch.tensor(rotmat_to_qvec(R), dtype=torch.float32)
    moved = {
        "means": torch.as_tensor(s * gt["means"].numpy() @ R.T + t, dtype=torch.float32),
        "scales": gt["scales"] + float(np.log(s)),
        "quats": _quat_mul(q_R.expand_as(gt["quats"]), gt["quats"]),
        "opacities": gt["opacities"], "sh0": gt["sh0"], "shN": torch.zeros(len(gt["means"]), 15, 3),
    }
    write_inria_ply(model / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply", moved)
    w2c = invert_se3(apply_sim3_to_c2w(invert_se3(scene.w2c[tr]), s, R, t))
    (model / "pose" / f"ours_{iteration}").mkdir(parents=True)
    np.save(model / "pose" / f"ours_{iteration}" / "pose_optimized.npy", w2c.astype(np.float32))
    sparse = src / f"sparse_{len(tr)}" / "0"
    sparse.mkdir(parents=True)
    names = sorted(p.name for p in (src / "images").iterdir())
    K = scene.K[tr[0]]
    cams = {k + 1: cio.ColmapCamera(k + 1, "PINHOLE", scene.width, scene.height,
                                     np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])) for k in range(len(tr))}
    # the geometry step's poses are deliberately wrong: the optimised ones must be used
    imgs = {k + 1: cio.ColmapImage(k + 1, np.array([1.0, 0, 0, 0]), np.zeros(3), k + 1, names[k], np.zeros(0))
            for k in range(len(tr))}
    cio.write_cameras_bin(sparse / "cameras.bin", cams)
    cio.write_images_bin(sparse / "images.bin", imgs)
    return w2c


def test_ply_roundtrip(tmp_path):
    p = {"means": torch.randn(5, 3), "scales": torch.randn(5, 3), "quats": torch.randn(5, 4),
         "opacities": torch.randn(5), "sh0": torch.randn(5, 1, 3), "shN": torch.randn(5, 15, 3)}
    write_inria_ply(tmp_path / "g.ply", p)
    q = read_inria_ply(tmp_path / "g.ply")
    for k in p:
        assert torch.allclose(p[k], q[k], atol=1e-6), k


def test_instantsplat_output_is_scored_like_our_runs(tmp_path):
    scene, _, _ = make_synthetic_scene()
    split = make_split(len(scene), 3)
    gt = _gt_gaussians()
    src, model = tmp_path / "src", tmp_path / "model"
    names = export_training_views(scene, split, src)
    assert names == sorted(names) and len(names) == 3 and (src / "images" / names[0]).exists()
    rng = np.random.default_rng(1)
    A = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R = A * np.sign(np.linalg.det(A))
    s, t = 0.4, np.array([0.3, -1.0, 2.0])
    w2c = _fake_instantsplat_run(scene, split, gt, src, model, s, R, t)
    w2c_read, K_read = read_training_cameras(src, model, 3, 1000)
    assert np.allclose(w2c_read, w2c, atol=1e-5) and np.allclose(K_read, scene.K[split["train"]])

    cfg = ExperimentConfig(**FAST)
    res = score_instantsplat(scene, split, src, model, tmp_path / "out", cfg)
    # reference: the same Gaussians scored in the COLMAP frame with the same protocol
    te = split["test"]
    ref_views = _to_views(scene.images[te], scene.K[te], scene.w2c[te], [scene.names[i] for i in te], torch.device("cpu"))
    gt_full = {**gt, "shN": torch.zeros(len(gt["means"]), 15, 3)}
    ref = evaluate(gt_full, ref_views, cfg, refine=False)["mean"]
    assert res["metrics"]["psnr_before_refine"] == pytest.approx(ref["psnr"], abs=0.05)
    assert res["metrics"]["psnr"] > 25
    d = res["diagnostics"]
    assert d["train_pose_error"]["rot_err_deg_max"] < 0.02 and d["focal_rel_error"] < 1e-6  # poses saved as float32
    assert d["train_pose_error"]["sim3_scale"] == pytest.approx(s, rel=1e-4)
    saved = json.loads((tmp_path / "out" / "results.json").read_text())
    assert saved["run"] == run_name(3) == "pose-instantsplat_prior-none_3v_seed0"
    assert saved["config"]["pose_source"] == "instantsplat"

    # a split that does not match the exported images is refused
    other = make_split(len(scene), 4)
    with pytest.raises(ValueError, match="other training views"):
        score_instantsplat(scene, other, src, model, None, cfg)


FAKE_INIT_GEO = '''
import argparse, os, sys
from pathlib import Path
import numpy as np
from utils.sfm_utils import split_train_test
sys.path.insert(0, os.environ["FEWVIEW_ROOT"])
from fewview3d import colmap_io as cio
ap = argparse.ArgumentParser()
ap.add_argument("-s"); ap.add_argument("-m"); ap.add_argument("--n_views", type=int)
ap.add_argument("--focal_avg", action="store_true"); ap.add_argument("--co_vis_dsp", action="store_true")
ap.add_argument("--conf_aware_ranking", action="store_true"); ap.add_argument("--ckpt_path")
a = ap.parse_args()
files = sorted(os.listdir(Path(a.s) / "images"))
train, test = split_train_test(files, 8, a.n_views)
assert train == files and len(test) == 1, (train, test)
d = np.load(os.environ["FAKE_IS"])
sp = Path(a.s) / f"sparse_{a.n_views}" / "0"; sp.mkdir(parents=True)
K = d["K"]
cio.write_cameras_bin(sp / "cameras.bin", {k + 1: cio.ColmapCamera(k + 1, "PINHOLE", int(d["wh"][0]), int(d["wh"][1]),
    np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])) for k in range(len(train))})
cio.write_images_bin(sp / "images.bin", {k + 1: cio.ColmapImage(k + 1, np.array([1.0, 0, 0, 0]), np.zeros(3), k + 1,
    n, np.zeros(0)) for k, n in enumerate(train)})
'''

FAKE_TRAIN = '''
import argparse, os, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.environ["FEWVIEW_ROOT"])
from fewview3d.instantsplat import write_inria_ply
ap = argparse.ArgumentParser()
ap.add_argument("-s"); ap.add_argument("-m"); ap.add_argument("-r"); ap.add_argument("--n_views")
ap.add_argument("--iterations", type=int); ap.add_argument("--pp_optimizer", action="store_true")
ap.add_argument("--optim_pose", action="store_true")
a = ap.parse_args()
d = np.load(os.environ["FAKE_IS"])
g = {k: torch.as_tensor(d[k]) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
write_inria_ply(Path(a.m) / "point_cloud" / f"iteration_{a.iterations}" / "point_cloud.ply", g)
p = Path(a.m) / "pose" / f"ours_{a.iterations}"; p.mkdir(parents=True)
np.save(p / "pose_optimized.npy", d["w2c"])
'''


def test_run_instantsplat_script_with_a_stand_in(tmp_path, monkeypatch):
    """The driver end to end, with stand-ins for InstantSplat's init_geo.py and train.py."""
    import subprocess
    import sys
    from pathlib import Path

    from fewview3d.splits import load_split

    from test_tools import _export_colmap, _run

    root = Path(__file__).resolve().parents[1]
    scene, _, _ = make_synthetic_scene()
    data, work, fake = tmp_path / "data", tmp_path / "work", tmp_path / "InstantSplat"
    _export_colmap(scene, data / "llff" / "fern")
    _run("make_splits.py", "--data-root", data, "--work-root", work, "--dataset", "llff", "--scenes", "fern",
         "--factor", 1, "--views", 3)
    split = load_split(work / "splits/llff/fern/split_3views.json")
    gt = _gt_gaussians()
    tr = split["train"]
    np.savez(tmp_path / "fake.npz", K=scene.K[tr[0]], wh=np.array([scene.width, scene.height]), w2c=scene.w2c[tr],
             means=gt["means"].numpy(), scales=gt["scales"].numpy(), quats=gt["quats"].numpy(),
             opacities=gt["opacities"].numpy(), sh0=gt["sh0"].numpy(), shN=np.zeros((len(gt["means"]), 15, 3), np.float32))
    (fake / "utils").mkdir(parents=True)
    (fake / "utils" / "__init__.py").write_text("")
    (fake / "utils" / "sfm_utils.py").write_text("def split_train_test(files, llffhold=8, n_views=None, verbose=True):\n"
                                                 "    raise AssertionError('must be replaced by the wrapper')\n")
    (fake / "init_geo.py").write_text(FAKE_INIT_GEO)
    (fake / "train.py").write_text(FAKE_TRAIN)
    env = {**__import__("os").environ, "FAKE_IS": str(tmp_path / "fake.npz"), "FEWVIEW_ROOT": str(root)}
    cmd = [sys.executable, str(root / "scripts" / "run_instantsplat.py"), "--data-root", str(data), "--work-root",
           str(work), "--dataset", "llff", "--scenes", "fern", "--factor", "1", "--views", "3", "--instantsplat-dir",
           str(fake), "--device", "cpu", "--no-with-lpips", "--pose-refine-steps", "20"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "1 run now, 0 failed" in proc.stdout
    res = json.loads((work / "outputs/llff/fern/pose-instantsplat_prior-none_3v_seed0/results.json").read_text())
    assert res["metrics"]["psnr"] > 25 and res["diagnostics"]["mv_model"] == "mast3r"
    # rerun: already done
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert "1 already done" in proc.stdout
    out = _run("aggregate.py", "--work-root", work, "--out", tmp_path / "res")
    md = (tmp_path / "res" / "RESULTS.md").read_text()
    assert "| llff | 3 | instantsplat | none |" in md and "InstantSplat" in md
