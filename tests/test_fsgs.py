"""FSGS export: COLMAP text cameras that round-trip, near/far bounds, initial cloud, centred principal point."""

import numpy as np

from fewview3d.fsgs import export_fsgs_scene, fsgs_args, near_far, shift_image
from fewview3d.geometry import qvec_to_rotmat
from fewview3d.splits import make_split
from fewview3d.synthetic import make_synthetic_scene


def test_export_round_trips_cameras_and_points(tmp_path):
    from plyfile import PlyData

    scene, _, _ = make_synthetic_scene()
    tr = make_split(len(scene), 3)["train"]
    xyz = np.random.default_rng(0).uniform([-2, -2, 3], [2, 2, 7], size=(300, 3))
    rgb = np.random.default_rng(1).uniform(size=(300, 3))
    names = export_fsgs_scene(scene.images[tr], scene.K[tr], scene.w2c[tr], xyz, rgb, tmp_path, 3)
    assert names == ["000.png", "001.png", "002.png"]
    cams = [ln.split() for ln in (tmp_path / "sparse/0/cameras.txt").read_text().splitlines() if not ln.startswith("#")]
    lines = [ln for ln in (tmp_path / "sparse/0/images.txt").read_text().split("\n")[1:]]
    ims = [lines[2 * k].split() for k in range(3)]  # header line + (empty) points line per image
    assert all(lines[2 * k + 1] == "" for k in range(3))
    for k, im in enumerate(ims):
        assert im[9] == names[k] and int(im[0]) == k + 1
        np.testing.assert_allclose(qvec_to_rotmat(np.array(im[1:5], float)), scene.w2c[tr[k]][:3, :3], atol=1e-9)
        np.testing.assert_allclose(np.array(im[5:8], float), scene.w2c[tr[k]][:3, 3], atol=1e-9)
        assert cams[k][1] == "PINHOLE" and float(cams[k][6]) == scene.width / 2
    b = np.load(tmp_path / "poses_bounds.npy")
    assert b.shape == (3, 17) and (b[:, -2] < b[:, -1]).all() and (b[:, -2] > 0).all()
    v = PlyData.read(str(tmp_path / "3_views" / "dense" / "fused.ply")).elements[0]
    np.testing.assert_allclose(np.stack([v["x"], v["y"], v["z"]], 1), xyz, rtol=1e-6)
    assert "nx" in v.data.dtype.names and v["red"].dtype == np.uint8


def test_shift_image_moves_the_principal_point_to_the_centre():
    img = np.zeros((30, 40, 3), np.uint8)
    img[10, 25] = 255  # the principal point pixel
    K = np.array([[50.0, 0, 25.0], [0, 50.0, 10.0], [0, 0, 1]])
    out = shift_image(img, K)
    assert out[15, 20].max() == 255


def test_near_far_and_args():
    w2c = np.tile(np.eye(4), (2, 1, 1))
    xyz = np.stack([np.zeros(100), np.zeros(100), np.linspace(2, 10, 100)], 1)
    nf = near_far(xyz, w2c)
    assert nf[0, 0] < 2.2 and nf[0, 1] > 9.8
    assert "--depth_pseudo_weight" in fsgs_args("mipnerf360", 12) and "--sample_pseudo_interval" in fsgs_args("llff", 3)


FAST = ["--pose-refine-steps", 5, "--max-init-points", 300]
FAKE_TRAIN = r'''
import argparse, numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement
p = argparse.ArgumentParser()
p.add_argument("-s"); p.add_argument("-m"); p.add_argument("--n_views", type=int); p.add_argument("--iterations", type=int)
args, _ = p.parse_known_args()
v = PlyData.read(str(Path(args.s) / f"{args.n_views}_views/dense/fused.ply")).elements[0]
n = len(v["x"])
assert len(list((Path(args.s) / "images").glob("*.png"))) == args.n_views
cols = [("x", v["x"]), ("y", v["y"]), ("z", v["z"])]
for c, k in enumerate(("red", "green", "blue")):
    cols.append((f"f_dc_{c}", (v[k] / 255.0 - 0.5) / 0.28209479177387814))
cols += [(f"f_rest_{j}", np.zeros(n)) for j in range(45)]
cols += [("opacity", np.full(n, 2.0))] + [(f"scale_{c}", np.full(n, -2.0)) for c in range(3)]
cols += [("rot_0", np.ones(n))] + [(f"rot_{c}", np.zeros(n)) for c in (1, 2, 3)]
arr = np.empty(n, dtype=[(k, "f4") for k, _ in cols])
for k, a in cols:
    arr[k] = a
out = Path(args.m) / "point_cloud" / f"iteration_{args.iterations}" / "point_cloud.ply"
out.parent.mkdir(parents=True)
PlyData([PlyElement.describe(arr, "vertex")]).write(str(out))
'''


def test_run_fsgs_end_to_end_with_a_stand_in(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    from fewview3d.aggregate import collect, method_table
    from fewview3d.priors import mv_prior_path, save_mv_prior
    from fewview3d.synthetic import fake_multiview_prior
    from test_tools import ROOT, _export_colmap, _run

    scene, depth, _ = make_synthetic_scene()
    data, work, fake = tmp_path / "data", tmp_path / "work", tmp_path / "FSGS"
    fake.mkdir()
    (fake / "train.py").write_text(FAKE_TRAIN)
    _export_colmap(scene, data / "llff" / "fern")
    common = ["--data-root", data, "--work-root", work, "--dataset", "llff", "--scenes", "fern", "--factor", 1]
    _run("make_splits.py", *common, "--views", 3)
    split = json.loads((work / "splits/llff/fern/split_3views.json").read_text())
    save_mv_prior(mv_prior_path(work / "priors/llff/fern", 3), fake_multiview_prior(scene, depth, split["train"]))
    out = _run("run_fsgs.py", *common, "--views", 3, "--fsgs-dir", fake, "--fsgs-python", sys.executable,
               "--iterations", 10, "--device", "cpu", "--no-with-lpips", *FAST)
    assert "2 run now, 0 failed" in out, out
    runs = sorted(p.parent.name for p in (work / "outputs/llff/fern").glob("*/results.json"))
    assert runs == ["pose-colmap_prior-none_3v_seed0_init-prior_method-fsgs", "pose-vggt_prior-none_3v_seed0_method-fsgs"]
    res = json.loads((work / "outputs/llff/fern" / runs[1] / "results.json").read_text())
    assert res["method"] == "fsgs" and res["pose_refined"] and res["metrics"]["psnr_before_refine"] is not None
    assert "1 already done, 0 run now" in _run("run_fsgs.py", *common, "--views", 3, "--fsgs-dir", fake, "--poses", "vggt",
                                        "--fsgs-python", sys.executable, "--iterations", 10, "--device", "cpu", *FAST)
    table = method_table(collect(work / "outputs"))
    assert "| llff | 3 | FSGS |" in table, table
    # a failing FSGS run is reported and makes the script exit non-zero (so the wrapper retries it)
    (fake / "train.py").write_text("raise SystemExit(3)")
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/run_fsgs.py"), *map(str, common), "--views", "3",
                           "--fsgs-dir", str(fake), "--fsgs-python", sys.executable, "--scenes", "fern",
                           "--work-root", str(tmp_path / "w2"), "--device", "cpu"], capture_output=True, text=True)
    assert proc.returncode == 1


def test_honest_eval_scores_an_external_ply(tmp_path):
    import json
    import sys

    from fewview3d.geometry import align_cameras_sim3, apply_sim3_to_c2w, invert_se3  # noqa: F401
    from fewview3d.instantsplat import write_inria_ply
    from fewview3d.synthetic import make_synthetic_scene as mk
    from test_tools import _export_colmap, _run

    import fewview3d.synthetic as syn

    scene, _, _ = mk()
    data, work = tmp_path / "data", tmp_path / "work"
    _export_colmap(scene, data / "llff" / "fern")
    common = ["--data-root", data, "--work-root", work, "--dataset", "llff", "--factor", 1]
    _run("make_splits.py", *common, "--scenes", "fern", "--views", 3)
    split = json.loads((work / "splits/llff/fern/split_3views.json").read_text())
    gt = syn._gt_gaussians()
    gt["shN"] = __import__("torch").zeros(len(gt["means"]), 15, 3)
    # the "external" model lives in a scaled, shifted frame; its cameras say so
    s, t = 2.0, np.array([1.0, -2.0, 0.5])
    moved = {**gt, "means": gt["means"] * s + __import__("torch").tensor(t, dtype=__import__("torch").float32),
             "scales": gt["scales"] + np.log(s)}
    write_inria_ply(tmp_path / "m.ply", moved)
    c2w = invert_se3(scene.w2c[split["train"]])
    c2w = apply_sim3_to_c2w(c2w, s, np.eye(3), t)
    cams = {"names": split["train_names"], "w2c": invert_se3(c2w).tolist(), "K": scene.K[split["train"]].tolist()}
    (tmp_path / "cams.json").write_text(json.dumps(cams))
    out = _run("honest_eval.py", *common, "--scene", "fern", "--views", 3, "--ply", tmp_path / "m.ply",
               "--cameras", tmp_path / "cams.json", "--pose-refine-steps", 5, "--no-with-lpips", "--device", "cpu",
               "--sh-degree", 3, "--out", tmp_path / "ev", "--split-eval")
    row = out.strip().splitlines()[-1].split("|")
    assert float(row[2]) > 30, out  # the exact scene, correctly aligned
    assert float(row[6]) < 0.01  # zero training-pose error
    assert json.loads((tmp_path / "ev/results.json").read_text())["metrics"]["psnr_split_heldout"] > 30
