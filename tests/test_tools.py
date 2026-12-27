"""Tests for the command-line tools, the aggregation tables and the prior runners (no GPU needed)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fewview3d import colmap_io as cio
from fewview3d.aggregate import collect, leakage_table, prior_gain_rows, report, seed_mean_std
from fewview3d.geometry import rotmat_to_qvec
from fewview3d.priors import mv_prior_path, save_mv_prior
from fewview3d.priors.vggt_runner import predictions_to_prior, preprocess, vggt_input_size
from fewview3d.synthetic import fake_mono_disparity, fake_multiview_prior, make_synthetic_scene

ROOT = Path(__file__).resolve().parents[1]


def test_vggt_input_size_and_preprocess():
    assert vggt_input_size(504, 378) == (518, 392)  # LLFF at 1/8 resolution
    assert vggt_input_size(378, 504) == (392, 518)
    for w, h in [(504, 378), (1297, 840), (640, 640), (300, 900)]:
        ww, hh = vggt_input_size(w, h)
        assert ww % 14 == 0 and hh % 14 == 0 and max(ww, hh) == 518
    x = preprocess(np.random.default_rng(0).integers(0, 255, (2, 378, 504, 3), dtype=np.uint8))
    assert x.shape == (2, 3, 392, 518) and 0 <= x.min() and x.max() <= 1


def test_predictions_to_prior_builds_4x4_poses():
    extr = np.tile(np.eye(4)[:3], (3, 1, 1))
    extr[:, :3, 3] = [[0, 0, 0], [1, 0, 0], [0, 2, 0]]
    prior = predictions_to_prior(["a", "b", "c"], extr, np.tile(np.eye(3), (3, 1, 1)),
                                 np.ones((3, 4, 6)), np.ones((3, 4, 6)))
    assert prior.w2c.shape == (3, 4, 4) and np.allclose(prior.w2c[:, 3], [0, 0, 0, 1])
    assert prior.proc_hw == (4, 6)
    with pytest.raises(ValueError):
        predictions_to_prior(["a"], extr, np.eye(3)[None], np.ones((3, 4, 6)), np.ones((3, 4, 6)))


def _fake_result(root, dataset, scene, pose, prior, seed, psnr):
    run = f"pose-{pose}_prior-{prior}_3v_seed{seed}"
    d = root / "outputs" / dataset / scene / run
    d.mkdir(parents=True)
    res = {"scene": scene, "config": {"n_views": 3, "pose_source": pose, "depth_prior": prior, "seed": seed},
           "stats": {"n_gaussians": 10}, "metrics": {"psnr": psnr, "ssim": 0.5, "lpips": None},
           "diagnostics": {}}
    (d / "results.json").write_text(json.dumps(res))


def test_aggregation_tables(tmp_path):
    # made-up numbers, chosen so that every derived quantity is easy to check by hand
    values = {("fern", "colmap", "none"): 20, ("fern", "colmap", "mono"): 22, ("fern", "vggt", "none"): 17,
              ("fern", "vggt", "mono"): 18, ("room", "colmap", "none"): 24, ("room", "colmap", "mono"): 23,
              ("room", "vggt", "none"): 20, ("room", "vggt", "mono"): 19}
    for (scene, pose, prior), v in values.items():
        for seed in (0, 1):
            _fake_result(tmp_path, "llff", scene, pose, prior, seed, v + seed)
    rows = collect(tmp_path / "outputs")
    assert len(rows) == 16
    cell = [r for r in rows if r["pose"] == "colmap" and r["prior"] == "none"]
    mean, std, n = seed_mean_std(cell, "psnr")
    assert mean == pytest.approx(22.5) and std == pytest.approx(0.5) and n == 2
    gains = {(g["scene"], g["pose"]): g["gain"] for g in prior_gain_rows(rows)}
    assert gains[("fern", "colmap")] == pytest.approx(2) and gains[("room", "vggt")] == pytest.approx(-1)
    assert "| llff | 3 | none | VGGT | 22.50 | 19.00 | +3.50 | 2 |" in leakage_table(rows)
    text = report(rows)
    assert "| llff | 3 | colmap | mono | textureless | -1.00 | 1 | 1 |" in text
    assert "| llff | 3 | colmap | mono | foliage | +2.00 | 1 | 0 |" in text


def test_leakage_control_table(tmp_path):
    # (pose, tag, refined psnr, unrefined psnr) per scene, made up
    for scene in ("fern", "room"):
        for pose, tag, ref, raw in [("colmap", "", 20.0, 19.0), ("colmap", "init-prior", 21.0, 20.0),
                                    ("vggt", "", 18.0, 16.0)]:
            run = f"pose-{pose}_prior-none_3v_seed0" + (f"_{tag}" if tag else "")
            d = tmp_path / "outputs" / "llff" / scene / run
            d.mkdir(parents=True)
            d.joinpath("results.json").write_text(json.dumps({
                "scene": scene, "config": {"n_views": 3, "pose_source": pose, "depth_prior": "none", "seed": 0},
                "stats": {"n_gaussians": 10}, "pose_refined": True, "diagnostics": {},
                "metrics": {"psnr": ref, "ssim": 0.5, "lpips": None, "psnr_before_refine": raw}}))
    text = report(collect(tmp_path / "outputs"))
    assert "| llff | 3 | COLMAP poses, SfM init | 20.00 | 19.00 | 2 |" in text
    assert "| llff | 3 | COLMAP poses, VGGT init | 21.00 | 20.00 | 2 |" in text
    assert "| llff | 3 | VGGT poses, VGGT init | 18.00 | 16.00 | 2 |" in text
    assert "| llff | 3 | none | VGGT | 20.00 | 18.00 | +2.00 | 2 |" in text  # the control run stays out of the main tables


def _fake_run(root, scene, run, pose, prior, seed, psnr, raw=None, n_views=3):
    d = root / "outputs" / "llff" / scene / run
    d.mkdir(parents=True)
    d.joinpath("results.json").write_text(json.dumps({
        "scene": scene, "config": {"n_views": n_views, "pose_source": pose, "depth_prior": prior, "seed": seed},
        "stats": {"n_gaussians": 10}, "pose_refined": True, "diagnostics": {},
        "metrics": {"psnr": psnr, "ssim": 0.5, "lpips": 0.3, "psnr_before_refine": psnr if raw is None else raw}}))


def test_second_pose_estimator_gets_its_own_control_block(tmp_path):
    for scene in ("fern", "room"):
        for pose, tag, ref, raw in [("colmap", "", 20.0, 19.0), ("colmap", "init-prior", 21.0, 20.0),
                                    ("vggt", "", 18.0, 16.0), ("colmap", "init-prior_mv-da3", 20.5, 19.5),
                                    ("da3", "", 19.0, 17.0)]:
            run = f"pose-{pose}_prior-none_3v_seed0" + (f"_{tag}" if tag else "")
            _fake_run(tmp_path, scene, run, pose, "none", 0, ref, raw)
    text = report(collect(tmp_path / "outputs"))
    assert "| llff | 3 | COLMAP poses, VGGT init | 21.00 | 20.00 | 2 |" in text
    assert "| llff | 3 | COLMAP poses, DA3 init | 20.50 | 19.50 | 2 |" in text
    assert "| llff | 3 | DA3 poses, DA3 init | 19.00 | 17.00 | 2 |" in text
    assert "| llff | 3 | none | DA3 | 20.00 | 19.00 | +1.00 | 2 |" in text
    assert "| llff | 3 | none | VGGT | 20.00 | 18.00 | +2.00 | 2 |" in text


def test_depth_weight_table(tmp_path):
    from fewview3d.aggregate import depth_weight_table, split_lambda_tag

    assert split_lambda_tag("init-prior_ld0.2") == ("init-prior", 0.2)
    assert split_lambda_tag("ld0.0125") == ("", 0.0125)
    assert split_lambda_tag("") == ("", None) and split_lambda_tag("poseopt") == ("poseopt", None)
    for scene in ("fern", "room"):
        for seed in (0, 1):
            _fake_run(tmp_path, scene, f"pose-vggt_prior-none_3v_seed{seed}", "vggt", "none", seed, 17.0)
            for lam, psnr in ((None, 18.0), (0.2, 18.5), (0.0125, 17.5)):
                run = f"pose-vggt_prior-mono_3v_seed{seed}" + (f"_ld{lam:g}" if lam else "")
                _fake_run(tmp_path, scene, run, "vggt", "mono", seed, psnr)
    # a lambda run on one scene only: compared on the common scenes, so fern alone
    _fake_run(tmp_path, "fern", "pose-vggt_prior-vggt_3v_seed0", "vggt", "vggt", 0, 18.0)
    _fake_run(tmp_path, "room", "pose-vggt_prior-vggt_3v_seed0", "vggt", "vggt", 0, 10.0)
    _fake_run(tmp_path, "fern", "pose-vggt_prior-vggt_3v_seed0_ld0.2", "vggt", "vggt", 0, 19.0)
    rows = collect(tmp_path / "outputs")
    table = depth_weight_table(rows)
    assert "| llff | 3 | vggt | mono | 0.0125 | 17.50 ± 0.00 | 0.500 ± 0.000 | 0.300 ± 0.000 | +0.50 | 2 | 2 |" in table
    assert "| llff | 3 | vggt | mono | 0.05 | 18.00 ± 0.00 |" in table
    assert "| llff | 3 | vggt | mono | 0.2 | 18.50 ± 0.00 |" in table
    assert "| llff | 3 | vggt | vggt | 0.05 | 18.00 ± 0.00 | 0.500 ± 0.000 | 0.300 ± 0.000 | +1.00 | 1 | 1 |" in table
    assert "| llff | 3 | vggt | vggt | 0.2 | 19.00 ± 0.00 |" in table
    assert "Depth-prior weight" in report(rows)
    # ablation runs stay out of the main table
    assert "| llff | 3 | vggt | mono | 18.00 ± 0.00 |" in report(rows)


def test_matched_init_prior_table(tmp_path):
    # (pose, prior, tag, psnr per scene), made up
    for scene, bump in (("fern", 0.0), ("room", 2.0)):
        for pose, prior, tag, psnr in [("colmap", "none", "init-prior", 20.0), ("colmap", "mono", "init-prior", 21.0),
                                       ("colmap", "mono", "", 30.0), ("vggt", "none", "", 18.0),
                                       ("vggt", "vggt_conf", "", 18.5)]:
            run = f"pose-{pose}_prior-{prior}_3v_seed0" + (f"_{tag}" if tag else "")
            d = tmp_path / "outputs" / "llff" / scene / run
            d.mkdir(parents=True)
            d.joinpath("results.json").write_text(json.dumps({
                "scene": scene, "config": {"n_views": 3, "pose_source": pose, "depth_prior": prior, "seed": 0},
                "stats": {"n_gaussians": 10}, "pose_refined": True, "diagnostics": {},
                "metrics": {"psnr": psnr + bump, "ssim": 0.5, "lpips": 0.3, "psnr_before_refine": psnr}}))
    text = report(collect(tmp_path / "outputs"))
    assert "| llff | 3 | COLMAP poses, VGGT init | none | 21.00 ± 0.00 | 0.500 ± 0.000 | 0.300 ± 0.000 | — | 2 | 1 |" in text
    assert "| llff | 3 | COLMAP poses, VGGT init | mono | 22.00 ± 0.00 | 0.500 ± 0.000 | 0.300 ± 0.000 | +1.00 | 2 | 1 |" in text
    assert "| llff | 3 | VGGT poses, VGGT init | vggt_conf | 19.50 ± 0.00 | 0.500 ± 0.000 | 0.300 ± 0.000 | +0.50 | 2 | 1 |" in text
    assert "| llff | 3 | colmap | mono | 31.00 ± 0.00 |" in text  # the untagged run stays in the main table


def test_training_pose_table_and_chart(tmp_path):
    # (pose, prior, tag, psnr, psnr before test-pose refinement, rot err before, rot err after), made up
    for scene, bump in (("fern", 0.0), ("room", 2.0)):
        for pose, prior, tag, psnr, raw, rot, rot_after in [
            ("vggt", "none", "", 18.0, 16.0, 1.0, None), ("vggt", "none", "poseopt", 19.0, 18.0, 1.0, 0.5),
            ("vggt", "none", "poseopt-lr0.001", 18.5, 17.0, 1.0, 0.8),
            ("colmap", "none", "init-prior", 20.0, 19.5, None, None),
            ("colmap", "none", "init-prior_poseopt", 19.8, 19.0, None, 0.1),
            ("vggt", "mono", "poseopt", 25.0, 25.0, 1.0, 0.5),  # no fixed counterpart: left out
        ]:
            run = f"pose-{pose}_prior-{prior}_3v_seed0" + (f"_{tag}" if tag else "")
            d = tmp_path / "outputs" / "llff" / scene / run
            d.mkdir(parents=True)
            diag = {}
            if rot is not None:
                diag["train_pose_error"] = {"rot_err_deg_mean": rot, "rel_centre_err_mean": 0.01}
            if rot_after is not None:
                diag["train_pose_error_after_opt"] = {"rot_err_deg_mean": rot_after, "rel_centre_err_mean": 0.01}
            d.joinpath("results.json").write_text(json.dumps({
                "scene": scene, "config": {"n_views": 3, "pose_source": pose, "depth_prior": prior, "seed": 0},
                "stats": {"n_gaussians": 10}, "pose_refined": True, "diagnostics": diag,
                "metrics": {"psnr": psnr + bump, "ssim": 0.5, "lpips": 0.3, "psnr_before_refine": raw + bump}}))
    text = report(collect(tmp_path / "outputs"))
    assert "| llff | 3 | VGGT poses, VGGT init | none | fixed | 19.00 | — | 17.00 | 1.00 | 2 |" in text
    assert "| llff | 3 | VGGT poses, VGGT init | none | refined | 20.00 | +1.00 | 19.00 | 0.50 | 2 |" in text
    assert "| llff | 3 | VGGT poses, VGGT init | none | refined (lr 0.001) | 19.50 | +0.50 | 18.00 | 0.80 | 2 |" in text
    assert "| llff | 3 | COLMAP poses, VGGT init | none | fixed | 21.00 | — | 20.50 | — | 2 |" in text
    assert "| llff | 3 | COLMAP poses, VGGT init | none | refined | 20.80 | -0.20 | 20.00 | 0.10 | 2 |" in text
    assert "| mono |" not in text.split("## Refining the training poses")[1].split("##")[0]
    assert "2 runs." in text  # poseopt runs stay out of the main tables
    md = tmp_path / "RESULTS.md"
    md.write_text(text)
    _run("plot_results.py", md, "--out", tmp_path / "fig", "--prefix", "t", "--views", 3)
    assert (tmp_path / "fig" / "t_poseopt.png").stat().st_size > 10_000


def test_poseopt_run_name():
    from fewview3d.experiment import ExperimentConfig
    assert ExperimentConfig(pose_source="vggt").run_name() == "pose-vggt_prior-none_3v_seed0"
    assert ExperimentConfig(pose_source="vggt", optimize_train_poses=True).run_name().endswith("_seed0_poseopt")
    assert ExperimentConfig(init="prior", optimize_train_poses=True, lr_pose=1e-3).run_name().endswith(
        "_init-prior_poseopt-lr0.001")


def _export_colmap(scene, root):
    (root / "images").mkdir(parents=True)
    (root / "sparse" / "0").mkdir(parents=True)
    K = scene.K[0]
    cams = {1: cio.ColmapCamera(1, "PINHOLE", scene.width, scene.height, np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]]))}
    ids_per_view = [[] for _ in scene.names]
    for j, views in enumerate(scene.point_views):
        for v in views:
            ids_per_view[v].append(j + 1)
    images = {}
    for i, name in enumerate(scene.names):
        Image.fromarray(scene.images[i]).save(root / "images" / name)
        images[i + 1] = cio.ColmapImage(i + 1, rotmat_to_qvec(scene.w2c[i][:3, :3]), scene.w2c[i][:3, 3], 1, name,
                                        np.array(ids_per_view[i], dtype=np.int64))
    cio.write_cameras_bin(root / "sparse/0/cameras.bin", cams)
    cio.write_images_bin(root / "sparse/0/images.bin", images)
    cio.write_points3D_bin(root / "sparse/0/points3D.bin", np.arange(len(scene.points)) + 1, scene.points, scene.points_rgb)


def _run(script, *args):
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout


def test_scripts_end_to_end_on_a_colmap_export(tmp_path):
    """make_splits -> train (both protocols) -> aggregate, through the real command-line entry points."""
    scene, depth, _ = make_synthetic_scene()
    data, work = tmp_path / "data", tmp_path / "work"
    _export_colmap(scene, data / "llff" / "fern")
    common = ["--data-root", data, "--work-root", work, "--dataset", "llff", "--scenes", "fern", "--factor", 1]
    out = _run("make_splits.py", *common, "--views", 3)
    assert "3 train / 3 test of 17 images" in out
    split = json.loads((work / "splits/llff/fern/split_3views.json").read_text())

    # stand-ins for the GPU prior scripts
    pdir = work / "priors/llff/fern"
    save_mv_prior(mv_prior_path(pdir, 3), fake_multiview_prior(scene, depth, split["train"]))
    (pdir / "mono").mkdir()
    for i in split["train"]:
        np.save(pdir / "mono" / (Path(scene.names[i]).stem + ".npy"), fake_mono_disparity(depth[i]))

    fast = ["--max-steps", 60, "--no-with-lpips", "--pose-refine-steps", 20, "--max-init-points", 300,
            "--device", "cpu"]
    # existing priors are kept, so the GPU models are never loaded here
    out = _run("estimate_vggt.py", *common, "--views", 3, "--device", "cpu")
    assert "kept existing" in out and (pdir / "vggt_3views_pose_error.json").exists()
    assert "(0 new)" in _run("precompute_mono_depth.py", *common, "--views", 3, "--device", "cpu")

    _run("train.py", *common, "--n-views", 3, *fast)
    cells = ["--cells", "colmap:mono", "vggt:vggt", "vggt:vggt_conf"]
    out = _run("run_sweep.py", *common, "--views", 3, "--seeds", 0, *cells, "--time-budget-hours", 1e-9, *fast)
    assert "3 not started (time budget)" in out
    _run("run_sweep.py", *common, "--views", 3, "--seeds", 0, *cells, "--no-save-gaussians", *fast)
    again = _run("run_sweep.py", *common, "--views", 3, "--seeds", 0, *cells, *fast)
    assert "3 already done, 0 run now" in again  # resumable
    runs = sorted(p.parent.name for p in (work / "outputs/llff/fern").glob("*/results.json"))
    assert runs == ["pose-colmap_prior-mono_3v_seed0", "pose-colmap_prior-none_3v_seed0",
                    "pose-vggt_prior-vggt_3v_seed0", "pose-vggt_prior-vggt_conf_3v_seed0"]
    assert (work / "outputs/llff/fern" / runs[0] / "renders").exists()
    assert not (work / "outputs/llff/fern" / runs[0] / "gaussians.pt").exists()
    assert (work / "outputs/llff/fern" / runs[1] / "gaussians.pt").exists()
    out = _run("run_sweep.py", *common, "--views", 3, "--seeds", 0, "--cells", "colmap:none:prior", "colmap:none",
               "--test-pose-refine", "off", *fast)
    assert "rerun pose-colmap_prior-none_3v_seed0" in out and "2 run now" in out
    assert (work / "outputs/llff/fern/pose-colmap_prior-none_3v_seed0_init-prior/results.json").exists()
    # prior cells under COLMAP poses with the VGGT init (matched-initialisation follow-up)
    out = _run("run_sweep.py", *common, "--views", 3, "--seeds", 0, "--cells", "colmap:mono:prior",
               "colmap:vggt:prior", "colmap:vggt_conf:prior", "--test-pose-refine", "off", *fast)
    assert "3 run now, 0 failed" in out
    for prior, conf_mode in (("mono", None), ("vggt", "none"), ("vggt_conf", "soft")):
        res = json.loads((work / f"outputs/llff/fern/pose-colmap_prior-{prior}_3v_seed0_init-prior/results.json").read_text())
        assert res["diagnostics"]["init"] == "prior"
        if conf_mode:
            assert res["diagnostics"]["conf_mode_used"] == conf_mode
            assert res["diagnostics"]["depth_align_used"] == "scale_shift"
    plain = json.loads((work / "outputs/llff/fern" / runs[2] / "results.json").read_text())
    conf = json.loads((work / "outputs/llff/fern" / runs[3] / "results.json").read_text())
    assert plain["diagnostics"]["conf_mode_used"] == "none" and conf["diagnostics"]["conf_mode_used"] == "soft"
    table = _run("aggregate.py", "--work-root", work, "--out", work / "results")
    assert "## Main table" in table and (work / "results/results.csv").exists()
    assert "| llff | 3 | COLMAP poses, VGGT init | vggt_conf |" in table
    out = _run("make_figures.py", *common, "--views", 3, "--out", work / "figures")
    fig = work / "figures/llff_3v_fern_renders.jpg"
    assert "wrote" in out and fig.exists() and Image.open(fig).size[0] > 1000
    (work / "results/RESULTS.md").write_text(table)
    out = _run("plot_results.py", work / "results/RESULTS.md", "--out", work / "figures", "--prefix", "t")
    assert (work / "figures/t_priors_psnr.png").exists()


def test_eval_saved_reports_train_and_test(tmp_path):
    scene, _, _ = make_synthetic_scene()
    data, work = tmp_path / "data", tmp_path / "work"
    _export_colmap(scene, data / "llff" / "fern")
    common = ["--data-root", data, "--work-root", work, "--dataset", "llff", "--scenes", "fern", "--factor", 1]
    _run("make_splits.py", *common, "--views", 3)
    _run("train.py", *common, "--n-views", 3, "--max-steps", 60, "--no-with-lpips", "--max-init-points", 300,
         "--device", "cpu")
    run = work / "outputs/llff/fern/pose-colmap_prior-none_3v_seed0"
    out = _run("eval_saved.py", "--data-root", data, "--dataset", "llff", "--factor", 1, "--run", run,
               "--device", "cpu")
    assert "train: mean PSNR" in out and "test: mean PSNR" in out and "train - test PSNR gap" in out
    saved = json.loads((run / "results.json").read_text())
    # the re-evaluation (no test-pose refinement) reproduces the unrefined test PSNR written at the end of training
    test_psnr = float(out.split("test: mean PSNR ")[1].split()[0])
    assert abs(test_psnr - saved["metrics"]["psnr_before_refine"]) < 0.05
    assert len(list((run / "diag").glob("*_render_gt_err.png"))) == len(saved["test_views"])


def test_sweep_shards_split_the_runs(tmp_path):
    scene, depth, _ = make_synthetic_scene()
    data, work = tmp_path / "data", tmp_path / "work"
    _export_colmap(scene, data / "llff" / "fern")
    common = ["--data-root", data, "--work-root", work, "--dataset", "llff", "--scenes", "fern", "--factor", 1]
    _run("make_splits.py", *common, "--views", 3)
    fast = ["--max-steps", 20, "--no-with-lpips", "--pose-refine-steps", 5, "--max-init-points", 200,
            "--device", "cpu", "--no-save-renders", "--views", 3, "--seeds", 0, 1, 2, "--cells", "colmap:none"]
    outs = [_run("run_sweep.py", *common, *fast, "--shard", i, "--num-shards", 2) for i in (0, 1)]
    assert "sweep: 2 runs in total" in outs[0] and "sweep: 1 runs in total" in outs[1]
    runs = sorted(p.parent.name for p in (work / "outputs/llff/fern").glob("*/results.json"))
    assert runs == [f"pose-colmap_prior-none_3v_seed{s}" for s in (0, 1, 2)]


def test_plot_pose_cost(tmp_path):
    md = tmp_path / "R.md"
    md.write_text("## Pose leakage controls: pose source vs initialisation vs refinement\n\n"
                  "| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |\n|---|---|---|---|---|---|\n"
                  "| llff | 6 | COLMAP poses, SfM init | 20.19 | 20.12 | 8 |\n"
                  "| llff | 6 | COLMAP poses, VGGT init | 20.67 | 20.55 | 8 |\n"
                  "| llff | 6 | VGGT poses, VGGT init | 20.04 | 18.22 | 8 |\n")
    sys.path.insert(0, str(ROOT / "scripts"))
    from plot_pose_cost import gaps
    g = gaps([md])
    assert list(g) == [("llff", 6)] and abs(g[("llff", 6)][0] - 0.63) < 1e-9 and abs(g[("llff", 6)][1] - 2.33) < 1e-9
    _run("plot_pose_cost.py", md, "--out", tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 10_000
    md2 = tmp_path / "D.md"
    md2.write_text("## Pose leakage controls: pose source vs initialisation vs refinement\n\n"
                   "| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |\n|---|---|---|---|---|---|\n"
                   "| llff | 6 | COLMAP poses, DA3 init | 20.50 | 20.40 | 8 |\n"
                   "| llff | 6 | DA3 poses, DA3 init | 20.00 | 19.00 | 8 |\n")
    assert abs(gaps([md2], "DA3")[("llff", 6)][1] - 1.40) < 1e-9
    _run("plot_pose_cost.py", md, md2, "--compare", "--out", tmp_path / "cmp.png")
    assert (tmp_path / "cmp.png").stat().st_size > 10_000


def test_plot_lambda(tmp_path):
    md = tmp_path / "L.md"
    md.write_text("## Depth-prior weight (λ_depth) ablation\n\n"
                  "| Dataset | Views | Poses | Depth prior | λ_depth | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |\n"
                  "|---|---|---|---|---|---|---|---|---|---|---|\n"
                  "| llff | 3 | vggt | mono | 0.0125 | 17.64 ± 0.01 | 0.591 ± 0.001 | 0.307 ± 0.000 | n/a | 8 | 3 |\n"
                  "| llff | 3 | vggt | mono | 0.2 | 18.02 ± 0.02 | 0.597 ± 0.000 | 0.304 ± 0.001 | n/a | 8 | 3 |\n"
                  "| llff | 3 | vggt | vggt | 0.2 | 17.97 ± 0.02 | 0.617 ± 0.000 | 0.289 ± 0.000 | n/a | 8 | 3 |\n")
    out = _run("plot_results.py", md, "--out", tmp_path, "--prefix", "t")
    assert "t_lambda.png" in out and (tmp_path / "t_lambda.png").stat().st_size > 10_000


def test_reeval_summary_table_groups_seeds():
    sys.path.insert(0, str(ROOT / "scripts"))
    from reeval_saved import summary_table
    recs = [{"run": f"pose-vggt_prior-none_24v_seed{s}", "scene": sc, "recorded_psnr": 20.0 + s,
             "recorded_psnr_before_refine": 17.0, "focal_rel_error": 0.01,
             "variants": {"long": {"psnr": 20.5 + s}, "long+focal": {"psnr": 21.0 + s, "focal_scale": 1.01}}}
            for s in (0, 1) for sc in ("a", "b")]
    t = summary_table(recs)
    assert "| pose-vggt_prior-none_24v | 4 | 17.00 | 20.50 | 21.00 | 21.50 | 1.0100 | 0.0100 |" in t


def test_reviewer_runs_da3_stage_on_two_shards(tmp_path):
    """The Kaggle driver: a DA3 stage split over two shards, then the DA3 control table."""
    from fewview3d.priors import mv_prior_path, save_mv_prior
    from fewview3d.splits import load_split
    from fewview3d.synthetic import fake_multiview_prior

    scene, depth, _ = make_synthetic_scene()
    data, work = tmp_path / "data", tmp_path / "work"
    _export_colmap(scene, data / "llff" / "fern")
    _run("make_splits.py", "--data-root", data, "--work-root", work, "--dataset", "llff", "--scenes", "fern",
         "--factor", 1, "--views", 3)
    split = load_split(work / "splits/llff/fern/split_3views.json")
    save_mv_prior(mv_prior_path(work / "priors/llff/fern", 3, model="da3"),
                  fake_multiview_prior(scene, depth, split["train"], scale=0.5))
    dry = _run("reviewer_runs.py", "--part", "lambda", "--work-root", work, "--dry-run", "--gpus", 2)
    assert dry.count("stage ") == 5 and "--lambda-depth 0.2" in dry and "--shard 0 --num-shards 2" in dry
    out = _run("reviewer_runs.py", "--part", "da3", "--data-root", data, "--work-root", work, "--skip-prep",
               "--stages", 3, "--gpus", 2, "--", "--scenes", "fern", "--factor", 1, "--seeds", 0, "--max-steps", 20,
               "--no-with-lpips", "--pose-refine-steps", 5, "--max-init-points", 200, "--device", "cpu",
               "--no-save-renders", "--no-save-gaussians")
    runs = sorted(p.parent.name for p in (work / "outputs/llff/fern").glob("*/results.json"))
    assert runs == ["pose-colmap_prior-none_3v_seed0_init-prior_mv-da3", "pose-da3_prior-none_3v_seed0"], out
    md = (work / "RESULTS_da3.md").read_text()
    assert "| llff | 3 | COLMAP poses, DA3 init |" in md and "| llff | 3 | DA3 poses, DA3 init |" in md
