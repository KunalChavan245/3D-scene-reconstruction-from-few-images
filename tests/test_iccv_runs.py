"""The single-script driver: job lists, output names that match the run scripts, flags the run
scripts accept, and the pool (resume, retries, cost limit, summary.zip) with stand-in jobs."""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ir = _load("iccv_runs")


def test_part_sizes_and_fixed_settings():
    P = ir.build_parts(test=False)
    n = {k: len(v) for k, v in P.items()}
    assert n["audit"] == 2 * (3 * 8 + 2 * 7)  # 76
    assert n["noise"] == 8 * (3 * 8 + 2 * 7)  # 304
    assert n["dtu"] == 5 * 3 * 15  # 225
    assert n["conf"] == 4 * (8 * 3 + 7)  # 124
    assert n["recipe"] == (3 * 8 + 2 * 7 + 3 * 15) + 2 * (8 + 7)  # 113
    assert n["fsgs"] == 2 * (2 * 8 + 2 * 7 + 15)  # 90
    assert n["anysplat"] == (3 * 8 + 2 * 7 + 3 * 15) + (8 + 7)  # 98
    assert n["corr"] == 3 * (2 * 8 + 2 * 7)  # 90
    assert n["seeds_dtu_fixed"] == 2 * 3 * 15 * 2  # 180
    assert n["seeds_dtu_mono"] == 2 * 3 * 15 * 2  # 180
    assert n["seeds_views48"] == 4 * 7 * 2  # 56
    assert n["colmaptrain"] == 3 * 7 + 3 * 8 + 2 * 7  # 59
    assert P["colmaptrain"][0].views == 48 and P["colmaptrain"][0].pose == "colmaptrain"
    fixed = {j.out(Path("w")).name for j in P["seeds_dtu_fixed"] if j.scene == "scan8" and j.views == 3}
    assert fixed == {"pose-colmap_prior-none_3v_seed1_init-prior", "pose-vggt_prior-none_3v_seed1",
                     "pose-colmap_prior-none_3v_seed2_init-prior", "pose-vggt_prior-none_3v_seed2"}
    # no part reads an earlier result: every job is fully specified here
    for j in P["recipe"]:
        c = j.cfg()
        assert (c.pose_source, c.depth_prior, c.lambda_depth, c.optimize_train_poses) == ("vggt", "vggt", 0.8, True)
    names = {j.out(Path("w")).name for jobs in P.values() for j in jobs}
    assert len(names) < sum(n.values())  # same run name in different scenes is fine; check per path below
    paths = [j.out(Path("w")) for jobs in P.values() for j in jobs]
    assert len(paths) == len(set(paths)), "two jobs would write the same run directory"
    T = ir.build_parts(test=True)
    assert {j.scene for jobs in T.values() for j in jobs} == {"fern", "garden", "scan8"}


def test_output_names_match_the_run_scripts():
    P = ir.build_parts(test=True)
    a = next(j for j in P["audit"] if j.pose == "colmap")
    assert a.out(Path("w")).name == "pose-colmap_prior-none_3v_seed0_init-prior"
    nz = [j.out(Path("w")).name for j in P["noise"] if j.dataset == "llff" and j.views == 3]
    assert any("_noise-" in s and s.endswith("_poseopt") for s in nz)
    conf = {j.out(Path("w")).name for j in P["conf"] if j.seed == 0 and j.dataset == "llff"}
    assert conf == {"pose-vggt_prior-vggt_3v_seed0", "pose-vggt_prior-vggt_conf_3v_seed0",
                    "pose-vggt_prior-vggt_conf_3v_seed0_conf-soft_inverted", "pose-vggt_prior-vggt_conf_3v_seed0_conf-soft_shuffled"}
    assert P["recipe"][0].out(Path("w")).name == "pose-vggt_prior-vggt_3v_seed0_ld0.8_poseopt"
    f = P["fsgs"][0].out(Path("w")).name
    assert f == "pose-colmap_prior-none_3v_seed0_init-prior_method-fsgs"
    assert {j.out(Path("w")).name for j in P["anysplat"] if j.dataset == "llff" and j.views == 3} == \
        {"pose-anysplat_prior-none_3v_seed0", "pose-anysplat_prior-none_3v_seed0_crop"}


def test_commands_parse_in_the_run_scripts(tmp_path):
    """Every sweep command's flags are accepted by run_sweep's parser (no run is started)."""
    from _common import add_config_args, add_data_args

    p = argparse.ArgumentParser()
    add_data_args(p)
    add_config_args(p, skip=("pose_source", "depth_prior", "n_views", "seed"))
    for k in ("--views", "--seeds"):
        p.add_argument(k, type=int, nargs="*")
    p.add_argument("--cells", nargs="*")
    a = SimpleNamespace(work_root=tmp_path, data_root=tmp_path, fsgs_dir=tmp_path, fsgs_python=sys.executable,
                        anysplat_dir=tmp_path, anysplat_python=sys.executable)
    for part, jobs in ir.build_parts(test=True).items():
        for j in jobs:
            cmd = ir.command(j, a)
            if j.kind == "sweep":
                ns = p.parse_args(cmd[2:])
                assert ns.split_eval == bool(j.over.get("split_eval"))
                assert ns.save_gaussians == bool(j.over.get("save_gaussians"))
            for smoke_cmd in [ir.command(j, a, smoke=True)]:
                assert "300" in smoke_cmd or j.kind == "anysplat"


def _driver(tmp_path, **kw):
    a = SimpleNamespace(base=tmp_path, work_root=tmp_path / "runI", data_root=tmp_path, gpus=2, per_gpu=2, rate=3.2, full_rate=3.2,
                        max_cost=0.0, setup_hours=0.0, test=False, fsgs_ok=True, anysplat_ok=True,
                        fsgs_dir=tmp_path, fsgs_python=sys.executable, anysplat_dir=tmp_path, anysplat_python=sys.executable)
    a.__dict__.update(kw)
    return ir.Driver(a)


def _fake(fail_names=(), flaky=None):
    """A command that writes results.json (or fails) instead of training."""
    def command(job, a, smoke=False, work=None):
        out = job.out(work or a.work_root)
        name = f"{job.scene}/{out.name}"
        fail = name in fail_names
        if flaky is not None and name in flaky and flaky[name] > 0:
            flaky[name] -= 1
            fail = True
        code = (f"import json, pathlib, sys; p = pathlib.Path({str(out)!r}); p.mkdir(parents=True, exist_ok=True); "
                f"(p / 'results.json').write_text(json.dumps({{'metrics': {{'psnr': 20.0}}}}))")
        return [sys.executable, "-c", "import sys; sys.exit(3)" if fail else code]
    return command


def test_pool_resumes_retries_and_reports(tmp_path, monkeypatch):
    jobs = ir.build_parts(test=True)["audit"]
    d = _driver(tmp_path)
    first = f"{jobs[2].scene}/{jobs[2].out(tmp_path).name}"
    bad = f"{jobs[1].scene}/{jobs[1].out(tmp_path).name}"
    monkeypatch.setattr(ir, "command", _fake(fail_names={bad}, flaky={first: 1}))
    d.run_part("audit", jobs)
    assert d.status["audit"] == f"{len(jobs) - 1}/{len(jobs)} runs, 1 failed"  # flaky run retried, bad one reported
    assert (jobs[2].out(d.a.work_root) / "results.json").exists()
    # rerun: finished runs are skipped, only the failed one is tried again
    tried = []
    monkeypatch.setattr(ir, "command", lambda j, a, smoke=False, work=None: tried.append(j) or _fake()(j, a, smoke, work))
    d.run_part("audit", jobs)
    assert len([j for j in tried if j.out(d.a.work_root) == jobs[1].out(d.a.work_root)]) >= 1
    assert d.status["audit"] == f"{len(jobs)}/{len(jobs)} runs"
    d.pack()
    import zipfile

    z = zipfile.ZipFile(tmp_path / "summary.zip")
    assert sum(n.endswith("results.json") for n in z.namelist()) >= len(jobs)
    assert json.loads(z.read("iccv_status.json"))["status"]["audit"].startswith(f"{len(jobs)}/")


def test_smoke_failure_skips_part_and_cost_limit_stops_new_runs(tmp_path, monkeypatch):
    jobs = ir.build_parts(test=True)["noise"]
    d = _driver(tmp_path)
    monkeypatch.setattr(ir, "command", _fake(fail_names={f"{jobs[0].scene}/{jobs[0].out(tmp_path).name}"}))
    d.run_part("noise", jobs)
    assert d.status["noise"].startswith("skipped (smoke test failed)")
    assert not list((tmp_path / "runI").glob("outputs/*/*/*/results.json"))
    d2 = _driver(tmp_path / "b", max_cost=10.0, setup_hours=3.0)  # 3 h x $3.20 + margin passes $10
    monkeypatch.setattr(ir, "command", _fake())
    d2.run_part("noise", jobs)
    assert d2.stop_flag and not list((tmp_path / "b/runI").glob("outputs/*/*/*/results.json"))


def test_install_failure_skips_part(tmp_path):
    d = _driver(tmp_path, fsgs_ok=False)
    d.run_part("fsgs", ir.build_parts(test=True)["fsgs"])
    assert d.status["fsgs"].startswith("skipped (FSGS install failed)")
