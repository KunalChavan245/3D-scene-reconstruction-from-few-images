"""scripts/export_paper_visuals.py on a fake work root: scene rule, files for parts A and B, runtime CSV."""

import importlib.util
import json
from pathlib import Path

import numpy as np

from fewview3d.dataset import SceneData

spec = importlib.util.spec_from_file_location("epv", Path(__file__).resolve().parents[1] / "scripts" / "export_paper_visuals.py")
epv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(epv)

NAMES = [f"{i:06d}.png" for i in range(6)]


def _run(work, ds, scene, run, psnrs, geometry=False):
    d = work / "outputs" / ds / scene / run
    (d / "renders").mkdir(parents=True)
    per = [{"name": n, "psnr": p} for n, p in zip(NAMES[3:], psnrs)]
    (d / "results.json").write_text(json.dumps({"metrics": {"psnr": float(np.mean(psnrs))}, "per_image": per,
                                                "stats": {"train_seconds": 80.0, "n_gaussians": 10}}))
    for n in NAMES[3:]:
        epv.save_png(np.zeros((4, 4, 3), np.uint8), d / "renders" / n)
        np.save(d / "renders" / (Path(n).stem + "_depth.npy"), np.ones((4, 4), np.float32))
    if geometry:
        np.save(d / "geometry_points.npy", np.random.default_rng(0).uniform(0, 10, (1000, 3)).astype(np.float32))


def test_export(tmp_path, monkeypatch):
    work = tmp_path / "w"
    for i, s in enumerate(["scan8", "scan21", "scan34"]):
        _run(work, "dtu", s, "pose-vggt_prior-none_3v_seed0", [18, 19, 20], geometry=True)
        _run(work, "dtu", s, "pose-vggt_prior-mono_3v_seed0", [19 + i, 20 + i, 21 + i], geometry=True)
    for ds, scene, n in epv.B_ITEMS:
        for run in epv.B_RUNS.values():
            if not (work / "outputs" / ds / scene / run.format(n=n)).exists():
                _run(work, ds, scene, run.format(n=n), [20, 21, 22])
    scene = SceneData(name="x", names=NAMES, images=np.zeros((6, 4, 4, 3), np.uint8), K=np.tile(np.eye(3), (6, 1, 1)),
                      w2c=np.tile(np.eye(4), (6, 1, 1)), extra={"masks": {n: np.ones((4, 4), bool) for n in NAMES}})
    monkeypatch.setattr(epv, "load_scene", lambda a, name: scene)
    monkeypatch.setattr(epv, "load_split", lambda path, names: {"train": [0, 1, 2], "test": [3, 4, 5]})
    import fewview3d.dtu as dtu
    stl = np.random.default_rng(1).uniform(0, 10, (5000, 3))
    monkeypatch.setattr(dtu, "load_gt", lambda root, scan: {"stl": stl, "ObsMask": np.ones((10, 10, 10), bool),
                                                            "BB": np.array([[0.0, 0, 0], [10, 10, 10]]), "Res": 1.0, "plane": None})
    out = tmp_path / "o"
    monkeypatch.setattr("sys.argv", ["x", "--work-root", str(work), "--data-root", str(tmp_path), "--gt-root", str(tmp_path),
                                     "--out", str(out), "--dtu-scan", "scan34"])
    epv.main()
    man = json.loads((out / "manifest.json").read_text())
    assert man["errors"] == {}
    assert man["A_rule"]["picked"] == "scan21"  # median gain of the scans present
    a = out / "A_dtu" / "scan34"
    for f in ("none_geometry_points_500k.npy", "mono_dist_to_gt_mm.npy", "mono_in_obsmask.npy", "gt_points_in_obsmask_200k.npy"):
        assert (a / f).exists(), f
    view = Path(man["A"]["scan34"]["view"]).stem
    assert (a / f"none_{view}.png").exists() and (a / f"mono_{view}_depth.npy").exists() and (a / f"mask_{view}.png").exists()
    d = np.load(a / "none_dist_to_gt_mm.npy")
    assert d.max() <= 20 and d.min() >= 0
    b = out / "B_error_maps" / "mipnerf360_stump_24v"
    assert len(list(b.glob("*.png"))) == 3
    assert (out / "C_runtime" / "train_seconds.csv").read_text().count("\n") > 10
