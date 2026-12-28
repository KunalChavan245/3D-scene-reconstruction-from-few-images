"""make_visuals.py: scene rule, panels and a fly-through video from saved Gaussians (CPU renderer)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _load():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("make_visuals", ROOT / "scripts/make_visuals.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_visuals"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_rule_panels_and_video(tmp_path, monkeypatch):
    pytest.importorskip("imageio")
    from fewview3d.registry import split_dir
    from fewview3d.splits import make_split, save_split, split_filename
    from fewview3d.synthetic import make_synthetic_scene

    mv = _load()
    scene, _, _ = make_synthetic_scene()
    monkeypatch.setattr(mv, "VIEWS", {"llff": [3]})
    monkeypatch.setattr(mv, "FRAMES", 6)
    monkeypatch.setattr(mv, "load_scene", lambda args, name: scene)
    split = make_split(len(scene), 3)
    gaps = {"fern": 0.1, "flower": 0.5, "fortress": 0.3}
    g = {"means": torch.randn(300, 3) * 0.5 + torch.tensor([0, 0, 4.0]), "quats": torch.nn.functional.normalize(torch.randn(300, 4), dim=1),
         "scales": torch.full((300, 3), -3.0), "opacities": torch.zeros(300), "sh0": torch.rand(300, 1, 3), "shN": torch.zeros(300, 3, 3)}
    for s, gap in gaps.items():
        save_split(split_dir(tmp_path, "llff", s) / split_filename(3), scene.names, split)
        for run, psnr in ((mv.COLMAP_RUN.format(n=3), 20 + gap), (mv.VGGT_RUN.format(n=3), 20.0)):
            d = tmp_path / "outputs/llff" / s / run
            (d / "renders").mkdir(parents=True)
            per = [{"name": scene.names[i], "psnr": psnr} for i in split["test"]]
            (d / "results.json").write_text(json.dumps({"metrics": {"psnr": psnr, "per_image": per}, "resolution": [scene.width, scene.height],
                                                        "test_cameras": {"w2c": scene.w2c[split["test"]].tolist(), "K": scene.K[split["test"]].tolist()}}))
            for i in split["test"]:
                Image.fromarray(np.zeros((scene.height, scene.width, 3), np.uint8)).save(d / "renders" / f"{Path(scene.names[i]).stem}.png")
                np.save(d / "renders" / f"{Path(scene.names[i]).stem}_depth.npy", np.ones((scene.height, scene.width), np.float32))
            torch.save(g, d / "gaussians.pt")
    assert [p[0] for p in mv.pick_scenes(tmp_path, "llff")] == ["fortress", "flower"]  # median, then largest gap
    monkeypatch.setattr(sys, "argv", ["x", "--work-root", str(tmp_path), "--out", str(tmp_path / "vis"), "--videos"])
    mv.main()
    assert (tmp_path / "vis/panels/llff_fortress_3v.jpg").exists() and (tmp_path / "vis/panels/llff_flower_3v.jpg").exists()
    cap = (tmp_path / "vis/captions.md").read_text()
    assert "median gap" in cap and "largest gap" in cap
    pytest.importorskip("imageio_ffmpeg")
    assert "video failed" not in cap, cap
    assert (tmp_path / "vis/videos/llff_fortress_3v.mp4").stat().st_size > 1000
