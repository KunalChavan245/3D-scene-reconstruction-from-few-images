"""COLMAP on the TRAINING views only, as an honest pose source ("colmaptrain"; added 2026-12-29).

Reviewers ask: at 24-48 views, why not just run SfM on the training photos? This script does that with
pycolmap (SIFT, exhaustive matching, incremental mapping; one shared SIMPLE_PINHOLE camera; CPU), and records
per scene how many training views were registered.

    # step 1 (CPU only): reconstructions + registration table
    python scripts/colmap_train_poses.py sfm --dataset mipnerf360 --views 12 24 48 --data-root data --work-root runC
    # step 2 (needs the VGGT priors vggt_<n>views.npz): write colmaptrain_<n>views.npz
    python scripts/colmap_train_poses.py prior --dataset mipnerf360 --views 12 24 48 --data-root data --work-root runC

The prior file holds the COLMAP-train poses and intrinsics (at VGGT's processing size) and VGGT's depth and
confidence, scaled into the COLMAP-train frame (Sim(3) between the two sets of training cameras). With
pose_source=colmaptrain the run starts from VGGT's depth unprojected through the COLMAP-train cameras, the
same kind of init as pose_source=vggt, so only the poses (and focal length) differ. The test cameras are mapped
with the Sim(3) between training cameras and refined, exactly as for VGGT.

Only scenes whose training views are ALL registered get a prior file; the others are recorded as failures
(registered count in colmaptrain_<n>views_sfm.json) and are not trained.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_data_args, load_scene, scenes_of  # noqa: E402

from fewview3d.geometry import align_cameras_sim3, invert_se3, pose_errors, scale_intrinsics  # noqa: E402
from fewview3d.priors import MultiViewPrior, load_mv_prior, mv_prior_path, save_mv_prior  # noqa: E402
from fewview3d.registry import prior_dir, split_dir  # noqa: E402
from fewview3d.splits import load_split, split_filename  # noqa: E402

MODEL = "colmaptrain"


def _rigid_to_w2c(rigid) -> np.ndarray:
    m = rigid() if callable(rigid) else rigid  # pycolmap < 3.12: method, >= 3.12: property
    m = np.asarray(m.matrix())
    w2c = np.eye(4)
    w2c[:3, :4] = m[:3, :4]
    return w2c


def _set(obj, key, value) -> None:
    """Set an option if this pycolmap version has it (option names move between versions)."""
    if hasattr(obj, key):
        setattr(obj, key, value)
    else:
        print(f"note: pycolmap {type(obj).__name__} has no option {key}", flush=True)


def run_sfm(images: np.ndarray, names: list[str], tmp: Path, threads: int) -> dict:
    """Incremental SfM on the given images. Returns poses (w2c) and K for the registered images of the largest model."""
    import pycolmap
    from PIL import Image

    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "images").mkdir(parents=True)
    for img, n in zip(images, names):
        Image.fromarray(img).save(tmp / "images" / (Path(n).stem + ".png"))
    db = tmp / "database.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_PINHOLE"
    ext = pycolmap.FeatureExtractionOptions()
    ext.num_threads = threads
    # tuned for few, small, wide-baseline images (images_8 of Mip-NeRF 360 are ~600 px wide): upsampled first
    # octave and affine / domain-size-pooled SIFT give more and better matches; set before any run, not per scene
    for k, v in dict(max_num_features=16384, first_octave=-1, estimate_affine_shape=True, domain_size_pooling=True).items():
        _set(ext.sift, k, v)
    pycolmap.extract_features(db, tmp / "images", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                              extraction_options=ext, device=pycolmap.Device.cpu)
    mopt = pycolmap.FeatureMatchingOptions()
    mopt.num_threads = threads
    _set(mopt, "guided_matching", True)
    pycolmap.match_exhaustive(db, matching_options=mopt, device=pycolmap.Device.cpu)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.min_model_size = 3  # default 10 would discard every 3-, 6- and 9-view model
    opts.num_threads = threads
    _set(opts, "min_num_matches", 10)
    _set(opts, "structure_less_registration_fallback", True)
    for k, v in dict(init_min_num_inliers=50, init_min_tri_angle=8.0, abs_pose_min_num_inliers=15,
                     abs_pose_min_inlier_ratio=0.15).items():
        _set(opts.mapper, k, v)
    (tmp / "sparse").mkdir()
    recs = pycolmap.incremental_mapping(db, tmp / "images", tmp / "sparse", options=opts)
    if not recs:
        return {"registered": 0, "models": 0}
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    stem_to_name = {Path(n).stem + ".png": n for n in names}
    w2c, K = {}, {}
    for _, im in rec.images.items():
        if not (im.has_pose if not callable(im.has_pose) else im.has_pose()):
            continue
        n = stem_to_name[im.name]
        w2c[n] = _rigid_to_w2c(im.cam_from_world)
        K[n] = np.asarray(rec.cameras[im.camera_id].calibration_matrix())
    return {"registered": len(w2c), "models": len(recs), "w2c": w2c, "K": K,
            "reproj_error_px": float(rec.compute_mean_reprojection_error()), "points": int(rec.num_points3D())}


def sfm_one(job) -> str:
    args, name, n, threads = job
    t0 = time.time()
    scene = load_scene(args, name)
    split = load_split(split_dir(args.work_root, args.dataset, name) / split_filename(n), scene.names)
    tr = split["train"]
    names = [scene.names[i] for i in tr]
    pdir = prior_dir(args.work_root, args.dataset, name)
    out = pdir / f"{MODEL}_{n}views_sfm.npz"
    info_path = pdir / f"{MODEL}_{n}views_sfm.json"
    if info_path.exists() and not args.overwrite:
        return _line(json.loads(info_path.read_text())) + " [kept]"
    try:
        r = run_sfm(scene.images[tr], names, Path(args.tmp) / f"{args.dataset}_{name}_{n}", threads)
    except Exception as e:  # noqa: BLE001 - a failed reconstruction is a result, not a crash
        r = {"registered": 0, "models": 0, "error": f"{type(e).__name__}: {e}"}
    info = {"dataset": args.dataset, "scene": name, "n_train": n, "registered": r["registered"], "models": r["models"],
            "all_registered": r["registered"] == n, "seconds": round(time.time() - t0, 1)}
    for k in ("reproj_error_px", "points", "error"):
        if k in r:
            info[k] = r[k]
    if r["registered"] == n:
        w2c = np.stack([r["w2c"][x] for x in names])
        K = np.stack([r["K"][x] for x in names])
        err = pose_errors(invert_se3(w2c), invert_se3(scene.w2c[tr]))
        info.update(rot_err_deg=err["rot_err_deg_mean"], rel_centre_err=err["rel_centre_err_mean"],
                    focal_rel_err=float(abs(K[:, 0, 0].mean() - scene.K[tr][:, 0, 0].mean()) / scene.K[tr][:, 0, 0].mean()))
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez(out, names=np.array(names), w2c=w2c, K=K, hw=np.array(scene.images.shape[1:3]))
    pdir.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=1))
    return _line(info)


def _line(info: dict) -> str:
    msg = f"{info['dataset']} {info['scene']} {info['n_train']}v: {info['registered']}/{info['n_train']} registered"
    if "rot_err_deg" in info:
        msg += f", rot err {info['rot_err_deg']:.2f} deg, relative centre err {info['rel_centre_err']:.3f}"
    return msg + f" ({info['seconds']:.0f} s)"


def write_prior(args, name: str, n: int) -> str:
    scene = load_scene(args, name)
    split = load_split(split_dir(args.work_root, args.dataset, name) / split_filename(n), scene.names)
    names = [scene.names[i] for i in split["train"]]
    pdir = prior_dir(args.work_root, args.dataset, name)
    sfm = pdir / f"{MODEL}_{n}views_sfm.npz"
    if not sfm.exists():
        return f"{args.dataset} {name} {n}v: no complete reconstruction, no prior (not trained)"
    d = np.load(sfm)
    assert list(d["names"]) == names
    vg = load_mv_prior(mv_prior_path(pdir, n, model="vggt"), expected_names=names)
    prior, s = colmaptrain_prior(vg, d["w2c"], d["K"], tuple(int(x) for x in d["hw"]))
    save_mv_prior(mv_prior_path(pdir, n, model=MODEL), prior)
    return f"{args.dataset} {name} {n}v: prior written (VGGT depth x {s:.3f})"


def colmaptrain_prior(vg: MultiViewPrior, w2c: np.ndarray, K: np.ndarray, hw: tuple[int, int]):
    """COLMAP-train cameras (K at image size hw) + VGGT's depth and confidence scaled into their frame."""
    s, _, _ = align_cameras_sim3(invert_se3(vg.w2c), invert_se3(w2c))  # VGGT frame -> COLMAP-train frame
    H, W = hw
    h, w = vg.proc_hw
    return MultiViewPrior(names=list(vg.names), w2c=np.asarray(w2c, dtype=np.float64),
                          K=scale_intrinsics(np.asarray(K, dtype=np.float64), w / W, h / H),
                          depth=vg.depth * s, conf=vg.conf), s


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["sfm", "prior"])
    add_data_args(p)
    p.add_argument("--views", type=int, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=8, help="scenes reconstructed at once (sfm)")
    p.add_argument("--threads", type=int, default=8, help="CPU threads per reconstruction (sfm)")
    p.add_argument("--tmp", default="/tmp/colmap_train")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.step == "sfm":
        jobs = [(args, name, n, args.threads) for n in args.views for name in scenes_of(args)]
        with ProcessPoolExecutor(args.workers) as ex:
            for msg in ex.map(sfm_one, jobs):
                print(msg, flush=True)
    else:
        for n in args.views:
            for name in scenes_of(args):
                print(write_prior(args, name, n), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
