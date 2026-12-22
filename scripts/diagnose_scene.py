"""Print what the loader does with a scene, to check the protocol before training.

    python scripts/diagnose_scene.py --dataset llff --scenes fern

For each scene: the COLMAP camera model and parameters, the image folder and size,
the intrinsics at that size, and, for each distortion setting, the fraction of
pure-black pixels (a black border means the ground truth has pixels no scene can
render) and the test split. Needs no GPU.
"""

import argparse
import json

import numpy as np
from _common import add_data_args, factor_of, scenes_of

from fewview3d import colmap_io
from fewview3d.dataset import load_colmap_scene
from fewview3d.registry import scene_dir, split_dir
from fewview3d.splits import load_split, split_filename


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    p.add_argument("--n-views", type=int, default=0, help="which split file to show (0 = full)")
    args = p.parse_args()
    for name in scenes_of(args):
        root = scene_dir(args.data_root, args.dataset, name)
        sparse = root / "sparse" / "0" if (root / "sparse" / "0").exists() else root / "sparse"
        print(f"== {name}  ({root})")
        for cam in colmap_io.read_cameras_bin(sparse / "cameras.bin").values():
            print(f"camera {cam.id}: {cam.model} {cam.width}x{cam.height} params {np.round(cam.params, 6).tolist()}")
        for undistort in (False, True):
            scene = load_colmap_scene(root, factor_of(args), name, undistort=undistort, log=None)
            black = float((scene.images.max(axis=-1) == 0).mean())
            print(f"undistort={'on ' if undistort else 'off'}: {len(scene)} images {scene.width}x{scene.height}, "
                  f"fx {scene.K[0, 0, 0]:.2f} fy {scene.K[0, 1, 1]:.2f} cx {scene.K[0, 0, 2]:.2f} "
                  f"cy {scene.K[0, 1, 2]:.2f}, black pixels {100 * black:.3f}%")
        print(f"image folder: {scene.image_paths[0].rsplit('/', 2)[-2]}  first files: "
              f"{[s.rsplit('/', 1)[-1] for s in scene.image_paths[:3]]} <- {scene.names[:3]}")
        split_path = split_dir(args.work_root, args.dataset, name) / split_filename(args.n_views)
        if split_path.exists():
            split = load_split(split_path, scene.names)
            print(f"split {split_path.name}: {len(split['train'])} train, test {split['test_names']}")
        else:
            print(f"no split file at {split_path}")
        c = np.linalg.inv(scene.w2c)[:, :3, 3]
        print("camera spread (max distance from mean centre):", json.dumps(float(np.linalg.norm(c - c.mean(0), axis=1).max())))


if __name__ == "__main__":
    main()
