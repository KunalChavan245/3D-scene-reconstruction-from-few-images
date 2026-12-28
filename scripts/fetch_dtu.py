"""Fetch the DTU data the study uses: images, cameras and test masks, and (optionally) the official geometry.

    python scripts/fetch_dtu.py --out data/dtu            # 15 scans, ~2 GB, from Hugging Face
    python scripts/fetch_dtu.py --gt --gt-out data/dtu_gt  # official GT points + observation masks

Images/cameras/masks: the preprocessed DTU release used by NeuS and the few-view papers (RegNeRF
split; object masks for the 25 test views), from the public mirror ``maeyounes/SparseCraft-dataset``
(``nvs/mvs_data/scan*``). Only ``image/``, ``mask/`` and ``cameras.npz`` are fetched.

Ground truth: from the official DTU server, Points.zip (``stl<scan>_total.ply``) and SampleSet.zip
(``ObsMask<scan>_10.mat``, ``Plane<scan>.mat``). Only the 15 scans' files are read, with HTTP range
requests (remotezip); if the server refuses range requests the whole zips are downloaded (6.3 GB
each) and the needed files extracted. Files already present are skipped. The DTU data is free for
research use; cite Jensen et al., CVPR 2014 / Aanæs et al., IJCV 2016.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fewview3d.dtu import DTU_SCANS, scan_id  # noqa: E402

HF_REPO = "maeyounes/SparseCraft-dataset"
DTU_SERVER = "http://roboimagedata2.compute.dtu.dk/data/MVS"


def fetch_images(out: Path, scans: list[str]) -> None:
    from huggingface_hub import snapshot_download

    patterns = []
    for s in scans:
        patterns += [f"nvs/mvs_data/{s}/image/*", f"nvs/mvs_data/{s}/mask/*", f"nvs/mvs_data/{s}/cameras.npz"]
    tmp = out.parent / "_dtu_hf"
    for attempt in range(5):
        try:
            snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=patterns, local_dir=str(tmp),
                              max_workers=16)
            break
        except Exception as e:  # noqa: BLE001
            print(f"retry {attempt + 1}: {type(e).__name__}: {e}", flush=True)
            time.sleep(5 * 2 ** attempt)
    else:
        raise SystemExit("could not download DTU from Hugging Face")
    for s in scans:
        src, dst = tmp / "nvs" / "mvs_data" / s, out / s
        dst.mkdir(parents=True, exist_ok=True)
        for sub in ("image", "mask"):
            if (dst / sub).exists():
                shutil.rmtree(dst / sub)
            shutil.copytree(src / sub, dst / sub)
        shutil.copy2(src / "cameras.npz", dst / "cameras.npz")
        n = len(list((dst / "image").glob("*.png")))
        m = len(list((dst / "mask").glob("*.png")))
        print(f"{s}: {n} images, {m} test masks", flush=True)
        if n != 49 or m != 25:
            raise SystemExit(f"{s}: expected 49 images and 25 masks")
    shutil.rmtree(tmp, ignore_errors=True)


def gt_wanted(scans: list[str]) -> dict[str, list[str]]:
    ids = [scan_id(s) for s in scans]
    return {"Points.zip": [f"stl{i:03d}_total.ply" for i in ids],
            "SampleSet.zip": [f"ObsMask{i}_10.mat" for i in ids] + [f"Plane{i}.mat" for i in ids]}


def fetch_gt(gt_out: Path, scans: list[str]) -> None:
    gt_out.mkdir(parents=True, exist_ok=True)
    for zname, basenames in gt_wanted(scans).items():
        todo = [b for b in basenames if not (gt_out / b).exists()]
        if not todo:
            print(f"{zname}: all {len(basenames)} files present")
            continue
        url = f"{DTU_SERVER}/{zname}"
        try:
            from remotezip import RemoteZip

            with RemoteZip(url) as z:
                members = {Path(i.filename).name: i.filename for i in z.infolist() if not i.filename.endswith("/")}
                for b in todo:
                    if b not in members:
                        continue
                    t0 = time.time()
                    with z.open(members[b]) as src, open(gt_out / (b + ".part"), "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    os.replace(gt_out / (b + ".part"), gt_out / b)
                    print(f"  {b}: {os.path.getsize(gt_out / b) / 1e6:.0f} MB in {time.time() - t0:.0f} s", flush=True)
            continue
        except Exception as e:  # noqa: BLE001
            print(f"{zname}: range requests failed ({type(e).__name__}: {e}); downloading the whole zip", flush=True)
        local = gt_out / zname
        tool = ["aria2c", "-x8", "-s8", "-c", "-d", str(gt_out), "-o", zname, url] if shutil.which("aria2c") \
            else ["wget", "-c", "-O", str(local), url]
        subprocess.run(tool, check=True)
        with zipfile.ZipFile(local) as z:
            for info in z.infolist():
                if Path(info.filename).name in todo:
                    with z.open(info) as src, open(gt_out / Path(info.filename).name, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
        local.unlink()
    missing = [b for bs in gt_wanted(scans).values() for b in bs if not (gt_out / b).exists()]
    planes = [b for b in missing if b.startswith("Plane")]
    if planes:  # the official SampleSet has no table plane for some scans (8 and 82); they are scored, flagged
        print(f"note: no table plane in the official data for {planes}; those scans are scored without it")
    missing = [b for b in missing if not b.startswith("Plane")]
    if missing:
        raise SystemExit(f"missing GT files: {missing[:5]}")
    print(f"DTU ground truth ready in {gt_out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/dtu")
    p.add_argument("--scans", nargs="*", default=DTU_SCANS)
    p.add_argument("--gt", action="store_true", help="fetch the official GT geometry instead of the images")
    p.add_argument("--gt-out", default="data/dtu_gt")
    args = p.parse_args()
    if args.gt:
        fetch_gt(Path(args.gt_out), args.scans)
    else:
        fetch_images(Path(args.out), args.scans)


if __name__ == "__main__":
    main()
