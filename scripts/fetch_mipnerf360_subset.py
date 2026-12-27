"""Fetch only what the study uses from the 12.5 GB Mip-NeRF 360 zip: images_8 and sparse/.

    python scripts/fetch_mipnerf360_subset.py --out data/mipnerf360

Reads the files straight out of the zip on Google's server with HTTP range requests
(remotezip), so only a few hundred MB move instead of 12.5 GB. Files already present are
skipped, so it can be rerun after an interruption.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

URL = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
SCENES = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]


def wanted(name: str, scenes) -> bool:
    return name.split("/")[0] in scenes and ("/images_8/" in name or "/sparse/" in name) and not name.endswith("/")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/mipnerf360")
    p.add_argument("--scenes", nargs="*", default=SCENES)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    from remotezip import RemoteZip

    with RemoteZip(URL) as z:
        infos = {i.filename: i.file_size for i in z.infolist()}
    todo = [n for n, size in infos.items() if wanted(n, args.scenes)
            and not (os.path.exists(os.path.join(args.out, n)) and os.path.getsize(os.path.join(args.out, n)) == size)]
    print(f"{len(todo)} files to fetch ({sum(infos[n] for n in todo) / 1e6:.0f} MB)", flush=True)

    def fetch(chunk):
        with RemoteZip(URL) as z:  # one connection per worker
            for n in chunk:
                z.extract(n, args.out)
        return len(chunk)

    chunks = [todo[i::args.workers] for i in range(args.workers)]
    with ThreadPoolExecutor(args.workers) as ex:
        done = sum(ex.map(fetch, [c for c in chunks if c]))
    print(f"fetched {done} files")
    for s in args.scenes:
        n = len(os.listdir(os.path.join(args.out, s, "images_8")))
        print(f"{s}: {n} images")


if __name__ == "__main__":
    main()
