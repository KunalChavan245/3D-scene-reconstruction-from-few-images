"""Fetch only what the study uses from the 12.5 GB Mip-NeRF 360 zip: images_8 and sparse/.

    python scripts/fetch_mipnerf360_subset.py --out data/mipnerf360

Reads the files straight out of the zip on Google's server with HTTP range requests
(remotezip), so only a few hundred MB move instead of 12.5 GB. Files already present are
skipped, so it can be rerun after an interruption.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

URL = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
SCENES = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]


def wanted(name: str, scenes) -> bool:
    return name.split("/")[0] in scenes and ("/images_8/" in name or "/sparse/" in name) and not name.endswith("/")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/mipnerf360")
    p.add_argument("--scenes", nargs="*", default=SCENES)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    from remotezip import RemoteZip

    with RemoteZip(URL) as z:
        infos = {i.filename: i.file_size for i in z.infolist()}
    todo = [n for n, size in infos.items() if wanted(n, args.scenes)
            and not (os.path.exists(os.path.join(args.out, n)) and os.path.getsize(os.path.join(args.out, n)) == size)]
    print(f"{len(todo)} files to fetch ({sum(infos[n] for n in todo) / 1e6:.0f} MB)", flush=True)

    def fetch(chunk):
        done, z = 0, None
        for n in chunk:
            for attempt in range(6):  # a dropped connection or a 429/5xx reopens and retries
                try:
                    z = z or RemoteZip(URL)
                    z.extract(n, args.out)
                    done += 1
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"retry {attempt + 1} for {n}: {type(e).__name__}: {e}", flush=True)
                    z = None
                    time.sleep(2 ** attempt)
        return done

    # Python 3.10's ZipFile.extract creates folders without exist_ok, so threads racing to make the
    # same folder crash (seen on the rented machine): make them all before the threads start.
    for d in {os.path.dirname(n) for n in todo}:
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    chunks = [todo[i::args.workers] for i in range(args.workers)]
    with ThreadPoolExecutor(args.workers) as ex:
        done = sum(ex.map(fetch, [c for c in chunks if c]))
    print(f"fetched {done} of {len(todo)} files")
    if done < len(todo):
        raise SystemExit("some files failed to download; run the script again to fetch the rest")
    for s in args.scenes:
        n = len(os.listdir(os.path.join(args.out, s, "images_8")))
        print(f"{s}: {n} images")


if __name__ == "__main__":
    main()
