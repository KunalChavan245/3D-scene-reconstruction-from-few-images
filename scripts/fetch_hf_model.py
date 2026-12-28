"""Download a Hugging Face model repo into a local folder with parallel range requests and checksums.

    python scripts/fetch_hf_model.py facebook/VGGT-1B ~/mc/models/VGGT-1B

Added 2026-12-28: hf_xet downloads stalled on a rented machine and single connections crawled. Every file is
fetched with aria2c (16 connections, restarts a connection that falls under 1 MB/s for 60 s, resumes), and every
large (LFS) file is checked against the sha256 that the Hugging Face API lists. Prints "MODEL OK <dir>" at the end,
or "MODEL FAILED: <why>" and exits 1. The folder can be passed to from_pretrained() in place of the repo id.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    repo, out = sys.argv[1], Path(sys.argv[2]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
    files = [f for f in json.load(urllib.request.urlopen(api, timeout=60)) if f.get("type") == "file"]
    if any(f["path"].endswith(".safetensors") for f in files):  # the same weights in another format: skip them
        files = [f for f in files if not f["path"].endswith((".pt", ".bin", ".pth"))]
    for f in files:
        name, lfs = f["path"], f.get("lfs")
        if "/" in name or name.startswith(".") or name.endswith((".md", ".gitattributes")):  # top-level model files
            continue
        dst = out / name
        want = lfs["oid"] if lfs else None
        for attempt in range(4):
            if dst.exists() and dst.stat().st_size == f["size"] and (want is None or sha256(dst) == want):
                break
            if attempt and dst.exists() and dst.stat().st_size == f["size"]:
                dst.unlink()  # complete size but wrong checksum: start again
            url = f"https://huggingface.co/{repo}/resolve/main/{name}"
            subprocess.run(["aria2c", "-q", "-x16", "-s16", "-k1M", "-c", "--lowest-speed-limit=1M", "--timeout=60",
                            "--max-tries=5", "--retry-wait=5", "--allow-overwrite=true", "--auto-file-renaming=false",
                            "-d", str(dst.parent), "-o", dst.name, url])
        else:
            print(f"MODEL FAILED: {repo}/{name} not downloaded intact after 4 attempts")
            return 1
        print(f"  {name}: {f['size'] / 1e6:.0f} MB ok", flush=True)
    print(f"MODEL OK {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
