#!/usr/bin/env bash
# One-shot setup for a bare rented GPU container (tested on GPU.ai 8x RTX 4090, Ubuntu 22.04,
# Python 3.10, PyTorch preinstalled). Safe to run again: every step checks before it acts.
#
#   apt-get update -qq && apt-get install -y -qq git
#   git clone https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git ~/mc/repo
#   bash ~/mc/repo/scripts/setup_rented_gpu.sh && source ~/.bashrc
#   (DATASETS=mipnerf360 bash ... fetches Mip-NeRF 360 instead of LLFF; DATASETS=mipnerf360_small fetches
#   only its images_8 + sparse/ by range requests, a few hundred MB; default: llff)
#
# Handles what went wrong on the first machine: no `python` command, a pip too old for an
# editable install, no CUDA compiler (nvcc), no Python headers (Python.h) for gsplat's build,
# and 16 sweep processes all downloading LPIPS's VGG16 weights at once (slow, one corrupt copy).
set -euo pipefail
BASE=${BASE:-$HOME/mc}
DATASETS=${DATASETS:-llff}   # space-separated, e.g. "llff mipnerf360"
REPO=$BASE/repo
mkdir -p "$BASE"
say() { printf '\n== %s\n' "$*"; }

say "1/8 system packages"
if command -v apt-get >/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq python3-venv python3-pip python3-dev build-essential git wget unzip > /dev/null
fi

say "2/8 Python environment ($BASE/venv, reuses a preinstalled PyTorch)"
[ -x "$BASE/venv/bin/python" ] || python3 -m venv --system-site-packages "$BASE/venv"
# shellcheck disable=SC1091
source "$BASE/venv/bin/activate"
grep -q "mc/venv/bin/activate" ~/.bashrc || cat >> ~/.bashrc <<EOF
export BASE=$BASE; source $BASE/venv/bin/activate
EOF
python -m pip install -q -U pip setuptools wheel
python -c "import torch" 2>/dev/null || python -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

say "3/8 repository and Python packages"
[ -d "$REPO/.git" ] || git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git "$REPO"
git -C "$REPO" pull -q --ff-only || true
git -C "$REPO" log --oneline -1
python -m pip install -q -e "$REPO" ninja lpips matplotlib opencv-python-headless transformers einops safetensors huggingface_hub remotezip
python -c "import vggt" 2>/dev/null || python -m pip install -q --no-deps git+https://github.com/facebookresearch/vggt

say "4/8 CUDA compiler matching PyTorch's CUDA version"
CU=$(python -c "import torch; print(torch.version.cuda)")
if [ -x "/usr/local/cuda-$CU/bin/nvcc" ]; then
  echo "found /usr/local/cuda-$CU/bin/nvcc"
elif command -v nvcc >/dev/null && nvcc --version | grep -q "release $CU"; then
  echo "found $(command -v nvcc)"
else
  . /etc/os-release
  UB=ubuntu${VERSION_ID//./}
  wget -q -O /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/$UB/x86_64/cuda-keyring_1.1-1_all.deb"
  dpkg -i /tmp/cuda-keyring.deb > /dev/null
  apt-get update -qq
  apt-get install -y -qq "cuda-toolkit-${CU/./-}" > /dev/null
fi
if [ -d "/usr/local/cuda-$CU" ]; then
  export CUDA_HOME=/usr/local/cuda-$CU PATH=/usr/local/cuda-$CU/bin:$PATH
  grep -q "CUDA_HOME=/usr/local/cuda-$CU" ~/.bashrc || \
    echo "export CUDA_HOME=/usr/local/cuda-$CU; export PATH=/usr/local/cuda-$CU/bin:\$PATH" >> ~/.bashrc
fi
nvcc --version | tail -1
python -c "import torch, gsplat; print('torch', torch.__version__, 'CUDA', torch.version.cuda, '|', torch.cuda.device_count(), 'x', torch.cuda.get_device_name(0), '| gsplat', gsplat.__version__)"

say "5/8 data (DATASETS=$DATASETS)"
mkdir -p "$REPO/data"
if [[ " $DATASETS " == *" llff "* ]]; then
  if [ ! -d "$BASE/llff/fern" ]; then
    (cd "$BASE" && python - <<'EOF'
import os, urllib.request, zipfile
urllib.request.urlretrieve("https://huggingface.co/datasets/YouLiXiya/nerf/resolve/main/nerf_llff_data.zip", "llff.zip")
zipfile.ZipFile("llff.zip").extractall(".")
os.remove("llff.zip"); os.rename("nerf_llff_data", "llff")
EOF
    )
  fi
  [ -e "$REPO/data/llff" ] || ln -s "$BASE/llff" "$REPO/data/llff"
  ls "$REPO/data/llff/"
fi
if [[ " $DATASETS " == *" mipnerf360 "* ]]; then
  # The official Mip-NeRF 360 release (7 scenes, about 12.5 GB zipped); the download resumes if rerun.
  if [ ! -d "$BASE/mipnerf360/bicycle/images_8" ]; then
    mkdir -p "$BASE/mipnerf360"
    wget -c -q --show-progress -O "$BASE/360_v2.zip" http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
    unzip -q -o "$BASE/360_v2.zip" -d "$BASE/mipnerf360" && rm -f "$BASE/360_v2.zip"
  fi
  [ -e "$REPO/data/mipnerf360" ] || ln -s "$BASE/mipnerf360" "$REPO/data/mipnerf360"
  ls "$REPO/data/mipnerf360/"
fi

if [[ " $DATASETS " == *" mipnerf360_small "* ]]; then
  # Only images_8 + sparse/ of the 7 scenes (a few hundred MB), read out of the zip by range requests.
  (cd "$REPO" && python scripts/fetch_mipnerf360_subset.py --out "$BASE/mipnerf360")
  [ -e "$REPO/data/mipnerf360" ] || ln -s "$BASE/mipnerf360" "$REPO/data/mipnerf360"
fi

say "6/8 compile gsplat once (about 5 minutes the first time)"
(cd "$REPO" && python - <<'EOF'
import torch
from gsplat import rasterization
d = "cuda"
out = rasterization(torch.tensor([[0., 0., 2.]], device=d), torch.tensor([[1., 0, 0, 0]], device=d),
                    torch.full((1, 3), 0.1, device=d), torch.ones(1, device=d), torch.ones(1, 3, device=d),
                    torch.eye(4, device=d)[None], torch.tensor([[[50., 0, 32], [0, 50., 32], [0, 0, 1]]], device=d), 64, 64)
print("gsplat OK", tuple(out[0].shape))
EOF
)

say "7/8 LPIPS weights (VGG16, 528 MB), downloaded once so the sweep processes do not race for them"
CKPT=$HOME/.cache/torch/hub/checkpoints/vgg16-397923af.pth
mkdir -p "$(dirname "$CKPT")"
for attempt in 1 2 3; do
  [ -f "$CKPT" ] && sha256sum "$CKPT" | grep -q '^397923af' && break
  wget -c -q --show-progress -O "$CKPT" https://download.pytorch.org/models/vgg16-397923af.pth || true
  sha256sum "$CKPT" | grep -q '^397923af' || { echo "bad or partial download, retrying"; [ "$attempt" = 2 ] && rm -f "$CKPT"; }
done
sha256sum "$CKPT" | grep -q '^397923af' && echo "VGG16 weights OK" || { echo "VGG16 download failed; run this script again"; exit 1; }

say "8/8 done"
echo "Setup finished. Run: source ~/.bashrc"
