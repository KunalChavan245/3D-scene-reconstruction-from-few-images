#!/usr/bin/env bash
# All pre-ICCV experiments on one rented GPU machine (GPU.ai container, Ubuntu 22.04), one paste.
# Guide: docs/RENTED_GPU_ICCV.md. The plan and the analysis fixed for each part: docs/ICCV_EXPERIMENTS.md.
#
#   Test first, on a 1-GPU machine (about 2 h):
#     nohup bash ~/mc/repo/scripts/run_all_iccv.sh --test --rate 0.45 > ~/run_all.log 2>&1 &
#   Then the full run, on 8x RTX 4090 (about 8 h), with a cost limit:
#     nohup bash ~/mc/repo/scripts/run_all_iccv.sh --max-cost 40 > ~/run_all.log 2>&1 &
#   Only some parts:   ... run_all_iccv.sh --parts audit,noise --max-cost 40
#
# Every other argument goes to scripts/iccv_runs.py. Rerunning resumes: setup steps check before they act,
# finished runs are skipped. A second copy refuses to start while the first one is running.
# Small results zip after every part: ~/mc/summary.zip (summary_test.zip in test mode).
set -uo pipefail
export BASE=${BASE:-$HOME/mc}
mkdir -p "$BASE"
exec 9> "$BASE/iccv.lock"
flock -n 9 || { echo "another copy of run_all_iccv.sh is already running (lock $BASE/iccv.lock); not starting a second one"; exit 1; }
say() { echo; echo "######## $(date '+%H:%M') $*"; }
stop() { say "STOPPED: $*"; exit 1; }
TEST=0; for x in "$@"; do [ "$x" = "--test" ] && TEST=1; done
T0F=$BASE/iccv_t0$([ $TEST = 1 ] && echo _test); [ -f "$T0F" ] || date +%s > "$T0F"   # machine time counts from the first start
FSGS=$BASE/FSGS; FSGS_COMMIT=a536a64c5b366b1088be64eeadf9e791ca26897c
ASP=$BASE/AnySplat; ASP_COMMIT=5f5e208
REPO=$BASE/repo

say "STAGE 1/5 base setup: Python env, CUDA compiler, gsplat, LLFF + Mip-NeRF 360 (about 25 min)"
command -v git >/dev/null || { apt-get update -qq; apt-get install -y -qq git >/dev/null; }
[ -d $REPO/.git ] || git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git $REPO || stop "git clone failed"
git -C $REPO pull -q --ff-only || true
DATASETS="llff mipnerf360_small" bash $REPO/scripts/setup_rented_gpu.sh || stop "setup failed"
source $BASE/venv/bin/activate
CU=$(python -c "import torch; print(torch.version.cuda)")
[ -d /usr/local/cuda-$CU ] && export CUDA_HOME=/usr/local/cuda-$CU PATH=/usr/local/cuda-$CU/bin:$PATH
export TORCH_CUDA_ARCH_LIST="$(python -c "import torch; c = torch.cuda.get_device_capability(0); print(f'{c[0]}.{c[1]}')")"
cd $REPO
ls data/llff/fern >/dev/null 2>&1 || stop "LLFF missing"
ls data/mipnerf360/*/images_8 >/dev/null 2>&1 || stop "Mip-NeRF 360 images missing"
python -m pip install -q remotezip plyfile scipy

say "STAGE 2/5 DTU images (Hugging Face, about 2 GB) and, in the background, DTU ground-truth geometry"
python scripts/fetch_dtu.py --out $BASE/dtu > $BASE/fetch_dtu.log 2>&1 || stop "DTU download failed (see $BASE/fetch_dtu.log)"
[ -e data/dtu ] || ln -s $BASE/dtu data/dtu
tail -n 2 $BASE/fetch_dtu.log
if [ ! -f $BASE/dtu_gt.ok ]; then
  rm -f $BASE/dtu_gt.failed
  ( python scripts/fetch_dtu.py --gt --gt-out $BASE/dtu_gt > $BASE/fetch_dtu_gt.log 2>&1 \
      && touch $BASE/dtu_gt.ok || touch $BASE/dtu_gt.failed ) &
fi

say "STAGE 3/5 FSGS (pinned commit, own venv) and AnySplat (pinned commit) (about 15 min)"
rm -f $BASE/fsgs.ok $BASE/anysplat.ok
# (each install runs in a subshell with set -e; its exit status is read on the next line, because
#  set -e is switched off inside a subshell that is part of an && / || list)
(
  set -e
  [ -f $FSGS/train.py ] || git clone -q https://github.com/VITA-Group/FSGS.git $FSGS
  git -C $FSGS checkout -q $FSGS_COMMIT
  # the rasteriser and simple-knn are vendored in the repo (its .gitmodules is stale: no submodule fetch)
  R=$FSGS/submodules/diff-gaussian-rasterization-confidence; K=$FSGS/submodules/simple-knn
  sed -i 's/\.data<\([a-zA-Z_0-9]*\)>()/.data_ptr<\1>()/g' $R/rasterize_points.cu $K/spatial.cu
  grep -q "<cstdint>" $R/cuda_rasterizer/rasterizer_impl.h || sed -i '1i #include <cstdint>' $R/cuda_rasterizer/rasterizer_impl.h
  grep -q "<cfloat>" $K/simple_knn.cu || sed -i '1i #include <cfloat>' $K/simple_knn.cu
  apt-get install -y -qq libusb-1.0-0 libgl1 libegl1 libgomp1 libx11-6 libglib2.0-0 > /dev/null || echo "apt install of open3d libraries failed"
  [ -x $BASE/fsgs_env/bin/python ] || python3 -m venv --system-site-packages $BASE/fsgs_env
  FP=$BASE/fsgs_env/bin/python
  $FP -m pip install -q -U pip
  $FP -m pip install -q "timm==0.9.12" "torchmetrics==1.2.0" open3d imageio plyfile matplotlib opencv-python-headless tqdm
  $FP -c "import diff_gaussian_rasterization, simple_knn" 2>/dev/null || \
    (cd $FSGS && $FP -m pip install -q --no-build-isolation $R $K)
  # MiDaS (FSGS's depth model) downloaded once, so 16 processes do not race for it
  (cd $FSGS && $FP -c "import torch; torch.hub.load('intel-isl/MiDaS', 'DPT_Hybrid', trust_repo=True); torch.hub.load('intel-isl/MiDaS', 'transforms', trust_repo=True)")
  # FSGS itself calls torch.hub.load without trust_repo; recent torch then asks y/N on stdin and crashes
  # (no terminal). The calls above put MiDaS on the trusted list; check that FSGS's own calls now pass.
  (cd $FSGS && $FP -c "import torch; torch.hub.load('intel-isl/MiDaS', 'DPT_Hybrid'); torch.hub.load('intel-isl/MiDaS', 'transforms'); print('MiDaS OK')" < /dev/null)
  (cd $FSGS && $FP -c "import diff_gaussian_rasterization, simple_knn._C, open3d, timm, torchmetrics; print('FSGS imports OK')")
) > $BASE/install_fsgs.log 2>&1
[ $? = 0 ] && touch $BASE/fsgs.ok && echo "FSGS ready" || { echo "FSGS install failed (see $BASE/install_fsgs.log): part fsgs will be skipped"; tail -n 8 $BASE/install_fsgs.log; }
(
  set -e
  [ -d $ASP/src ] || git clone -q https://github.com/OpenRobotLab/AnySplat.git $ASP
  git -C $ASP checkout -q $ASP_COMMIT
  # its pinned torch_scatter / xformers / old gsplat are not installed: scripts/run_anysplat.py replaces the
  # two kernels it uses with pure-PyTorch versions and renders with our gsplat
  # dacite, lightning and scikit-video are imported by its package __init__ chain; torch/numpy stay pinned
  python -c "import torch,torchvision,numpy;print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={numpy.__version__}')" > $BASE/asp_pins.txt
  python -m pip install -q -c $BASE/asp_pins.txt e3nn jaxtyping beartype colorspacious omegaconf einops huggingface_hub safetensors \
    dacite lightning scikit-video opencv-python-headless imageio matplotlib scipy
  (cd $ASP && python -c "import sys; sys.path.insert(0, '$BASE/repo'); from fewview3d.anysplat import install_shims; install_shims(); from src.model.model.anysplat import AnySplat; print('AnySplat import OK')")
  python -c "from huggingface_hub import snapshot_download; snapshot_download('lhjiang/anysplat'); print('AnySplat weights OK')"
) > $BASE/install_anysplat.log 2>&1
[ $? = 0 ] && touch $BASE/anysplat.ok && echo "AnySplat ready" || { echo "AnySplat install failed (see $BASE/install_anysplat.log): part anysplat will be skipped"; tail -n 8 $BASE/install_anysplat.log; }

say "STAGE 4/5 experiments: splits and priors, then the parts in priority order (scripts/iccv_runs.py)"
SETUP_H=$(python -c "import time; print(round((time.time() - $(cat $T0F)) / 3600, 3))")
python scripts/iccv_runs.py --base $BASE --data-root $REPO/data --setup-hours $SETUP_H "$@"
RC=$?

say "STAGE 5/5 done (exit $RC)"
ls -la $BASE/summary*.zip $BASE/gaussians_key.zip 2>/dev/null
echo "Download (from your laptop):  scp -P <port> root@frp.gpu.ai:~/mc/summary$([ $TEST = 1 ] && echo _test).zip ."
[ $TEST = 1 ] || echo "                              scp -P <port> root@frp.gpu.ai:~/mc/gaussians_key.zip ."
exit $RC
