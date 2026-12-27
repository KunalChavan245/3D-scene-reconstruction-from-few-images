#!/usr/bin/env bash
# Reviewer runs on one rented 8x RTX 4090 machine (GPU.ai container, Ubuntu 22.04), one paste:
#
#   nohup bash ~/mc/repo/scripts/run_all_reviewer.sh > ~/run_all.log 2>&1 &
#
# Three parts in priority order (see docs/REVIEWER_EXPERIMENTS.md), each independent: a part that
# fails is reported and the next one still runs.
#   da3           60 runs   Depth Anything 3 as a second honest pose estimator (360 12/24v, LLFF 3/9v)
#   lambda        112 runs  depth-prior weight 0.0125 / 0.2 (+ 0.05 check), LLFF 3v, 3 seeds
#   instantsplat  22 scenes InstantSplat on our splits, scored by our evaluator (360 12v, LLFF 3v, 360 24v);
#                           installed only when it is its turn, so a short balance goes to the first two
# GPU smoke tests check the new DA3 and InstantSplat code before their long runs ("SMOKE ... OK").
# A small results zip is written after each part (~/mc/summary.zip, no Gaussians, no renders);
# the tables are printed at the end of ~/run_all.log. Rerunning the script resumes.
set -uo pipefail
export BASE=${BASE:-$HOME/mc}
say() { echo; echo "######## $(date '+%H:%M') $*"; }
stop() { say "STOPPED: $*"; exit 1; }
W=$BASE/rev
IS=$BASE/InstantSplat
IS_COMMIT=b951567ab64a2c830713cc3e43b3dd0deeba81eb
DA3_COMMIT=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
OK_DA3=1; OK_IS=1

say "STAGE 1/7 setup (about 30 min)"
mkdir -p $BASE
command -v git >/dev/null || { apt-get update -qq; apt-get install -y -qq git >/dev/null; }
[ -d $BASE/repo/.git ] || git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git $BASE/repo || stop "git clone failed"
git -C $BASE/repo pull -q --ff-only
DATASETS="llff mipnerf360_small" bash $BASE/repo/scripts/setup_rented_gpu.sh || stop "setup failed"
source $BASE/venv/bin/activate
CU=$(python -c "import torch; print(torch.version.cuda)")
[ -d /usr/local/cuda-$CU ] && export CUDA_HOME=/usr/local/cuda-$CU PATH=/usr/local/cuda-$CU/bin:$PATH
export TORCH_CUDA_ARCH_LIST="$(python -c "import torch; c = torch.cuda.get_device_capability(0); print(f'{c[0]}.{c[1]}')")"
cd $BASE/repo
ls data/mipnerf360/*/images_8 >/dev/null 2>&1 || stop "Mip-NeRF 360 images missing"
ls data/llff/fern >/dev/null 2>&1 || stop "LLFF missing"

say "  Depth Anything 3 (pinned commit, without its pinned extras)"
python -c "import depth_anything_3" 2>/dev/null || \
  python -m pip install -q --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3@$DA3_COMMIT"
python -m pip install -q addict omegaconf "moviepy==1.0.3" plyfile pycolmap trimesh evo
python -c "import torch; torch.jit.script = getattr(torch.jit, 'script', lambda f=None, *a, **k: f); import depth_anything_3.api; print('DA3 import OK')" \
  || { say "DA3 does not import: part da3 skipped"; OK_DA3=0; }

say "STAGE 2/7 splits and priors (about 10 min)"
python scripts/make_splits.py --dataset llff --views 3 6 9 --work-root $W > /dev/null || stop "LLFF splits failed"
python scripts/make_splits.py --dataset mipnerf360 --views 12 24 --work-root $W > /dev/null || stop "360 splits failed"
python scripts/estimate_vggt.py --dataset llff --views 3 --work-root $W 2>&1 | grep "rot err" | tee $BASE/vggt_pose_errors.txt
python scripts/precompute_mono_depth.py --dataset llff --views 3 --work-root $W > $BASE/mono.log 2>&1 || echo "mono depth failed (see $BASE/mono.log)"
if [ $OK_DA3 = 1 ]; then
  : > $BASE/da3_pose_errors.txt
  for spec in "llff 3 6 9" "mipnerf360 12 24"; do
    set -- $spec
    python scripts/estimate_vggt.py --model da3 --dataset $1 --views ${@:2} --work-root $W 2>&1 | grep "rot err" | tee -a $BASE/da3_pose_errors.txt
  done
  [ $(grep -c "rot err" $BASE/da3_pose_errors.txt) -ge 38 ] || { say "DA3 priors incomplete: part da3 skipped"; OK_DA3=0; }
fi

say "STAGE 3/7 GPU smoke test of the DA3 code (about 3 min)"
SM=$BASE/smoke; mkdir -p $SM/priors/llff/fern $SM/splits; cp -r $W/splits/. $SM/splits/; cp $W/priors/llff/fern/*.npz $SM/priors/llff/fern/ 2>/dev/null
if [ $OK_DA3 = 1 ]; then
  python scripts/run_sweep.py --dataset llff --scenes fern --views 3 --seeds 0 --cells da3:none colmap:none:prior \
      --mv-model da3 --work-root $SM --max-steps 300 --no-save-gaussians > $BASE/smoke_da3.log 2>&1 \
    && say "SMOKE DA3 OK: $(python -c "import json,glob; print([round(json.load(open(p))['metrics']['psnr'],2) for p in sorted(glob.glob('$SM/outputs/llff/fern/*da3*/results.json'))])")" \
    || { say "SMOKE DA3 FAILED (see $BASE/smoke_da3.log): part da3 skipped"; OK_DA3=0; }
fi
count() { find $W/outputs -name results.json 2>/dev/null | wc -l; }
pack() {  # small zip: tables, per-run results.json, logs, pose errors (no Gaussians, no renders)
  python scripts/aggregate.py --work-root $W --out $BASE/results_rev > /dev/null 2>&1
  (cd $BASE && python - <<'PYEOF'
import glob, os, zipfile
with zipfile.ZipFile("summary.zip", "w", zipfile.ZIP_DEFLATED) as z:
    files = (glob.glob("results_rev/*") + glob.glob("rev/RESULTS_*.md") + glob.glob("rev/*.log")
             + glob.glob("rev/outputs/*/*/*/results.json") + glob.glob("rev/instantsplat/*/*/*/instantsplat.log")
             + glob.glob("*_pose_errors.txt") + glob.glob("smoke*.log") + glob.glob("smoke/instantsplat/*/*/*/instantsplat.log"))
    for f in files:
        if os.path.isfile(f):
            z.write(f)
print("summary.zip", round(os.path.getsize("summary.zip") / 1e6, 1), "MB")
PYEOF
  )
  say "summary.zip updated ($(count) results so far); safe to download now: scp -P <port> root@frp.gpu.ai:~/mc/summary.zip ."
}

say "STAGE 4/7 part da3: 60 runs, 2 per GPU (about 25 min)"
if [ $OK_DA3 = 1 ]; then
  python scripts/reviewer_runs.py --part da3 --work-root $W --skip-prep --per-gpu 2 --hours 3 -- --no-save-gaussians \
    > $BASE/part_da3.log 2>&1 || say "part da3 ended with an error (see $BASE/part_da3.log)"
  tail -n 6 $BASE/part_da3.log
else echo "skipped"; fi
pack

say "STAGE 5/7 part lambda: 112 runs, 2 per GPU (about 35 min)"
python scripts/reviewer_runs.py --part lambda --work-root $W --skip-prep --per-gpu 2 --hours 3 -- --no-save-gaussians \
  > $BASE/part_lambda.log 2>&1 || say "part lambda ended with an error (see $BASE/part_lambda.log)"
tail -n 6 $BASE/part_lambda.log
pack

say "STAGE 6/7 part instantsplat: install (about 10 min), smoke test, 22 scenes 1 per GPU (about 25 min)"
(
  set -e
  # simple-knn's Inria GitLab refuses clones (2026-12-27), so it comes from a GitHub mirror with the same history
  [ -f $IS/train.py ] || git clone -q https://github.com/NVlabs/InstantSplat.git $IS
  git -C $IS checkout -q $IS_COMMIT
  git -C $IS submodule update -q --init --recursive croco submodules/diff-gaussian-rasterization submodules/fused-ssim
  [ -f $IS/submodules/simple-knn/setup.py ] || { rm -rf $IS/submodules/simple-knn
    git clone -q https://github.com/camenduru/simple-knn.git $IS/submodules/simple-knn
    git -C $IS/submodules/simple-knn checkout -q 60f461f; }
  sed -i 's/\.data<\([a-z_0-9]*\)>()/.data_ptr<\1>()/g' $IS/submodules/diff-gaussian-rasterization/rasterize_points.cu
  grep -q "<cstdint>" $IS/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h || \
    sed -i '1i #include <cstdint>' $IS/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h
  # open3d needs these system libraries in a bare container
  apt-get update -qq && apt-get install -y -qq libusb-1.0-0 libgl1 libegl1 libgomp1 libx11-6 libglib2.0-0 > /dev/null || echo "apt install of open3d libraries failed"
  python -m pip install -q roma icecream open3d "pyglet<2" scikit-learn
  python -c "import diff_gaussian_rasterization, simple_knn" 2>/dev/null || \
    (cd $IS && python -m pip install -q --no-build-isolation submodules/simple-knn submodules/diff-gaussian-rasterization)
  (cd $IS && python -m pip install -q --no-build-isolation submodules/fused-ssim) || echo "fused-ssim not built (optional)"
  CK=$IS/mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
  mkdir -p $(dirname $CK)
  [ -s $CK ] || wget -q -O $CK https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth \
    || { rm -f $CK; echo "MASt3R from Naver failed; the runs will use the Hugging Face copy"; }
  cd $IS && python -c "import diff_gaussian_rasterization, simple_knn, open3d, roma; print('InstantSplat deps OK')"
) || { say "InstantSplat install failed: part instantsplat skipped"; OK_IS=0; }

if [ $OK_IS = 1 ]; then
  python scripts/run_instantsplat.py --dataset llff --scenes fern --views 3 --work-root $SM --instantsplat-dir $IS \
      --iterations 100 > $BASE/smoke_is.log 2>&1 \
    && say "SMOKE INSTANTSPLAT OK: $(grep -h 'PSNR' $BASE/smoke_is.log | tail -1)" \
    || { say "SMOKE INSTANTSPLAT FAILED (see $BASE/smoke_is.log and $SM/instantsplat/llff/fern/3v/instantsplat.log): part skipped"; OK_IS=0; }
fi

if [ $OK_IS = 1 ]; then
  python scripts/reviewer_runs.py --part instantsplat --instantsplat-dir $IS --work-root $W --skip-prep --hours 3 \
    > $BASE/part_instantsplat.log 2>&1 || say "part instantsplat ended with an error (see $BASE/part_instantsplat.log)"
  tail -n 6 $BASE/part_instantsplat.log
else echo "skipped"; fi
pack

say "STAGE 7/7 ALL DONE: $(count) results (da3 60 + instantsplat 22 + lambda 112 = 194 expected)"
echo "DA3 part: $([ $OK_DA3 = 1 ] && echo ran || echo SKIPPED), InstantSplat part: $([ $OK_IS = 1 ] && echo ran || echo SKIPPED)"
grep -h "failed:\|Traceback" $W/sweep_*.log 2>/dev/null | sort | uniq -c | head
echo; echo "===== DA3 pose errors"; cat $BASE/da3_pose_errors.txt 2>/dev/null
echo; echo "===== RESULTS.md"; cat $BASE/results_rev/RESULTS.md 2>/dev/null
