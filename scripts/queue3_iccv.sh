#!/usr/bin/env bash
# Queue 3 of the pre-ICCV extras (added 2026-12-28): MASt3R as a third, pairwise-matching pose estimator,
# and InstantSplat at 10,000 iterations (the reviewer runs used its 1,000-iteration default).
#
# Started by the queue-3 launcher on the rented machine as:  COMMIT=<sha> bash ~/queue3_iccv.sh
# (the launcher fetches this file from branch gpu-queue3 at <sha>). Needs nothing else and reads no input.
#
# Safety: InstantSplat and MASt3R get their own environment ($BASE/is_env, with the system torch), so
# nothing is installed into $BASE/venv; installs and downloads have time limits; each item has a smoke
# test and a cost or time cap; a failed item does not stop the next one; summary.zip is rewritten after
# every item. Order by value: install -> MASt3R priors -> part mast3r (60 runs) -> InstantSplat 10k
# (360 24v, then 360 12v, then LLFF 3v).
set -u -o pipefail
BASE=$HOME/mc; R=$BASE/repo; W=$BASE/runI; D=$R/data
IS=$BASE/InstantSplat; IS_COMMIT=b951567ab64a2c830713cc3e43b3dd0deeba81eb; ENV=$BASE/is_env; EP=$ENV/bin/python
COMMIT=${COMMIT:?COMMIT not set}
LOGD=$BASE/logs_iccv; mkdir -p "$LOGD"
say() { echo "[$(date -u +%H:%M) UTC] $*"; }
exec < /dev/null

say "QUEUE 3 START at commit $COMMIT"
cd "$R" && timeout 300 git fetch -q origin gpu-queue3 && git checkout -q "$COMMIT" || { say "QUEUE 3 FAILED: checkout"; exit 1; }
git log --oneline -1
source "$BASE/venv/bin/activate"
T0=$(cat "$BASE/iccv_t0")
hours() { python -c "import time; print((time.time()-$T0)/3600)"; }
pack() { python scripts/iccv_runs.py --parts geometry --data-root "$D" --setup-hours "$(hours)" > "$LOGD/queue3_pack.log" 2>&1; \
         say "summary.zip rewritten ($(find "$W/outputs" -name results.json | wc -l) results)"; }
CU=$(python -c "import torch; print(torch.version.cuda)")
[ -d /usr/local/cuda-$CU ] && export CUDA_HOME=/usr/local/cuda-$CU PATH=/usr/local/cuda-$CU/bin:$PATH
export TORCH_CUDA_ARCH_LIST="$(python -c "import torch; c = torch.cuda.get_device_capability(0); print(f'{c[0]}.{c[1]}')")"
NG=$(python -c "import torch; print(torch.cuda.device_count())")
H_START=$(hours); BUDGET=10.0   # dollars of machine time for the whole queue
spent() { python -c "print(round(($(hours)-$H_START)*3.2,2))"; }
room() { python -c "import sys; sys.exit(0 if ($(hours)-$H_START)*3.2 + $1 <= $BUDGET else 1)"; }  # room for $1 more dollars?

# ---------------------------------------------------------------- 1. install (own env, 30 min limit)
say "== 1/4 InstantSplat + MASt3R install into $ENV (log $BASE/install_is.log)"
OK_IS=0
timeout 1800 bash -c '
set -uo pipefail
IS='"$IS"'; IS_COMMIT='"$IS_COMMIT"'; ENV='"$ENV"'; EP='"$EP"'
[ -f $IS/train.py ] || timeout 300 git clone -q https://github.com/NVlabs/InstantSplat.git $IS || exit 11
cd $IS && git checkout -q -f $IS_COMMIT || exit 12
for M in croco submodules/diff-gaussian-rasterization submodules/fused-ssim; do
  [ -n "$(ls -A $M 2>/dev/null)" ] && [ -e $M/.git ] && continue
  git submodule deinit -q -f $M 2>/dev/null; rm -rf $M .git/modules/$M
done
timeout 600 git submodule update -q --init --recursive --force croco submodules/diff-gaussian-rasterization submodules/fused-ssim || exit 13
rm -rf submodules/simple-knn
timeout 300 git clone -q https://github.com/camenduru/simple-knn.git submodules/simple-knn && git -C submodules/simple-knn checkout -q 60f461f || exit 14
DGR=submodules/diff-gaussian-rasterization
grep -q "<cstdint>" $DGR/cuda_rasterizer/rasterizer_impl.h || sed -i "1i #include <cstdint>" $DGR/cuda_rasterizer/rasterizer_impl.h
sed -i "s/\.data<\([a-z_0-9]*\)>()/.data_ptr<\1>()/g" $DGR/rasterize_points.cu
[ -x $EP ] || python3 -m venv --system-site-packages $ENV || exit 15
$EP -c "import torch; assert torch.cuda.is_available(); print(\"is_env torch\", torch.__version__)" || exit 16
timeout 900 $EP -m pip install -q --upgrade pip setuptools wheel ninja || exit 17
timeout 600 apt-get install -y -qq libusb-1.0-0 libgl1 libegl1 libgomp1 libx11-6 libglib2.0-0 > /dev/null 2>&1 || echo "apt libs: skipped"
timeout 1200 $EP -m pip install -q roma einops trimesh "huggingface-hub[torch]>=0.22" opencv-python-headless scipy plyfile \
  icecream tqdm imageio matplotlib "pyglet<2" open3d scikit-learn pillow evo || exit 18
for P in submodules/simple-knn $DGR; do
  MAX_JOBS=8 timeout 1200 $EP -m pip install -v --no-build-isolation $P > build_$(basename $P).log 2>&1 || { tail -n 30 build_$(basename $P).log; exit 19; }
done
MAX_JOBS=8 timeout 900 $EP -m pip install --no-build-isolation submodules/fused-ssim > build_fused_ssim.log 2>&1 || echo "fused-ssim not built (optional)"
$EP -c "import diff_gaussian_rasterization, simple_knn, roma; print(\"InstantSplat deps OK\")" || exit 20
# MASt3R weights once (Hugging Face), so the parallel jobs below do not race for the download
timeout 1200 $EP -c "import sys; sys.path.insert(0, \".\"); from mast3r.model import AsymmetricMASt3R; AsymmetricMASt3R.from_pretrained(\"naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric\"); print(\"MASt3R weights OK\")" || exit 21
' > "$BASE/install_is.log" 2>&1 && OK_IS=1
[ $OK_IS = 1 ] && say "install OK" || { say "install FAILED (exit $?): MASt3R and InstantSplat items skipped"; tail -n 15 "$BASE/install_is.log"; }

# ---------------------------------------------------------------- 2. MASt3R priors (4 settings in parallel)
OK_M3=0
if [ $OK_IS = 1 ]; then
  say "== 2/4 MASt3R poses + depth from the training views (LLFF 3/9, 360 12/24; 4 GPUs)"
  i=0; pids=()
  for spec in "llff 3" "llff 9" "mipnerf360 12" "mipnerf360 24"; do
    set -- $spec
    CUDA_VISIBLE_DEVICES=$((i % NG)) PYTHONPATH=$R timeout 2700 $EP scripts/estimate_vggt.py --model mast3r \
      --instantsplat-dir "$IS" --data-root "$D" --work-root "$W" --dataset $1 --views $2 \
      > "$LOGD/mast3r_prior_$1_$2.log" 2>&1 & pids+=($!); i=$((i + 1))
  done
  for p in "${pids[@]}"; do wait $p; done
  grep -h "rot err" "$LOGD"/mast3r_prior_*.log > "$BASE/mast3r_pose_errors.txt"
  n=$(ls "$W"/priors/{llff,mipnerf360}/*/mast3r_*views.npz 2>/dev/null | wc -l)
  say "MASt3R priors: $n of 30 (pose errors in $BASE/mast3r_pose_errors.txt)"
  head -n 4 "$BASE/mast3r_pose_errors.txt"
  [ "$n" -ge 1 ] && OK_M3=1 || tail -n 15 "$LOGD/mast3r_prior_llff_3.log"
fi

# ---------------------------------------------------------------- 3. part mast3r (60 runs, cap +$3)
if [ $OK_M3 = 1 ] && ! room 1.0; then say "mast3r skipped: queue budget used (\$$(spent))"; OK_M3=0; fi
if [ $OK_M3 = 1 ]; then
  H=$(hours); MAX=$(python -c "print(round($H*3.2+min(3.0,$BUDGET-$(spent)),2))")
  say "== 3/4 part mast3r (60 runs; stops starting runs at est. \$$MAX)"
  timeout 5400 python scripts/iccv_runs.py --parts mast3r --data-root "$D" --setup-hours "$H" --max-cost "$MAX" \
    > "$LOGD/queue3_mast3r.log" 2>&1 && say "mast3r DONE" || say "mast3r FAILED or STOPPED (exit $?)"
  grep -E "SMOKE|DONE|LIMIT|FAILED" "$LOGD/queue3_mast3r.log" | tail -n 4
fi
pack

# ---------------------------------------------------------------- 4. InstantSplat at 10k iterations (cap ~$4)
if [ $OK_IS = 1 ]; then
  say "== 4/4 InstantSplat 10k: smoke test (fern 3v, 100 iterations)"
  SM=$BASE/smoke_is3_$(date +%s); mkdir -p "$SM/splits/llff" && cp -r "$W/splits/llff/fern" "$SM/splits/llff/"
  if timeout 1200 python scripts/run_instantsplat.py --dataset llff --scenes fern --views 3 --work-root "$SM" \
       --instantsplat-dir "$IS" --is-python "$EP" --iterations 100 > "$LOGD/smoke_is10k.log" 2>&1; then
    say "SMOKE INSTANTSPLAT OK: $(grep -h 'PSNR' "$LOGD/smoke_is10k.log" | tail -1)"
    for group in "mipnerf360|24 12|0.75" "llff|3|0.3"; do
      IFS='|' read -r ds views hrs <<< "$group"
      # a group may cost up to (hrs + 20 min) of machine time; skip it if that no longer fits the budget
      if ! room "$(python -c "print(($hrs+0.33)*3.2)")"; then say "InstantSplat $ds skipped: queue budget (\$$(spent) spent)"; continue; fi
      say "InstantSplat 10k: $ds views $views ($NG GPUs, time budget $hrs h)"
      pids=()
      for g in $(seq 0 $((NG - 1))); do
        CUDA_VISIBLE_DEVICES=$g timeout $(python -c "print(int($hrs*3600+1200))") python scripts/run_instantsplat.py \
          --dataset $ds --views $views --work-root "$W" --instantsplat-dir "$IS" --is-python "$EP" --iterations 10000 \
          --shard $g --num-shards $NG --time-budget-hours $hrs > "$LOGD/is10k_${ds}_shard$g.log" 2>&1 & pids+=($!)
      done
      for p in "${pids[@]}"; do wait $p; done
      say "$ds: $(find "$W/outputs/$ds" -path '*instantsplat*_it10000*' -name results.json | wc -l) InstantSplat 10k results"
      grep -h "PSNR\|Error\|failed" "$LOGD"/is10k_${ds}_shard*.log | tail -n 6
      pack
    done
  else
    say "SMOKE INSTANTSPLAT FAILED (see $LOGD/smoke_is10k.log): InstantSplat 10k skipped"
    tail -n 20 "$LOGD/smoke_is10k.log"
  fi
fi
pack
say "queue 3 spent about \$$(spent); est. cost so far \$$(python -c "print(round($(hours)*3.2,2))")"
say "QUEUE 3 FINISHED $(date -u +%H:%M)"
