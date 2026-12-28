#!/usr/bin/env bash
# InstantSplat at 10,000 iterations on a FRESH machine, after scripts/rerun_views48_mast3r.sh (added 2026-12-28).
# Can be pasted at any time: it waits for "RERUN FINISHED" / "RERUN FAILED" in ~/rerun.log first.
#
#   nohup bash ~/is10k.sh > ~/is10k.log 2>&1 &          (log ends "IS10K FINISHED" or "IS10K STOPPED: <why>")
#
# Steps: wait for the rerun -> full InstantSplat install into ~/mc/is_env (CUDA builds, as in queue 3) ->
# smoke test (fern 3v, 100 iterations) -> 360 24v first, with the RAM of ONE 24-view job measured before more
# 24-view jobs start (at most 4 at once, ~25% headroom, watchdog) and 360 12v on GPUs 4-7 meanwhile -> LLFF 3v.
# 2 CPU threads per process. ~/mc/summary.zip is rewritten every 5 minutes and after each group.
# Budget: BUDGET dollars (default 5.5) of machine time from the moment the rerun has finished; no new scene
# starts in the last 25 minutes of it, and everything still running is stopped at the end of it.
set -u -o pipefail
BASE=${BASE:-$HOME/mc}; R=$BASE/repo; W=$BASE/runI; D=$R/data; LOGD=$BASE/logs_iccv
IS=$BASE/InstantSplat; IS_COMMIT=${IS_COMMIT:-b951567ab64a2c830713cc3e43b3dd0deeba81eb}; ENV=$BASE/is_env; EP=$ENV/bin/python
RERUN_LOG=${RERUN_LOG:-$HOME/rerun.log}; BUDGET=${BUDGET:-5.5}; RATE=${RATE:-3.2}
POLL=${POLL:-60}; PACK_EVERY=${PACK_EVERY:-300}; SAMPLE=${SAMPLE:-2}
say() { echo "[$(date -u +%H:%M) UTC] $*"; }
stop() { say "IS10K STOPPED: $*"; exit 1; }
exec < /dev/null
mkdir -p "$LOGD"

# ---------------------------------------------------------------- 0. wait for the rerun
say "== 0/5 waiting for the rerun to finish ($RERUN_LOG)"
waited=0
while :; do
  if grep -q "RERUN FAILED" "$RERUN_LOG" 2>/dev/null; then
    grep "RERUN FAILED" "$RERUN_LOG" | tail -n 1
    stop "the rerun failed (base setup or data), so there is no environment to build on. Check ~/rerun.log for the error."
  fi
  grep -q "RERUN FINISHED" "$RERUN_LOG" 2>/dev/null && break
  if [ $waited -ge 600 ] && ! pgrep -f "rerun.sh" > /dev/null && ! pgrep -f "rerun_views48_mast3r.sh" > /dev/null; then
    stop "the rerun is not running and $RERUN_LOG has no RERUN FINISHED line. Check ~/rerun.log for the error."
  fi
  [ $((waited % 600)) = 0 ] && say "  still waiting ($((waited / 60)) min): $(tail -n 1 "$RERUN_LOG" 2>/dev/null)"
  sleep "$POLL"; waited=$((waited + POLL))
done
say "rerun finished: $(grep -E 'est. machine cost' "$RERUN_LOG" | tail -n 1)"

cd "$R" || stop "no repo at $R"
source "$BASE/venv/bin/activate" || stop "no venv at $BASE/venv"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
CU=$(python -c "import torch; print(torch.version.cuda)")
[ -d /usr/local/cuda-$CU ] && export CUDA_HOME=/usr/local/cuda-$CU PATH=/usr/local/cuda-$CU/bin:$PATH
export TORCH_CUDA_ARCH_LIST="$(python -c "import torch; c = torch.cuda.get_device_capability(0); print(f'{c[0]}.{c[1]}')")"
NG=$(python -c "import torch; print(torch.cuda.device_count())")
T_START=$(date +%s); DEADLINE=$((T_START + $(python -c "print(int($BUDGET / $RATE * 3600))")))
left() { echo $((DEADLINE - $(date +%s))); }                                    # seconds of budget left
spent() { python -c "print(round(($(date +%s) - $T_START) / 3600 * $RATE, 2))"; }
memav() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }      # GB
n_is() { find "$W/outputs" -path '*instantsplat*_it10000*' -name results.json 2>/dev/null | wc -l; }
T0=$(cat "$BASE/iccv_t0")
# no DTU on this machine: the flag makes part geometry skip at once instead of waiting 30 min for DTU ground truth
[ -f "$BASE/dtu_gt.ok" ] || touch "$BASE/dtu_gt.failed"
pack() {
  flock -w 600 "$BASE/pack.lock" python scripts/iccv_runs.py --parts geometry --data-root "$D" \
    --setup-hours "$(python -c "import time; print((time.time() - $T0) / 3600)")" > "$LOGD/is10k_pack.log" 2>&1
  say "summary.zip rewritten: $(find "$W/outputs" -name results.json | wc -l) results, $(n_is) InstantSplat 10k"
}
say "budget \$$BUDGET = $(( (DEADLINE - T_START) / 60 )) min of machine time; $NG GPUs; RAM available $(memav) GB of $(free -g | awk '/Mem:/ {print $2}') GB; $(nproc) CPU threads"

# ---------------------------------------------------------------- 1. full InstantSplat install (as queue 3)
say "== 1/5 InstantSplat install into $ENV (CUDA builds; log $BASE/install_is10k.log)"
timeout 2400 bash -c '
set -uo pipefail
IS='"$IS"'; ENV='"$ENV"'; EP='"$EP"'
[ -f $IS/train.py ] || timeout 300 git clone -q https://github.com/NVlabs/InstantSplat.git $IS || exit 11
cd $IS && git checkout -q -f '"$IS_COMMIT"' || exit 12
for M in submodules/diff-gaussian-rasterization submodules/fused-ssim; do
  [ -n "$(ls -A $M 2>/dev/null)" ] && [ -e $M/.git ] && continue
  git submodule deinit -q -f $M 2>/dev/null; rm -rf $M .git/modules/$M
done
timeout 600 git submodule update -q --init --recursive croco submodules/diff-gaussian-rasterization submodules/fused-ssim || exit 13
[ -f submodules/simple-knn/setup.py ] && [ -e submodules/simple-knn/.git ] || { rm -rf submodules/simple-knn; \
  timeout 300 git clone -q https://github.com/camenduru/simple-knn.git submodules/simple-knn && git -C submodules/simple-knn checkout -q 60f461f || exit 14; }
DGR=submodules/diff-gaussian-rasterization
grep -q "<cstdint>" $DGR/cuda_rasterizer/rasterizer_impl.h || sed -i "1i #include <cstdint>" $DGR/cuda_rasterizer/rasterizer_impl.h
sed -i "s/\.data<\([a-z_0-9]*\)>()/.data_ptr<\1>()/g" $DGR/rasterize_points.cu
[ -x $EP ] || python3 -m venv --system-site-packages $ENV || exit 15
$EP -c "import torch; assert torch.cuda.is_available(); print(\"is_env torch\", torch.__version__)" || exit 16
timeout 900 $EP -m pip install -q --upgrade pip setuptools wheel ninja || exit 17
timeout 600 apt-get install -y -qq libusb-1.0-0 libgl1 libegl1 libgomp1 libx11-6 libglib2.0-0 > /dev/null 2>&1 || echo "apt libs: skipped"
timeout 1200 $EP -m pip install -q roma einops trimesh "huggingface-hub[torch]>=0.22" opencv-python-headless scipy plyfile \
  icecream tqdm imageio matplotlib "pyglet<2" open3d scikit-learn pillow evo || exit 18
if ! $EP -c "import diff_gaussian_rasterization, simple_knn" 2>/dev/null; then
  for P in submodules/simple-knn $DGR; do
    MAX_JOBS=8 timeout 1200 $EP -m pip install -v --no-build-isolation $P > build_$(basename $P).log 2>&1 || { tail -n 30 build_$(basename $P).log; exit 19; }
  done
fi
$EP -c "import fused_ssim" 2>/dev/null || MAX_JOBS=8 timeout 900 $EP -m pip install --no-build-isolation submodules/fused-ssim > build_fused_ssim.log 2>&1 || echo "fused-ssim not built (optional)"
$EP -c "import diff_gaussian_rasterization, simple_knn, roma; print(\"InstantSplat deps OK\")" || exit 20
timeout 1200 $EP -c "import sys; sys.path.insert(0, \".\"); from mast3r.model import AsymmetricMASt3R; AsymmetricMASt3R.from_pretrained(\"naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric\"); print(\"MASt3R weights OK\")" || exit 21
' > "$BASE/install_is10k.log" 2>&1 || { rc=$?; tail -n 15 "$BASE/install_is10k.log"; stop "InstantSplat install failed (exit $rc); see $BASE/install_is10k.log"; }
say "install OK (\$$(spent) of \$$BUDGET used)"

# ---------------------------------------------------------------- 2. splits + smoke test
say "== 2/5 splits (LLFF 3v, 360 12/24v) and smoke test (fern 3v, 100 iterations)"
# scoring (main venv) reads InstantSplat's .ply files; the rerun's environment does not have plyfile
python -m pip install -q plyfile || say "pip install plyfile into the main venv failed"
python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset llff --views 3 >> "$LOGD/prep.log" 2>&1
python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 12 24 >> "$LOGD/prep.log" 2>&1
python - "$W" <<'PY' || stop "splits missing (see above)"
import sys
from pathlib import Path
sys.path.insert(0, ".")
from fewview3d.registry import DATASETS
from fewview3d.splits import split_filename
W = Path(sys.argv[1])
miss = [f"{ds}/{sc}/{n}v" for ds, views in {"llff": [3], "mipnerf360": [12, 24]}.items()
        for sc in DATASETS[ds]["scenes"] for n in views if not (W / "splits" / ds / sc / split_filename(n)).exists()]
print("splits OK" if not miss else "MISSING splits: " + ", ".join(miss))
sys.exit(1 if miss else 0)
PY
SM=$BASE/smoke_is10k_$(date +%s); mkdir -p "$SM/splits/llff" && cp -r "$W/splits/llff/fern" "$SM/splits/llff/"
CUDA_VISIBLE_DEVICES=0 timeout 1200 python scripts/run_instantsplat.py --dataset llff --scenes fern --views 3 --work-root "$SM" \
  --instantsplat-dir "$IS" --is-python "$EP" --iterations 100 > "$LOGD/smoke_is10k.log" 2>&1 \
  || { tail -n 20 "$LOGD/smoke_is10k.log"; stop "smoke test failed (see $LOGD/smoke_is10k.log)"; }
say "SMOKE INSTANTSPLAT OK: $(grep -h 'PSNR' "$LOGD/smoke_is10k.log" | tail -n 1)"

# ---------------------------------------------------------------- helpers for the runs
# run <gpu> <dataset> <views> <tag> [scenes...]: one process working through its scenes; it starts no new
# scene in the last 25 min of the budget and is stopped at the end of the budget
run() {
  local g=$1 ds=$2 v=$3 tag=$4; shift 4
  local sec; sec=$(left); [ "$sec" -gt 1500 ] || { echo "no budget left for $tag" >> "$LOGD/is10k_$tag.log"; return 0; }
  local sc=(); [ $# -gt 0 ] && sc=(--scenes "$@")
  CUDA_VISIBLE_DEVICES=$g timeout "$sec" python scripts/run_instantsplat.py --dataset "$ds" --views "$v" "${sc[@]}" \
    --work-root "$W" --instantsplat-dir "$IS" --is-python "$EP" --iterations 10000 \
    --time-budget-hours "$(python -c "print(max(0.01, ($sec - 1500) / 3600))")" > "$LOGD/is10k_$tag.log" 2>&1
}
# shard <list...>: prints the scenes of shard $K of $N (round robin)
shard() { local k=$1 n=$2 i=0; shift 2; for s in "$@"; do [ $((i % n)) = "$k" ] && printf '%s ' "$s"; i=$((i + 1)); done; }
S360="bicycle bonsai counter garden kitchen room stump"
# watchdog: under 12 GB of available RAM, kill the newest InstantSplat geometry / training process;
# at the end of the budget, stop all of them
( while sleep 5; do
    a=$(memav)
    if [ "$a" -lt 12 ]; then
      p=$(pgrep -n -f "_instantsplat_init_geo.py|train.py -s .*/instantsplat/")
      [ -n "$p" ] && { kill -9 "$p"; echo "[watchdog $(date -u +%H:%M)] RAM ${a} GB: killed $p ($(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-120))"; }
    fi
    [ "$(left)" -le 0 ] && { pkill -f run_instantsplat.py; pkill -f _instantsplat_init_geo.py; pkill -f "train.py -s .*/instantsplat/"; }
  done ) >> "$LOGD/is10k_watchdog.log" 2>&1 & WD=$!
( while sleep "$PACK_EVERY"; do pack > /dev/null; done ) & PK=$!
trap 'kill $WD $PK 2>/dev/null' EXIT

# ---------------------------------------------------------------- 3. 360 24v (RAM measured first) + 12v
say "== 3/5 Mip-NeRF 360: one 24-view job alone on GPU 0 to measure its RAM; 12 views on GPUs 4-7 meanwhile"
FIRST=bicycle; REST="bonsai counter garden kitchen room stump"
AV0=$(memav)
run 0 mipnerf360 24 360_24v_first $FIRST & P_FIRST=$!
pids=()
G12=""; for g in 4 5 6 7; do [ $g -lt "$NG" ] && G12="$G12 $g"; done
N12=$(echo $G12 | wc -w)
k=0; for g in $G12; do run $g mipnerf360 12 360_12v_shard$k $(shard $k $N12 $S360) & pids+=($!); k=$((k + 1)); done
# peak RSS of the 24-view geometry step (MASt3R on all 552 pairs + global alignment), sampled every SAMPLE s
peak=0; seen=0; t=0
while [ $t -lt 1800 ]; do
  pid=$(pgrep -f "_instantsplat_init_geo.py.*--n_views 24" | head -n 1)
  if [ -n "$pid" ]; then
    seen=1
    rss=$(ps -o rss= -p "$pid" 2>/dev/null | awk '{print int($1 / 1024)}')   # MB
    [ -n "$rss" ] && [ "$rss" -gt "$peak" ] && peak=$rss
  elif [ $seen = 1 ] || ! kill -0 $P_FIRST 2>/dev/null; then
    break
  fi
  sleep "$SAMPLE"; t=$((t + SAMPLE))
done
PEAK_GB=$(( (peak + 1023) / 1024 ))
AV1=$(memav)
if [ $seen = 1 ] && [ "$PEAK_GB" -gt 0 ]; then
  # each further 24-view job needs its peak plus 25%; keep 24 GB free for everything else
  K=$(python -c "print(max(0, min(3, int(($AV1 - 24) / ($PEAK_GB * 1.25)))))")
  say "one 24-view geometry step peaked at ${PEAK_GB} GB RSS (RAM available ${AV0} GB before, ${AV1} GB now): $K more 24-view job(s) at once"
else
  K=0
  say "could not measure the 24-view geometry step (not seen within 30 min, or the job ended early): the other 24-view scenes run one at a time after it"
fi
pids24=()
if [ "$K" -ge 1 ]; then
  for k in $(seq 0 $((K - 1))); do run $((k + 1)) mipnerf360 24 360_24v_shard$k $(shard $k $K $REST) & pids24+=($!); done
else
  ( wait $P_FIRST 2>/dev/null; while kill -0 $P_FIRST 2>/dev/null; do sleep 5; done; run 0 mipnerf360 24 360_24v_rest $REST ) & pids24+=($!)
fi
wait $P_FIRST; for p in "${pids24[@]}"; do wait $p; done
say "360 24v: $(find "$W/outputs/mipnerf360" -path '*pose-instantsplat_prior-none_24v_*_it10000/*' -name results.json | wc -l) of 7 done (\$$(spent) used)"
pack
for p in "${pids[@]}"; do wait $p; done
say "360 12v: $(find "$W/outputs/mipnerf360" -path '*pose-instantsplat_prior-none_12v_*_it10000/*' -name results.json | wc -l) of 7 done (\$$(spent) used)"
grep -h "PSNR\|Error\|failed" "$LOGD"/is10k_360_*.log | tail -n 8
pack

# ---------------------------------------------------------------- 4. LLFF 3v
say "== 4/5 LLFF 3 views ($NG GPUs)"
SLL="fern flower fortress horns leaves orchids room trex"
pids=(); for g in $(seq 0 $((NG - 1))); do run $g llff 3 llff_3v_shard$g $(shard $g "$NG" $SLL) & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
say "LLFF 3v: $(find "$W/outputs/llff" -path '*pose-instantsplat_prior-none_3v_*_it10000/*' -name results.json | wc -l) of 8 done"
grep -h "PSNR\|Error\|failed" "$LOGD"/is10k_llff_*.log | tail -n 4

# ---------------------------------------------------------------- 5. pack
say "== 5/5 final summary.zip"
tail -n 3 "$LOGD/is10k_watchdog.log" 2>/dev/null
pack
say "InstantSplat 10k cost about \$$(spent) on top of the rerun"
say "IS10K FINISHED: download ~/mc/summary.zip, then terminate the machine"
