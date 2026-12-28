#!/usr/bin/env bash
# Queue 3 recovery (added 2026-12-28 after the machine became unreachable during InstantSplat 10k).
#
#   bash queue3_resume.sh pack     -> prints why the machine went down (if it can tell), stops nothing,
#                                     scores any unscored DTU run and rewrites ~/mc/summary.zip. Safe, ~5 min.
#   bash queue3_resume.sh is10k    -> OPTIONAL, costs machine time (~1-1.5 h, at most ~1.6 h = ~$5): stops any leftover
#                                     queue-3 InstantSplat processes and reruns InstantSplat 10k with limits:
#                                     360 24v on at most 4 GPUs (RAM-checked), 360 12v on the other 4, then
#                                     LLFF 3v; 2 CPU threads per process; a RAM watchdog; no new scene after 36 min (360) / 12 min (LLFF).
#                                     Finished scenes are skipped. Rewrites summary.zip at the end.
#
# Likely cause of the outage: queue 3 started 8 InstantSplat jobs at once at 24 views. Each one runs MASt3R on
# the complete pair graph (24 x 23 = 552 pairs, dense points + descriptors per pair, tens of GB of host RAM)
# with no thread limit (load average 421), so the machine probably ran out of RAM or thrashed.
set -u -o pipefail
BASE=$HOME/mc; R=$BASE/repo; W=$BASE/runI; D=$R/data
IS=$BASE/InstantSplat; EP=$BASE/is_env/bin/python; LOGD=$BASE/logs_iccv
say() { echo "[$(date -u +%H:%M) UTC] $*"; }
exec < /dev/null
cd "$R" || { echo "no repo at $R"; exit 1; }
source "$BASE/venv/bin/activate"
T0=$(cat "$BASE/iccv_t0")
hours() { python -c "import time; print((time.time()-$T0)/3600)"; }
n_is() { find "$W/outputs" -path '*instantsplat*_it10000*' -name results.json 2>/dev/null | wc -l; }
pack() { say "scoring unscored DTU runs + rewriting summary.zip"; \
         python scripts/iccv_runs.py --parts geometry --data-root "$D" --setup-hours "$(hours)" > "$LOGD/resume_pack.log" 2>&1; \
         tail -n 1 "$LOGD/geometry.log"; \
         say "summary.zip: $(find "$W/outputs" -name results.json | wc -l) results ($(n_is) InstantSplat 10k); $(ls -la "$BASE/summary.zip" | awk '{print $5, $6, $7, $8}')"; }

case "${1:-}" in
pack)
  say "== state"
  uptime; free -g | head -2; nproc
  echo "boot: $(uptime -s 2>/dev/null)"
  (dmesg 2>/dev/null || true) | grep -iE "out of memory|oom-kill|killed process" | tail -n 5
  echo "queue 3 / InstantSplat processes still alive: $(pgrep -fc 'queue3_iccv.sh|run_instantsplat.py|_instantsplat_init_geo.py|train.py -s .*/instantsplat/')"
  tail -n 6 "$HOME/queue3.log" 2>/dev/null
  grep -h "PSNR\|Error\|Killed\|failed" "$LOGD"/is10k_*_shard*.log 2>/dev/null | tail -n 6
  echo "views48 results: $(find "$W/outputs" -path '*views48*' -name results.json | wc -l) | mast3r results: $(find "$W/outputs" -path '*mast3r*' -name results.json | wc -l)"
  pack
  say "PACK FINISHED: download ~/mc/summary.zip now"
  ;;
is10k)
  [ -x "$EP" ] && [ -f "$IS/train.py" ] || { say "InstantSplat env missing (machine was reset?): not resuming"; exit 1; }
  say "== stopping leftover queue-3 InstantSplat processes"
  pkill -f queue3_iccv.sh; pkill -f run_instantsplat.py; pkill -f _instantsplat_init_geo.py; pkill -f "train.py -s .*/instantsplat/"
  sleep 10
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 TORCH_NUM_THREADS=2
  CU=$(python -c "import torch; print(torch.version.cuda)")
  [ -d /usr/local/cuda-$CU ] && export CUDA_HOME=/usr/local/cuda-$CU PATH=/usr/local/cuda-$CU/bin:$PATH
  NG=$(python -c "import torch; print(torch.cuda.device_count())")
  AV=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  N24=$(( AV / 60 )); [ $N24 -gt 4 ] && N24=4; [ $N24 -lt 1 ] && N24=1   # allow ~60 GB per 24-view job
  N12=$(( NG - N24 ))
  say "RAM available ${AV} GB: 360 24v on $N24 GPU(s), 360 12v on $N12 GPU(s); $(n_is) InstantSplat 10k results so far"
  # watchdog: if available RAM falls under 12 GB, kill the newest InstantSplat geometry/training process
  ( while sleep 5; do a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
      if [ "$a" -lt 12 ]; then p=$(pgrep -n -f "_instantsplat_init_geo.py|train.py -s .*/instantsplat/"); \
        [ -n "$p" ] && { kill -9 "$p"; echo "[watchdog $(date -u +%H:%M)] RAM ${a} GB: killed $p"; }; fi; done ) \
    >> "$LOGD/resume_watchdog.log" 2>&1 & WD=$!
  run() {  # gpu dataset views shard nshards budget-hours hard-timeout-seconds
    CUDA_VISIBLE_DEVICES=$1 timeout $7 python scripts/run_instantsplat.py --dataset $2 --views $3 --work-root "$W" \
      --instantsplat-dir "$IS" --is-python "$EP" --iterations 10000 --shard $4 --num-shards $5 --time-budget-hours $6 \
      > "$LOGD/resume_is10k_$2_$3v_shard$4.log" 2>&1; }
  pids=()
  for s in $(seq 0 $((N24 - 1))); do run $s mipnerf360 24 $s $N24 0.6 3600 & pids+=($!); done
  for s in $(seq 0 $((N12 - 1))); do run $((N24 + s)) mipnerf360 12 $s $N12 0.6 3600 & pids+=($!); done
  for p in "${pids[@]}"; do wait $p; done
  say "360 done: $(n_is) InstantSplat 10k results"
  pids=()
  for g in $(seq 0 $((NG - 1))); do run $g llff 3 $g $NG 0.2 1800 & pids+=($!); done
  for p in "${pids[@]}"; do wait $p; done
  kill $WD 2>/dev/null
  grep -h "PSNR\|Error\|failed" "$LOGD"/resume_is10k_*.log | tail -n 8
  cat "$LOGD/resume_watchdog.log" 2>/dev/null | tail -n 3
  pack
  say "RESUME FINISHED: download ~/mc/summary.zip, then terminate the machine"
  ;;
*) echo "usage: bash queue3_resume.sh pack | is10k"; exit 2 ;;
esac
