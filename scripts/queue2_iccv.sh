#!/usr/bin/env bash
# Queue 2 of the pre-ICCV extras (added 2026-12-28). Waits for "QUEUE 1 FINISHED" in ~/queue1.log (the DTU
# seed runs use the repo folder until then), then checks out its own pinned commit and runs the items in
# order. Each item has its own smoke test (inside iccv_runs.py) and its own cost cap, and a failed item does
# not stop the next one. summary.zip is rewritten after every item (by iccv_runs.py) and the visuals zip
# right after the export, so a cut-off run loses at most the item in progress.
#
#   nohup bash ~/queue2_iccv.sh > ~/queue2.log 2>&1 &       (copy of this file, see the paste)
#   ITEMS="export lambda360 views48" COMMIT=<sha> as environment variables to change what runs.
set -u -o pipefail
BASE=${BASE:-$HOME/mc}
R=$BASE/repo; W=$BASE/runI; D=$R/data
COMMIT=${COMMIT:?set COMMIT to the pinned commit}
ITEMS=${ITEMS:-"export lambda360 views48"}
WAIT_FILE=${WAIT_FILE:-$HOME/queue1.log}
say() { echo "[$(date -u +%H:%M) UTC] $*"; }

say "QUEUE 2 WAITING for 'QUEUE 1 FINISHED' in $WAIT_FILE (items: $ITEMS)"
until grep -q "QUEUE 1 FINISHED" "$WAIT_FILE" 2>/dev/null; do sleep 60; done
while pgrep -f "scripts/iccv_runs.py" > /dev/null; do sleep 30; done  # belt and braces
say "queue 1 done; checking out $COMMIT"
cd "$R" && git fetch -q origin claude/project-thread-uzcfhq && git checkout -q "$COMMIT" || { say "QUEUE 2 FAILED: checkout"; exit 1; }
git log --oneline -1
source "$BASE/venv/bin/activate"
mkdir -p "$BASE/logs_iccv"
T0=$(cat "$BASE/iccv_t0")
hours() { python -c "import time; print((time.time()-$T0)/3600)"; }

# run one iccv_runs.py part with a cap of $2 dollars above what is already spent
part() {
  local name=$1 budget=$2 H MAX
  H=$(hours); MAX=$(python -c "print(round($H*3.2+$budget,2))")
  say "== $name (cap +\$$budget, stops starting runs at est. \$$MAX)"
  python scripts/iccv_runs.py --parts "$name" --data-root "$D" --setup-hours "$H" --max-cost "$MAX" \
    && say "$name DONE" || say "$name FAILED or STOPPED (exit $?)"
}

for item in $ITEMS; do
  case $item in
    export)
      say "== export (paper visuals, timing)"
      rm -rf "$BASE/paper_visuals"
      timeout 3600 python scripts/export_paper_visuals.py --work-root "$W" --data-root "$D" --gt-root "$BASE/dtu_gt" \
        --out "$BASE/paper_visuals" --time-priors && say "export DONE" || say "export FAILED (exit $?)"
      (cd "$BASE" && rm -f paper_visuals.zip && python -m zipfile -c paper_visuals.zip paper_visuals && ls -la paper_visuals.zip) ;;
    lambda360)
      say "== mono depth for Mip-NeRF 360 12 views"
      python scripts/precompute_mono_depth.py --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 12 \
        && part lambda360 2.5 || say "lambda360 FAILED: mono depth" ;;
    views48)
      say "== splits + VGGT priors at 48 views"
      python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 48 \
        && python scripts/estimate_vggt.py --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 48 \
             | tee -a "$BASE/logs_iccv/vggt_pose_errors_48v.txt" \
        && part views48 4.0 || say "views48 FAILED: prep" ;;
    *) part "$item" 4.0 ;;
  esac
done
say "est. cost so far \$$(python -c "print(round($(hours)*3.2,2))")"
say "QUEUE 2 FINISHED $(date -u +%H:%M)"
