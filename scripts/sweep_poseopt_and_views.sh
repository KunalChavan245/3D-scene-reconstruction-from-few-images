#!/usr/bin/env bash
# One shard of the training-pose-refinement + view-count session (docs/RENTED_GPU_POSEOPT_VIEWS.md).
#
#   bash scripts/sweep_poseopt_and_views.sh SHARD NUM_SHARDS
#
# Part A (pose refinement) runs first in every shard, so its results are complete before
# part B (view counts) starts. Finished runs are skipped, so rerunning a shard resumes it.
set -uo pipefail
SHARD=$1; NSHARD=$2
BASE=${BASE:-$HOME/mc}
cd "$BASE/repo"
COMMON=(--seeds 0 1 2 --no-save-gaussians --shard "$SHARD" --num-shards "$NSHARD")
POSE_CELLS="vggt:none vggt:mono colmap:none:prior colmap:mono:prior"
ALL_CELLS="vggt:none vggt:vggt_conf colmap:none colmap:none:prior colmap:vggt_conf vggt:mono colmap:mono vggt:vggt colmap:mono:prior colmap:vggt:prior colmap:vggt_conf:prior"

for DS in "llff 3 runA_llff" "mipnerf360 12 runA_360"; do
  set -- $DS
  echo "##### part A: $1 $2 views, training poses fixed"
  python scripts/run_sweep.py --dataset "$1" --views "$2" --work-root "$BASE/$3" --cells $POSE_CELLS "${COMMON[@]}"
  echo "##### part A: $1 $2 views, training poses refined"
  python scripts/run_sweep.py --dataset "$1" --views "$2" --work-root "$BASE/$3" --cells $POSE_CELLS \
    --optimize-train-poses "${COMMON[@]}"
  echo "##### part A: $1 $2 views, training poses refined, 10x learning rate"
  python scripts/run_sweep.py --dataset "$1" --views "$2" --work-root "$BASE/$3" --cells vggt:none \
    --optimize-train-poses --lr-pose 1e-3 "${COMMON[@]}"
done
echo "##### part A finished"

echo "##### part B: llff 6 and 9 views"
python scripts/run_sweep.py --dataset llff --views 6 9 --work-root "$BASE/runB_llff" --cells $ALL_CELLS "${COMMON[@]}"
echo "##### part B: mipnerf360 24 views"
python scripts/run_sweep.py --dataset mipnerf360 --views 24 --work-root "$BASE/runB_360" --cells $ALL_CELLS "${COMMON[@]}"
echo "##### part B finished"
