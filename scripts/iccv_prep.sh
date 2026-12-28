#!/usr/bin/env bash
# Splits and priors for scripts/iccv_runs.py: bash scripts/iccv_prep.sh <work_root> <data_root> <test 0|1>
# Safe to rerun (existing priors are kept). Fails only if a split or a VGGT prior is missing at the end.
set -uo pipefail
W=$1; D=$2; TEST=${3:-0}
LOG=${BASE:-$HOME/mc}/logs_iccv; mkdir -p "$LOG"
if [ "$TEST" = 1 ]; then S_LLFF="--scenes fern"; S_360="--scenes garden"; S_DTU="--scenes scan8"; else S_LLFF=""; S_360=""; S_DTU=""; fi
run() { echo "  $*"; "$@" >> "$LOG/prep.log" 2>&1 || echo "  ^ failed (see $LOG/prep.log)"; }
echo "== splits"
run python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset llff --views 3 6 9 $S_LLFF
run python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 12 24 $S_360
run python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset dtu --views 3 6 9 $S_DTU
echo "== VGGT priors (poses, depth, confidence, point cloud)"
: > "$LOG/vggt_pose_errors.txt"
for spec in "llff|3 6 9|$S_LLFF" "mipnerf360|12 24|$S_360" "dtu|3 6 9|$S_DTU"; do
  IFS='|' read -r ds views sc <<< "$spec"
  python scripts/estimate_vggt.py --data-root "$D" --work-root "$W" --dataset "$ds" --views $views $sc 2>&1 \
    | tee -a "$LOG/prep.log" | grep "rot err" | tee -a "$LOG/vggt_pose_errors.txt"
done
cp "$LOG/vggt_pose_errors.txt" "${BASE:-$HOME/mc}/iccv_vggt_pose_errors.txt" 2>/dev/null
echo "== monocular depth (DTU, for the mono-prior cells)"
run python scripts/precompute_mono_depth.py --data-root "$D" --work-root "$W" --dataset dtu --views 3 6 9 $S_DTU
echo "== check"
python - "$W" "$TEST" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, ".")
from fewview3d.registry import DATASETS
from fewview3d.splits import split_filename
W, test = Path(sys.argv[1]), sys.argv[2] == "1"
want = {"llff": [3, 6, 9], "mipnerf360": [12, 24], "dtu": [3, 6, 9]}
one = {"llff": ["fern"], "mipnerf360": ["garden"], "dtu": ["scan8"]}
missing = []
for ds, views in want.items():
    for sc in (one[ds] if test else DATASETS[ds]["scenes"]):
        for n in views:
            if not (W / "splits" / ds / sc / split_filename(n)).exists():
                missing.append(f"split {ds}/{sc}/{n}v")
            if not (W / "priors" / ds / sc / f"vggt_{n}views.npz").exists():
                missing.append(f"VGGT prior {ds}/{sc}/{n}v")
print("prep OK" if not missing else "MISSING: " + ", ".join(missing))
sys.exit(1 if missing else 0)
PY
