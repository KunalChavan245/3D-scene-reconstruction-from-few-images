#!/usr/bin/env bash
# Optional extra spend (about 10 min of the 8-GPU machine, about $0.55): 4 runs that save renders so the
# pose-noise study gets a picture: exact COLMAP poses vs 0.3 and 1 deg rotation noise, for the median-gap
# scene of LLFF (9 views) and Mip-NeRF 360 (24 views) (same rule as make_visuals.py). Run after ALL DONE,
# BEFORE iccv_morning.sh (which then adds the panels to visuals.zip).
#   bash ~/mc/repo/scripts/iccv_noise_examples.sh
set -uo pipefail
export BASE=${BASE:-$HOME/mc}
exec 9> "$BASE/iccv.lock"
flock -n 9 || { echo "the main job is still running: wait for ALL DONE"; exit 1; }
cd $BASE/repo && git pull -q --ff-only
source $BASE/venv/bin/activate
W=$BASE/runI; V=$BASE/runV
read -r LS NS < <(python - <<PY
import sys; sys.path.insert(0, "scripts")
from pathlib import Path
import make_visuals as mv
print(mv.pick_scenes(Path("$W"), "llff")[0][0], mv.pick_scenes(Path("$W"), "mipnerf360")[0][0])
PY
)
echo "median-gap scenes: llff $LS, mipnerf360 $NS"
for spec in "llff $LS 9" "mipnerf360 $NS 24"; do
  set -- $spec
  for sub in splits priors; do mkdir -p $V/$sub/$1; [ -e $V/$sub/$1/$2 ] || ln -s $W/$sub/$1/$2 $V/$sub/$1/$2; done
done
g=0
for spec in "llff $LS 9" "mipnerf360 $NS 24"; do
  set -- $spec
  for deg in 0.3 1.0; do
    CUDA_VISIBLE_DEVICES=$g nohup python scripts/run_sweep.py --dataset $1 --scenes $2 --views $3 --seeds 0 \
      --cells colmap:none:prior --pose-noise-rot-deg $deg --save-renders --no-save-gaussians \
      --data-root $BASE/repo/data --work-root $V > $BASE/logs_iccv/noise_example_${1}_${deg}.log 2>&1 &
    g=$((g + 1))
  done
done
wait
ls $V/outputs/*/*/*/results.json | wc -l | xargs echo "noise example runs finished (of 4):"
