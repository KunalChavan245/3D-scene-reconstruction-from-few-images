#!/usr/bin/env bash
# Last rented-GPU session: Mip-NeRF 360 at 24 views, training-pose refinement + misregistration check.
#
#   nohup bash ~/mc/repo/scripts/run_all_24v_poseopt.sh > ~/run_all.log 2>&1 &
#
# 84 runs (7 scenes x 3 seeds x 4 cells: VGGT poses and the COLMAP control, each with training
# poses fixed and refined), Gaussians saved, then every run re-scored with 600-step test-pose
# refinement, with and without focal-length tuning. A small results zip is written right after
# training (~/mc/summary_train.zip) and again at the end (~/mc/summary.zip); both tables are also
# printed at the end of ~/run_all.log. Rerunning the script resumes: finished runs are skipped.
set -uo pipefail
export BASE=${BASE:-$HOME/mc}
say() { echo; echo "######## $(date '+%H:%M') $*"; }
stop() { say "STOPPED: $*"; exit 1; }
W=$BASE/run24
CELLS="vggt:none colmap:none:prior"

say "STAGE 1/6 setup (about 25 min)"
mkdir -p $BASE
command -v git >/dev/null || { apt-get update -qq; apt-get install -y -qq git >/dev/null; }
[ -d $BASE/repo/.git ] || git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git $BASE/repo || stop "git clone failed"
git -C $BASE/repo pull -q --ff-only
DATASETS="mipnerf360_small" bash $BASE/repo/scripts/setup_rented_gpu.sh || stop "setup failed"
source $BASE/venv/bin/activate
CU=$(python -c "import torch; print(torch.version.cuda)")
[ -d /usr/local/cuda-$CU ] && export CUDA_HOME=/usr/local/cuda-$CU PATH=/usr/local/cuda-$CU/bin:$PATH
cd $BASE/repo
ls data/mipnerf360/*/images_8 >/dev/null 2>&1 || stop "Mip-NeRF 360 images missing"

say "STAGE 2/6 split and VGGT poses for 24 views (about 5 min)"
python scripts/make_splits.py --dataset mipnerf360 --views 24 --work-root $W || stop "splits failed"
python scripts/estimate_vggt.py --dataset mipnerf360 --views 24 --work-root $W 2>&1 | tee $BASE/vggt_pose_errors.txt
grep -q "rot err" $BASE/vggt_pose_errors.txt || stop "VGGT priors failed"

count() { find $W/outputs -name results.json 2>/dev/null | wc -l; }
NGPU=$(nvidia-smi -L | wc -l); NSHARD=$((2 * NGPU))
mkdir -p $BASE/logs24
pack() {  # small zip: tables, per-run results, re-scores, logs (no Gaussians, no renders)
  (cd $BASE && python - "$1" <<'PYEOF'
import os, sys, zipfile
name = sys.argv[1]
with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("results24", "logs24", "run24/outputs"):
        for root, _, files in os.walk(top):
            for f in files:
                if f in ("results.json", "reeval.json") or top != "run24/outputs":
                    z.write(os.path.join(root, f))
    for f in ("vggt_pose_errors.txt", "run24/REEVAL.md"):
        if os.path.exists(f):
            z.write(f)
print(name, round(os.path.getsize(name) / 1e6, 1), "MB")
PYEOF
  )
}

say "STAGE 3/6 training 84 runs on $NGPU GPUs (about 50 min)"
for pass in 1 2; do
  for i in $(seq 0 $((NSHARD - 1))); do
    ( CUDA_VISIBLE_DEVICES=$((i % NGPU)) python scripts/run_sweep.py --dataset mipnerf360 --views 24 --seeds 0 1 2 \
        --cells $CELLS --work-root $W --optimize-train-poses --shard $i --num-shards $NSHARD
      CUDA_VISIBLE_DEVICES=$((i % NGPU)) python scripts/run_sweep.py --dataset mipnerf360 --views 24 --seeds 0 1 2 \
        --cells $CELLS --work-root $W --shard $i --num-shards $NSHARD ) > $BASE/logs24/train$i.pass$pass.log 2>&1 &
  done
  wait
  [ $(count) -ge 84 ] && break
  say "$(count) of 84 runs done, retrying the missing ones once"
done
say "training over: $(count) of 84 runs finished"
python scripts/aggregate.py --work-root $W --out $BASE/results24 > /dev/null
pack summary_train.zip

say "STAGE 4/6 re-scoring all runs with stronger test-pose refinement (about 75 min)"
for i in $(seq 0 $((NSHARD - 1))); do
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) python scripts/reeval_saved.py --dataset mipnerf360 --work-root $W --steps 600 \
    --shard $i --num-shards $NSHARD > $BASE/logs24/reeval$i.log 2>&1 &
done
wait
python scripts/reeval_saved.py --dataset mipnerf360 --work-root $W --steps 600 > $BASE/logs24/reeval_collect.log 2>&1
say "re-scored: $(find $W/outputs -name reeval.json | wc -l) of $(count) runs"

say "STAGE 5/6 tables and zip"
python scripts/aggregate.py --work-root $W --out $BASE/results24 > /dev/null
pack summary.zip

say "STAGE 6/6 ALL DONE: $(count) runs, $(find $W/outputs -name reeval.json | wc -l) re-scored"
echo; echo "===== RESULTS.md"; cat $BASE/results24/RESULTS.md
echo; echo "===== REEVAL.md"; cat $W/REEVAL.md 2>/dev/null
