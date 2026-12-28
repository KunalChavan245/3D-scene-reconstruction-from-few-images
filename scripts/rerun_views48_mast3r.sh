#!/usr/bin/env bash
# Redo ONLY parts views48 (28 runs) and mast3r (60 runs) on a FRESH rented 8x RTX 4090 machine (added
# 2026-12-28 for the case that the queue-3 machine is lost before its last summary.zip was downloaded).
# No DTU, FSGS, AnySplat or InstantSplat. Splits are deterministic, so the runs match the earlier ones.
#
# Paste on the new machine (one line, runs in the background, log ~/rerun.log, ends "RERUN FINISHED"):
#   curl -fsSL https://raw.githubusercontent.com/KunalChavan245/3D-scene-reconstruction-from-few-images/<sha>/scripts/rerun_views48_mast3r.sh -o ~/rerun.sh && COMMIT=<sha> nohup bash ~/rerun.sh > ~/rerun.log 2>&1 &
#
# Estimate: setup ~30 min, MASt3R code + weights ~10 min, priors ~10 min, 88 runs ~60 min: ~1.8 h, ~$6
# at $3.20/h. Hard stop: no new run starts once the machine has cost MAX_COST dollars (default 7).
set -u -o pipefail
COMMIT=${COMMIT:?COMMIT not set}; MAX_COST=${MAX_COST:-7}
export BASE=$HOME/mc; R=$BASE/repo; W=$BASE/runI; D=$R/data; LOGD=$BASE/logs_iccv
IS=$BASE/InstantSplat; IS_COMMIT=b951567ab64a2c830713cc3e43b3dd0deeba81eb; ENV=$BASE/is_env; EP=$ENV/bin/python
say() { echo "[$(date -u +%H:%M) UTC] $*"; }
exec < /dev/null
mkdir -p "$BASE" "$LOGD"; [ -f "$BASE/iccv_t0" ] || date +%s > "$BASE/iccv_t0"
hours() { python3 -c "import time; print((time.time()-$(cat "$BASE/iccv_t0"))/3600)"; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

say "== 1/5 base setup (Python env, gsplat, LLFF + Mip-NeRF 360 images)"
command -v git > /dev/null || { apt-get update -qq; apt-get install -y -qq git > /dev/null; }
[ -d "$R/.git" ] || git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git "$R" || { say "RERUN FAILED: clone"; exit 1; }
cd "$R" && git fetch -q origin && git checkout -q "$COMMIT" || { say "RERUN FAILED: checkout $COMMIT"; exit 1; }
DATASETS="llff mipnerf360_small" bash scripts/setup_rented_gpu.sh > "$BASE/setup.log" 2>&1 || { tail -n 20 "$BASE/setup.log"; say "RERUN FAILED: setup"; exit 1; }
source "$BASE/venv/bin/activate"
ls data/llff/fern > /dev/null && ls data/mipnerf360/*/images_8 > /dev/null || { say "RERUN FAILED: data missing"; exit 1; }
say "setup done ($(python -c "print(round($(hours), 2))") h)"

say "== 2/5 MASt3R code (InstantSplat checkout, no CUDA builds) + weights, own env $ENV"
timeout 1800 bash -c '
set -uo pipefail
IS='"$IS"'; ENV='"$ENV"'; EP='"$EP"'
[ -f $IS/train.py ] || timeout 300 git clone -q https://github.com/NVlabs/InstantSplat.git $IS || exit 11
cd $IS && git checkout -q -f '"$IS_COMMIT"' && timeout 600 git submodule update -q --init --recursive croco || exit 12
[ -x $EP ] || python3 -m venv --system-site-packages $ENV || exit 13
timeout 900 $EP -m pip install -q --upgrade pip || exit 14
timeout 600 apt-get install -y -qq libusb-1.0-0 libgl1 libegl1 libgomp1 libx11-6 libglib2.0-0 > /dev/null 2>&1
timeout 1200 $EP -m pip install -q roma einops trimesh "huggingface-hub[torch]>=0.22" opencv-python-headless scipy plyfile \
  tqdm imageio matplotlib scikit-learn pillow || exit 15
timeout 1200 $EP -c "import sys; sys.path.insert(0, \".\"); from mast3r.model import AsymmetricMASt3R; AsymmetricMASt3R.from_pretrained(\"naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric\"); print(\"MASt3R weights OK\")" || exit 16
' > "$BASE/install_is.log" 2>&1 || { tail -n 15 "$BASE/install_is.log"; say "MASt3R install FAILED: part mast3r will be skipped"; }

say "== 3/5 splits; VGGT priors at 360 48v"
python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset llff --views 3 9 >> "$LOGD/prep.log" 2>&1
python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 12 24 48 >> "$LOGD/prep.log" 2>&1
python scripts/estimate_vggt.py --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 48 2>&1 \
  | tee -a "$LOGD/prep.log" | grep "rot err" > "$BASE/vggt_pose_errors_48v.txt"
say "VGGT 48v priors: $(ls "$W"/priors/mipnerf360/*/vggt_48views.npz 2>/dev/null | wc -l) of 7"

say "== 4/5 MASt3R poses + depth from the training views (LLFF 3/9, 360 12/24; 4 GPUs)"
if [ -x "$EP" ] && [ -f "$IS/mast3r/model.py" ]; then
  i=0; pids=()
  for spec in "llff 3" "llff 9" "mipnerf360 12" "mipnerf360 24"; do
    set -- $spec
    CUDA_VISIBLE_DEVICES=$i PYTHONPATH=$R timeout 2700 $EP scripts/estimate_vggt.py --model mast3r --instantsplat-dir "$IS" \
      --data-root "$D" --work-root "$W" --dataset $1 --views $2 > "$LOGD/mast3r_prior_$1_$2.log" 2>&1 & pids+=($!); i=$((i + 1))
  done
  for p in "${pids[@]}"; do wait $p; done
  grep -h "rot err" "$LOGD"/mast3r_prior_*.log > "$BASE/mast3r_pose_errors.txt"
fi
say "MASt3R priors: $(ls "$W"/priors/{llff,mipnerf360}/*/mast3r_*views.npz 2>/dev/null | wc -l) of 30"

say "== 5/5 parts views48 + mast3r (88 runs; no new run after est. \$$MAX_COST); summary.zip after each part"
PARTS=views48; [ "$(ls "$W"/priors/{llff,mipnerf360}/*/mast3r_*views.npz 2>/dev/null | wc -l)" -ge 1 ] && PARTS=views48,mast3r
python scripts/iccv_runs.py --parts $PARTS --data-root "$D" --setup-hours "$(hours)" --max-cost "$MAX_COST" > "$LOGD/rerun_parts.log" 2>&1
grep -E "SMOKE|DONE|LIMIT|FAILED|updated" "$LOGD/rerun_parts.log" | tail -n 8
say "est. machine cost so far \$$(python -c "print(round($(hours)*3.2, 2))")"
say "RERUN FINISHED: download ~/mc/summary.zip (scp -P <port> root@frp.gpu.ai:~/mc/summary.zip .), then terminate"
