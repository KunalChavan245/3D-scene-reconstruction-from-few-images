#!/usr/bin/env bash
# COLMAP on the TRAINING views only, as an honest pose source (added 2026-12-29), on the machine that is still
# running scripts/dtu_fixed_seeds_fresh.sh. It never touches that job: own clone, own work root (~/mc_ct), own
# venv (reads ~/mc/venv's packages), own summary zip (~/mc_ct/summary.zip, rewritten every 5 min).
#
#   A. now, CPU only, lowest priority: LLFF + Mip-NeRF 360 images, splits, COLMAP on the training views
#      (LLFF 3/6/9, 360 12/24/48; registration table in ~/mc_ct/colmaptrain_pose_errors.txt)
#   B. after "DTU FINISHED" / "DTU FAILED" in ~/dtu.log and the DTU runs have exited: VGGT priors, the
#      colmaptrain priors, part colmaptrain (59 runs, seed 0), summary zip.
#
# Paste (one line; log ~/ct.log; ends "CT FINISHED" or "CT FAILED: <why>"):
#   curl -fsSL https://raw.githubusercontent.com/KunalChavan245/3D-scene-reconstruction-from-few-images/<sha>/scripts/colmaptrain_on_dtu_machine.sh -o ~/ct.sh && COMMIT=<sha> nohup bash ~/ct.sh > ~/ct.log 2>&1 &
#
# Cost counted from the moment the DTU job ends (before that the machine runs for DTU anyway): no new run
# after est. $MAX_COST (3.3); everything stopped at $HARD_COST (4.0).
set -u -o pipefail
COMMIT=${COMMIT:?COMMIT not set}; RATE=3.2; MAX_COST=${MAX_COST:-3.3}; HARD_COST=${HARD_COST:-4.0}
DTU_LOG=${DTU_LOG:-$HOME/dtu.log}; MC=${MC:-$HOME/mc}
export B=${CT_BASE:-$HOME/mc_ct}; export R=$B/repo W=$B/runC D=$B/repo/data LOGD=$B/logs_iccv
export HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
POLL=${POLL:-60}; PACK_EVERY=${PACK_EVERY:-300}
say() { echo "[$(date -u +%H:%M) UTC] $*"; }
fail() { say "CT FAILED: $*"; exit 1; }
exec < /dev/null
TS=$(date +%s)   # if the DTU job has already ended, cost counts from here
grep -qE "DTU FINISHED|DTU FAILED" "$DTU_LOG" 2>/dev/null && DTU_DONE_AT_START=1 || DTU_DONE_AT_START=0
mkdir -p "$B" "$LOGD"
say "COLMAP-train control: commit $COMMIT; base $B; no new run after \$$MAX_COST, hard stop \$$HARD_COST (counted after DTU)"

# ---------------------------------------------------------------- A1. clone + venv (never ~/mc/repo or ~/mc/venv itself)
[ -d "$R/.git" ] || timeout 600 git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git "$R" || fail "git clone"
cd "$R" && timeout 300 git fetch -q origin && git checkout -q "$COMMIT" || fail "checkout $COMMIT"
[ -x "$MC/venv/bin/python" ] || fail "no $MC/venv (the DTU machine's environment)"
SP=$("$MC/venv/bin/python" -c "import site; print(site.getsitepackages()[0])")
[ -x "$B/venv/bin/python" ] || python3 -m venv --system-site-packages "$B/venv" || fail "venv"
"$B/venv/bin/python" -c "import site; print(site.getsitepackages()[0])" > "$B/.sp"
echo "$SP" > "$(cat "$B/.sp")/mc_venv.pth"
source "$B/venv/bin/activate"
export PYTHONPATH=$R   # this clone's fewview3d before the editable install of ~/mc/repo
# gsplat compiles / loads its CUDA extension through torch: it needs ninja (in ~/mc/venv/bin, not in this venv's
# bin) and nvcc. Without them the smoke test failed with "Ninja is required to load C++ extensions" (2026-12-29).
export PATH=$B/venv/bin:$MC/venv/bin:$PATH
CU=$(python -c "import torch; print(torch.version.cuda)")
[ -d /usr/local/cuda-$CU ] && export CUDA_HOME=/usr/local/cuda-$CU PATH=$B/venv/bin:$MC/venv/bin:/usr/local/cuda-$CU/bin:$PATH
command -v ninja > /dev/null || fail "ninja not found (gsplat needs it)"
timeout 900 python -m pip install -q --no-deps pycolmap || fail "pip install pycolmap"
python - "$R" <<'PY' || fail "an import is missing or resolves to the wrong checkout (see above)"
import importlib, sys
bad = []
for m in ["numpy", "torch", "gsplat", "lpips", "pycolmap", "PIL", "remotezip", "vggt.models.vggt", "plyfile",
          "fewview3d.experiment", "fewview3d.aggregate"]:
    try:
        importlib.import_module(m)
    except Exception as e:  # noqa: BLE001
        bad.append(f"{m} ({type(e).__name__}: {e})")
import fewview3d, fewview3d.experiment as ex
if not fewview3d.__file__.startswith(sys.argv[1]):
    bad.append(f"fewview3d from {fewview3d.__file__}, not the clone")
if "colmaptrain" not in ex.MV_MODELS:
    bad.append("fewview3d has no colmaptrain pose source")
print("MISSING: " + "; ".join(bad) if bad else "imports OK, pycolmap " + importlib.import_module("pycolmap").__version__)
sys.exit(1 if bad else 0)
PY

# ---------------------------------------------------------------- A2. data (parallel downloads, checked)
say "== A2 LLFF (1.8 GB, 16 connections) and Mip-NeRF 360 images_8 + sparse (range requests)"
command -v aria2c > /dev/null || { apt-get install -y -qq aria2 > /dev/null 2>&1; }
mkdir -p "$D"
if [ ! -d "$B/llff/fern" ]; then
  ok=0
  for i in 1 2 3; do
    nice -n 19 aria2c -q -x16 -s16 -k1M -c --lowest-speed-limit=1M --timeout=60 --max-tries=5 --allow-overwrite=true \
      -d "$B" -o llff.zip https://huggingface.co/datasets/YouLiXiya/nerf/resolve/main/nerf_llff_data.zip \
      && [ "$(stat -c %s "$B/llff.zip")" = 1780545599 ] && { ok=1; break; }
  done
  [ $ok = 1 ] || fail "LLFF download"
  (cd "$B" && nice -n 19 python -c "import zipfile; zipfile.ZipFile('llff.zip').extractall('.')" && mv nerf_llff_data llff && rm -f llff.zip) || fail "LLFF unzip"
fi
[ -e "$D/llff" ] || ln -s "$B/llff" "$D/llff"
for i in 1 2 3; do
  [ "$(ls -d "$B"/mipnerf360/*/images_8 2>/dev/null | wc -l)" = 7 ] && break
  nice -n 19 timeout 1800 python scripts/fetch_mipnerf360_subset.py --out "$B/mipnerf360" > "$LOGD/fetch_360.log" 2>&1 && break
done
[ -e "$D/mipnerf360" ] || ln -s "$B/mipnerf360" "$D/mipnerf360"
ls "$D"/llff/fern/images > /dev/null 2>&1 && ls "$D"/mipnerf360/*/images_8 > /dev/null 2>&1 || fail "data missing (see $LOGD/fetch_360.log)"

# ---------------------------------------------------------------- A3. splits + COLMAP on the training views (CPU)
say "== A3 splits and COLMAP on the training views (CPU, lowest priority)"
python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset llff --views 3 6 9 >> "$LOGD/prep.log" 2>&1
python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 12 24 48 >> "$LOGD/prep.log" 2>&1
: > "$B/colmaptrain_pose_errors.txt"
for spec in "mipnerf360|12 24 48" "llff|3 6 9"; do
  IFS='|' read -r ds views <<< "$spec"
  nice -n 19 timeout 3600 python scripts/colmap_train_poses.py sfm --data-root "$D" --work-root "$W" --dataset "$ds" \
    --views $views --workers 10 --threads 6 --tmp "$B/colmap_tmp" 2> "$LOGD/colmap_${ds}.log" | tee -a "$B/colmaptrain_pose_errors.txt"
done
nreg=$(grep -c "registered, rot err" "$B/colmaptrain_pose_errors.txt"); ntot=$(grep -c "registered" "$B/colmaptrain_pose_errors.txt")
say "COLMAP-train: $nreg of $ntot scene settings fully registered (45 expected in total)"
(cd "$B" && python -c "
import zipfile, glob
with zipfile.ZipFile('summary.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('colmaptrain_pose_errors.txt')
    for f in glob.glob('runC/priors/*/*/colmaptrain_*_sfm.json'): z.write(f)
")
say "registration table packed in $B/summary.zip"

# ---------------------------------------------------------------- wait for the DTU job
say "== waiting for DTU FINISHED / DTU FAILED in $DTU_LOG"
while ! grep -qE "DTU FINISHED|DTU FAILED" "$DTU_LOG" 2>/dev/null; do sleep "$POLL"; done
while pgrep -f "run_sweep.py.*$MC/runI" > /dev/null || pgrep -f "iccv_runs.py --parts seeds" > /dev/null; do sleep 20; done
say "DTU job ended: $(grep -E 'DTU FINISHED|DTU FAILED' "$DTU_LOG" | tail -n 1 | cut -c1-80)"
T1=$(date +%s); [ "$DTU_DONE_AT_START" = 1 ] && T1=$TS; echo "$T1" > "$B/iccv_t0"
hours() { python -c "import time; print((time.time() - $T1) / 3600)"; }
cost() { python -c "print(round($(hours) * $RATE, 2))"; }

# ---------------------------------------------------------------- B1. VGGT priors + colmaptrain priors
say "== B1 VGGT priors (2 GPUs) and the COLMAP-train priors"
CKPT=facebook/VGGT-1B; [ -f "$MC/models/VGGT-1B/model.safetensors" ] && CKPT=$MC/models/VGGT-1B
CUDA_VISIBLE_DEVICES=0 python scripts/estimate_vggt.py --checkpoint "$CKPT" --data-root "$D" --work-root "$W" --dataset llff --views 3 6 9 > "$LOGD/vggt_llff.log" 2>&1 & p1=$!
CUDA_VISIBLE_DEVICES=1 python scripts/estimate_vggt.py --checkpoint "$CKPT" --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 12 24 48 > "$LOGD/vggt_360.log" 2>&1 & p2=$!
wait $p1; wait $p2
grep -h "rot err" "$LOGD"/vggt_*.log > "$B/vggt_pose_errors.txt"
[ "$(ls "$W"/priors/*/*/vggt_*views.npz 2>/dev/null | wc -l)" -ge 45 ] || { tail -n 10 "$LOGD"/vggt_*.log; fail "VGGT priors: $(ls "$W"/priors/*/*/vggt_*views.npz 2>/dev/null | wc -l) of 45"; }
python scripts/colmap_train_poses.py prior --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 12 24 48 > "$LOGD/ct_prior.log" 2>&1
python scripts/colmap_train_poses.py prior --data-root "$D" --work-root "$W" --dataset llff --views 3 6 9 >> "$LOGD/ct_prior.log" 2>&1
np_=$(ls "$W"/priors/*/*/colmaptrain_*views.npz 2>/dev/null | grep -vc _sfm)
[ "$np_" -ge 1 ] || { tail -n 10 "$LOGD/ct_prior.log"; fail "no COLMAP-train prior was written"; }
say "COLMAP-train priors: $np_ (est. \$$(cost) since DTU ended)"

# ---------------------------------------------------------------- B2. packer, hard stop, training
touch "$B/dtu_gt.failed"   # no DTU here: the packer's geometry step skips at once
pack() { local sh; sh=$(hours)
         flock -w 600 "$B/pack.lock" python scripts/iccv_runs.py --base "$B" --work-root "$W" --parts geometry \
           --data-root "$D" --setup-hours "$sh" > "$LOGD/pack.log" 2>&1
         say "summary.zip: $(find "$W/outputs" -name results.json 2>/dev/null | wc -l) results (est. \$$(cost))"; }
( while sleep "$PACK_EVERY"; do pack; done ) >> "$LOGD/packer.log" 2>&1 & PK=$!
( while sleep 30; do
    if python -c "import sys; sys.exit(0 if ($(date +%s) - $T1) / 3600 * $RATE >= $HARD_COST else 1)"; then
      echo "[$(date -u +%H:%M) UTC] HARD COST STOP"; touch "$B/hard_stop"
      pkill -f "$R/scripts/iccv_runs.py --base $B --work-root $W --parts colmaptrain"; sleep 2; pkill -f "run_sweep.py.*$W"; break
    fi
  done ) >> "$LOGD/hardstop.log" 2>&1 & HS=$!
trap 'kill $PK $HS 2>/dev/null' EXIT
say "== B2 part colmaptrain (59 runs at most; scenes without a full reconstruction fail on purpose)"
python "$R/scripts/iccv_runs.py" --base "$B" --work-root "$W" --parts colmaptrain --data-root "$D" \
  --setup-hours "$(hours)" --max-cost "$MAX_COST" > "$LOGD/ct_parts.log" 2>&1
grep -E "SMOKE|DONE|LIMIT|ALL DONE" "$LOGD/ct_parts.log" | tail -n 5
[ -f "$B/hard_stop" ] && say "training was stopped at the hard cost limit"
kill $PK 2>/dev/null; pack
cp "$B/colmaptrain_pose_errors.txt" "$B/vggt_pose_errors.txt" "$B/results_iccv/" 2>/dev/null
for f in "$W"/priors/*/*/colmaptrain_*_sfm.json; do cp "$f" "$B/results_iccv/$(echo "$f" | awk -F/ '{print $(NF-2)"_"$(NF-1)"_"$NF}')"; done 2>/dev/null
pack > /dev/null
n=$(find "$W/outputs" -path '*pose-colmaptrain*' -name results.json | wc -l)
say "COLMAP-train runs finished: $n; est. cost since DTU ended \$$(cost)"
[ "$n" -ge 1 ] || fail "no COLMAP-train run finished (see $LOGD/ct_parts.log)"
say "CT FINISHED: download ~/mc_ct/summary.zip (scp -P <port> root@frp.gpu.ai:~/mc_ct/summary.zip .), then terminate"
