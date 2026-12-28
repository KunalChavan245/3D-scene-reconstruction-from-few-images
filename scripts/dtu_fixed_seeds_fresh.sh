#!/usr/bin/env bash
# DTU fixed-pose seeds 1-2 again, on a FRESH rented 8x RTX 4090 (added 2026-12-28). The first training of part
# seeds_dtu_fixed (180 runs) was lost with its machine before its geometry was scored; this redoes the runs
# and scores their Chamfer distance, with the same code path (and the same handling of the missing table planes
# of scans 8 and 82) as seed 0.
#
# Paste (one line; runs in the background; log ~/dtu.log; ends "DTU FINISHED" or "DTU FAILED: <why>"):
#   curl -fsSL https://raw.githubusercontent.com/KunalChavan245/3D-scene-reconstruction-from-few-images/<sha>/scripts/dtu_fixed_seeds_fresh.sh -o ~/dtu.sh && COMMIT=<sha> nohup bash ~/dtu.sh > ~/dtu.log 2>&1 &
#
# Optional extras, OFF unless named in OPT (each adds its own cost):
#   OPT="mono"    part seeds_dtu_mono: DTU mono-prior cells, seeds 1-2 (180 runs; ~45 min, ~+$2.50)
#   OPT="v48"     part seeds_views48: Mip-NeRF 360 at 48 views, seeds 1-2 (56 runs; ~55 min, ~+$3)
#   OPT="mono v48" both.  The DTU fixed seeds always run first.
#
# Cost control at $3.20/h, counted from the moment this script starts:
#   MAX_COST (default 7, or 10 / 13 with one / both extras): no new training run starts after this estimate;
#   HARD_COST (MAX_COST + 1.5): everything still running is stopped, the finished runs are scored and packed.
# ~/mc/summary.zip is rewritten every 5 minutes, with every finished run's Chamfer score (scored scan by scan
# while the training goes on), so a lost machine loses at most 5 minutes of results.
set -u -o pipefail
COMMIT=${COMMIT:?COMMIT not set}; OPT=${OPT:-}; RATE=3.2
case " $OPT " in *" mono "*" v48 "*|*" v48 "*" mono "*) DEF=13;; *" mono "*|*" v48 "*) DEF=10;; *) DEF=7;; esac
MAX_COST=${MAX_COST:-$DEF}; HARD_COST=${HARD_COST:-$(python3 -c "print($MAX_COST + 1.5)")}
export BASE=${BASE:-$HOME/mc}; export R=$BASE/repo W=$BASE/runI D=$BASE/repo/data LOGD=$BASE/logs_iccv M=$BASE/models
export HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
say() { echo "[$(date -u +%H:%M) UTC] $*"; }
fail() { say "DTU FAILED: $*"; exit 1; }
exec < /dev/null
mkdir -p "$BASE" "$LOGD" "$M"; [ -f "$BASE/iccv_t0" ] || date +%s > "$BASE/iccv_t0"
hours() { python3 -c "import time; print((time.time() - $(cat "$BASE/iccv_t0")) / 3600)"; }
cost() { python3 -c "print(round($(hours) * $RATE, 2))"; }
say "DTU fixed-pose seeds 1-2: commit $COMMIT, extras '${OPT:-none}', no new run after \$$MAX_COST, hard stop \$$HARD_COST"

# ---------------------------------------------------------------- 1. tools, repo, LPIPS weights (parallel, checked)
say "== 1/7 tools and repository"
apt-get update -qq > /dev/null 2>&1; apt-get install -y -qq git aria2 wget unzip > /dev/null 2>&1
command -v aria2c > /dev/null || fail "aria2c could not be installed"
[ -d "$R/.git" ] || timeout 600 git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git "$R" || fail "git clone"
cd "$R" && timeout 300 git fetch -q origin && git checkout -q "$COMMIT" || fail "checkout $COMMIT"
CK=$HOME/.cache/torch/hub/checkpoints; mkdir -p "$CK"
for i in 1 2 3; do  # LPIPS's VGG16 (528 MB); setup_rented_gpu.sh skips its own slow download when this is intact
  sha256sum "$CK/vgg16-397923af.pth" 2>/dev/null | grep -q '^397923af' && break
  aria2c -q -x16 -s16 -c --lowest-speed-limit=1M --timeout=60 --max-tries=5 --allow-overwrite=true -d "$CK" \
    -o vgg16-397923af.pth https://download.pytorch.org/models/vgg16-397923af.pth
done
sha256sum "$CK/vgg16-397923af.pth" | grep -q '^397923af' || fail "VGG16 weights (LPIPS) not downloaded intact"

# ---------------------------------------------------------------- 2. base setup + every import checked
say "== 2/7 base setup: Python env, CUDA compiler, gsplat (about 20 min; log $BASE/setup.log)"
DS=none; case " $OPT " in *" v48 "*) DS=mipnerf360_small;; esac
DATASETS=$DS timeout 3600 bash scripts/setup_rented_gpu.sh > "$BASE/setup.log" 2>&1 || { tail -n 20 "$BASE/setup.log"; fail "base setup (see $BASE/setup.log)"; }
source "$BASE/venv/bin/activate" || fail "no venv"
timeout 900 python -m pip install -q plyfile scipy remotezip || fail "pip install plyfile scipy remotezip"
python - <<'PY' || fail "an import is missing (see above)"
import importlib, sys
mods = ["torch", "gsplat", "lpips", "plyfile", "scipy.spatial", "scipy.io", "remotezip", "huggingface_hub", "cv2",
        "transformers", "safetensors", "vggt.models.vggt", "fewview3d.dtu", "fewview3d.experiment", "fewview3d.aggregate"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:  # noqa: BLE001
        bad.append(f"{m} ({type(e).__name__}: {e})")
import torch
print("imports OK" if not bad else "MISSING: " + "; ".join(bad), "|", torch.cuda.device_count(), "GPUs")
sys.exit(1 if bad or not torch.cuda.is_available() else 0)
PY
say "setup done (est. \$$(cost))"

# ---------------------------------------------------------------- 3. downloads (parallel; each with time limits and retries)
say "== 3/7 VGGT-1B, DTU images (Hugging Face), DTU ground truth (DTU server)"
( timeout 2400 python scripts/fetch_hf_model.py facebook/VGGT-1B "$M/VGGT-1B" > "$LOGD/fetch_vggt.log" 2>&1 ) & P1=$!
( for i in 1 2 3; do timeout 1200 python scripts/fetch_dtu.py --out "$BASE/dtu" && exit 0; sleep 10; done; exit 1 ) > "$BASE/fetch_dtu.log" 2>&1 & P2=$!
# the GT files are read out of the official zips by range requests; one stalled for 40 min last time, so each
# attempt is limited to 10 min and finished files are kept between attempts
( for i in 1 2 3 4 5 6; do timeout 600 python scripts/fetch_dtu.py --gt --gt-out "$BASE/dtu_gt" && exit 0; sleep 10; done; exit 1 ) > "$BASE/fetch_dtu_gt.log" 2>&1 & P3=$!
P4=; case " $OPT " in *" mono "*) ( timeout 1800 python scripts/fetch_hf_model.py depth-anything/Depth-Anything-V2-Large-hf "$M/DA2L" > "$LOGD/fetch_mono.log" 2>&1 ) & P4=$!;; esac
wait $P1 || { tail -n 3 "$LOGD/fetch_vggt.log"; fail "VGGT-1B download"; }
wait $P2 || { tail -n 5 "$BASE/fetch_dtu.log"; fail "DTU images download"; }
[ -e data/dtu ] || ln -s "$BASE/dtu" data/dtu
wait $P3 && touch "$BASE/dtu_gt.ok" || { tail -n 5 "$BASE/fetch_dtu_gt.log"; fail "DTU ground truth download"; }
grep -h "note:\|ready" "$BASE/fetch_dtu_gt.log" | tail -n 2
if [ -n "$P4" ]; then wait $P4 || { say "mono model download failed: extra 'mono' dropped"; OPT=${OPT//mono/}; }; fi
say "downloads done (est. \$$(cost))"

# ---------------------------------------------------------------- 4. splits and priors
say "== 4/7 splits and VGGT priors (DTU 3/6/9 views${OPT:+; extras: $OPT})"
python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset dtu --views 3 6 9 >> "$LOGD/prep.log" 2>&1
python scripts/estimate_vggt.py --checkpoint "$M/VGGT-1B" --data-root "$D" --work-root "$W" --dataset dtu --views 3 6 9 2>&1 \
  | tee -a "$LOGD/prep.log" | grep "rot err" > "$BASE/iccv_vggt_pose_errors.txt"
n=$(ls "$W"/splits/dtu/*/* 2>/dev/null | wc -l); np_=$(ls "$W"/priors/dtu/*/vggt_*views.npz 2>/dev/null | wc -l)
[ "$np_" -ge 45 ] || { tail -n 15 "$LOGD/prep.log"; fail "VGGT priors: $np_ of 45 (splits: $n files)"; }
case " $OPT " in *" mono "*)
  python scripts/precompute_mono_depth.py --model "$M/DA2L" --data-root "$D" --work-root "$W" --dataset dtu --views 3 6 9 >> "$LOGD/prep.log" 2>&1 \
    || { say "mono depth failed: extra 'mono' dropped"; OPT=${OPT//mono/}; };; esac
case " $OPT " in *" v48 "*)
  ls data/mipnerf360/*/images_8 > /dev/null 2>&1 \
    && python scripts/make_splits.py --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 48 >> "$LOGD/prep.log" 2>&1 \
    && python scripts/estimate_vggt.py --checkpoint "$M/VGGT-1B" --data-root "$D" --work-root "$W" --dataset mipnerf360 --views 48 2>&1 \
       | tee -a "$LOGD/prep.log" | grep "rot err" > "$BASE/vggt_pose_errors_48v.txt" \
    && [ "$(ls "$W"/priors/mipnerf360/*/vggt_48views.npz 2>/dev/null | wc -l)" = 7 ] \
    || { say "48-view data or priors failed: extra 'v48' dropped"; OPT=${OPT//v48/}; };; esac
say "VGGT priors: $np_; DTU pose errors: $(awk '{s += $(NF-5)} END {printf "%.2f", s / NR}' "$BASE/iccv_vggt_pose_errors.txt" 2>/dev/null) deg mean (est. \$$(cost))"

# ---------------------------------------------------------------- 5. scorer + packer (every 5 min) and the hard cost stop
pack() {  # score every finished, unscored DTU run (scan by scan), then rewrite summary.zip; never two at once
  SH=$(hours) flock -w 900 "$BASE/pack.lock" bash -c '
    python scripts/dtu_geometry.py --work-root "$W" --gt-root "$BASE/dtu_gt" --workers 8 > "$LOGD/geometry_live.log" 2>&1
    python scripts/iccv_runs.py --parts geometry --data-root "$D" --setup-hours "$SH" > "$LOGD/pack.log" 2>&1'
  say "summary.zip: $(find "$W/outputs" -name results.json | wc -l) results; scoring: $(tail -n 1 "$LOGD/geometry_live.log" 2>/dev/null) (est. \$$(cost))"
}
( while sleep 300; do pack; done ) >> "$LOGD/packer.log" 2>&1 & PK=$!
( while sleep 30; do
    if python3 -c "import sys; sys.exit(0 if $(hours) * $RATE >= $HARD_COST else 1)"; then
      echo "[$(date -u +%H:%M) UTC] HARD COST STOP at \$$(cost): stopping the training"; touch "$BASE/hard_stop"
      pkill -f "iccv_runs.py --parts seeds"; sleep 2; pkill -f "run_sweep.py"; break
    fi
  done ) >> "$LOGD/hardstop.log" 2>&1 & HS=$!
trap 'kill $PK $HS 2>/dev/null' EXIT

# ---------------------------------------------------------------- 6. training (16 processes; smoke test per part)
PARTS=seeds_dtu_fixed
case " $OPT " in *" mono "*) PARTS="$PARTS,seeds_dtu_mono";; esac
case " $OPT " in *" v48 "*) PARTS="$PARTS,seeds_views48";; esac
say "== 6/7 parts $PARTS (no new run after est. \$$MAX_COST; log $LOGD/dtu_parts.log)"
python scripts/iccv_runs.py --parts "$PARTS" --data-root "$D" --setup-hours "$(hours)" --max-cost "$MAX_COST" > "$LOGD/dtu_parts.log" 2>&1
grep -E "SMOKE|DONE|LIMIT|FAILED|ALL DONE" "$LOGD/dtu_parts.log" | tail -n 8
[ -f "$BASE/hard_stop" ] && say "training was stopped at the hard cost limit"

# ---------------------------------------------------------------- 7. final scoring, pack, reproduction check
say "== 7/7 final geometry scoring and summary.zip"
kill $PK 2>/dev/null; pack
python scripts/check_dtu_seed_repro.py --work-root "$W" | tee "$BASE/dtu_seed_repro.txt"
cp "$BASE/dtu_seed_repro.txt" "$BASE/results_iccv/" 2>/dev/null; pack > /dev/null
nf=$(python - "$W" <<'PY'
import json, sys
from pathlib import Path
n = sum(1 for f in Path(sys.argv[1]).glob("outputs/dtu/*/pose-*seed[12]*/results.json")
        if "poseopt" not in f.parent.name and "mono" not in f.parent.name
        and json.loads(f.read_text()).get("geometry", {}).get("chamfer") is not None)
print(n)
PY
)
say "fixed-pose seeds 1-2 with a Chamfer score: $nf of 180; est. machine cost \$$(cost)"
[ "$nf" -ge 1 ] || fail "no Chamfer score was produced (see $LOGD/geometry_live.log)"
say "DTU FINISHED: download ~/mc/summary.zip now (scp -P <port> root@frp.gpu.ai:~/mc/summary.zip .), then terminate"
