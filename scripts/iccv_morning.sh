#!/usr/bin/env bash
# After run_all_iccv.sh prints ALL DONE (and before terminating): CPU-only extras, about 10-20 min.
#   bash ~/mc/repo/scripts/iccv_morning.sh
# 1. pulls the latest code (needs nothing running: the main job must be finished)
# 2. pose_consistency.py: neighbour-relative pose errors for VGGT and every noise level
# 3. DTU geometry (Chamfer) with the official ground truth already downloaded in ~/mc/dtu_gt
#    (scans 8 and 82 have no official table plane: scored, flagged, kept out of the headline means)
# 4. visual examples (scripts/make_visuals.py): ~/mc/visuals.zip, panels + short videos, tens of MB
# 5. a fresh ~/mc/summary.zip (tables, results.json with geometry, pose_consistency/) and
#    ~/mc/geometry_points.zip (each DTU run's surface points, compressed)
set -uo pipefail
export BASE=${BASE:-$HOME/mc}
exec 9> "$BASE/iccv.lock"
flock -n 9 || { echo "run_all_iccv.sh (or another copy of this) is still running: wait for ALL DONE"; exit 1; }
cd $BASE/repo && git pull -q --ff-only && git log --oneline -1
source $BASE/venv/bin/activate
echo "== pose consistency"
python scripts/pose_consistency.py --data-root $BASE/repo/data --work-root $BASE/runI --out $BASE/pose_consistency | tail -n 2
echo "== DTU geometry"
ls $BASE/dtu_gt/stl*_total.ply 2>/dev/null | wc -l | xargs echo "GT point clouds:"
rm -f $BASE/dtu_gt.failed; touch $BASE/dtu_gt.ok
SETUP_H=$(python -c "import time; print(round((time.time() - $(cat $BASE/iccv_t0)) / 3600, 3))")
python scripts/iccv_runs.py --base $BASE --data-root $BASE/repo/data --parts geometry --setup-hours $SETUP_H | grep -v "^\[" | tail -n 4
grep "dtu_geometry:" $BASE/logs_iccv/geometry.log
python - <<PY
import io, json, zipfile
from pathlib import Path
import numpy as np
base = Path("$BASE")
paths = sorted((base / "runI/outputs/dtu").glob("*/*/geometry_points.npy"))
with zipfile.ZipFile(base / "geometry_points.zip", "w", zipfile.ZIP_STORED) as z:
    for p in paths:
        buf = io.BytesIO()
        np.savez_compressed(buf, points_mm=np.load(p).astype(np.float32))
        z.writestr(str(p.parent.relative_to(base / "runI") / "geometry_points.npz"), buf.getvalue())
print(f"geometry_points.zip: {len(paths)} runs, {(base / 'geometry_points.zip').stat().st_size / 1e9:.2f} GB")
PY
echo "== visual examples (panels + fly-through videos, GPU)"
python -m pip install -q imageio-ffmpeg
NOISE=""; [ -d $BASE/runV/outputs ] && NOISE="--noise-root $BASE/runV"
python scripts/make_visuals.py --data-root $BASE/repo/data --work-root $BASE/runI --out $BASE/visuals --videos $NOISE > $BASE/logs_iccv/visuals.log 2>&1 \
  || echo "visuals failed (see $BASE/logs_iccv/visuals.log)"
python - <<PY
import zipfile
from pathlib import Path
base = Path("$BASE")
files = [f for f in (base / "visuals").rglob("*") if f.is_file()]
with zipfile.ZipFile(base / "visuals.zip", "w", zipfile.ZIP_STORED) as z:
    for f in files:
        z.write(f, f.relative_to(base))
print(f"visuals.zip: {len(files)} files, {(base / 'visuals.zip').stat().st_size / 1e6:.0f} MB")
PY
echo "MORNING DONE. Download: scp -P <port> root@frp.gpu.ai:~/mc/summary.zip .  and  ~/mc/visuals.zip  (geometry_points.zip is optional)"
