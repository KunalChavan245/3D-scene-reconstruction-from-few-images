#!/usr/bin/env bash
# InstantSplat only, on a machine where run_all_reviewer.sh already ran (BASE=~/mc): install with
# simple-knn from a GitHub mirror (the Inria GitLab refuses clones), smoke test, 22 scenes, refresh summary.zip.
set -uo pipefail
export BASE=$HOME/mc; W=$BASE/rev; IS=$BASE/InstantSplat; SM=$BASE/smoke
say() { echo; echo "######## $(date '+%H:%M') $*"; }
source $BASE/venv/bin/activate
CU=$(python -c "import torch; print(torch.version.cuda)")
[ -d /usr/local/cuda-$CU ] && export CUDA_HOME=/usr/local/cuda-$CU PATH=/usr/local/cuda-$CU/bin:$PATH
export TORCH_CUDA_ARCH_LIST="$(python -c "import torch; c = torch.cuda.get_device_capability(0); print(f'{c[0]}.{c[1]}')")"

say "IS 1/4 submodules (simple-knn from github.com/camenduru/simple-knn: the Inria GitLab refuses clones)"
cd $IS || exit 1
git checkout -q b951567ab64a2c830713cc3e43b3dd0deeba81eb || { say "STOPPED: InstantSplat checkout"; exit 1; }
# A failed earlier install can leave these folders empty with git believing they are checked out, so
# "submodule update" alone does nothing: remove them and their git data, then fetch them again.
for M in croco submodules/diff-gaussian-rasterization submodules/fused-ssim; do
  [ -n "$(ls -A $M 2>/dev/null)" ] && [ -e $M/.git ] && continue
  git submodule deinit -q -f $M 2>/dev/null; rm -rf $M .git/modules/$M
done
git submodule update -q --init --recursive --force croco submodules/diff-gaussian-rasterization submodules/fused-ssim || { say "STOPPED: submodules"; exit 1; }
rm -rf submodules/simple-knn
git clone -q https://github.com/camenduru/simple-knn.git submodules/simple-knn && git -C submodules/simple-knn checkout -q 60f461f || { say "STOPPED: simple-knn clone"; exit 1; }
D=submodules/diff-gaussian-rasterization
grep -q "<cstdint>" $D/cuda_rasterizer/rasterizer_impl.h || sed -i '1i #include <cstdint>' $D/cuda_rasterizer/rasterizer_impl.h
sed -i 's/\.data<\([a-z_0-9]*\)>()/.data_ptr<\1>()/g' $D/rasterize_points.cu   # same call; .data<T>() is deprecated in PyTorch
ls submodules/simple-knn/setup.py $D/setup.py $D/cuda_rasterizer/rasterizer_impl.h $D/third_party/glm/glm/glm.hpp submodules/fused-ssim/setup.py croco/models/croco.py || { say "STOPPED: submodule files missing"; exit 1; }

say "IS 2/4 compile (about 5-10 min; full build log in $BASE/is_build.log)"
echo "python $(python -V 2>&1) | torch $(python -c 'import torch; print(torch.__version__, torch.version.cuda)') | CUDA_HOME=${CUDA_HOME:-unset} | arch $TORCH_CUDA_ARCH_LIST"
which nvcc && nvcc --version | tail -n 2 || echo "nvcc NOT FOUND"
python -m pip install -q --upgrade pip setuptools wheel ninja
# open3d needs these system libraries in a bare container
apt-get update -qq && apt-get install -y -qq libusb-1.0-0 libgl1 libegl1 libgomp1 libx11-6 libglib2.0-0 > /dev/null || echo "apt install of open3d libraries failed"
python -m pip install -q roma icecream open3d "pyglet<2" scikit-learn || echo "some python deps failed (open3d is only needed for its import below)"
: > $BASE/is_build.log
for P in submodules/simple-knn $D; do
  echo "== building $P"
  MAX_JOBS=8 python -m pip install -v --no-build-isolation $P >> $BASE/is_build.log 2>&1 && echo "   built $P" || {
    say "STOPPED: compile failed in $P. First errors:"
    grep -n -i -E "error|fatal|mismatch|not found|no module" $BASE/is_build.log | grep -v -i "werror\|-Wno" | head -n 25
    echo "---- last 25 lines of $BASE/is_build.log"; tail -n 25 $BASE/is_build.log; exit 1; }
done
MAX_JOBS=8 python -m pip install --no-build-isolation submodules/fused-ssim >> $BASE/is_build.log 2>&1 || echo "fused-ssim not built (optional)"
python -c "import diff_gaussian_rasterization, simple_knn, open3d, roma; print('InstantSplat deps OK')" || { say "STOPPED: imports"; exit 1; }

# The GPU runs must not overlap the lambda runs (lam_more.sh); compiling above is CPU only.
while pgrep -f lam_more.sh > /dev/null; do say "waiting for lam_more.sh (lambda runs) to finish"; sleep 120; done

say "IS 3/4 smoke test (fern, 3 views, 100 iterations)"
cd $BASE/repo
python scripts/run_instantsplat.py --dataset llff --scenes fern --views 3 --work-root $SM --instantsplat-dir $IS \
    --iterations 100 > $BASE/smoke_is.log 2>&1 \
  && say "SMOKE INSTANTSPLAT OK: $(grep -h 'PSNR' $BASE/smoke_is.log | tail -1)" \
  || { say "SMOKE INSTANTSPLAT FAILED: see $BASE/smoke_is.log and $SM/instantsplat/llff/fern/3v/instantsplat.log"; tail -n 30 $SM/instantsplat/llff/fern/3v/instantsplat.log; exit 1; }

say "IS 4/4 22 scenes, 1 per GPU (about 25 min)"
python scripts/reviewer_runs.py --part instantsplat --instantsplat-dir $IS --work-root $W --skip-prep --hours 2 \
  > $BASE/part_instantsplat.log 2>&1 || say "part instantsplat ended with an error (see $BASE/part_instantsplat.log)"
tail -n 8 $BASE/part_instantsplat.log
python scripts/aggregate.py --work-root $W --out $BASE/results_rev > /dev/null 2>&1
(cd $BASE && python - <<'PYEOF'
import glob, os, zipfile
with zipfile.ZipFile("summary.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in (glob.glob("results_rev/*") + glob.glob("rev/RESULTS_*.md") + glob.glob("rev/*.log")
              + glob.glob("rev/outputs/*/*/*/results.json") + glob.glob("rev/instantsplat/*/*/*/instantsplat.log")
              + glob.glob("*_pose_errors.txt") + glob.glob("smoke*.log") + glob.glob("smoke/instantsplat/*/*/*/instantsplat.log")):
        if os.path.isfile(f):
            z.write(f)
print("summary.zip", round(os.path.getsize("summary.zip") / 1e6, 1), "MB")
PYEOF
)
say "IS DONE: $(find $W/outputs -path '*instantsplat*' -name results.json | wc -l) of 22 InstantSplat scenes; summary.zip refreshed"
grep -h "^instantsplat:\|^failed:" $W/sweep_instantsplat_*.log
