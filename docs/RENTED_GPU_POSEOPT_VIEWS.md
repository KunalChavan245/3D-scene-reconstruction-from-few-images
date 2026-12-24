# Training-pose refinement and view counts (1,164 runs, one machine session)

This session runs the two experiments the paper still needs, on one GPU.ai machine, with one launch:

**Part A: does refining the training poses remove the honest-pose cost?** On Mip-NeRF 360 at 12 views, VGGT poses cost 0.88 dB against COLMAP poses with the same VGGT start (18.30 vs 17.42), and 2.27 dB before test-pose refinement. A reviewer's first question will be whether optimising the training cameras together with the Gaussians closes that gap. Part A answers it on LLFF (3 views) and Mip-NeRF 360 (12 views):
- 4 cells: VGGT poses with no prior and with mono depth, and COLMAP poses with the VGGT start (`colmap:none:prior`, `colmap:mono:prior`) as the control. COLMAP poses are already good, so refinement should change little there; if it helps them as much as VGGT poses, the gain is not about pose errors.
- Each cell twice: training poses fixed (the same runs as before, rerun on this machine so both halves of the comparison share code and hardware) and refined (`--optimize-train-poses`, learning rate 1e-4).
- One sensitivity check: VGGT poses, no prior, refined with a 10× learning rate (1e-3).
- LLFF 8 scenes × 3 seeds × 9 = 216 runs; Mip-NeRF 360 7 scenes × 3 seeds × 9 = 189 runs.

How the refinement works: every training camera gets a small correction (rotation plus translation, the translation measured in units of the scene size), learned by Adam together with the Gaussians. The first camera stays fixed and anchors the frame. After training, the test cameras are placed again from the refined training cameras, then refined as usual. Results record the training-pose error before and after.

**Part B: the standard view counts.** Mip-NeRF 360 at 24 views (the setting FSGS and DNGaussian report) and LLFF at 6 and 9 views, with the same 11 cells as before. This shows whether the honest-pose cost on 360° scenes shrinks as views are added, and gives numbers comparable to published work. LLFF 8 × 3 × 11 × 2 view counts = 528 runs; Mip-NeRF 360 7 × 3 × 11 = 231 runs.

**Machine and time.** Same as before: GPU.ai, 8× RTX 4090 Community Container, PyTorch image, **at least 120 GB disk** (both datasets). Setup and priors take about 50 minutes. Part A takes roughly 1 to 1.5 hours and Part B roughly 2 hours, so about 4 hours in all; the "took" lines in step 4 give the real figure. Every shard finishes Part A before it starts Part B, so you can send the Part A results while Part B is still running.

Commands use `PORT` and `ADDRESS` from the machine's GPU.ai page.

## 1. Connect and set up (about 40 minutes)

From PowerShell on your computer: `ssh -p PORT root@ADDRESS`. Then on the machine:

```bash
apt-get update -qq && apt-get install -y -qq git
git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git ~/mc/repo
DATASETS="llff mipnerf360" bash ~/mc/repo/scripts/setup_rented_gpu.sh && source ~/.bashrc
```

Same script as last time, now fetching both datasets. It ends with `VGG16 weights OK` and `8/8 done`. If it stops with an error, send the last 30 lines.

## 2. Splits and priors (about 15 minutes)

```bash
cd $BASE/repo
for X in "llff 3 runA_llff" "mipnerf360 12 runA_360" "llff 6 9 runB_llff" "mipnerf360 24 runB_360"; do
  set -- $X; ROOT=${@: -1}; DS=$1; VIEWS="${@:2:$#-2}"
  python scripts/make_splits.py --dataset $DS --views $VIEWS --work-root $BASE/$ROOT
  python scripts/estimate_vggt.py --dataset $DS --views $VIEWS --work-root $BASE/$ROOT 2>&1 | tee -a $BASE/vggt_pose_errors.txt
  python scripts/precompute_mono_depth.py --dataset $DS --views $VIEWS --work-root $BASE/$ROOT
done
```

Send me the rotation and centre error lines from `$BASE/vggt_pose_errors.txt` for Mip-NeRF 360 at 24 views and LLFF at 6 and 9 views. They show whether VGGT's poses get better with more views, before any training.

## 3. Start all runs (16 processes, two per GPU)

```bash
cd $BASE/repo && mkdir -p $BASE/logsPV
NGPU=$(nvidia-smi -L | wc -l); NSHARD=$((2 * NGPU)); echo "$NGPU GPUs, $NSHARD shards"
for i in $(seq 0 $((NSHARD - 1))); do
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) nohup bash scripts/sweep_poseopt_and_views.sh $i $NSHARD \
    > $BASE/logsPV/shard$i.log 2>&1 &
done
sleep 60; nvidia-smi
```

`nvidia-smi` should show two python processes on each GPU.

## 4. Check progress

```bash
grep -h "took" $BASE/logsPV/shard*.log | tail -n 16
for R in runA_llff runA_360 runB_llff runB_360; do echo "$R $(ls $BASE/$R/outputs/*/*/*/results.json 2>/dev/null | wc -l)"; done
grep -l Traceback $BASE/logsPV/shard*.log
grep -h "part A finished" $BASE/logsPV/shard*.log | wc -l     # 16: Part A done
grep -h "part B finished" $BASE/logsPV/shard*.log | wc -l     # 16: everything done
```

Final counts: runA_llff 216, runA_360 189, runB_llff 528, runB_360 231.

**Check after 15 to 20 minutes** and send me the output. The refined runs are new code on the GPU, so a Traceback there should be looked at early. If a process dies, restart just that shard: rerun the `NGPU`/`NSHARD` lines, then the loop with `for i in 5; do` (its number). Finished runs are skipped.

## 5. Part A results (when the "part A finished" count is 16)

```bash
cd $BASE/repo && git pull -q
for X in "runA_llff llff_3v_poseopt 3 LLFF, 3 views" "runA_360 mipnerf360_12v_poseopt 12 Mip-NeRF 360, 12 views"; do
  set -- $X; R=$1; P=$2; V=$3; shift 3
  python scripts/aggregate.py --work-root $BASE/$R --out $BASE/results_$R
  python scripts/plot_results.py $BASE/results_$R/RESULTS.md --out $BASE/figuresPV --prefix $P --views $V --label "$*"
done
```

Paste both printed `RESULTS.md` files into the chat (the section that matters is "Refining the training poses during optimisation"). Part B keeps running meanwhile.

## 6. Part B results and download (when the "part B finished" count is 16)

```bash
cd $BASE/repo && git pull -q
python scripts/aggregate.py --work-root $BASE/runB_llff --out $BASE/results_runB_llff
python scripts/aggregate.py --work-root $BASE/runB_360 --out $BASE/results_runB_360
for V in 6 9; do
  python scripts/plot_results.py $BASE/results_runB_llff/RESULTS.md --out $BASE/figuresPV --prefix llff_${V}v --views $V --label "LLFF, $V views"
  python scripts/make_figures.py --dataset llff --views $V --work-root $BASE/runB_llff --out $BASE/figuresPV
done
python scripts/plot_results.py $BASE/results_runB_360/RESULTS.md --out $BASE/figuresPV --prefix mipnerf360_24v --views 24 --label "Mip-NeRF 360, 24 views"
python scripts/make_figures.py --dataset mipnerf360 --views 24 --work-root $BASE/runB_360 --out $BASE/figuresPV
cd $BASE && python -c "import shutil; shutil.make_archive('figuresPV', 'zip', 'figuresPV')" && du -h figuresPV.zip
cd $BASE && python - <<'PYEOF'
import os, zipfile
with zipfile.ZipFile("poseopt_views.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("results_runA_llff", "results_runA_360", "results_runB_llff", "results_runB_360", "logsPV",
                "runA_llff/outputs", "runA_360/outputs", "runB_llff/outputs", "runB_360/outputs"):
        for root, _, files in os.walk(top):
            for f in files:
                if not f.endswith((".pt", ".npy")):
                    z.write(os.path.join(root, f))
    z.write("vggt_pose_errors.txt")
print(round(os.path.getsize("poseopt_views.zip") / 1e6), "MB")
PYEOF
```

Paste the two printed `RESULTS.md` files into the chat. Then, in **PowerShell on your computer**:

```powershell
scp -P PORT root@ADDRESS:~/mc/poseopt_views.zip $env:USERPROFILE\Downloads\
scp -P PORT root@ADDRESS:~/mc/figuresPV.zip $env:USERPROFILE\Downloads\
```

Attach `figuresPV.zip` in the chat so the charts and render comparisons go into the repo and the README with the results.

## 7. Stop paying

Once both zips are in Downloads, terminate the machine on GPU.ai.
