# Mip-NeRF 360 at 12 views (231 runs)

**Question.** On LLFF (forward-facing, small baselines) VGGT's training poses were within 0.33 degrees of full-view COLMAP, so honest poses cost nothing. Mip-NeRF 360 scenes are captured all the way around an object, with wide baselines between the training views, which is where pose estimation from few views should actually be hard. This run asks whether the LLFF findings (initialisation and test-pose refinement matter more than the pose source; mono ≥ VGGT depth > confidence-weighted VGGT depth) still hold there.

**Why 12 views, not 3.** Three views spread around a 360° scene barely overlap, and no published few-view method reports that setting. FSGS and DNGaussian report 24 views; 12 is the harder setting some papers add. 12 keeps the problem hard while staying comparable.

**Runs.** The same 11 cells as on LLFF: the 8 Milestone C cells (including the `colmap:none:prior` control) plus the 3 matched-initialisation prior cells. 7 scenes (bicycle, bonsai, counter, garden, kitchen, room, stump) × 3 seeds × 11 cells = 231 runs. Every 8th image is held out for testing (the standard protocol), images at 1/8 resolution (`images_8`).

**Machine and time.** Same as before: GPU.ai, 8× RTX 4090 Community Container, PyTorch image. Ask for **at least 100 GB disk** (the dataset is 12.5 GB zipped, about the same unzipped). Mip-NeRF 360 has never run through this code on a GPU, and its runs evaluate more test views (up to 39 per scene vs 3 to 8 on LLFF), so the time per run is a guess: probably 4 to 8 minutes. That makes about 1 to 2 hours for the runs, plus about 40 minutes of setup and priors. The first "took" lines (step 5) give the real figure.

Commands use `PORT` and `ADDRESS` from the machine's GPU.ai page (the last machine was `-p 10382 root@frp.gpu.ai`; a new one may differ).

## 1. Connect and set up (about 30 to 40 minutes)

From PowerShell on your computer: `ssh -p PORT root@ADDRESS`. Then on the machine:

```bash
apt-get update -qq && apt-get install -y -qq git
git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git ~/mc/repo
DATASETS=mipnerf360 bash ~/mc/repo/scripts/setup_rented_gpu.sh && source ~/.bashrc
```

Same script as last time, now told to fetch Mip-NeRF 360 instead of LLFF. The 12.5 GB download shows a progress bar; if the connection drops, run the last line again and it resumes. It ends with `VGG16 weights OK` and `8/8 done`, and step 5 of its output lists `bicycle bonsai counter garden kitchen room stump` (plus two small text files). If it stops with an error, send the last 30 lines.

## 2. Splits and priors (about 10 minutes)

```bash
cd $BASE/repo
python scripts/make_splits.py --dataset mipnerf360 --views 12 --work-root $BASE/run360
python scripts/estimate_vggt.py --dataset mipnerf360 --views 12 --work-root $BASE/run360 2>&1 | tee $BASE/vggt_pose_errors_360.txt
python scripts/precompute_mono_depth.py --dataset mipnerf360 --views 12 --work-root $BASE/run360
```

Send me the lines of `vggt_pose_errors_360.txt` with the rotation and centre errors per scene. These are the first real answer to the question above: how far VGGT's poses are from COLMAP's when the views are spread around the scene.

## 3. Start the 231 runs (16 processes, two per GPU)

```bash
cd $BASE/repo && mkdir -p $BASE/logs360
NGPU=$(nvidia-smi -L | wc -l); NSHARD=$((2 * NGPU)); echo "$NGPU GPUs, $NSHARD shards"
CELLS="vggt:none vggt:vggt_conf colmap:none colmap:none:prior colmap:vggt_conf vggt:mono colmap:mono vggt:vggt colmap:mono:prior colmap:vggt:prior colmap:vggt_conf:prior"
for i in $(seq 0 $((NSHARD - 1))); do
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) nohup python scripts/run_sweep.py --dataset mipnerf360 --views 12 --seeds 0 1 2 \
    --cells $CELLS --work-root $BASE/run360 --no-save-gaussians --shard $i --num-shards $NSHARD \
    > $BASE/logs360/shard$i.log 2>&1 &
done
sleep 60; nvidia-smi
```

`nvidia-smi` should show two python processes on each GPU.

## 4. Check progress

```bash
grep -h "took" $BASE/logs360/shard*.log | tail -n 16
ls $BASE/run360/outputs/mipnerf360/*/*/results.json 2>/dev/null | wc -l    # 231 when done
grep -l Traceback $BASE/logs360/shard*.log
grep -h "^sweep:" $BASE/logs360/shard*.log | wc -l                          # 16 when every process has finished
```

**Check after 15 to 20 minutes** and send me the output: the "took" lines give the real finish time, and since this dataset has never run on a GPU, a Traceback there should be looked at before the machine runs for hours. If a process dies, restart just that shard: rerun the `NGPU`/`NSHARD`/`CELLS` lines, then the loop with `for i in 5; do` (its number). Finished runs are skipped.

## 5. Tables and download

When the count is 231 and there are 16 `sweep:` lines:

```bash
cd $BASE/repo && git pull -q && python -m pip install -q matplotlib
python scripts/aggregate.py --work-root $BASE/run360 --out $BASE/results360
python scripts/plot_results.py $BASE/results360/RESULTS.md --out $BASE/results360/figures --prefix mipnerf360_12v --label "Mip-NeRF 360, 12 views"
python scripts/make_figures.py --dataset mipnerf360 --views 12 --work-root $BASE/run360 --out $BASE/results360/figures
cd $BASE && python -c "import shutil; shutil.make_archive('figures360', 'zip', 'results360/figures')" && du -h figures360.zip
cd $BASE && python - <<'EOF'
import os, zipfile
with zipfile.ZipFile("mipnerf360_12v.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("results360", "logs360", "run360/outputs", "run360/priors"):
        for root, _, files in os.walk(top):
            for f in files:
                if not f.endswith((".pt", ".npy")):
                    z.write(os.path.join(root, f))
    z.write("vggt_pose_errors_360.txt")
print(round(os.path.getsize("mipnerf360_12v.zip") / 1e6), "MB")
EOF
```

The two figure scripts write charts (`*_priors_psnr.png`, `*_controls.png`, `*_pose_error.png`) and one render comparison per scene (`mipnerf360_12v_<scene>_renders.jpg`: ground truth next to each prior's render and depth, with each image's PSNR) into `results360/figures`, also packed on their own as `figures360.zip` (a few MB).

Paste the printed `RESULTS.md` into the chat. Then, in **PowerShell on your computer**:

```powershell
scp -P PORT root@ADDRESS:~/mc/mipnerf360_12v.zip $env:USERPROFILE\Downloads\
scp -P PORT root@ADDRESS:~/mc/figures360.zip $env:USERPROFILE\Downloads\
```

Attach `figures360.zip` in the chat so the figures can go into the repo with the results.

## 6. Stop paying

Once the zip is in Downloads, terminate the machine on GPU.ai.
