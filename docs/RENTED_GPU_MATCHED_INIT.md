# Follow-up run: depth priors with matched initialisation (72 runs)

**Question.** In Milestone C, the prior gains under COLMAP poses (mono +1.31 dB) and under VGGT poses (+0.68 dB) are not comparable, because the COLMAP runs start from sparse SfM points and the VGGT runs from the dense VGGT point cloud. These 72 runs give COLMAP poses the same VGGT point cloud for every prior, so prior and initialisation can be separated:

- `colmap:mono:prior`, `colmap:vggt:prior`, `colmap:vggt_conf:prior`: 3 cells × 8 scenes × 3 seeds = 72 runs.
- Baselines already exist from Milestone C: `colmap:none:prior` (the control) and the four VGGT-pose cells.
- `aggregate.py` adds the table "Depth priors with matched initialisation", which puts both pose sources side by side, each with ΔPSNR against its own no-prior run.

Same machine type as before: GPU.ai, 8× RTX 4090 Community Container, PyTorch image, about 100 GB disk. Expect roughly 25 minutes of setup, 5 minutes of priors and 20 to 25 minutes of runs, so about 1 hour in total.

Commands below use `PORT` and `ADDRESS` for the new machine's SSH port and host, shown on its GPU.ai page (last time: `-p 10320 root@frp.gpu.ai`; a new machine may differ).

## 1. Connect and set up (one script, about 25 minutes)

From PowerShell on your computer: `ssh -p PORT root@ADDRESS`. Then on the machine:

```bash
apt-get update -qq && apt-get install -y -qq git
git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git ~/mc/repo
bash ~/mc/repo/scripts/setup_rented_gpu.sh && source ~/.bashrc
```

`scripts/setup_rented_gpu.sh` installs everything the first machine was missing: the Python headers (`python3-dev`) and a compiler, a virtual environment (gives a `python` command and a new pip), the CUDA toolkit matching PyTorch's CUDA version when `nvcc` is missing, the Python packages, the LLFF data, and it compiles gsplat once. It should end with `gsplat OK` and `Setup finished`. If it stops with an error, send the last 30 lines.

## 2. Upload the Milestone C results (about 2 to 5 minutes)

So that the new runs reuse the exact same VGGT priors (the VGGT point cloud the control used) and everything ends up in one table. In a **new PowerShell window on your computer**:

```powershell
scp -P PORT $env:USERPROFILE\Downloads\milestone_c.zip root@ADDRESS:~/mc/
```

Then on the machine:

```bash
cd $BASE && python -c "import zipfile; zipfile.ZipFile('milestone_c.zip').extractall('.')"
mv logs logs_milestone_c && mv results results_milestone_c
ls run1/outputs/llff/*/*/results.json | wc -l      # expect 192
ls run1/priors/llff/*/vggt_3views.npz | wc -l       # expect 8
```

(If the upload is not possible, skip this step: the priors are recomputed in step 3, the 72 runs still work, and the new table then shows only the COLMAP-pose rows; add `colmap:none:prior` to `CELLS` in step 4 so that row has its no-prior baseline, 24 more runs.)

## 3. Splits and priors (about 5 minutes)

```bash
cd $BASE/repo
python scripts/make_splits.py --dataset llff --views 3 --work-root $BASE/run1
python scripts/estimate_vggt.py --dataset llff --views 3 --work-root $BASE/run1
python scripts/precompute_mono_depth.py --dataset llff --views 3 --work-root $BASE/run1
```

With the upload, `estimate_vggt.py` prints `kept existing` for all 8 scenes. The monocular depth maps were not in the zip, so they are computed again (same model, same images).

## 4. Start the 72 runs (16 processes, two per GPU)

```bash
cd $BASE/repo && mkdir -p $BASE/logs
NGPU=$(nvidia-smi -L | wc -l); NSHARD=$((2 * NGPU)); echo "$NGPU GPUs, $NSHARD shards"
CELLS="colmap:mono:prior colmap:vggt:prior colmap:vggt_conf:prior"
for i in $(seq 0 $((NSHARD - 1))); do
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) nohup python scripts/run_sweep.py --dataset llff --views 3 --seeds 0 1 2 \
    --cells $CELLS --work-root $BASE/run1 --no-save-gaussians --shard $i --num-shards $NSHARD \
    > $BASE/logs/shard$i.log 2>&1 &
done
sleep 60; nvidia-smi
```

## 5. Check progress

```bash
grep -h "took" $BASE/logs/shard*.log | tail -n 16
ls $BASE/run1/outputs/llff/*/*/results.json | wc -l    # 192 + 72 = 264 when done (72 without the upload)
grep -l Traceback $BASE/logs/shard*.log
grep -h "^sweep:" $BASE/logs/shard*.log | wc -l        # 16 when every process has finished
```

## 6. Tables and download

```bash
cd $BASE/repo && python scripts/aggregate.py --work-root $BASE/run1 --out $BASE/results
cd $BASE && python - <<'EOF'
import os, zipfile
with zipfile.ZipFile("matched_init.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("results", "logs"):
        for root, _, files in os.walk(top):
            for f in files:
                z.write(os.path.join(root, f))
    for root, _, files in os.walk("run1/outputs"):
        if "_init-prior" in root:
            for f in files:
                if not f.endswith((".pt", ".npy")):
                    z.write(os.path.join(root, f))
print(round(os.path.getsize("matched_init.zip") / 1e6), "MB")
EOF
```

Paste the printed `RESULTS.md` (the aggregate command prints it) into the chat, then download the zip in a PowerShell window on your computer:

```powershell
scp -P PORT root@ADDRESS:~/mc/matched_init.zip $env:USERPROFILE\Downloads\
```

## 7. Stop paying

Once the zip is in Downloads, terminate the machine on GPU.ai (stopping may still bill for storage).
