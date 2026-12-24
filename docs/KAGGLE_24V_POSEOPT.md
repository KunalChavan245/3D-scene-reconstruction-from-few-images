# Kaggle (free GPU): pose refinement at 24 views + misregistration check

Two open questions from the 1,164-run session, answered on Kaggle's free T4s:

1. **Does training-pose refinement close the honest-pose gap at Mip-NeRF 360, 24 views?** There the gap is the largest (1.82 dB with the same VGGT start). At 12 views refinement cut it from 0.87 to 0.29 dB.
2. **How much of the gap is misregistration of the test camera rather than a worse reconstruction?** The test cameras come from COLMAP's geometry with VGGT's focal length, and the usual test-pose refinement only moves the camera (200 steps). `scripts/reeval_saved.py` re-scores each saved run with no refinement, the usual 200 steps, 1000 steps, and 1000 steps that also tune the focal length. If "1000 steps + focal" closes much of the gap between VGGT and COLMAP poses, much of the measured cost is misregistration.

**Runs.** Mip-NeRF 360, 24 views, 7 scenes, seed 0, 4 cells = **28 runs**, all saving their Gaussians:

| Cell | What it is |
|---|---|
| `vggt:none`, training poses refined | honest poses with refinement |
| `colmap:none:prior`, training poses refined | the COLMAP control with refinement |
| `vggt:none` | honest poses, training poses fixed |
| `colmap:none:prior` | the COLMAP control, fixed |

All four run on the same machine with the same VGGT priors, so the comparison does not mix hardware (VGGT runs in float16 on a T4 and bfloat16 on a 4090, so its poses can differ slightly from the rented session's).

**Time.** Mip-NeRF 360 has never run on a T4, so this is a guess: about 20 to 30 minutes per run on one T4, with two runs in parallel on *T4 x2*, so about 5 to 7 hours for the 28 runs, then 1 to 2 hours of re-scoring. Plan on **two sessions** (Kaggle allows about 30 GPU hours a week and 12 hours per session). Every cell picks up where the last session stopped.

## Notebook settings (once)

*Accelerator: GPU T4 x2*, *Internet: on*, *Persistence: Files only* if offered. No inputs for session 1. No Hugging Face token needed.

## The cells

Paste each block into its own cell, in this order.

### Cell 1: code and packages (about 3 minutes; the first run also compiles gsplat, about 5 minutes)

```python
%cd /kaggle/working
!rm -rf repo && git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git repo
%cd /kaggle/working/repo
!git log --oneline -1
!pip install -q -e . lpips opencv-python-headless transformers einops safetensors huggingface_hub remotezip
!pip install -q --no-deps git+https://github.com/facebookresearch/vggt
!python -c "import torch, gsplat; print(torch.__version__, torch.cuda.device_count(), 'GPUs', torch.cuda.get_device_name(0), gsplat.__version__)"
```

The last line should say `2 GPUs` and `Tesla T4`.

### Cell 2: Mip-NeRF 360 images (about 5 to 10 minutes)

Only the parts that are used are fetched: the 1/8-resolution images (`images_8`) and the COLMAP model (`sparse`) of the 7 scenes, read straight out of the 12.5 GB zip on Google's server, without downloading the whole archive. That is a few hundred MB. It goes into `/tmp`, so it is not saved with the output.

```python
import os
from remotezip import RemoteZip
URL = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
SCENES = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]
DEST = "/tmp/mipnerf360"
if not all(os.path.isdir(f"{DEST}/{s}/images_8") and os.path.isdir(f"{DEST}/{s}/sparse") for s in SCENES):
    with RemoteZip(URL) as z:
        names = [n for n in z.namelist() if n.split("/")[0] in SCENES and ("/images_8/" in n or "/sparse/" in n) and not n.endswith("/")]
        print(len(names), "files to fetch")
        for k, n in enumerate(names):
            z.extract(n, DEST)
            if k % 200 == 0:
                print(k, n, flush=True)
os.makedirs("data", exist_ok=True)
if not os.path.exists("data/mipnerf360"):
    os.symlink(DEST, "data/mipnerf360")
for s in SCENES:
    print(s, len(os.listdir(f"{DEST}/{s}/images_8")), "images")
```

If this fails (for example the server refuses partial downloads), use the whole zip instead: `!apt-get -qq install -y aria2 && cd /tmp && aria2c -x16 -s16 -q http://storage.googleapis.com/gresearch/refraw360/360_v2.zip && unzip -q 360_v2.zip -d /tmp/mipnerf360 "*/images_8/*" "*/sparse/*" && rm 360_v2.zip`, then rerun Cell 2 (it finds the files and skips the fetch). Check `!df -h /tmp` first: it needs about 14 GB free.

### Cell 3: bring back the previous session's work (sessions 2 and later)

Copies the work folder from the previous session's output, **including** the saved Gaussians (`gaussians.pt`), which the re-scoring needs.

```python
import glob, os, shutil
WORK = "/kaggle/working/run24"
os.makedirs(WORK, exist_ok=True)
for src in sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/run24/splits", recursive=True)}):
    for root, dirs, files in os.walk(src):
        d = os.path.join(WORK, os.path.relpath(root, src))
        os.makedirs(d, exist_ok=True)
        for f in files:
            if not f.endswith(".tmp") and not os.path.exists(os.path.join(d, f)):
                shutil.copyfile(os.path.join(root, f), os.path.join(d, f))
    print("copied", src)
print(len(glob.glob(f"{WORK}/outputs/*/*/*/results.json")), "finished runs so far")
```

### Cell 4: split and priors (first session about 10 minutes; later sessions reuse them)

```python
!python scripts/make_splits.py --dataset mipnerf360 --views 24 --work-root /kaggle/working/run24
!python scripts/estimate_vggt.py --dataset mipnerf360 --views 24 --work-root /kaggle/working/run24 2>&1 | grep -i "err\|error\|Traceback" | tee -a /kaggle/working/vggt_pose_errors.txt
```

It prints one line per scene with VGGT's rotation and centre error. If it runs out of GPU memory, send the error.

### Cell 5: the 28 runs, two at a time (stops starting new runs after 8 hours in all)

```python
import subprocess
cmd = ("python scripts/run_sweep.py --dataset mipnerf360 --views 24 --seeds 0 --work-root /kaggle/working/run24 "
       "--time-budget-hours {hours} --shard {i} --num-shards 2 --cells vggt:none colmap:none:prior {extra}")
jobs = []
for i in (0, 1):
    # refined first (the new result), then the fixed baselines
    # (4.5 h + 3.5 h, so a session never runs past Kaggle's 12-hour limit)
    full = f"({cmd.format(i=i, hours=4.5, extra='--optimize-train-poses')}) ; ({cmd.format(i=i, hours=3.5, extra='')})"
    jobs.append(subprocess.Popen(f"CUDA_VISIBLE_DEVICES={i} bash -c '{full}' > /kaggle/working/sweep{i}.log 2>&1", shell=True))
for j in jobs:
    j.wait()
!grep -h "took\|^sweep:" /kaggle/working/sweep0.log /kaggle/working/sweep1.log | tail -n 12
!grep -l Traceback /kaggle/working/sweep*.log
```

**Check the first "took" line** if you are watching (open `sweep0.log` in the output panel): it gives the real time per run.

### Cell 6: re-score the saved runs (stops starting new runs after 1.5 hours)

```python
import subprocess
cmd = "python scripts/reeval_saved.py --dataset mipnerf360 --work-root /kaggle/working/run24 --time-budget-hours 1.5 --shard {i} --num-shards 2"
jobs = [subprocess.Popen(f"CUDA_VISIBLE_DEVICES={i} {cmd.format(i=i)} > /kaggle/working/reeval{i}.log 2>&1", shell=True) for i in (0, 1)]
for j in jobs:
    j.wait()
!python scripts/reeval_saved.py --dataset mipnerf360 --work-root /kaggle/working/run24 --num-shards 1 2>&1 | tail -n 8
```

The last command only collects what is done (it re-scores nothing new unless the earlier processes left runs over) and writes `run24/REEVAL.md`.

### Cell 7: tables, copied to /kaggle/working

```python
!python scripts/aggregate.py --work-root /kaggle/working/run24 --out /kaggle/working/results24
!cp /kaggle/working/run24/REEVAL.md /kaggle/working/ 2>/dev/null; ls /kaggle/working
!cat /kaggle/working/results24/RESULTS.md
!cat /kaggle/working/REEVAL.md
```

## Each session

1. *Save Version → Save & Run All (Commit)*. It runs in the background; you can close the browser.
2. When it ends, open the version's *Output* and send back `results24/RESULTS.md`, `REEVAL.md`, `vggt_pose_errors.txt` and the last lines of `sweep0.log` / `sweep1.log` (any `Traceback` too).
3. If runs are left (the `sweep:` lines say how many were not started, or REEVAL.md has fewer than 28 rows' worth of scenes), start session 2: *Add Input → Your Work → Notebooks*, pick the output of the session that just finished, then *Save & Run All* again. Cell 3 copies everything forward, including the Gaussians.

The output folder holds the saved Gaussians, about 60 MB per run (under 2 GB for all 28), well within Kaggle's 20 GB.
