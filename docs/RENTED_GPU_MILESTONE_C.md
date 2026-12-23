# Milestone C on a rented multi-GPU machine (RunPod, 4× RTX A6000)

All 192 Milestone C runs from scratch on one rented machine, split across its GPUs. Everything runs on the same hardware with one set of priors, so the tables are consistent. A Kaggle run of the same cells, if any, is only a cross-check.

## Which machine

**Cheapest and fastest: 4 separate RTX 4090 pods (community cloud, about $0.37/hour each), 2 processes per pod.** For 3D Gaussian splatting on small images a 4090 is fast (high clock speed; often on par with or faster than an A100 for this kind of work), it is an Ada card, so gsplat's CUDA build is not a risk, and four of them cost about $1.50/hour together. The 192 runs are split into 8 shards, 2 per pod, and the results are merged at the end ([section 10](#10-variant-4-separate-rtx-4090-pods)).

Estimate, not a measurement: about 2.5 to 3.5 minutes per run on a 4090 (a T4 took about 9.7), so about 2 to 3 hours per pod including about 25 minutes of setup, roughly **$3 to $6 in total**. Step 7 shows how to check the real speed after the first runs.

Alternative, one machine, less copying: **4× RTX A6000 (about $2.21/hour)**, steps 1 to 9 as written, about 3 to 5 hours (A6000 is the older Ampere generation, slower per run than a 4090). If RunPod offers a single pod with 2× or 4× RTX 4090, that is the best of both: follow steps 1 to 9 and change the 4s in step 6 to the number of GPUs.

Avoid the Blackwell cards (RTX PRO 6000, RTX 5090, B200, B300): gsplat compiles its CUDA code on first use, and new architectures need a recent CUDA and PyTorch, which may not match.

## 1. Start the machine

1. Add some credit to the RunPod account (about $15 is enough).
2. *Pods → Deploy*, choose **4× RTX A6000**.
3. Template: **RunPod PyTorch** (a 2.x version with CUDA 12.x; it includes Jupyter Lab and the CUDA compiler).
4. *Edit template*: Container disk **50 GB**, Volume disk **50 GB**.
5. Deploy. When it is running, click *Connect → Jupyter Lab* and open *File → New → Terminal*.

## 2. Install (about 5 minutes)

Paste into the terminal:

```bash
cd /workspace
apt-get update -qq && apt-get install -y -qq unzip zip wget > /dev/null
git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git repo
cd repo && git log --oneline -1
pip install -q -e . ninja lpips opencv-python-headless transformers einops safetensors huggingface_hub
pip install -q --no-deps git+https://github.com/facebookresearch/vggt
python -c "import torch, gsplat; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0), gsplat.__version__)"
nvcc --version | tail -1
```

The Python line should print the PyTorch version, `4`, `NVIDIA RTX A6000` and gsplat `1.5.3`.

## 3. Data (about 3 minutes)

```bash
cd /workspace
wget -q https://huggingface.co/datasets/YouLiXiya/nerf/resolve/main/nerf_llff_data.zip
unzip -q nerf_llff_data.zip && rm nerf_llff_data.zip && mv nerf_llff_data llff
mkdir -p repo/data && ln -s /workspace/llff repo/data/llff
ls repo/data/llff
```

Expect: `fern flower fortress horns leaves orchids room trex`.

## 4. Compile gsplat once (about 5 minutes)

So that 8 processes do not all compile at the same time:

```bash
cd /workspace/repo
python -c "
import torch
from gsplat import rasterization
d = 'cuda'
out = rasterization(torch.zeros(1, 3, device=d) + torch.tensor([0., 0., 2.], device=d),
                    torch.tensor([[1., 0, 0, 0]], device=d), torch.full((1, 3), 0.1, device=d),
                    torch.ones(1, device=d), torch.ones(1, 3, device=d),
                    torch.eye(4, device=d)[None], torch.tensor([[[50., 0, 32], [0, 50., 32], [0, 0, 1]]], device=d), 64, 64)
print('gsplat OK', out[0].shape)
"
```

## 5. Splits and priors (about 10 minutes, one process)

```bash
cd /workspace/repo
W=/workspace/run1
python scripts/make_splits.py --dataset llff --views 3 --work-root $W
python scripts/estimate_vggt.py --dataset llff --views 3 --work-root $W 2>&1 | tee /workspace/vggt_pose_errors.txt
python scripts/precompute_mono_depth.py --dataset llff --views 3 --work-root $W
```

## 6. Start the 8 sweep processes

Two shards per GPU. `nohup` keeps them running if the browser tab closes.

```bash
cd /workspace/repo && mkdir -p /workspace/logs
CELLS="vggt:none vggt:vggt_conf colmap:none colmap:none:prior colmap:vggt_conf vggt:mono colmap:mono vggt:vggt"
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$((i % 4)) nohup python scripts/run_sweep.py --dataset llff --views 3 --seeds 0 1 2 \
    --cells $CELLS --work-root /workspace/run1 --no-save-gaussians --shard $i --num-shards 8 \
    > /workspace/logs/shard$i.log 2>&1 &
done
sleep 60; nvidia-smi
```

`nvidia-smi` should show two python processes on each of the 4 GPUs.

## 7. Check progress

```bash
grep -h "took" /workspace/logs/shard*.log | tail -n 8      # minutes per run
ls /workspace/run1/outputs/llff/*/*/results.json | wc -l    # finished runs, out of 192
grep -l Traceback /workspace/logs/shard*.log                # any shard with an error
```

After the first 15 to 20 minutes, send back the "took" lines; they give the real finish time. If a shard prints a Traceback, send its log. Each shard ends with a `sweep:` summary line.

If a process dies, rerun the same loop line for that shard only (for example `i=3`); it skips finished runs and continues.

## 8. Tables and download

When all 8 logs end with a `sweep:` line and the count is 192:

```bash
cd /workspace/repo
python scripts/aggregate.py --work-root /workspace/run1 --out /workspace/results
cd /workspace && zip -qr milestone_c.zip results logs vggt_pose_errors.txt run1/outputs run1/priors -x "*.pt" "*.npy"
ls -lh milestone_c.zip
```

In Jupyter Lab's file browser (left panel, `/workspace`), right-click `milestone_c.zip` → *Download*. Send back `RESULTS.md` (inside `results/`) and keep the zip.

## 9. Stop paying

After the download, go to *Pods* and **Terminate** the pod. *Stop* alone keeps billing for the disk.

## 10. Variant: 4 separate RTX 4090 pods

Each pod runs 2 of the 8 shards. Number the pods 0, 1, 2, 3 and keep a note of which is which.

**On every pod:**

1. Deploy a **1× RTX 4090** pod (community cloud) with the same template and disk sizes as step 1, and open a terminal in Jupyter Lab.
2. Run steps 2, 3, 4 and 5 unchanged. Each pod computes the priors itself from the same 3 training views with the same software and GPU model.
3. Check that all pods got the same priors. Run this on each pod and compare the printed code across the 4 pods:
   ```bash
   cd /workspace/repo && python -c "
   import glob, hashlib, numpy as np
   h = hashlib.md5()
   for f in sorted(glob.glob('/workspace/run1/priors/llff/*/vggt_3views.npz')):
       d = np.load(f); [h.update(np.ascontiguousarray(d[k]).tobytes()) for k in ('w2c', 'K', 'depth', 'conf')]
   print('prior check', h.hexdigest()[:12])"
   ```
   If the codes differ, send them; the runs can still go ahead (the differences would be floating-point noise), but it gets recorded.
4. Start this pod's 2 shards. Set `POD` to the pod's number (0, 1, 2 or 3):
   ```bash
   POD=0
   cd /workspace/repo && mkdir -p /workspace/logs
   CELLS="vggt:none vggt:vggt_conf colmap:none colmap:none:prior colmap:vggt_conf vggt:mono colmap:mono vggt:vggt"
   for i in $((2 * POD)) $((2 * POD + 1)); do
     CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_sweep.py --dataset llff --views 3 --seeds 0 1 2 \
       --cells $CELLS --work-root /workspace/run1 --no-save-gaussians --shard $i --num-shards 8 \
       > /workspace/logs/shard$i.log 2>&1 &
   done
   sleep 60; nvidia-smi
   ```
   Each pod has 48 runs to do. Check progress with step 7 (the count goes up to 48 per pod).
5. When both logs on the pod end with a `sweep:` line, pack the results. The small zip holds only the numbers; the big one also has the renders:
   ```bash
   cd /workspace
   zip -qr results_pod$POD.zip run1/outputs -i "*/results.json"
   zip -qr full_pod$POD.zip logs vggt_pose_errors.txt run1/outputs -x "*.pt" "*.npy"
   ls -lh results_pod$POD.zip full_pod$POD.zip
   ```
   Download both from the Jupyter file browser (right-click → *Download*), then **Terminate** that pod.

**Merging:** send the four `results_pod*.zip` files back in the chat; they are small (a few hundred KB). They are unpacked into one folder and `aggregate.py` builds `RESULTS.md` from all 192 runs, with no GPU needed. To do it yourself on any machine with the repo installed:
```bash
mkdir merged && for z in results_pod*.zip; do unzip -qo $z -d merged; done
python scripts/aggregate.py --work-root merged/run1 --out merged/results
```
The shards never write the same run folder, so nothing is overwritten.

**If a pod drops or is taken away:** its finished runs are lost unless you downloaded them. Deploy a new 4090 pod, run steps 2 to 5 again, and start step 4 with the same `POD` number. To lose less, download `results_pod$POD.zip` now and then while it runs (rerun the first `zip` line; it is quick). A run that was half done when the pod died restarts from the beginning; finished runs in a downloaded zip don't need to be redone, but the simplest recovery is to rerun the whole pod's 2 shards.
