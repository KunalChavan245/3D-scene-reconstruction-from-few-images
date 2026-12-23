# Milestone C on a rented multi-GPU machine (RunPod, 4× RTX A6000)

All 192 Milestone C runs from scratch on one rented machine, split across its GPUs. Everything runs on the same hardware with one set of priors, so the tables are consistent. A Kaggle run of the same cells, if any, is only a cross-check.

## Which machine

**4× RTX A6000 (48 GB each), about $2.21/hour.** The runs are independent, so the sweep is split into shards, two processes per GPU (8 in total). Each run needs only a few GB of GPU memory, and on these small images (504 × 378) one process does not keep a GPU busy, so two per GPU should get more done.

Time is an estimate, not a measurement: a T4 took about 9.7 minutes per run; an A6000 should be roughly 2 to 3 times faster per run, which puts 192 runs on 8 processes at about **3 to 5 hours, about $7 to $11**. Step 7 shows how to check the real speed after the first runs.

Avoid the Blackwell cards (RTX PRO 6000, RTX 5090, B200, B300) for this: gsplat compiles its CUDA code on first use, and new architectures need a recent CUDA and PyTorch, which may not match. 8× A100 would be faster but costs about 5 times more per hour; a single RTX 4090 ($0.37/hour) is cheapest, but it would likely take 6 to 10 hours.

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
