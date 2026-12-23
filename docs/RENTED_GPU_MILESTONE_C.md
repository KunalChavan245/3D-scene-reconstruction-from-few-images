# Milestone C on a rented multi-GPU machine (GPU.ai, 8× RTX 4090)

All 192 Milestone C runs from scratch on one rented machine, split across its GPUs. Every run uses the same hardware and one set of priors, so the tables are consistent. A Kaggle run of the same cells, if any, is only a cross-check.

## 1. Which machine

On GPU.ai: **On-Demand GPU Cloud → Featured Community → 8× RTX 4090, Community Container** (about $0.40 per GPU per hour, $3.20/hour for the machine), a US region, the **PyTorch** image (PyTorch 2.5, CUDA 12.4), disk **about 100 GB** (the data, models and results need about 20 GB). Fallback if it is gone: **8× RTX 3090** ($0.18/GPU/hr, Ampere, about 1.5 to 2 times slower per run). 4× or 8× RTX A6000 works too, with the same steps. The browser *PyTorch Cloud IDE* has only one GPU and stops itself when idle, so it is not suitable.

The runs are independent, so the sweep is split into shards, **two processes per GPU** (16 on 8 GPUs). One run needs roughly 2 to 4 GB of GPU memory (about 0.5 million Gaussians with their optimiser state, the LPIPS network and CUDA's own overhead), so two fit easily in 24 GB; on these small images (504 × 378) one process does not keep a GPU busy.

Time is an estimate, not a measurement: a T4 took about 9.7 minutes per run; a 4090 should be roughly 3 to 4 times faster per run. 192 runs on 16 processes: about **1.5 to 2.5 hours plus about 25 minutes of setup, roughly $6 to $10**. Step 7 shows how to check the real speed after the first runs. Add credit before you start (about $15 leaves a margin).

Avoid the Blackwell cards (RTX PRO 5000/6000, RTX 5090, B200, B300): gsplat compiles its CUDA code on first use, and new architectures need a recent CUDA and PyTorch, which may not match.

**Community container:** the machine runs on someone else's hardware and can disappear, and its disk is gone once it stops. Download the results as soon as they are done (step 8), and if the machine vanishes mid-run, start a new one and run the guide again (finished runs on the lost machine are lost). You are normally root inside the container, so no `sudo` is needed; the console shows the SSH address and port to use.

All commands from step 2 on go into the machine's terminal over SSH (next section). Everything lives under `~/mc`, so it works whatever the provider's folder layout is.

## 1b. Connect from Windows over SSH (once, about 5 minutes)

Windows 10 and 11 have SSH built in. Open **PowerShell** (Start menu → type `PowerShell`).

1. Make a key pair (press Enter at every question):
   ```powershell
   ssh-keygen -t ed25519
   ```
2. Show the public key and copy the whole line it prints (starts with `ssh-ed25519`):
   ```powershell
   Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
   ```
3. In the GPU.ai console, add it as an SSH key (sidebar *Access* → SSH keys), **before** you create the machine, and select it when you create the machine.
4. When the machine is running, the console shows how to connect: a user name, an address and maybe a port. Connect with:
   ```powershell
   ssh -p PORT USER@ADDRESS
   ```
   (leave out `-p PORT` if no port is shown). Type `yes` the first time. You are in when the prompt changes to the machine's name.

If the connection drops, run the same `ssh` line again. The sweep processes in step 6 keep running without you. A setup step that was interrupted (steps 2 to 5) can simply be run again; it reuses what is already done.

## 2. Install (5 to 15 minutes)

Containers differ: some have no `python` command (only `python3`), an old `pip`, no PyTorch, or no Python headers (`Python.h`, which gsplat's build needs). This block handles all of these by making a virtual environment that reuses a preinstalled PyTorch if there is one. Paste it as a whole:

```bash
export BASE=$HOME/mc && mkdir -p $BASE && cd $BASE
command -v apt-get >/dev/null && (apt-get update -qq && apt-get install -y -qq python3-venv python3-pip python3-dev build-essential git wget > /dev/null)
python3 -m venv --system-site-packages $BASE/venv
grep -q "mc/venv" ~/.bashrc || echo 'export BASE=$HOME/mc; source $HOME/mc/venv/bin/activate; export PATH=$PATH:/usr/local/cuda/bin' >> ~/.bashrc
source ~/.bashrc
python -m pip install -q -U pip setuptools wheel
python -c "import torch" 2>/dev/null || python -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
[ -d repo ] || git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git repo
cd repo && git pull -q && git log --oneline -1
python -m pip install -q -e . ninja lpips opencv-python-headless transformers einops safetensors huggingface_hub
python -m pip install -q --no-deps git+https://github.com/facebookresearch/vggt
python -c "import torch, gsplat; print(torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.device_count(), torch.cuda.get_device_name(0), gsplat.__version__)"
which nvcc && nvcc --version | tail -1
```

The Python line should print the PyTorch version, its CUDA version, the number of GPUs (`8`), the GPU name (for example `NVIDIA GeForce RTX 4090`) and gsplat `1.5.3`. Every later step and every new SSH login uses this environment automatically (it is in `~/.bashrc`).

**If `which nvcc` prints nothing** (the CUDA compiler is missing; gsplat needs it once to build its kernels), install NVIDIA's CUDA toolkit for the same CUDA version as PyTorch (about 5 minutes, a few GB), then check again:

```bash
CU=$(python -c "import torch; print(torch.version.cuda)"); CUDASH=${CU/./-}
. /etc/os-release; UB=ubuntu${VERSION_ID//./}
cd /tmp && wget -q https://developer.download.nvidia.com/compute/cuda/repos/$UB/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -qq && apt-get install -y -qq cuda-toolkit-$CUDASH > /dev/null
echo "export CUDA_HOME=/usr/local/cuda-$CU; export PATH=/usr/local/cuda-$CU/bin:\$PATH" >> ~/.bashrc && source ~/.bashrc
which nvcc && nvcc --version | tail -1
```

If either block ends with an error, stop and send its output.

## 3. Data (about 3 minutes)

```bash
cd $BASE && python - <<'EOF'
import os, urllib.request, zipfile
url = "https://huggingface.co/datasets/YouLiXiya/nerf/resolve/main/nerf_llff_data.zip"
urllib.request.urlretrieve(url, "llff.zip")
zipfile.ZipFile("llff.zip").extractall(".")
os.remove("llff.zip"); os.rename("nerf_llff_data", "llff")
os.makedirs("repo/data", exist_ok=True); os.symlink(os.path.abspath("llff"), "repo/data/llff")
print(sorted(os.listdir("repo/data/llff")))
EOF
```

Expect: `fern flower fortress horns leaves orchids room trex` (plus a readme file, if any).

## 4. Compile gsplat once (about 5 minutes)

So that the sweep processes do not all compile at the same time:

```bash
cd $BASE/repo && python -c "
import torch
from gsplat import rasterization
d = 'cuda'
out = rasterization(torch.tensor([[0., 0., 2.]], device=d), torch.tensor([[1., 0, 0, 0]], device=d),
                    torch.full((1, 3), 0.1, device=d), torch.ones(1, device=d), torch.ones(1, 3, device=d),
                    torch.eye(4, device=d)[None], torch.tensor([[[50., 0, 32], [0, 50., 32], [0, 0, 1]]], device=d), 64, 64)
print('gsplat OK', out[0].shape)
"
```

Send the error text if this fails. Two known causes on bare containers:

- `fatal error: Python.h: No such file or directory`: the Python headers are missing. Run `apt-get install -y python3-dev` and run this step again (the files that already compiled are reused).
- `nvcc: not found` or `CUDA_HOME` errors: do the CUDA toolkit block at the end of step 2.

The other steps need nothing else from the system: OpenCV is the headless build (no display libraries), and VGGT and Depth Anything are plain Python packages.

## 5. Splits and priors (about 10 minutes, one process)

```bash
cd $BASE/repo
python scripts/make_splits.py --dataset llff --views 3 --work-root $BASE/run1
python scripts/estimate_vggt.py --dataset llff --views 3 --work-root $BASE/run1 2>&1 | tee $BASE/vggt_pose_errors.txt
python scripts/precompute_mono_depth.py --dataset llff --views 3 --work-root $BASE/run1
```

## 6. Start the sweep processes (two per GPU)

`nohup` keeps them running when the SSH connection closes or drops.

```bash
cd $BASE/repo && mkdir -p $BASE/logs
NGPU=$(nvidia-smi -L | wc -l); NSHARD=$((2 * NGPU)); echo "$NGPU GPUs, $NSHARD shards"
CELLS="vggt:none vggt:vggt_conf colmap:none colmap:none:prior colmap:vggt_conf vggt:mono colmap:mono vggt:vggt"
for i in $(seq 0 $((NSHARD - 1))); do
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) nohup python scripts/run_sweep.py --dataset llff --views 3 --seeds 0 1 2 \
    --cells $CELLS --work-root $BASE/run1 --no-save-gaussians --shard $i --num-shards $NSHARD \
    > $BASE/logs/shard$i.log 2>&1 &
done
sleep 60; nvidia-smi
```

`nvidia-smi` should show two python processes on each GPU.

## 7. Check progress

```bash
grep -h "took" $BASE/logs/shard*.log | tail -n 16     # minutes per run
ls $BASE/run1/outputs/llff/*/*/results.json 2>/dev/null | wc -l    # finished runs, out of 192
grep -l Traceback $BASE/logs/shard*.log               # any shard with an error
```

After the first 15 to 20 minutes, send back the "took" lines; they give the real finish time. If a shard prints a Traceback, send its log. Each shard ends with a `sweep:` summary line. If `nvidia-smi` shows the GPUs well below 100% busy, that is expected for small images; do not start extra processes on top, as they would take runs another shard already owns.

If a process dies, start that shard again: run the three lines that set `NGPU`, `NSHARD` and `CELLS`, then the loop with `for i in 3; do` (the shard's number) instead of `for i in $(seq ...)`. It skips finished runs and continues.

## 8. Tables and download

When every log ends with a `sweep:` line and the count is 192:

```bash
cd $BASE/repo
python scripts/aggregate.py --work-root $BASE/run1 --out $BASE/results
cd $BASE && python - <<'EOF'
import os, zipfile
with zipfile.ZipFile("milestone_c.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("results", "logs", "run1/outputs", "run1/priors"):
        for root, _, files in os.walk(top):
            for f in files:
                if not f.endswith((".pt", ".npy")):
                    z.write(os.path.join(root, f))
    z.write("vggt_pose_errors.txt")
print(round(os.path.getsize("milestone_c.zip") / 1e6), "MB")
EOF
```

Copy it to your computer: in a **new PowerShell window on your computer** (not in the SSH session), with the same user, address and port as for `ssh`:

```powershell
scp -P PORT USER@ADDRESS:~/mc/milestone_c.zip $env:USERPROFILE\Downloads\
```

(`scp` takes a capital `-P` for the port; leave it out if there is no port.) The zip lands in your Downloads folder. Send back `results/RESULTS.md` from inside it and keep the zip.

## 9. Stop paying

After the download, check the zip opens on your computer, then **terminate/delete** the machine in the GPU.ai console. A stopped machine may still be billed for its disk.
