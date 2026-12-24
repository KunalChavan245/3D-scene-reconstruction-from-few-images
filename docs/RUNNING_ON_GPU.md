# Running the experiments on a GPU (Kaggle or Colab)

None of this has been executed on a GPU yet. Treat the first run as a test of the gsplat and model paths, and send back the full error text if a step fails.

You need an NVIDIA GPU with about 16 GB of memory. A Kaggle notebook with "GPU T4 x2" or "P100" and **Internet turned on** is enough for LLFF.

## 0. Setup (one cell)

```bash
!git clone https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git
%cd 3D-scene-reconstruction-from-few-images
!pip install -q -e .
!pip install -q lpips opencv-python-headless transformers einops safetensors huggingface_hub
!pip install -q --no-deps git+https://github.com/facebookresearch/vggt
!python -c "import torch, gsplat; print(torch.__version__, torch.cuda.is_available(), gsplat.__version__)"
```

`--no-deps` on VGGT stops it from downgrading NumPy. The first gsplat render may spend several minutes compiling its CUDA code; that happens once per session.

`facebook/VGGT-1B` and `depth-anything/Depth-Anything-V2-Large-hf` are public, ungated checkpoints (both non-commercial licences), so no Hugging Face token is needed. VGGT-Omega (May 2026) needs an access request; see the research log.

## 1. Check the install (2 minutes)

```bash
!python -m pytest -q -k "not experiment and not scripts"
```

## 2. Get the data

The scripts expect `data/<dataset>/<scene>/` with `images/`, optionally `images_8/`, and `sparse/0/`.

**LLFF.** Download `nerf_llff_data.zip` from the official NeRF data folder linked in the NeRF repository (https://github.com/bmild/nerf, "nerf_llff_data"), or attach a Kaggle dataset that mirrors it. Then:

```bash
!mkdir -p data && unzip -q nerf_llff_data.zip -d data && mv data/nerf_llff_data data/llff
!ls data/llff/fern      # expect: images  images_4  images_8  sparse  poses_bounds.npy ...
```

**Mip-NeRF 360.**

```bash
!wget -q http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
!mkdir -p data/mipnerf360 && unzip -q 360_v2.zip -d data/mipnerf360
```

## 3. Milestone A: validate the GPU path on one scene

Train with **all** views first. If this number is far from published results on LLFF `fern` (NeRF reports about 25 dB PSNR on fern with all views), stop and report it before running anything else.

```bash
!python scripts/make_splits.py --dataset llff --views 0 3 6 9
!python scripts/diagnose_scene.py --dataset llff --scenes fern
!python scripts/train.py --dataset llff --scenes fern --n-views 0 --init sfm_all --max-steps 30000 --refine-stop-frac 0.5
```

`diagnose_scene.py` prints the COLMAP camera model, the image size and intrinsics, and the share of pure-black pixels with and without undistortion. LLFF ships `SIMPLE_RADIAL` cameras; by default LLFF images are used raw as pinhole (`--undistort auto`), which is the protocol of NeRF, RegNeRF, FSGS and DNGaussian. The renders of the test views are saved in `outputs/.../renders/`; look at them next to the ground truth if a number is off.

## 4. Milestone B: the few-view failure (vanilla 3DGS, leaky protocol)

```bash
!python scripts/run_sweep.py --dataset llff --views 3 6 9 --seeds 0 1 2 --cells colmap:none
!python scripts/aggregate.py
```

## 5. Milestone C: priors and the full 2 x 4 grid

Copy-paste Kaggle cells, split into sessions under the 12-hour limit: [KAGGLE_MILESTONE_C.md](KAGGLE_MILESTONE_C.md). The commands underneath:

```bash
!python scripts/estimate_vggt.py         --dataset llff --views 3
!python scripts/precompute_mono_depth.py --dataset llff --views 3
!python scripts/run_sweep.py --dataset llff --views 3 --seeds 0 1 2 --no-save-gaussians --time-budget-hours 9
!python scripts/aggregate.py
```

The grid is poses {`colmap`, `vggt`} × depth prior {`none`, `mono`, `vggt`, `vggt_conf`}. `vggt` weights every pixel of VGGT's depth equally; `vggt_conf` weights it by VGGT's confidence (`--conf-mode`, default `soft`).

`estimate_vggt.py` prints, for each scene, how far the honest poses are from full-view COLMAP (rotation error in degrees, camera-centre error relative to the camera spread). Keep that output.

If the session drops, rerun the same command. See [Resuming after a lost session](#resuming-after-a-lost-session).

## Resuming after a lost session

Training resumes at two levels, so a dropped GPU costs at most a few minutes of work:

- **Between runs.** `run_sweep.py` skips every run that already has a `results.json`.
- **Inside a run.** Every 1000 steps (`--ckpt-every N`, `0` turns it off), and once more after the last step, the run writes `outputs/<dataset>/<scene>/<run>/checkpoint.pt`. It holds the Gaussians, the Adam states, the densification statistics, the refined training poses (with `--optimize-train-poses`), the step count and the random-number-generator states. Rerunning the **same command** finds it, prints `resuming from ... at step N/M`, and continues. On the CPU reference path the resumed run ends bit-for-bit where an uninterrupted run ends (`tests/test_checkpoint.py`); on the GPU, gsplat's CUDA kernels are not bitwise deterministic, so expect tiny differences, as between any two GPU runs.

If the session dies during evaluation, the rerun skips training and only evaluates again. Once `results.json` and `gaussians.pt` are written, the checkpoint is deleted to save disk (`--keep-checkpoint` keeps it).

A checkpoint records the training settings it was made with. If you rerun with a different training flag (for example another `--lambda-depth`), the run stops with an error that lists the differences instead of silently mixing two configurations. Use a new `--tag`, delete the checkpoint, or pass `--no-resume` to start that run from scratch. Evaluation-only flags (`--pose-refine-steps`, `--with-lpips`, `--save-renders`, `--test-pose-refine`) can change freely.

**Make sure the files survive the session.** Checkpoints live under `--work-root`, so pass the same `--work-root` to every script and put it somewhere that outlives the machine:

- **Colab:** mount Google Drive and use it as the work root.
  ```python
  from google.colab import drive; drive.mount("/content/drive")
  ```
  then add `--work-root /content/drive/MyDrive/fewview3d` to every command.
- **Kaggle:** files in `/kaggle/working` of an interactive session are lost when it ends unless you keep them. Either turn on *Persistence: Files* in the notebook's settings panel (if your account has it), or run the notebook with *Save Version → Save & Run All (Commit)*, which runs in the background and keeps `/kaggle/working` as the version's output. To continue in a new session, add that output as an input and copy it back before rerunning, because inputs are read-only:
  ```bash
  !cp -r /kaggle/input/<your-notebook-output>/run1 /kaggle/working/run1
  !python scripts/run_sweep.py --work-root /kaggle/working/run1 ...   # same flags as before
  ```

A checkpoint takes roughly 3 x 236 bytes per Gaussian at SH degree 3 (parameters plus two Adam moments), so about 0.7 GB at a million Gaussians. Only one is kept per run, written atomically, so a crash mid-write leaves the previous one intact.

## 6. Ablations (one scene first)

```bash
# depth-loss weight
!for L in 0.001 0.01 0.05 0.1 0.5; do python scripts/train.py --dataset llff --scenes fern --n-views 3 \
    --pose-source vggt --depth-prior vggt_conf --lambda-depth $L --tag lam$L; done
# confidence weighting off / hard threshold / soft
!for M in none threshold soft; do python scripts/train.py --dataset llff --scenes fern --n-views 3 \
    --pose-source vggt --depth-prior vggt_conf --conf-mode $M --tag conf-$M; done
# refine the estimated training poses during optimisation
!python scripts/train.py --dataset llff --scenes fern --n-views 3 --pose-source vggt --depth-prior vggt_conf \
    --optimize-train-poses
```

Runs with a `--tag` are kept out of the main tables. So are runs with `--optimize-train-poses` (their names end in `_poseopt`) and runs with a non-default `--init` (`_init-...`).

## 7. What to send back

1. `results/RESULTS.md` and `results/results.csv`
2. The printed output of `estimate_vggt.py`
3. A few images from `outputs/llff/<scene>/<run>/renders/`
4. Any error, as full text

These go into `docs/RESEARCH_LOG.md` and then into the README and the paper. No number is written anywhere until it comes from one of these files.
