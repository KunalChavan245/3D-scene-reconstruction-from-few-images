# Kaggle (free GPU): the runs reviewers asked for

> **Not used.** The runs were done on a rented GPU instead ([RENTED_GPU_REVIEWER.md](RENTED_GPU_REVIEWER.md); results in [results/2026-12-27_reviewer_da3_lambda.md](results/2026-12-27_reviewer_da3_lambda.md)). Kept for anyone reproducing on Kaggle. If you install InstantSplat, take `simple-knn` from github.com/camenduru/simple-knn (the Inria GitLab refuses clones) as `scripts/run_all_reviewer.sh` does.

Three parts, one Kaggle session each, same notebook. The plan behind them (why these runs and not more, and what is cited instead of rerun) is in [REVIEWER_EXPERIMENTS.md](REVIEWER_EXPERIMENTS.md).

| Part | Question it answers | Runs | T4 time (guess) |
|---|---|---|---|
| `da3` | Is the cost of honest poses a VGGT artefact? Same measurement with a second pose estimator, Depth Anything 3. | 60 | about 16 GPU hours, about 8 hours on T4 x2 |
| `lambda` | Is "mono depth beats VGGT depth" a tuning artefact of the depth weight λ? | 112 | about 19 GPU hours, about 9.5 hours on T4 x2 |
| `instantsplat` | How does a published honest-pose method do on our splits, scored the same way? | 22 scenes | about 2 to 4 GPU hours plus about 20 minutes of installing |

Per-run times on a T4 are estimates: LLFF 3 views took about 10 minutes per run on Kaggle in Milestone C; Mip-NeRF 360 has never run on a T4, so 15 to 20 minutes (12 views) and 20 to 30 minutes (24 views) are guesses from the 4090 timings. Kaggle gives about 30 GPU hours a week and at most 12 hours per session; each part stops starting new runs after 10.5 hours and continues in a new session if anything is left.

## Notebook settings (once)

*Accelerator: GPU T4 x2*, *Internet: on*, *Persistence: Files only* if offered. No inputs for the first session. No Hugging Face token needed: VGGT-1B, DA3-GIANT-1.1 and Depth Anything V2 are all ungated (checked 2026-12-27).

## The cells

Paste each block into its own cell, in this order. Only Cell 4 changes between the two parts.

### Cell 1: code and packages (about 5 minutes; the first run also compiles gsplat, about 5 more)

```python
%cd /kaggle/working
!rm -rf repo && git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git repo
%cd /kaggle/working/repo
!git log --oneline -1
!pip install -q -e . lpips opencv-python-headless transformers einops safetensors huggingface_hub remotezip
!pip install -q --no-deps git+https://github.com/facebookresearch/vggt
# Depth Anything 3 without its pinned extras (it pins numpy<2 and pulls open3d, gradio, ...), then what it imports
!pip install -q --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
!pip install -q addict omegaconf "moviepy==1.0.3" plyfile pycolmap trimesh evo
!python -c "import torch, gsplat, numpy; print(torch.__version__, numpy.__version__, torch.cuda.device_count(), 'GPUs', torch.cuda.get_device_name(0), gsplat.__version__)"
!python -c "import torch; torch.jit.script = getattr(torch.jit, 'script', lambda f=None, *a, **k: f); import depth_anything_3.api; print('DA3 import OK')"
```

The last two lines should say `2 GPUs`, `Tesla T4` and `DA3 import OK`. If the numpy version printed starts with 1 while it said 2 before, a package downgraded it; send the output.

### Cell 2: data (LLFF about 3 minutes; Mip-NeRF 360, parts `da3` and `instantsplat`, about 5 to 10 minutes)

Both go into `/tmp`, so the images are not saved with the output. For Mip-NeRF 360 only the 1/8-resolution images and the COLMAP model of the 7 scenes are read out of the 12.5 GB zip.

```python
PART = "da3"   # "da3" first, then "lambda", then "instantsplat"
import glob, os, subprocess
os.makedirs("data", exist_ok=True)
if not os.path.exists("/tmp/llff/fern/sparse/0"):
    subprocess.run("cd /tmp && wget -q https://huggingface.co/datasets/YouLiXiya/nerf/resolve/main/nerf_llff_data.zip "
                   "&& unzip -q nerf_llff_data.zip && rm nerf_llff_data.zip && mv nerf_llff_data llff",
                   shell=True, check=True)
if not os.path.exists("data/llff"):
    os.symlink("/tmp/llff", "data/llff")
print("LLFF:", sorted(os.listdir("data/llff")))
if PART in ("da3", "instantsplat"):
    from remotezip import RemoteZip
    URL = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
    SCENES = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]
    DEST = "/tmp/mipnerf360"
    if not all(os.path.isdir(f"{DEST}/{s}/images_8") and os.path.isdir(f"{DEST}/{s}/sparse") for s in SCENES):
        with RemoteZip(URL) as z:
            names = [n for n in z.namelist() if n.split("/")[0] in SCENES and ("/images_8/" in n or "/sparse/" in n) and not n.endswith("/")]
            for s in SCENES:  # create the folders first
                os.makedirs(f"{DEST}/{s}", exist_ok=True)
            for k, n in enumerate(names):
                z.extract(n, DEST)
                if k % 300 == 0:
                    print(k, "/", len(names), flush=True)
    if not os.path.exists("data/mipnerf360"):
        os.symlink(DEST, "data/mipnerf360")
    print("Mip-NeRF 360:", {s: len(os.listdir(f"{DEST}/{s}/images_8")) for s in SCENES})
```

### Cell 3: bring back the previous session's work (only when continuing a part)

```python
import glob, os, shutil
WORK = "/kaggle/working/rev"
os.makedirs(WORK, exist_ok=True)
for src in sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/rev/splits", recursive=True)}):
    for root, dirs, files in os.walk(src):
        d = os.path.join(WORK, os.path.relpath(root, src))
        os.makedirs(d, exist_ok=True)
        for f in files:
            if not f.endswith((".tmp", ".pt")) and not os.path.exists(os.path.join(d, f)):
                shutil.copyfile(os.path.join(root, f), os.path.join(d, f))
    print("copied", src)
print(len(glob.glob(f"{WORK}/outputs/*/*/*/results.json")), "finished runs so far")
```

### Cell 3b: InstantSplat (part `instantsplat` only; about 20 minutes, mostly compiling)

InstantSplat goes into `/tmp` (its MASt3R checkpoint is 2.6 GB and should not be saved with the output). Pinned to the commit the adapter was written against. Its `requirements.txt` is not used, because it would pull gradio; only what its training and geometry code import is installed.

```python
if PART == "instantsplat":
    import os, subprocess
    IS = "/tmp/InstantSplat"
    if not os.path.exists(f"{IS}/train.py"):
        subprocess.run(f"git clone -q --recursive https://github.com/NVlabs/InstantSplat.git {IS} && cd {IS} "
                       "&& git checkout -q b951567ab64a2c830713cc3e43b3dd0deeba81eb && git submodule update -q --init --recursive",
                       shell=True, check=True)
    ck = f"{IS}/mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    if not os.path.exists(ck):
        os.makedirs(os.path.dirname(ck), exist_ok=True)
        r = subprocess.run(f"wget -q -O {ck} https://download.europe.naverlabs.com/ComputerVision/MASt3R/"
                           "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth", shell=True)
        if r.returncode != 0 and os.path.exists(ck):
            os.remove(ck)  # a half download; the runs fall back to the Hugging Face copy
    subprocess.run("pip install -q roma icecream plyfile open3d evo trimesh 'pyglet<2' scikit-learn", shell=True, check=True)
    subprocess.run(f"cd {IS} && pip install -q --no-build-isolation submodules/simple-knn submodules/diff-gaussian-rasterization",
                   shell=True, check=True)
    subprocess.run(f"cd {IS} && pip install -q --no-build-isolation submodules/fused-ssim", shell=True)  # optional
    subprocess.run(f"cd {IS}/croco/models/curope && python setup.py build_ext --inplace -q", shell=True)  # optional speed-up
    subprocess.run(f"cd {IS} && python -c 'import diff_gaussian_rasterization, simple_knn, open3d, roma; print(\"InstantSplat deps OK\")'",
                   shell=True, check=True)
```

The last line should print `InstantSplat deps OK`. If the MASt3R download from Naver's server fails, skip it: the runs then load the same weights from Hugging Face (`naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`) on their own.

### Cell 4: the runs (prepares splits and priors first, then runs two at a time)

```python
extra = "--instantsplat-dir /tmp/InstantSplat" if PART == "instantsplat" else ""
!python scripts/reviewer_runs.py --part {PART} {extra} --work-root /kaggle/working/rev --hours 10.5 -- --no-save-gaussians
```

For `instantsplat`, each scene prints its time, PSNR and InstantSplat's training-pose error. A scene that fails (most likely Mip-NeRF 360 at 24 views, out of memory in MASt3R's alignment) is listed after `failed:` and the others go on; InstantSplat's own log for it is `rev/instantsplat/<dataset>/<scene>/<n>v/instantsplat.log`. Send it: if 24 views do not fit a T4, the paper reports InstantSplat at 3 (LLFF) and 12 (Mip-NeRF 360) views and says why.

It prints the priors it computes (for `da3`, one line per scene and view count with DA3's pose error, also saved to `rev/da3_pose_errors.txt`), then works silently; progress goes to `rev/sweep_<part>_0.log` and `rev/sweep_<part>_1.log`. At the end it prints the `sweep:` summary lines and writes `rev/RESULTS_<part>.md`.

### Cell 5: copy the tables to the top of the output

```python
!cp /kaggle/working/rev/RESULTS_{PART}.md /kaggle/working/ 2>/dev/null; cp /kaggle/working/rev/da3_pose_errors.txt /kaggle/working/ 2>/dev/null; ls /kaggle/working
!grep -h "took\|^sweep:" /kaggle/working/rev/sweep_{PART}_*.log | tail -n 8
!grep -l Traceback /kaggle/working/rev/sweep_*.log /kaggle/working/rev/prep_*.log
!cat /kaggle/working/RESULTS_{PART}.md
```

## Each session

1. Set `PART` in Cell 2 (`"da3"` first), then *Save Version → Save & Run All (Commit)*. It runs in the background; you can close the browser.
2. When it ends, open the version's *Output* and send back `RESULTS_<part>.md`, `da3_pose_errors.txt` (part `da3`) and the output of Cell 5 (the `took` and `sweep:` lines, and any file name with a `Traceback`).
3. If the `sweep:` lines say runs were not started, run the same part again: *Add Input → Your Work → Notebooks*, pick the output of the session that just finished, *Save & Run All*. Cell 3 copies everything forward and finished runs are skipped.
4. Then switch `PART` to `"lambda"` and run again, then to `"instantsplat"`. Its runs share the same work folder, so keep the `da3` output as an input: the final tables then hold both parts.

## If something goes wrong

- **DA3 out of memory** while computing priors (most likely at Mip-NeRF 360, 24 views): send the error. The fallback is `DA3-LARGE-1.1` (0.35B parameters): add `--checkpoint depth-anything/DA3-LARGE-1.1` to the `estimate_vggt.py ... --model da3` call by running that call alone in a cell before Cell 4. Say in the paper which checkpoint was used.
- **`No module named ...`** when DA3 loads: `!pip install -q <that module>` in Cell 1 and rerun.
- **Kaggle counts T4 x2 as double quota:** then each part uses about 16 to 19 of the 30 weekly hours, so the two parts take two weeks of quota. Run `da3` first; it answers the more important question.
