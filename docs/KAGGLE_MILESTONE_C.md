# Milestone C on Kaggle: copy-paste cells

What it runs: LLFF, 3 training views, 8 scenes, 3 seeds, for these cells:

| Poses \ depth prior | none | mono (Depth Anything V2) | vggt (multi-view, plain) | vggt_conf (multi-view, confidence-weighted) |
|---|---|---|---|---|
| colmap (full-view, leaky) | yes, plus a control with VGGT's point cloud as init | yes | dropped (see below) | yes |
| vggt (from the 3 input views only, honest) | yes | yes | yes | yes |

**Fair pose comparison.** Every run refines the test camera poses at evaluation (200 steps per test image, Gaussians frozen) and stores the score before and after, whatever the pose source. VGGT runs also start from VGGT's dense point cloud while COLMAP runs start from sparse SfM points, so the control cell `colmap:none:prior` trains with COLMAP poses from the same VGGT point cloud, moved into the COLMAP frame. `RESULTS.md` then separates the pose source from the initialisation and the refinement ("Pose leakage controls" table). The COLMAP-pose runs are rerun here even though Milestone B had colmap/none, because Milestone B did not refine test poses.

**Dropped:** `colmap:vggt` (plain multi-view depth with COLMAP poses). The plain-vs-confidence comparison is made under honest poses (`vggt:vggt` vs `vggt:vggt_conf`), and the COLMAP row keeps the confidence-weighted version.

That is 8 cells × 8 scenes × 3 seeds = **192 runs**. Session 1 measured about 9.7 minutes per VGGT-pose run on a T4, so plan on roughly 30 GPU hours: **4 sessions** with a 9-hour budget each (Kaggle stops a session at 12). The notebook is the same every session; each one picks up where the last one stopped, and cells run in order of importance, so if the quota runs out the key cells are already done.

Kaggle's GPU quota is about 30 hours a week (shown in the notebook's settings panel), so expect this to spread over the weekly reset.

## Before the first session (once)

1. **No Hugging Face token is needed.** Both checkpoints, `facebook/VGGT-1B` (non-commercial licence, CC BY-NC 4.0) and `depth-anything/Depth-Anything-V2-Large-hf`, are public and not gated on Hugging Face (checked 23 Dec 2026). Only `VGGT-1B-Commercial` needs an access form, and it is not used here.
2. **Notebook settings:** Accelerator *GPU T4 x2* (one GPU is used), *Internet on*.
3. **Inputs** (*Add Input*): none needed for session 1 (Cell 2 downloads LLFF). If Milestone B was run with *Save & Run All*, you can add that notebook's output. With it, the 24 colmap/none runs at 3 views are reused; without it they are rerun at the end (about 3 more hours).

## The cells

Paste each block into its own cell, in this order.

### Cell 1: code and packages (about 3 minutes)

```python
%cd /kaggle/working
!rm -rf 3D-scene-reconstruction-from-few-images
!git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git
%cd /kaggle/working/3D-scene-reconstruction-from-few-images
!git log --oneline -1
!pip install -q -e .
!pip install -q lpips opencv-python-headless transformers einops safetensors huggingface_hub
!pip install -q --no-deps git+https://github.com/facebookresearch/vggt
!python -c "import torch, gsplat; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), gsplat.__version__)"
```

### Cell 2: get the LLFF data

Uses an attached LLFF dataset if there is one, otherwise downloads `nerf_llff_data.zip` (as in Milestone B) into `/tmp`, outside `/kaggle/working`, so the images are not saved with the output.

```python
import glob, os, subprocess
hits = sorted(glob.glob("/kaggle/input/**/fern/sparse/0", recursive=True))
if hits:
    llff = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
else:
    llff = "/tmp/llff"
    if not os.path.exists(os.path.join(llff, "fern", "sparse", "0")):
        subprocess.run("cd /tmp && wget -q https://huggingface.co/datasets/YouLiXiya/nerf/resolve/main/nerf_llff_data.zip "
                       "&& unzip -q nerf_llff_data.zip && rm nerf_llff_data.zip && mv nerf_llff_data llff",
                       shell=True, check=True)
os.makedirs("data", exist_ok=True)
if not os.path.exists("data/llff"):
    os.symlink(llff, "data/llff")
print("LLFF at", llff, "->", sorted(os.listdir("data/llff")))
```

### Cell 3: bring back the earlier runs from the inputs

Copies every `run1` work folder found among the inputs (Milestone B, earlier Milestone C sessions) into `/kaggle/working/run1`. Model files (`*.pt`) are left out to save space; only results, renders, splits and priors are needed.

```python
import glob, os, shutil
WORK = "/kaggle/working/run1"
os.makedirs(WORK, exist_ok=True)
found = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/run1/splits", recursive=True)})
for src in found:
    for root, dirs, files in os.walk(src):
        dst_dir = os.path.join(WORK, os.path.relpath(root, src))
        os.makedirs(dst_dir, exist_ok=True)
        for f in files:
            dst = os.path.join(dst_dir, f)
            if not f.endswith((".pt", ".tmp")) and not os.path.exists(dst):
                shutil.copyfile(os.path.join(root, f), dst)  # copyfile: the copy stays writable
    print("copied", src)
print(len(found), "earlier work folder(s);", len(glob.glob(f"{WORK}/outputs/*/*/*/results.json")), "finished runs so far")
```

### Cell 4: splits and priors (first session about 10 minutes; later sessions reuse the saved priors)

`estimate_vggt.py` runs VGGT on the 3 training views of each scene, and only those. It prints how far the honest poses are from full-view COLMAP; that output is also saved to `/kaggle/working/vggt_pose_errors.txt`.

```python
!python scripts/make_splits.py --dataset llff --views 3 --work-root /kaggle/working/run1
!python scripts/estimate_vggt.py --dataset llff --views 3 --work-root /kaggle/working/run1 2>&1 | tee -a /kaggle/working/vggt_pose_errors.txt
!python scripts/precompute_mono_depth.py --dataset llff --views 3 --work-root /kaggle/working/run1
```

### Cell 5: the sweep (stops starting new runs after 9 hours)

Runs go one cell at a time, most important first: honest baseline, honest + confidence-weighted VGGT depth, the COLMAP baseline and its init control, then the rest. Finished runs are skipped, so the same line works in every session. A finished run that was scored without test-pose refinement (from an older version of the code) is rerun automatically. The log is also saved to `/kaggle/working/sweep_log.txt`.

```python
!python scripts/run_sweep.py --dataset llff --views 3 --seeds 0 1 2 --cells vggt:none vggt:vggt_conf colmap:none colmap:none:prior colmap:vggt_conf vggt:mono colmap:mono vggt:vggt --work-root /kaggle/working/run1 --no-save-gaussians --time-budget-hours 9 2>&1 | tee -a /kaggle/working/sweep_log.txt
```

The last lines say how many runs are done and how many were not started. "0 not started" with "0 failed" means Milestone C is complete.

### Cell 6: tables, copied to /kaggle/working

```python
!python scripts/aggregate.py --work-root /kaggle/working/run1 --out /kaggle/working/results
!cp /kaggle/working/results/RESULTS.md /kaggle/working/results/results.csv /kaggle/working/
!du -sh /kaggle/working/run1
!tail -n 4 /kaggle/working/sweep_log.txt
```

## Each session

1. **Session 1:** *Save Version → Save & Run All (Commit)*. It runs in the background for up to about 9.5 hours; you can close the browser.
2. When it finishes, open the version's *Output* tab and send back `RESULTS.md`, `results.csv`, `vggt_pose_errors.txt` and the end of `sweep_log.txt` (any `Traceback` in it too).
3. **Sessions 2 and 3:** in the editor, *Add Input → Your Work → Notebooks* and pick the output of the session that just finished (if Kaggle won't add a notebook's own output, use *File → Copy & Edit* and add the original notebook's output to the copy). Keep the other inputs. Then *Save & Run All* again. Cell 3 copies the finished runs and the priors forward, so the priors are computed only once and every run uses the same ones.
4. Repeat until the summary line in `sweep_log.txt` shows 0 runs not started.

`RESULTS.md` after each session already has the finished cells; the pose-leakage and prior-gain tables fill in as the matching cells complete.

## If something fails

- **Model download refused or rate-limited (401/403/429):** create a *Read* token on huggingface.co, add it in the Kaggle editor under *Add-ons → Secrets* with the label `HF_TOKEN` (tick the box that attaches it to this notebook), and add this at the top of Cell 1, so the token never appears in the code:
  ```python
  import os
  from kaggle_secrets import UserSecretsClient
  os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
  ```
- **A run fails:** the sweep carries on and lists the failed runs at the end. Send the traceback from `sweep_log.txt`.
- **The session is cut short:** start the next session as in step 3. An unfinished run restarts (its checkpoint is not carried over between sessions), everything finished is kept.
