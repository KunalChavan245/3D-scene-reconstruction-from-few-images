# Research log

One entry per working session: what was run, the exact command, the result, and what it means.

## 2026-11-15: code base written and CPU-tested

- Wrote the library, scripts and tests (see README section 8).
- `python -m pytest`: 43 tests pass on CPU (PyTorch 2.15, gsplat 1.5.3, Python 3.13).
- `python scripts/demo_synthetic.py`: both protocols run end to end on the synthetic scene and produce `assets/sandbox_check.png`. Synthetic data with simulated priors; not a result.
- Not yet run: the gsplat CUDA path, VGGT inference, Depth Anything V2 inference, any real dataset. (All of these have run on GPU since 22 Dec 2026; see the entries below.)
- Design decisions worth remembering:
  - Scene scale is the extent of the *training* cameras in both protocols, so learning rates and densification thresholds do not depend on held-out cameras.
  - The Sim(3) between the COLMAP frame and the estimated frame uses averaged relative rotations plus the spread of camera centres, because three forward-facing cameras can be nearly collinear and a centres-only (Umeyama) fit is then ill-posed.
  - VGGT input is a pure resize to a 518-pixel longest side with both sides multiples of 14 (no crop or padding), so its intrinsics rescale exactly to the training resolution.
  - Default `init` under COLMAP poses is `sfm_train` (points seen by at least 2 training views). `sfm_all` remains available because it is what many papers use.

## 2026-12-22: first GPU run (Milestone A) came out low; two causes fixed

- kunal ran Milestone A on a Kaggle T4 (gsplat 1.5.3, Python 3.13): full-view fern, `--init sfm_all`, 30k steps, resumed once from the step-8000 checkpoint. Result: PSNR 20.27, SSIM 0.816, LPIPS 0.183, 1,225,250 Gaussians. Far below the ~25 dB NeRF reports on fern, while SSIM and LPIPS looked reasonable.
- Cause 1 (protocol and ground truth): `nerf_llff_data` has `SIMPLE_RADIAL` cameras. The loader undistorted every image with `cv2.remap` and the original K, which leaves a pure-black border for one sign of the distortion. That border is in the training images and in the test ground truth, at the same pixels in every view, so no scene can render it. Now LLFF images are used raw as pinhole (the published protocol), and when undistortion is on (Mip-NeRF 360) the result is cropped to the valid region.
- Cause 2 (densification): gsplat 1.5.3's `DefaultStrategy` tests `step % reset_every == 0 & step > 0`, which Python parses as a chained comparison that is always False, so opacity was never reset. That lets floaters and the Gaussian count grow (3DGS relies on the reset to prune them). The training loop now resets opacity itself every `reset_every` steps until densification stops. Fixed upstream on gsplat `main`, not in the 1.5.3 release.
- Rerun (kunal, Kaggle T4, same command plus `--tag fix1`, fresh start, no resume): **PSNR 25.74, SSIM 0.858, LPIPS 0.135**, 952,609 Gaussians, final rgb loss 0.014. That is +5.5 dB over the first run and in line with published full-view LLFF fern numbers (NeRF reports about 25 dB). Milestone A passed; the GPU path is validated.
- The two fixes changed together, so their separate shares are not measured. A CPU reproduction with fern's camera (k1 = 0.01975) put about 1% of pixels pure black and 1% darkened under the old loader.

## 2026-12-23: Milestone B done (vanilla 3DGS, leaky protocol, LLFF 3/6/9 views)

- kunal ran `run_sweep.py --views 3 6 9 --seeds 0 1 2 --cells colmap:none` on a Kaggle T4: 72 runs, about 6 to 8 minutes each.
- PSNR 15.53 ± 0.20 (3 views), 20.11 ± 0.19 (6 views), 22.07 ± 0.16 (9 views). Full tables and per-scene numbers: [results/2026-12-23_milestone_b_llff.md](results/2026-12-23_milestone_b_llff.md).
- Room is the one scene where 9 views score below 6 views (22.15 vs 22.86) and whose seeds spread most (3 views: 12.02 / 14.91 / 12.18). The note in the results file explains why this reads as split geometry plus optimisation variance rather than a bug.

## 2026-12-23: Milestone C prepared (code only, no new results)

- The grid now has eight cells: poses {colmap, vggt} × prior {none, mono, vggt, vggt_conf}. `vggt` is VGGT multi-view depth with every pixel weighted equally; `vggt_conf` weights it by VGGT's confidence (`--conf-mode`). Before this change `vggt` always used the confidence, so the plain multi-view prior could not be separated from the weighting.
- Depth losses now ignore pixels the render does not cover (alpha below `--depth-min-alpha`, 0.5). There the alpha-normalised depth is 0, its inverse is huge, and the Pearson loss would be dominated by empty pixels early in training.
- `run_sweep.py` runs cell by cell (so a stopped session leaves whole cells done), takes `--time-budget-hours`, and prints a summary. `estimate_vggt.py` and `precompute_mono_depth.py` keep priors that already exist, so a sweep over several Kaggle sessions uses one set of priors. `--no-save-gaussians` keeps the output small.
- Kaggle cells: [KAGGLE_MILESTONE_C.md](KAGGLE_MILESTONE_C.md).
- VGGT-Omega (Wang et al., arXiv 2605.15195, May 2026; repo facebookresearch/vggt-omega) is VGGT's successor: about 1B parameters, cameras plus depth plus depth confidence, checkpoints at 512, 416 (the September 2026 retrain the authors name as the benchmarking reference) and 256. Weights need an access request on Hugging Face (automated approval). Its README reports 6.0 to 6.7 GB peak GPU memory for 1 to 10 frames at 624 × 416 on an A100, so 3 to 9 LLFF views should fit on a 16 GB T4. Plan: keep VGGT-1B as the main pose and depth source (its depth confidence is what `vggt_conf` is built on, and it is the model the related work uses), and add VGGT-Omega later as a second honest pose/depth source, to show the findings do not hinge on one model. Not implemented yet; its API differs (`vggt_omega.models.VGGTOmega`, `encoding_to_camera`).
- Checked on CPU: VGGT's real model code (random weights; the checkpoint can't be downloaded in the sandbox) through `run_vggt` returns the expected shapes; the Depth Anything pipeline path through `predict_disparity` works with a tiny random model on transformers 5.27. 59 CPU tests pass. The real checkpoints have still never run here.

## 2026-12-23: Milestone C session 1 started; pose comparison made fair

- First Milestone C runs on a Kaggle T4 (VGGT poses, no prior, fern, 3 views): PSNR 18.23 / 18.46 / 18.29 (seeds 0-2) after test-pose refinement, 17.52 / 17.72 / 17.56 before it. Fern with COLMAP poses in Milestone B: 17.16 / 17.27 / 17.23, without refinement. About 9.7 minutes per run (the first included the gsplat compile), slower than the 6 to 8 minutes of Milestone B: VGGT's dense init gives more Gaussians (about 530k vs 370k on fern) and the test poses are refined.
- That comparison is confounded: the VGGT runs start from 100k VGGT points and are scored after test-pose refinement; the COLMAP runs start from about 1.4k SfM points and were scored at the given poses. Fixes:
  - Test-pose refinement is now on for every pose source by default (`--test-pose-refine auto`), and the score before refinement is always stored. The pose-leakage table compares refined with refined.
  - `--init prior` works with COLMAP poses: the VGGT point cloud is moved into the COLMAP frame with the Sim(3) between the training cameras. The control cell `colmap:none:prior` (run name suffix `_init-prior`) is kept out of the main tables and reported in a "Pose leakage controls" table next to COLMAP+SfM init and VGGT+VGGT init, each with and without refinement.
  - `run_sweep.py` reruns a finished run whose refinement setting differs from the current one, so COLMAP runs scored the old way are redone.
- Dropped `colmap:vggt` (plain multi-view depth under COLMAP poses) to save about 3 GPU hours; the plain-vs-confidence comparison is made under honest poses. Plan: 192 runs, about 30 GPU hours, 4 Kaggle sessions.

## 2026-12-23: Milestone C moved to a rented machine

- kunal is renting 8× RTX 4090 (GPU.ai community container) to run all 192 Milestone C runs from scratch on one machine (same hardware and priors for every run). `run_sweep.py` gained `--shard i --num-shards N` (shard i takes every N-th run), used as 2 processes per GPU. Steps: [RENTED_GPU_MILESTONE_C.md](RENTED_GPU_MILESTONE_C.md). The Kaggle session 1 runs serve only as a cross-check (T4 vs 4090).

## 2026-12-23: Milestone C done (LLFF, 3 views)

- kunal ran all 192 runs (7 cells + the `colmap:none:prior` control, 8 scenes, 3 seeds) on a rented 8× RTX 4090 machine in about 55 minutes, 16 processes, no errors. Tables and reading: [results/2026-12-23_milestone_c_llff_3views.md](results/2026-12-23_milestone_c_llff_3views.md).
- Best PSNR: VGGT poses + monocular prior, 17.85 ± 0.04; best SSIM / LPIPS: VGGT poses + plain VGGT depth, 0.604 / 0.298. Leaky COLMAP baseline: 15.89 ± 0.10.
- Honest (VGGT) poses beat leaky COLMAP poses by 1.29 dB without a prior, but the control attributes 0.91 dB of that to VGGT's dense initialisation; the remaining 0.37 dB appears only after test-pose refinement (before refinement VGGT poses are 0.60 dB behind COLMAP poses with the same initialisation).
- Confidence weighting of VGGT depth hurts (gain over no prior +0.20 dB vs +0.54 for uniform weights, under VGGT poses). Every prior helps in 39 of 40 scene-level comparisons.
- VGGT training-pose error vs full-view COLMAP: 0.04 to 0.33 degrees.

## 2026-12-23: Matched-initialisation follow-up prepared (code only, no new results)

- `aggregate.py` gains the table "Depth priors with matched initialisation": COLMAP poses + VGGT init (`init-prior` runs) next to VGGT poses + VGGT init, each prior with ΔPSNR against its own no-prior run.
- The follow-up cells `colmap:mono:prior`, `colmap:vggt:prior`, `colmap:vggt_conf:prior` (72 runs) are checked end to end on CPU. Steps: [RENTED_GPU_MATCHED_INIT.md](RENTED_GPU_MATCHED_INIT.md), with the one-shot container setup `scripts/setup_rented_gpu.sh`.

## 2026-12-24: Matched-initialisation follow-up done (72 runs)

- kunal ran `colmap:{mono,vggt,vggt_conf}:prior` on a second 8× RTX 4090 machine, reusing the Milestone C VGGT priors; aggregated with the 192 earlier runs. Table and reading: [results/2026-12-23_milestone_c_llff_3views.md](results/2026-12-23_milestone_c_llff_3views.md#follow-up-depth-priors-with-matched-initialisation-72-runs-2026-12-24).
- With both pose sources starting from the VGGT point cloud, mono gains +0.96 dB under COLMAP poses vs +0.67 under VGGT poses (it was +1.31 vs +0.67 with sparse SfM init), so most of the earlier difference was initialisation.
- With matched initialisation and the mono prior, COLMAP and VGGT poses are 0.08 dB apart in PSNR (17.77 vs 17.85); SSIM / LPIPS still favour VGGT poses at every prior.
- Prior ranking mono > vggt > vggt_conf (PSNR) holds under both pose sources; confidence weighting costs 0.28 to 0.34 dB against uniform weights.

## 2026-12-24: Mip-NeRF 360 at 12 views done (231 runs)

- kunal ran 11 cells × 7 scenes × 3 seeds on 8× RTX 4090, no errors. Tables, charts and reading: [results/2026-12-24_mipnerf360_12views.md](results/2026-12-24_mipnerf360_12views.md).
- Honest poses now cost quality: VGGT poses 17.42 vs COLMAP 18.07 without a prior (0.88 dB with the same VGGT initialisation); before test-pose refinement 15.96 vs 18.23. On LLFF the sign was the other way.
- VGGT 12-view rotation error 0.30 to 1.44 degrees (LLFF 3 views: 0.04 to 0.33).
- Priors give +0.02 to +0.24 dB; ranking mono > vggt > vggt_conf again; confidence weighting again below uniform weights.

## 2026-12-24: Training-pose refinement and view counts prepared (code only, no new results)

- `--optimize-train-poses` now applies to both pose sources: the test cameras are re-anchored on the refined training cameras under COLMAP poses too. The translation part of the correction is scaled by the scene size, so `--lr-pose` means the same for COLMAP and VGGT scenes. The first training camera is held fixed.
- Run names end in `_poseopt` (or `_poseopt-lr<x>` for a non-default learning rate), which keeps these runs out of the main tables. `aggregate.py` adds the table "Refining the training poses during optimisation" (fixed vs refined, PSNR with and without test-pose refinement, training-pose rotation error before and after). `plot_results.py` draws it (`*_poseopt.png`) and takes `--views` for files holding several view counts.
- One session, 1,164 runs: [RENTED_GPU_POSEOPT_VIEWS.md](RENTED_GPU_POSEOPT_VIEWS.md), launched with `scripts/sweep_poseopt_and_views.sh`.

## 2026-12-24: Training-pose refinement and view counts done (1,164 runs)

- kunal ran the whole session on one GPU.ai 8× RTX 4090 machine with a wrapper around the guide (setup, priors, one smoke run, 16 shards, tables, zips): 05:35 to 12:09, no errors. Tables, charts and reading: [results/2026-12-24_poseopt_and_views.md](results/2026-12-24_poseopt_and_views.md).
- Cost of honest poses (same VGGT init, no prior, test poses refined): LLFF −0.37 / +0.63 / +0.93 dB at 3 / 6 / 9 views, Mip-NeRF 360 +0.88 / +1.82 dB at 12 / 24 views; before test-pose refinement +0.60 / +2.33 / +2.93 and +2.27 / +4.72. VGGT's rotation error does not grow with views. The Milestone C reading "honest poses cost nothing on LLFF" holds only at 3 views.
- Training-pose refinement at Mip-NeRF 360 12v: VGGT poses +0.67 dB, COLMAP poses +0.09; gap 0.87 → 0.29 dB. Rotation error against COLMAP barely moves (0.77° → 0.69°; 1.27° at 10× learning rate). At LLFF 3v both pose sources gain about the same (+0.32 to +0.40).
- Priors: mono ≥ VGGT depth > confidence-weighted everywhere on PSNR; gains shrink with views.
- Reruns of earlier cells agree within 0.13 dB.
- `scripts/plot_pose_cost.py` draws the cost of honest poses across datasets and view counts.

## Next (as of 2026-12-24; the last two items were done on 2026-12-27)

- Check why confidence weighting hurts (weight maps vs where the prior helps; `threshold` mode).
- Training-pose refinement at Mip-NeRF 360 24 views (the largest gap, 1.82 dB), if it fits Kaggle's free GPU.
- Check how much of the measured cost comes from evaluating against COLMAP test cameras (longer test-pose refinement, train-view PSNR).

## 2026-12-27: Training-pose refinement at Mip-NeRF 360 24 views (84 runs, rented 8× RTX 4090)

- Refining the training poses shrinks the honest-pose gap from 1.78 to 0.53 dB (VGGT +1.40, COLMAP +0.15). Rotation error vs COLMAP only drops from 0.64° to 0.56°. Details in [results page](results/2026-12-27_mipnerf360_24v_poseopt.md).
- 600-step test-pose refinement adds at most 0.01 dB over 200 steps.
- Bug: the focal-length re-score was a no-op on the GPU (gsplat 1.5.3 gives no gradient for K, while the CPU reference rasteriser does, so the CPU tests passed). Fixed by tuning the focal through the view matrix, diag(f, f, 1, 1) @ w2c, which renders the same image. A test now simulates a rasteriser without a K gradient. Corrected re-score (seed 0, 300 steps): focal tuning closes only about 0.1 dB of the gap (1.78 → 1.67 fixed, 0.52 → 0.40 refined), and the tuned focal moves by only 0.2% to 0.3% on average. Test-camera misregistration is ruled out as the main cause.
- Setup crash first: parallel downloads raced on `os.makedirs` (Python 3.10 `ZipFile.extract`); fixed in PR 20.

## 2026-12-27: Reviewer checks done (290 runs, rented 8× RTX 4090)

- **Second honest pose estimator, Depth Anything 3** (DA3-GIANT-1.1, seed 0): with the same DA3 start point cloud, DA3 poses cost +0.04 / +0.97 / +0.83 / +1.87 dB against COLMAP poses at LLFF 3 / 9 and Mip-NeRF 360 12 / 24 views (VGGT: −0.37 / +0.93 / +0.88 / +1.82). DA3 is more accurate than VGGT on Mip-NeRF 360, but the refined gap is the same. Before test-pose refinement DA3 costs less than VGGT.
- **λ_depth ablation** (LLFF 3v, VGGT poses, 0.0125 to 3.2, 3 seeds): both priors peak at 0.8 (mono 18.18, VGGT depth 18.11 dB), about 0.3 dB above the 0.05 default used in every other table. Tied on PSNR at their best weights, while VGGT depth is better on SSIM and LPIPS at every λ ≥ 0.05. The 0.05 rerun matches the old numbers within 0.06 dB.
- **InstantSplat** on our splits, scored by our evaluator (seed 0, 1,000 iterations): LLFF 3v 18.30 dB (8 scenes), Mip-NeRF 360 17.46 at 12 views and 18.42 at 24 views. The 24-view number is confounded by its short training.
- Difficulties: the Inria GitLab refused the `simple-knn` clone (switched to a GitHub mirror); the failed clone left a submodule empty while git thought it was checked out (deinit, then `--force`); open3d needed system libraries; two copies of the λ follow-up overlapped for a few minutes (every kept run trained from step 0); one InstantSplat scoring run hit a one-off gsplat "invalid device function" error, and a rerun of that scene was fine.
- Details: [results/2026-12-27_reviewer_da3_lambda.md](results/2026-12-27_reviewer_da3_lambda.md).
