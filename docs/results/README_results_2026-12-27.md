# Results summary as of 27 Dec 2026 (moved from the README)

This is the README's results section before the pre-ICCV runs of 28 Dec. It is kept unchanged for reference; some statements here are superseded by [2026-12-28_iccv_runs.md](2026-12-28_iccv_runs.md), see its list of claims that must change. Image paths are relative to the repository root.

## 5. Results

All numbers below come from GPU runs on real data (gsplat, 10k steps, 3 seeds per cell, mean ± std over seeds where shown). The full tables, per-scene breakdowns and notes are on the detailed pages:
[Milestone B (LLFF baseline)](../results/2026-12-23_milestone_b_llff.md) ·
[Milestone C + matched initialisation (LLFF, 3 views)](../results/2026-12-23_milestone_c_llff_3views.md) ·
[Mip-NeRF 360, 12 views](../results/2026-12-24_mipnerf360_12views.md) ·
[Training-pose refinement + LLFF 6/9 views + Mip-NeRF 360 24 views](../results/2026-12-24_poseopt_and_views.md) ·
[Training-pose refinement at Mip-NeRF 360 24 views](../results/2026-12-27_mipnerf360_24v_poseopt.md) ·
[Second pose estimator (Depth Anything 3), depth-prior weight ablation and InstantSplat baseline](../results/2026-12-27_reviewer_da3_lambda.md).

Terms used in the tables:
- **COLMAP poses**: the usual (leaky) protocol, camera poses from COLMAP run on *all* images of the scene, test images included.
- **VGGT poses** (honest): poses estimated by VGGT-1B from the training views only.
- **SfM init / VGGT init**: the Gaussians start from COLMAP's sparse points or from VGGT's dense point cloud.
- **Depth priors**: `mono` = Depth Anything V2 (Pearson loss), `vggt` = VGGT depth, `vggt_conf` = VGGT depth weighted by its confidence.
- Test poses are refined on every run (test-pose refinement); the "not refined" columns show the score before that step.

### Main findings so far

1. **The cost of honest poses grows with the number of views.** With both pose sources starting from the same VGGT point cloud and no depth prior, VGGT poses cost −0.37 dB on LLFF at 3 views (a small gain), then +0.63 at 6 views and +0.93 at 9 views; on Mip-NeRF 360 +0.88 at 12 views and +1.82 at 24 views. VGGT's pose error stays about the same as views are added (0.20° to 0.25° on LLFF, 0.65° to 0.77° on Mip-NeRF 360); the sharper reconstruction makes the same error cost more. The early finding that honest poses are free on forward-facing scenes holds only at 3 views. **A second estimator, Depth Anything 3, gives the same costs** (+0.04 / +0.97 / +0.83 / +1.87 dB at LLFF 3 / 9 and Mip-NeRF 360 12 / 24 views), even though its poses are more accurate on Mip-NeRF 360 (0.42° to 0.54° vs 0.65° to 0.77°). So the finding is not specific to VGGT, and rotation error alone does not explain it.
2. **Evaluation choices hide most of that cost.** Test-pose refinement removes 60% or more of it in every setting (Mip-NeRF 360 24 views: 4.72 dB before, 1.82 dB after). The initialisation can flip its sign: on LLFF at 3 views, honest poses look 1.29 dB *better* than COLMAP poses, mostly because of the denser VGGT start.
3. **Refining the training poses during optimisation removes most of the remaining cost on Mip-NeRF 360 at 12 views**: +0.67 dB for VGGT poses vs +0.09 for COLMAP poses, leaving a 0.29 dB gap (18.40 vs 18.11). At 24 views it does the same: +1.40 dB for VGGT poses vs +0.15 for COLMAP poses, shrinking the gap from 1.78 to 0.53 dB (22.25 vs 21.72). The refined cameras barely get closer to COLMAP's (0.77° → 0.69° at 12 views, 0.64° → 0.56° at 24); they get more consistent with the reconstruction. Longer test-pose refinement adds at most 0.01 dB, and also tuning each test camera's focal length closes only about 0.1 dB (gap 1.78 → 1.67 dB fixed, 0.52 → 0.40 dB refined, seed 0), so the remaining gap comes from the reconstruction, not from how the test camera is placed.
4. **Depth priors: monocular ≥ VGGT depth > confidence-weighted VGGT depth on PSNR at the default weight λ = 0.05**, in every dataset, view count and pose source. Confidence weighting never beat uniform weights. Gains shrink with views: under VGGT poses mono gives +0.86 / +0.51 / +0.31 dB on LLFF at 3 / 6 / 9 views and +0.21 / +0.17 dB on Mip-NeRF 360 at 12 / 24 views. **Caveat: every main table uses λ = 0.05, which is below the best value we tested.** In the λ ablation (LLFF 3 views, VGGT poses, λ 0.0125 to 3.2, 3 seeds) both priors peak at λ = 0.8 (mono 18.18, VGGT depth 18.11 dB, about 0.3 dB above λ = 0.05). There the two are tied on PSNR, and VGGT depth is better on SSIM and LPIPS at every λ ≥ 0.05. So "mono is best" holds only at small λ and only on PSNR.
5. **Per scene, priors almost never hurt under honest poses with the dense VGGT start** (8 of 114 scene-level gains negative, none below −0.10 dB). Under COLMAP poses with sparse SfM points they swing both ways: up to +3.38 dB where the sparse start leaves floaters (LLFF room, horns) and down to −0.47 dB for confidence-weighted VGGT depth. Plain VGGT depth beats mono in a stable set of scenes (LLFF leaves and flower, Mip-NeRF 360 garden, kitchen and room). 15 scenes are too few to tie this to scene types. Map: Figure 4 of the [paper draft](../../paper/main.pdf).
6. **A published honest-pose baseline, InstantSplat** (MASt3R, 1,000 iterations, rerun on our splits and scored with our evaluator, seed 0), gets 18.30 dB on LLFF at 3 views. That is 0.18 dB above our best tuned-prior setting and 0.39 dB above our λ 0.05 default. It matches our plain honest runs on Mip-NeRF 360 at 12 views (17.46 vs 17.42). It falls behind at 24 views (18.42 vs 19.87 to 21.72), but that run is confounded by its short training (1,000 vs our 10,000 steps).

### Reviewer checks: second pose estimator, depth-prior weight, InstantSplat

Run on 27 Dec 2026 (290 runs, rented 8× RTX 4090). Full tables and reading: [results page](../results/2026-12-27_reviewer_da3_lambda.md).

![Cost of honest poses, VGGT vs Depth Anything 3](../results/figures/pose_cost_vggt_vs_da3.png)

![Depth-prior weight ablation](../results/figures/lambda_llff_3v.png)

| Method (seed 0 unless noted) | LLFF 3v (8 scenes) | Mip-NeRF 360 12v | Mip-NeRF 360 24v |
|---|---|---|---|
| InstantSplat (published pose-free pipeline, 1,000 iterations) | **18.30** | 17.46 | 18.42 |
| Ours: DA3 poses + init, no prior | 16.58 | 17.21 | 19.87 |
| Ours: VGGT poses + init, mono prior, λ 0.05 / 0.8 | 17.91 / 18.12 | 17.66 (λ 0.05, 3 seeds) | 20.50 (λ 0.05, 3 seeds) |
| Ours: VGGT poses, training poses refined, no prior (3 seeds) | 17.40 | **18.11** | 21.72 |
| COLMAP poses (leaky), SfM init, no prior (3 seeds) | 15.89 | 18.07 | **22.53** |

PSNR in dB, test poses refined. Published COLMAP-protocol methods (DNGaussian, FSGS, CoR-GS) are cited, not rerun, in [REVIEWER_EXPERIMENTS.md](../REVIEWER_EXPERIMENTS.md#3-published-baselines).

### Cost of honest poses across view counts

![Cost of honest poses across datasets and view counts](../results/figures/pose_cost_vs_views.png)

| Dataset | Views | COLMAP poses, VGGT init | VGGT poses, VGGT init | Cost, test poses refined | Cost, not refined | VGGT rotation error (mean) |
|---|---|---|---|---|---|---|
| LLFF | 3 | 16.80 | 17.17 | −0.37 | +0.60 | 0.20° |
| LLFF | 6 | 20.67 | 20.04 | +0.63 | +2.33 | 0.25° |
| LLFF | 9 | 22.54 | 21.61 | +0.93 | +2.93 | 0.23° |
| Mip-NeRF 360 | 12 | 18.30 | 17.42 | +0.88 | +2.27 | 0.77° |
| Mip-NeRF 360 | 24 | 22.15 | 20.33 | +1.82 | +4.72 | 0.65° |

PSNR, no depth prior, mean over scenes and 3 seeds.

### Training-pose refinement (Mip-NeRF 360, 12 and 24 views)

| Setting | Depth prior | Training poses fixed | Training poses refined | Gain | Rotation error vs COLMAP, fixed → refined |
|---|---|---|---|---|---|
| COLMAP poses, VGGT init | none | 18.31 | 18.40 | +0.09 | 0 → 0.12° |
| COLMAP poses, VGGT init | mono | 18.54 | 18.63 | +0.09 | 0 → 0.11° |
| VGGT poses, VGGT init | none | 17.44 | 18.11 | +0.67 | 0.77° → 0.69° |
| VGGT poses, VGGT init | mono | 17.65 | 18.34 | +0.69 | 0.77° → 0.69° |
| **24 views:** COLMAP poses, VGGT init | none | 22.10 | 22.25 | +0.15 | 0 → 0.09° |
| **24 views:** VGGT poses, VGGT init | none | 20.32 | 21.72 | +1.40 | 0.64° → 0.56° |

On LLFF at 3 views refinement helps both pose sources about equally (+0.32 to +0.40 dB), so there it is a general gain rather than a pose fix. Learning rate 1e-4; 10× that is worse on Mip-NeRF 360 (17.79). Full table: [results page](../results/2026-12-24_poseopt_and_views.md#training-pose-refinement-part-a).

<p>
<img src="../results/figures/mipnerf360_12v_poseopt_poseopt.png" width="49%" alt="Mip-NeRF 360 12 views: training poses fixed vs refined">
<img src="../results/figures/poseopt_mipnerf360_24v_poseopt.png" width="49%" alt="Mip-NeRF 360 24 views: training poses fixed vs refined">
<img src="../results/figures/llff_3v_poseopt_poseopt.png" width="49%" alt="LLFF 3 views: training poses fixed vs refined">
</p>

### More views: LLFF 6 / 9 and Mip-NeRF 360 24 (PSNR)

| Poses | Depth prior | LLFF 6v | LLFF 9v | Mip-NeRF 360 24v |
|---|---|---|---|---|
| COLMAP (SfM init) | none | 20.19 ± 0.19 | 22.13 ± 0.22 | 22.53 ± 0.04 |
| COLMAP (SfM init) | mono | **21.45 ± 0.08** | **23.02 ± 0.05** | **22.97 ± 0.03** |
| COLMAP (SfM init) | vggt_conf | 20.58 ± 0.01 | 22.25 ± 0.08 | 22.82 ± 0.07 |
| VGGT | none | 20.04 ± 0.07 | 21.61 ± 0.07 | 20.33 ± 0.05 |
| VGGT | mono | 20.55 ± 0.04 | 21.92 ± 0.02 | 20.50 ± 0.04 |
| VGGT | vggt | 20.47 ± 0.03 | 21.78 ± 0.01 | 20.46 ± 0.02 |
| VGGT | vggt_conf | 20.16 ± 0.03 | 21.69 ± 0.03 | 20.35 ± 0.04 |

SSIM, LPIPS and the matched-initialisation tables are on the [results page](../results/2026-12-24_poseopt_and_views.md). At Mip-NeRF 360 24 views the VGGT point cloud no longer helps COLMAP poses (22.15 vs 22.53 with SfM init).

### LLFF baseline: plain 3DGS, COLMAP poses, no prior (Milestone B, Kaggle T4)

| Views | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| 3 | 15.53 ± 0.20 | 0.465 ± 0.004 | 0.420 ± 0.005 |
| 6 | 20.11 ± 0.19 | 0.678 ± 0.006 | 0.265 ± 0.005 |
| 9 | 22.07 ± 0.16 | 0.761 ± 0.004 | 0.213 ± 0.004 |

8 scenes × 3 seeds per row.

### LLFF, 3 views: pose source × depth prior (Milestone C)

| Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| COLMAP | none | 15.89 ± 0.10 | 0.480 ± 0.003 | 0.410 ± 0.003 |
| COLMAP | mono | 17.20 ± 0.07 | 0.543 ± 0.005 | 0.364 ± 0.005 |
| COLMAP | vggt_conf | 16.50 ± 0.10 | 0.517 ± 0.008 | 0.383 ± 0.007 |
| VGGT | none | 17.17 ± 0.05 | 0.578 ± 0.001 | 0.318 ± 0.001 |
| VGGT | mono | **17.85 ± 0.04** | 0.596 ± 0.001 | 0.304 ± 0.001 |
| VGGT | vggt | 17.71 ± 0.04 | **0.604 ± 0.001** | **0.298 ± 0.001** |
| VGGT | vggt_conf | 17.37 ± 0.04 | 0.589 ± 0.001 | 0.309 ± 0.001 |

(COLMAP poses start from SfM points, VGGT poses from the VGGT point cloud. The COLMAP + VGGT-depth cell was not run.)

### Pose source vs initialisation vs test-pose refinement (no depth prior)

| Setting | LLFF 3 views, refined | LLFF 3 views, not refined | Mip-NeRF 360 12 views, refined | Mip-NeRF 360 12 views, not refined |
|---|---|---|---|---|
| COLMAP poses, SfM init | 15.89 | 15.79 | 18.07 | 18.03 |
| COLMAP poses, VGGT init | 16.80 | 16.67 | 18.30 | 18.23 |
| VGGT poses, VGGT init | 17.17 | 16.07 | 17.42 | 15.96 |

PSNR, mean over 8 LLFF / 7 Mip-NeRF 360 scenes and 3 seeds.

<p>
<img src="../results/figures/llff_3v_controls.png" width="49%" alt="LLFF 3 views: pose source vs initialisation vs test-pose refinement">
<img src="../results/figures/mipnerf360_12v_controls.png" width="49%" alt="Mip-NeRF 360 12 views: pose source vs initialisation vs test-pose refinement">
</p>

### Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Setting | Depth prior | LLFF 3v PSNR | Δ vs no prior | Mip-NeRF 360 12v PSNR | Δ vs no prior |
|---|---|---|---|---|---|
| COLMAP poses, VGGT init | none | 16.80 ± 0.06 | — | 18.30 ± 0.04 | — |
| COLMAP poses, VGGT init | mono | 17.77 ± 0.01 | +0.96 | 18.53 ± 0.04 | +0.23 |
| COLMAP poses, VGGT init | vggt | 17.53 ± 0.06 | +0.73 | 18.44 ± 0.02 | +0.14 |
| COLMAP poses, VGGT init | vggt_conf | 17.25 ± 0.08 | +0.45 | 18.32 ± 0.01 | +0.02 |
| VGGT poses, VGGT init | none | 17.17 ± 0.05 | — | 17.42 ± 0.01 | — |
| VGGT poses, VGGT init | mono | 17.85 ± 0.04 | +0.67 | 17.66 ± 0.02 | +0.24 |
| VGGT poses, VGGT init | vggt | 17.71 ± 0.04 | +0.54 | 17.51 ± 0.03 | +0.09 |
| VGGT poses, VGGT init | vggt_conf | 17.37 ± 0.04 | +0.19 | 17.45 ± 0.03 | +0.03 |

<p>
<img src="../results/figures/llff_3v_priors_psnr.png" width="49%" alt="LLFF 3 views: PSNR per depth prior">
<img src="../results/figures/mipnerf360_12v_priors_psnr.png" width="49%" alt="Mip-NeRF 360 12 views: PSNR per depth prior">
</p>

### Mip-NeRF 360, 12 views: pose source × depth prior

| Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| COLMAP | none | 18.07 ± 0.04 | 0.510 ± 0.001 | 0.399 ± 0.002 |
| COLMAP | mono | **18.44 ± 0.10** | **0.525 ± 0.001** | **0.387 ± 0.001** |
| COLMAP | vggt_conf | 18.29 ± 0.04 | 0.523 ± 0.001 | 0.390 ± 0.001 |
| VGGT | none | 17.42 ± 0.01 | 0.428 ± 0.001 | 0.424 ± 0.000 |
| VGGT | mono | 17.66 ± 0.02 | 0.436 ± 0.000 | 0.417 ± 0.001 |
| VGGT | vggt | 17.51 ± 0.03 | 0.436 ± 0.001 | 0.415 ± 0.001 |
| VGGT | vggt_conf | 17.45 ± 0.03 | 0.434 ± 0.001 | 0.417 ± 0.001 |

7 scenes (bicycle, bonsai, counter, garden, kitchen, room, stump) × 3 seeds. Every 8th image is held out for testing.

### How accurate are the honest poses?

Mean rotation error of VGGT's training poses against full-view COLMAP:

| Dataset | Views | Range over scenes | Worst scene |
|---|---|---|---|
| LLFF | 3 | 0.04° to 0.33° | leaves, orchids (0.33°) |
| LLFF | 6 | 0.04° to 0.84° | orchids (0.84°) |
| LLFF | 9 | 0.06° to 0.64° | orchids (0.64°) |
| Mip-NeRF 360 | 12 | 0.30° to 1.44° | stump (1.44°) |
| Mip-NeRF 360 | 24 | 0.31° to 0.85° | room (0.85°) |

<p>
<img src="../results/figures/llff_3v_pose_error.png" width="49%" alt="LLFF 3 views: VGGT rotation error per scene">
<img src="../results/figures/mipnerf360_12v_pose_error.png" width="49%" alt="Mip-NeRF 360 12 views: VGGT rotation error per scene">
</p>

### Render comparisons

One held-out test view, seed 0. Rows: COLMAP poses + SfM init, COLMAP poses + VGGT init, VGGT poses + VGGT init. Columns: ground truth, then each depth prior, with the rendered inverse depth underneath and that image's PSNR in the label. With the same VGGT initialisation, the VGGT-pose renders are softer (bicycle: 16.46 dB vs 18.01 dB with COLMAP poses, no prior). The other five scenes are on the [Mip-NeRF 360 page](../results/2026-12-24_mipnerf360_12views.md#render-comparisons).

![Mip-NeRF 360 bicycle, 12 views: renders per pose source and depth prior](../results/figures/mipnerf360_12v_bicycle_renders.jpg)

![Mip-NeRF 360 stump, 12 views: renders per pose source and depth prior](../results/figures/mipnerf360_12v_stump_renders.jpg)

### Render comparisons at more views

Mip-NeRF 360 garden at 24 views: the VGGT-pose renders (bottom row) look as sharp as the COLMAP-pose ones but score about 2.2 dB lower (25.05 vs 27.24 dB), so the cost is spread as small errors rather than visible blur. It is not test-camera misregistration: tuning each test camera's pose and focal length closes only about 0.1 dB of the gap (27 Dec check). LLFF horns at 9 views: mono depth removes COLMAP-init floaters (20.19 → 22.59 dB). All 23 scenes are on the [results page](../results/2026-12-24_poseopt_and_views.md#render-comparisons).

![Mip-NeRF 360 garden, 24 views](../results/figures/mipnerf360_24v_garden_renders.jpg)

![LLFF horns, 9 views](../results/figures/llff_9v_horns_renders.jpg)

### Still to run

Nothing essential. All planned GPU runs, including the reviewer checks, are done. The 27 Dec check found that test-camera misregistration (pose and focal) explains only about 0.1 dB of the honest-pose gap at Mip-NeRF 360 24 views, so the gap reflects the reconstruction itself. Not run, and stated as limitations: DTU geometry accuracy, the λ sweep beyond LLFF 3 views, and InstantSplat with longer training at 24 views.

### Sandbox check (not a result)

![Sandbox check on a synthetic scene](assets/sandbox_check.png)

This figure comes from `scripts/demo_synthetic.py`, which runs both protocols on a small synthetic scene using a CPU reference rasteriser. The "estimated" poses and depth there are simulated by perturbing the ground truth. It shows that the pipeline runs from 3 views to held-out renders and depth in both protocols. It says nothing about how the methods rank on real data.

