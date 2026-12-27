# Milestone C: honest poses × depth priors on LLFF, 3 views

> **Later result (2026-12-24):** the finding below that honest poses cost nothing on LLFF holds at 3 views only. At LLFF 6 and 9 views, with the same matched initialisation, honest poses cost 0.63 and 0.93 dB without a prior. See [training-pose refinement and view counts](2026-12-24_poseopt_and_views.md).
>
> **Later result (2026-12-27):** all priors here use λ_depth = 0.05. In the λ ablation both priors do best at λ = 0.8, where mono and VGGT depth tie on PSNR (18.18 vs 18.11) and VGGT depth is better on SSIM and LPIPS. See [reviewer checks](2026-12-27_reviewer_da3_lambda.md).

Run by kunal on a rented 8× RTX 4090 machine (GPU.ai), 16 sweep processes (2 per GPU), started 21:46 UTC and finished by about 22:40 UTC on 2026-12-23, with no errors in any log. Code: main after PR #6 (`52d4ed3`; later commits only change docs).
Command per process: `python scripts/run_sweep.py --dataset llff --views 3 --seeds 0 1 2 --cells vggt:none vggt:vggt_conf colmap:none colmap:none:prior colmap:vggt_conf vggt:mono colmap:mono vggt:vggt --no-save-gaussians --shard i --num-shards 16`.
192 runs: 7 main cells plus the control cell `colmap:none:prior` (COLMAP poses, VGGT point cloud as initialisation), each 8 scenes × 3 seeds. `RESULTS.md` says "168 runs" because it counts only the untagged runs; the 24 control runs appear only in the controls table. Most runs took about 3 minutes, a few 7 to 8.
All numbers below are copied from the `RESULTS.md` kunal sent back; nothing is estimated. Every run refines the test camera poses before scoring (all pose sources alike); the controls table also gives the score before refinement.

![PSNR per depth prior, by pose source and initialisation](figures/llff_3v_priors_psnr.png)

![Pose source vs initialisation vs test-pose refinement](figures/llff_3v_controls.png)

![VGGT training-pose rotation error per scene](figures/llff_3v_pose_error.png)

Charts made with `scripts/plot_results.py` from the aggregated tables ([raw copy](raw/llff_3v_RESULTS.md)); they show the same numbers as the tables below.

## Main table

Mean over the 8 scenes within each seed, then mean ± std across the 3 seeds.

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| llff | 3 | colmap | none | 15.89 ± 0.10 | 0.480 ± 0.003 | 0.410 ± 0.003 | 8 | 3 |
| llff | 3 | colmap | mono | 17.20 ± 0.07 | 0.543 ± 0.005 | 0.364 ± 0.005 | 8 | 3 |
| llff | 3 | colmap | vggt_conf | 16.50 ± 0.10 | 0.517 ± 0.008 | 0.383 ± 0.007 | 8 | 3 |
| llff | 3 | vggt | none | 17.17 ± 0.05 | 0.578 ± 0.001 | 0.318 ± 0.001 | 8 | 3 |
| llff | 3 | vggt | mono | 17.85 ± 0.04 | 0.596 ± 0.001 | 0.304 ± 0.001 | 8 | 3 |
| llff | 3 | vggt | vggt | 17.71 ± 0.04 | 0.604 ± 0.001 | 0.298 ± 0.001 | 8 | 3 |
| llff | 3 | vggt | vggt_conf | 17.37 ± 0.04 | 0.589 ± 0.001 | 0.309 ± 0.001 | 8 | 3 |

(`colmap` = poses from COLMAP on all images, the leaky protocol; `vggt` = VGGT-1B on the 3 training images only. `mono` = Depth Anything V2 Large with a Pearson loss; `vggt` prior = VGGT depth, every pixel weighted equally; `vggt_conf` = VGGT depth weighted by VGGT's confidence.)

## Pose leakage: COLMAP poses vs honest poses (test poses refined in both)

| Depth prior | PSNR COLMAP poses | PSNR honest poses | Gap |
|---|---|---|---|
| none | 15.89 | 17.17 | -1.29 |
| mono | 17.20 | 17.85 | -0.65 |
| vggt_conf | 16.50 | 17.37 | -0.87 |

## Pose leakage controls (no depth prior, 8 scenes)

| Setting | PSNR, test poses refined | PSNR, not refined |
|---|---|---|
| COLMAP poses, SfM init | 15.89 | 15.79 |
| COLMAP poses, VGGT init | 16.80 | 16.67 |
| VGGT poses, VGGT init | 17.17 | 16.07 |

## Per-scene gain of each prior (ΔPSNR vs the same poses without a prior)

| Poses | Prior | fern | flower | fortress | horns | leaves | orchids | room | trex |
|---|---|---|---|---|---|---|---|---|---|
| colmap | mono | +1.54 | +0.38 | +0.79 | +1.88 | +0.81 | +0.83 | +1.46 | +2.82 |
| colmap | vggt_conf | +0.28 | +0.32 | +0.07 | +1.30 | +0.41 | +0.66 | +0.12 | +1.75 |
| vggt | mono | +1.06 | +0.33 | +0.58 | +0.43 | +0.56 | +0.32 | +1.14 | +0.97 |
| vggt | vggt | +0.41 | +0.38 | +0.39 | +0.39 | +0.65 | +0.16 | +1.18 | +0.72 |
| vggt | vggt_conf | +0.05 | +0.12 | +0.09 | -0.02 | +0.18 | +0.00 | +0.83 | +0.31 |

The by-scene-type version of this table is in the `RESULTS.md` inside kunal's archive (`milestone_c.zip`).

## Honest pose accuracy (VGGT training poses vs full-view COLMAP)

| Scene | fern | flower | fortress | horns | leaves | orchids | room | trex |
|---|---|---|---|---|---|---|---|---|
| Rotation error (deg) | 0.09 | 0.17 | 0.18 | 0.18 | 0.33 | 0.33 | 0.04 | 0.26 |
| Centre error (rel. to camera spread) | 0.026 | 0.072 | 0.023 | 0.023 | 0.036 | 0.018 | 0.011 | 0.055 |

## Reading

- **Honest poses do not cost anything here; they gain, but mostly through initialisation.** With no prior, VGGT poses score 1.29 dB above leaky COLMAP poses. The control splits that: giving COLMAP poses the same VGGT point cloud as initialisation accounts for 0.91 dB (15.89 → 16.80), and the pose source itself for the remaining 0.37 dB (16.80 → 17.17).
- **That remaining 0.37 dB exists only after test-pose refinement.** Refinement adds about 0.1 dB under COLMAP poses but 1.10 dB under VGGT poses (16.07 → 17.17). Before refinement, VGGT poses score 0.60 dB below COLMAP poses with the same initialisation (16.07 vs 16.67). The test cameras are placed into VGGT's frame by a Sim(3) fitted on the training cameras, and refinement corrects what that alignment gets wrong; so the unrefined numbers measure alignment error as much as reconstruction quality. Why VGGT poses end up ahead after refinement is not established; one untested explanation is that VGGT's poses and points come from one model and are mutually consistent, while the VGGT points mapped into the COLMAP frame are not exactly.
- **VGGT's poses are very close to COLMAP's** on LLFF (0.04 to 0.33 degrees, centre error at most 0.072 of the camera spread). LLFF is forward-facing with small baselines; this says nothing yet about wide-baseline or 360° scenes.
- **Every prior helps, under both pose sources.** Only one of the 40 scene-level deltas is negative (horns, VGGT poses, `vggt_conf`: -0.02).
- **Monocular vs multi-view depth is a tie, depending on the metric.** Under VGGT poses, `mono` has the best PSNR (17.85 vs 17.71), the plain `vggt` prior the best SSIM (0.604 vs 0.596) and LPIPS (0.298 vs 0.304).
- **Confidence weighting hurts.** Under VGGT poses `vggt_conf` gains +0.20 dB over no prior, the plain `vggt` prior +0.54, and `vggt_conf` is behind on all three metrics. The soft weighting (`fewview3d/losses.py`, `confidence_weights`) gives zero weight to the least confident 20% of pixels and ramps up to the 80th percentile; a plausible but unchecked explanation is that low confidence falls exactly where the scene is least constrained and a prior is most useful. Room is the exception where `vggt_conf` keeps most of the gain (+0.83 vs +1.18).
- **Prior gains are smaller under VGGT poses** (mono +0.68 vs +1.31 under COLMAP poses). VGGT poses come with VGGT's dense initialisation, which already supplies much of the geometry a depth prior would add; COLMAP runs here start from sparse SfM points. The two pose rows are therefore not a clean test of whether priors matter more with honest poses.
- **Cross-check with Milestone B.** The same leaky baseline (`colmap:none`, 3 views) scored 15.53 ± 0.20 on the Kaggle T4 in Milestone B, without test-pose refinement; here it is 15.79 before and 15.89 after refinement. The 0.26 dB difference before refinement is between different GPUs (T4 vs RTX 4090), software versions (PyTorch 2.11 vs 2.13) and code (main after PR #3 vs after PR #6); its cause has not been isolated.

## Follow-up: depth priors with matched initialisation (72 runs, 2026-12-24)

Run by kunal on a second rented 8× RTX 4090 machine (GPU.ai), code at main after PR #10 plus the LPIPS-weights fix (PR #11). Cells `colmap:mono:prior`, `colmap:vggt:prior`, `colmap:vggt_conf:prior` (COLMAP poses, VGGT point cloud as initialisation, the same VGGT priors as above: the Milestone C priors were uploaded and reused), 8 scenes × 3 seeds. The first launch stalled in evaluation (all 16 processes downloading the LPIPS weights at once); after a restart, 17 runs resumed from their step checkpoints and only redid the scoring. No errors. Aggregated together with the 192 runs above; the main table, leakage tables and per-scene tables are unchanged.

| Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior |
|---|---|---|---|---|---|
| COLMAP poses, VGGT init | none | 16.80 ± 0.06 | 0.539 ± 0.001 | 0.345 ± 0.001 | — |
| COLMAP poses, VGGT init | mono | 17.77 ± 0.01 | 0.566 ± 0.001 | 0.324 ± 0.001 | +0.96 |
| COLMAP poses, VGGT init | vggt | 17.53 ± 0.06 | 0.554 ± 0.001 | 0.334 ± 0.003 | +0.73 |
| COLMAP poses, VGGT init | vggt_conf | 17.25 ± 0.08 | 0.556 ± 0.002 | 0.333 ± 0.002 | +0.45 |
| VGGT poses, VGGT init | none | 17.17 ± 0.05 | 0.578 ± 0.001 | 0.318 ± 0.001 | — |
| VGGT poses, VGGT init | mono | 17.85 ± 0.04 | 0.596 ± 0.001 | 0.304 ± 0.001 | +0.67 |
| VGGT poses, VGGT init | vggt | 17.71 ± 0.04 | 0.604 ± 0.001 | 0.298 ± 0.001 | +0.54 |
| VGGT poses, VGGT init | vggt_conf | 17.37 ± 0.04 | 0.589 ± 0.001 | 0.309 ± 0.001 | +0.19 |

(8 scenes and 3 seeds in every row; mean ± std across seeds of the 8-scene mean.)

### Reading

- **Most of the earlier "priors help more under COLMAP poses" was initialisation.** With sparse SfM init the monocular prior gained +1.31 dB under COLMAP poses; with the VGGT init it gains +0.96, against +0.67 under VGGT poses. A gap of about 0.3 dB remains (0.19 to 0.29 dB across the three priors), so priors still help somewhat more with COLMAP poses, but much less than the first comparison suggested.
- **With matched initialisation and a prior, the pose source barely matters in PSNR.** Best prior (mono): 17.77 with COLMAP poses vs 17.85 with VGGT poses, 0.08 dB. The gap is 0.37 dB without a prior and 0.12 to 0.18 dB with the VGGT priors.
- **SSIM and LPIPS still favour VGGT poses, at every prior,** by 0.030 to 0.050 SSIM and 0.020 to 0.036 LPIPS, well above the seed spread. Why is not established; the per-image results (in the archive) would show whether it is spread over all test views or concentrated in a few.
- **The prior ranking is the same under both pose sources: mono > vggt > vggt_conf in PSNR.** Under COLMAP poses mono is also best in SSIM and LPIPS; under VGGT poses the plain VGGT prior is best in SSIM and LPIPS (as above).
- **Confidence weighting hurts under both pose sources:** -0.28 dB (COLMAP poses) and -0.34 dB (VGGT poses) relative to the same VGGT depth with uniform weights. This is now the most robust prior finding on LLFF.
