# Reviewer runs: a second honest pose estimator (Depth Anything 3) and the depth-prior weight λ

Run 2026-12-27 on a rented 8x RTX 4090 machine (GPU.ai) with `scripts/run_all_reviewer.sh`. 172 of 172 runs finished with
no errors: part `da3` 60 runs (seed 0), part `lambda` 112 runs. A follow-up on the same machine added λ = 0.8 and 3.2
(96 runs, 268 in total), and the InstantSplat baseline then ran on all 22 of its scenes (290 results in
total; see section 3). The raw aggregate is
[raw/reviewer_da3_lambda_RESULTS.md](raw/reviewer_da3_lambda_RESULTS.md) and the DA3 pose errors are in
[raw/da3_pose_errors.txt](raw/da3_pose_errors.txt). Every number below comes from those two files or from the earlier
VGGT result pages.

## 1. Is the honest-pose cost specific to VGGT? No.

Depth Anything 3 (`depth-anything/DA3-GIANT-1.1`) estimates the training poses and the starting point cloud from the
training views only, exactly as VGGT did. The control is the same as before: COLMAP poses with the same DA3 point
cloud (`colmap:none:prior --mv-model da3`), so the only difference is the pose source. No depth prior, seed 0.

![Honest-pose cost, VGGT vs DA3](figures/pose_cost_vggt_vs_da3.png)

| Dataset | Views | COLMAP poses, DA3 init | DA3 poses, DA3 init | **DA3 gap** (unrefined) | VGGT gap (unrefined) |
|---|---|---|---|---|---|
| LLFF | 3 | 16.62 | 16.58 | **+0.04** (+0.92) | −0.37 (+0.60) |
| LLFF | 9 | 21.93 | 20.96 | **+0.97** (+2.48) | +0.93 (+2.93) |
| Mip-NeRF 360 | 12 | 18.04 | 17.21 | **+0.83** (+1.68) | +0.88 (+2.27) |
| Mip-NeRF 360 | 24 | 21.74 | 19.87 | **+1.87** (+3.38) | +1.82 (+4.72) |

PSNR in dB, test poses refined (200 steps) unless marked unrefined. The VGGT gaps are the matched-init controls from the
earlier pages (LLFF 3v from Milestone C, 3 seeds; the others from the 2026-12-24 session, 3 seeds). The DA3 rows are one
seed, but the seed spread of the scene-mean PSNR has been about 0.04 dB in every VGGT table.

What this shows:

- With the usual protocol (test poses refined), the cost of honest poses is almost the same for both estimators, and for
  both it grows with the number of views: about 0 dB at LLFF 3 views up to about 1.85 dB at Mip-NeRF 360 24 views.
- Without test-pose refinement DA3 costs less than VGGT on three of the four settings. Test-pose refinement hides that
  difference.
- DA3's training poses are more accurate than VGGT's on Mip-NeRF 360 (mean rotation error 0.54° vs 0.77° at 12 views,
  0.42° vs 0.65° at 24 views) and about the same on LLFF (0.25° vs 0.20° at 3 views, 0.24° vs 0.23° at 9 views). Even so,
  the refined gap is the same. So rotation error alone does not explain the gap. This matches the 24-view result that
  training-pose refinement removes most of the gap while the rotation error barely moves (0.64° to 0.56°).

![DA3 training-pose rotation error](figures/da3_pose_error.png)

## 2. Depth-prior weight λ_depth

LLFF, 3 views, VGGT poses and VGGT init. λ = 0.0125, 0.2, 0.8 and 3.2 with 3 seeds each; λ = 0.05 (the default used in
every other result) is a seed-0 rerun as a reproduction check.

![λ ablation](figures/lambda_llff_3v.png)

| λ_depth | Mono depth PSNR / SSIM / LPIPS | VGGT depth PSNR / SSIM / LPIPS | Mono − VGGT (PSNR) | Scene-seeds where mono wins |
|---|---|---|---|---|
| 0.0125 | 17.64 / 0.591 / 0.307 | 17.44 / 0.590 / 0.307 | +0.20 | 21 of 24 |
| 0.05 (seed 0) | 17.91 / 0.598 / 0.303 | 17.73 / 0.603 / 0.297 | +0.18 | 8 of 8 |
| 0.2 | 18.02 / 0.597 / 0.304 | 17.97 / 0.617 / 0.289 | +0.04 | 12 of 24 |
| 0.8 | **18.18** / 0.594 / 0.309 | 18.11 / **0.625** / **0.287** | +0.07 | 10 of 24 |
| 3.2 | 18.04 / 0.576 / 0.324 | 18.04 / 0.620 / 0.295 | 0.00 | 9 of 24 |

Seed std of the scene-mean PSNR is 0.01 to 0.04 dB in every row.

- **Reproduction:** the λ = 0.05 rerun (17.91 / 17.73) matches the earlier 3-seed means (17.85 / 17.71) within 0.06 dB.
- **All other tables (on this page, the earlier pages and the paper) use the default λ = 0.05, which is below the best value
  tested.** Their prior results therefore understate what a tuned prior gives.
- **Both priors peak at λ = 0.8** in PSNR (mono 18.18, VGGT depth 18.11) and drop a little at 3.2. The default 0.05 is
  about 0.3 to 0.4 dB below the peak for both, so every earlier prior result is a conservative estimate of what a tuned
  prior gives.
- **At their best weights the two priors are tied in PSNR** (0.07 dB apart at 0.8, which is about two seed stds, and mono
  wins only 10 of 24 scene-seeds there). Mono's clear lead exists only at small λ (0.20 dB, 21 of 24 wins at 0.0125).
- **VGGT depth is better on SSIM and LPIPS at every λ ≥ 0.05**, and the gap grows with λ. Mono depth's SSIM falls from
  0.598 to 0.576 between 0.05 and 3.2, while VGGT depth stays at 0.62. A strong monocular prior seems to blur structure that the
  multi-view prior keeps.
- So the earlier claim "the monocular prior is best" does not hold once λ is tuned. The fair statement is that the two
  priors are tied in PSNR at their best weights, and the multi-view prior is better in SSIM and LPIPS.
- Not measured here: ΔPSNR against no prior (the `vggt:none` cell was not rerun; the earlier 3-seed value is 17.17 dB, so a
  tuned prior adds about 1 dB at LLFF 3 views), and the λ sweep at other datasets or view counts.
- Run provenance for λ 0.8 and 3.2: for a few minutes two copies of the launch script ran at once, then one was stopped,
  and the missing runs were launched again. All 96 `results.json` files record `resumed_from_step: 0`, so each kept
  result comes from one uninterrupted 10k-step run. Training times range from 55 to 510 s (median 165 s), and the slow ones
  are from the period when the GPUs were shared.

## 3. A published honest-pose baseline: InstantSplat

InstantSplat (NVlabs, pinned commit b951567) is pose-free. MASt3R estimates the cameras and point cloud from the training
views only, and InstantSplat then optimises the Gaussians and the training poses together (1,000 iterations, the paper's
setting). We ran it on our own splits and scored it with our own evaluator: the test cameras are mapped into its frame by
the same Sim(3) alignment, and the test poses get the same 200-step refinement. Seed 0.

LLFF fern was scored in a separate rerun on the same split: in the main run, InstantSplat trained fine but our scoring
step crashed on one GPU with a gsplat "CUDA error: invalid device function". The rerun gave 19.78 dB.

**LLFF, 3 views (all 8 scenes, all seed 0):**

| Method | PSNR | SSIM | LPIPS |
|---|---|---|---|
| InstantSplat | **18.30** | 0.622 | 0.321 |
| Ours: DA3 poses + init, no prior | 16.58 | 0.522 | 0.355 |
| Ours: VGGT poses + init, mono prior, λ 0.05 (the default) | 17.91 | 0.598 | 0.303 |
| Ours: VGGT poses + init, mono prior, λ 0.8 | 18.12 | 0.594 | 0.310 |
| Ours: VGGT poses + init, VGGT depth prior, λ 0.8 | 18.06 | **0.623** | **0.287** |

**Mip-NeRF 360 (all 7 scenes):**

| Method | 12 views PSNR / SSIM / LPIPS | 24 views PSNR / SSIM / LPIPS |
|---|---|---|
| InstantSplat (seed 0) | 17.46 / 0.414 / 0.463 | 18.42 / 0.460 / 0.442 |
| Ours: DA3 poses + init, no prior (seed 0) | 17.21 / 0.410 / 0.444 | 19.87 / 0.527 / 0.356 |
| Ours: VGGT poses + init, no prior (3 seeds) | 17.42 / 0.428 / 0.424 | 20.33 / 0.567 / 0.324 |
| Ours: VGGT poses + init, mono prior (3 seeds) | 17.66 / 0.436 / 0.417 | 20.50 / 0.572 / 0.321 |
| Ours: VGGT, training poses refined, no prior (3 seeds) | 18.11 | 21.72 |
| COLMAP poses (leaky), SfM init, no prior (3 seeds) | 18.07 / 0.510 / 0.399 | 22.53 / 0.718 / 0.253 |

The ours rows on Mip-NeRF 360 come from the earlier result pages (3 seeds; the seed spread is about 0.05 dB).

What this shows:

- **LLFF 3 views:** InstantSplat is the best method by PSNR. It is 0.18 dB above our best tuned-prior setting (18.30 vs
  18.12) and 0.39 dB above our default λ 0.05 setting. Our VGGT-depth setting matches its SSIM and has better LPIPS. The
  scenes split both ways: InstantSplat is 0.6 and 1.6 dB above our best seed-0 run at any λ on fortress and horns, and 1.6
  and 0.7 dB below it on flower and leaves.
- **Mip-NeRF 360, 12 views:** InstantSplat is level with our plain honest-pose runs (17.46 vs 17.42) and below our
  training-pose-refined runs (18.11). Note that InstantSplat refines training poses too.
- **Mip-NeRF 360, 24 views:** InstantSplat falls well behind: 18.42 dB, against 19.87 to 21.72 for our honest-pose settings.
  It is below our DA3 run on 6 of 7 scenes (stump is the exception). It gains only about 1 dB going from 12 to 24 views,
  while our settings gain 2.7 to 3.6 dB. **This result is confounded by training length:** InstantSplat ran its published
  few-view setting of 1,000 iterations at every view count, while our runs train for 10,000 steps. Treat the 24-view row as
  "InstantSplat at its published setting", not as its best possible result, and not as evidence about pose cost.
- **Does this change the paper's claim?** No, but it doesn't add much support either. At 12 views InstantSplat, another
  honest-pose method, is 0.6 dB below the leaky COLMAP setting, similar to our own honest-pose runs. At 24 views the gap is
  4.1 dB, but because of the iteration count we can't attribute that gap to poses. On LLFF 3 views, where we found no
  honest-pose cost, it beats the leaky COLMAP run (15.89 dB, 8 scenes, 3 seeds) by a wide margin, as our own honest runs do.
- Per-scene numbers are in the `results.json` files of the run (rev/outputs/*/*/pose-instantsplat_*), summarised in
  [raw/reviewer_da3_lambda_RESULTS.md](raw/reviewer_da3_lambda_RESULTS.md).

Install notes for a rerun: `simple-knn` comes from the GitHub mirror (the Inria GitLab refuses clones), open3d needs
`libusb-1.0-0 libgl1 libegl1 libgomp1 libx11-6 libglib2.0-0`, and after a failed first install the submodules must be
fetched again with `--force` (see `scripts/fix_instantsplat_rented.sh`).

## Reproduce

```
python scripts/plot_pose_cost.py docs/results/raw/llff_3v_RESULTS.md docs/results/raw/llff_6v_9v_RESULTS.md \
    docs/results/raw/mipnerf360_12v_RESULTS.md docs/results/raw/mipnerf360_24v_RESULTS.md \
    docs/results/raw/reviewer_da3_lambda_RESULTS.md --compare --out docs/results/figures/pose_cost_vggt_vs_da3.png
python scripts/plot_results.py docs/results/raw/reviewer_da3_lambda_RESULTS.md --out /tmp/figs --prefix rev \
    --label "LLFF, 3 views, VGGT poses"   # rev_lambda.png, rev_pose_error_da3.png
```
