# Experiments for reviewers: the smallest set that answers each gap

> **Status (27 Dec 2026): done.** All three GPU parts ran on one rented 8× RTX 4090 machine instead of Kaggle (290 runs, [RENTED_GPU_REVIEWER.md](RENTED_GPU_REVIEWER.md)). Results: [results/2026-12-27_reviewer_da3_lambda.md](results/2026-12-27_reviewer_da3_lambda.md). The plan below is kept as written; the T4 estimates were not used.

Written 2026-12-27 after an outside review of the draft. Compute is Kaggle's free T4s (about 30 GPU hours a week, 12 hours per session); no more rented GPUs. How to run them: [KAGGLE_REVIEWER_RUNS.md](KAGGLE_REVIEWER_RUNS.md).

Per-run T4 times are estimates: LLFF 3 views took about 10 minutes per run on Kaggle (Milestone C, session 1); Mip-NeRF 360 has never run on a T4, so 15 to 20 minutes (12 views) and 20 to 30 minutes (24 views) are guesses scaled from the 4090 runs. With *T4 x2* two runs go in parallel, so session time is about half the GPU time.

| # | Reviewer gap | What we run | Runs | GPU hours (T4) | Status |
|---|---|---|---|---|---|
| 1 | Leakage gap measured with one pose estimator only | Depth Anything 3 in place of VGGT, no prior, both matched-start cells, LLFF 3/9 and 360 12/24 views, seed 0 | 60 | about 16 | **done** 2026-12-27 (rented 4090s): [results](results/2026-12-27_reviewer_da3_lambda.md) |
| 2 | Mono vs VGGT depth ranking could be a λ artefact | λ_depth 0.0125 and 0.2 (around the 0.05 default), mono and VGGT depth, VGGT poses, LLFF 3 views, 3 seeds, plus a 0.05 reproduction check | 112 | about 19 | **done** 2026-12-27: [results](results/2026-12-27_reviewer_da3_lambda.md) |
| 3 | No published-baseline comparison | Cite COLMAP-protocol methods on the same split (no GPU); rerun one honest, pose-free method (InstantSplat) on our splits and score it with our evaluator | 22 (InstantSplat) | about 2 to 4 | citations below; InstantSplat **done** (22 scenes): [results](results/2026-12-27_reviewer_da3_lambda.md) |
| 4 | Render quality only, no geometry (DTU) | Not run. Stated as a limitation for the workshop version | 0 | 0 | limitation |

## 1. Second honest pose estimator: Depth Anything 3

**Choice.** Depth Anything 3 (Lin et al., arXiv:2511.10647, Nov 2025), checkpoint `depth-anything/DA3-GIANT-1.1` (1.15B parameters, about VGGT-1B's size). Like VGGT it predicts poses, intrinsics, depth and depth confidence for a set of views in one forward pass, so it drops into the same pipeline (`priors/<dataset>/<scene>/da3_<n>views.npz`); it is a different architecture (plain DINOv2 with a depth-ray head) trained by a different group. Ungated on Hugging Face; weights CC BY-NC 4.0 (research use is fine; VGGT-1B's weights are non-commercial too). `pip install` without its pinned extras works (see the guide). The `-1.1` checkpoints are the retrained ones the authors recommend.

**Why not MASt3R-SfM.** It needs a recursive clone, a compiled RoPE kernel, the ASMK retrieval package and a pairwise global alignment whose memory grows with the number of pairs (24 views = 552 pairs); CC BY-NC-SA. Much more setup risk on Kaggle for the same question. VGGT-Omega (May 2026) is gated and is a VGGT successor, so it would not show independence from VGGT.

**Cells.** `da3:none` (DA3 poses and DA3 point cloud) and `colmap:none:prior --mv-model da3` (COLMAP poses, the same DA3 point cloud moved into the COLMAP frame). Their difference is the cost of honest poses with a matched start, exactly the "Pose leakage controls" measurement made with VGGT. No depth prior (the priors question is separate, and DA3 depth is not used as a prior here).

**Why seed 0 only.** In every VGGT table the seed-to-seed spread of a scene-averaged PSNR is about 0.04 dB, while the gaps being checked are 0.4 to 1.8 dB. `--extra` adds LLFF 3 views at seeds 1 and 2 if a reviewer wants the LLFF 3-view sign (the one small gap, -0.37 dB) with seeds.

**What to compare against** (VGGT, from `docs/results/raw`, test poses refined / not refined):

| Dataset | Views | COLMAP poses, VGGT init | VGGT poses, VGGT init | Gap (refined) |
|---|---|---|---|---|
| LLFF | 3 | 16.80 / 16.67 | 17.17 / 16.07 | -0.37 |
| LLFF | 9 | 22.54 / 22.39 | 21.61 / 19.46 | +0.93 |
| Mip-NeRF 360 | 12 | 18.30 / 18.23 | 17.42 / 15.96 | +0.88 |
| Mip-NeRF 360 | 24 | 22.15 / 22.08 | 20.33 / 17.36 | +1.82 |

The claim survives if DA3 shows the same pattern: little or no cost at LLFF 3 views and a cost that grows with the number of views on Mip-NeRF 360. DA3's raw pose errors (rotation, centre) for every view count come for free and go next to VGGT's.

**CPU check done here.** The DA3 adapter was run with the small Apache-2.0 checkpoint (`DA3-SMALL`) on real LLFF data on CPU: training-pose errors against full-view COLMAP were 0.78 deg (fern, 3 views), 0.42 (fern, 9), 0.53 (horns, 3), 0.45 (horns, 9), so the pose convention and the resolution mapping are right. The giant checkpoint then ran on the rented GPU (27 Dec, all 60 runs); results in [results/2026-12-27_reviewer_da3_lambda.md](results/2026-12-27_reviewer_da3_lambda.md).

**Time.** 360 12v 14 runs x 15 to 20 min, 360 24v 14 x 20 to 30, LLFF 3v 16 x 10, LLFF 9v 16 x 12: about 16 GPU hours, one T4 x2 session.

## 2. Depth-prior weight λ

The two losses are not on the same scale: the mono prior uses a Pearson loss (bounded, scale-free), the VGGT prior an L1 on depth in VGGT's own units, both weighted by λ_depth = 0.05. A reviewer can therefore say the ranking mono > VGGT > VGGT-conf reflects that one shared λ. The smallest answer is a log-spaced sweep around 0.05 (0.0125, 0.05, 0.2: a factor of 4 each way) for the two priors whose order is in question, in the main honest setting (VGGT poses, LLFF 3 views, where priors matter most), with 3 seeds because the mono-vs-VGGT difference is small (17.85 vs 17.71, ± 0.04). The fair reading is best-λ against best-λ. VGGT-conf is left out: it is the same depth with confidence weights, and with matched init it was below plain VGGT depth at every setting.

A 0.05 reproduction check (seed 0) runs first, so old and new numbers are compared on the same hardware and the same freshly computed priors (VGGT runs in float16 on a T4 and bfloat16 on a 4090, so priors can differ slightly). If the best λ for either prior is at an end of the range, `--extra` adds 0.8.

**Time.** 16 + 32 + 64 runs x about 10 min: about 19 GPU hours, one T4 x2 session. Mip-NeRF 360 is left out: priors changed PSNR there by only +0.02 to +0.24 dB.

## 3. Published baselines

### Cite, do not rerun: methods that use COLMAP poses

Our splits are the RegNeRF/FSGS/DNGaussian protocol (every 8th image is a test view, training views evenly spaced among the rest; LLFF at 1/8 resolution, 504x378), so these numbers are on the same views. All of them assume the dataset's COLMAP poses (computed from all images), score without test-pose refinement, and add regularisers and/or a different initialisation to plain 3DGS, so they belong next to our **COLMAP poses, not refined** column, not next to the honest-pose numbers.

| Method | LLFF 3v PSNR / SSIM / LPIPS | Mip-NeRF 360 | Initialisation | Source |
|---|---|---|---|---|
| 3DGS (DNGaussian's run) | 15.52 / 0.408 / 0.405 | | random | DNGaussian, CVPR 2024, Table 1 |
| DNGaussian | 19.12 / 0.591 / 0.294 | | random | same |
| 3DGS (FSGS's run) | 17.43 / 0.522 / 0.321 | 24v, 1/8 res: 20.89 / 0.633 / 0.317 | SfM from training views | FSGS, ECCV 2024, Tables 1 and 2 |
| FSGS | 20.31 / 0.652 / 0.288 | 24v, 1/8 res: 23.70 / 0.745 / 0.220 | SfM + dense stereo from training views | same |
| 3DGS (CoR-GS's run) | 19.22 / 0.649 / 0.229 | (1/4 res, not comparable) | FSGS's fused stereo cloud | CoR-GS, ECCV 2024, Table 1 |
| CoR-GS | 20.45 / 0.712 / 0.196 | (1/4 res, not comparable) | same | same |
| Ours, plain 3DGS, COLMAP poses, SfM init (not refined) | 15.79 | 24v: 22.48 | SfM from training views | `docs/results/raw` |

Protocol differences to state in the paper: (a) they all use leaky full-view COLMAP poses, which is the point of our study; (b) the same "3DGS" baseline ranges from 15.5 to 19.2 dB across these papers depending on the initialisation, which supports our finding that initialisation is a hidden variable; (c) CoR-GS's Mip-NeRF 360 numbers are at 1/4 resolution, ours at 1/8; (d) FSGS's LLFF resolution wording is inconsistent between its text and table (check before quoting a resolution). All numbers above were read from the papers on 2026-12-27; the paper thread should check them once more against the PDFs before submission.

### Rerun: one honest, pose-free method

No published honest-pose number exists on our splits, so this one has to be run. **InstantSplat** (code Apache 2.0, uses MASt3R weights, CC BY-NC-SA) is the closest match: it starts from a multi-view model's points and poses using only the training views, jointly refines training poses and Gaussians, and evaluates with test-time pose optimisation, as we do. Its own evaluation uses Tanks and Temples and MVImgNet with a different view sampling, so its published numbers cannot be cited for our splits. Smallest set: LLFF 3v (8 scenes), Mip-NeRF 360 12v and 24v (7 + 7), seed 0 = 22 runs, each a minute or two on an A100, so roughly 2 to 4 T4 hours including MASt3R. The fair way to score it is to load its Gaussians and training cameras into our evaluator (`evaluate()` with the same Sim(3) test-camera mapping and 200-step test-pose refinement), so every number in the table is scored identically. Risk: MASt3R's pairwise alignment at 24 views may not fit a T4's 16 GB.

**Implemented** (`fewview3d/instantsplat.py`, `scripts/run_instantsplat.py`, `--part instantsplat`): our exact training images are exported (`000_<name>.png`, so its sorted order is our split's order), InstantSplat's split function is replaced so every exported image is a training view, its geometry step and 1,000-iteration joint training run with the paper's flags (`--focal_avg --co_vis_dsp --conf_aware_ranking`, `--pp_optimizer --optim_pose`), and its `point_cloud.ply` and `pose_optimized.npy` are read back and scored by our `evaluate`. A CPU test with stand-ins for its two scripts checks the wiring, and a frame test checks that a perfect reconstruction in an arbitrary similarity frame scores the same as in the COLMAP frame. Rendering uses our gsplat rasteriser rather than InstantSplat's own (both are the classic 3DGS rasteriser with the 0.3-pixel blur).

**Licences.** InstantSplat's code is Apache 2.0. It builds on Inria's `diff-gaussian-rasterization` (non-commercial research licence) and MASt3R's weights (CC BY-NC-SA 4.0). Running them for a research paper and reporting the numbers is within those terms. We do not redistribute their code or weights: the notebook clones and downloads them on Kaggle.

AnySplat (MIT licence, feed-forward, Mip-NeRF 360 reported at 16 views on its own split: 21.85 dB) is a cheaper second option, inference only; same adapter.

## 4. DTU geometry

Not run. It needs a new dataset, masks and Chamfer evaluation of an extracted surface; it would also need a mesh or depth export that 3DGS does not give directly. For a workshop paper this stays a stated limitation: the study is about novel-view synthesis protocols, and geometry accuracy is future work.
