# 3D scene reconstruction from few images

**An honest-protocol study of few-view 3D Gaussian Splatting.** Suppose the camera poses come only from the few
input photos (3 to 9 on LLFF and DTU, 12 or 24 on Mip-NeRF 360), not from COLMAP run on every photo of the
scene. How much of the published quality survives? Which evaluation choices hide the difference? And which depth
prior actually helps?

> **Status (28 Dec 2026).** About 4,100 GPU training runs on real data. The 28 Dec pre-ICCV run added:
> a third dataset with ground-truth geometry (DTU), a second reconstruction method (FSGS), a feed-forward
> baseline (AnySplat), controlled pose noise, a split-image audit of test-pose refinement, a confidence-weighting
> test and an honest baseline recipe; later the same day, 3 DTU seeds, a λ sweep at Mip-NeRF 360, 48 views,
> MASt3R as a third pose estimator and InstantSplat at 10k iterations.
> **Main result:** the cost of honest (feed-forward) poses grows with the number of views on all three datasets,
> for both methods, in image metrics and in geometry. SfM on the training photos alone avoids most of it where it
> works, but fails to register most Mip-NeRF 360 scenes. The usual evaluation choices hide most of it.
> Nothing here claims to beat another method.
> Detailed results: [docs/results/2026-12-28_iccv_runs.md](docs/results/2026-12-28_iccv_runs.md).

<p>
<img src="docs/results/figures/iccv/llff_fern_9v_flythrough.gif" width="100%" alt="LLFF fern, 9 views: fly-through, COLMAP poses (leaky) vs VGGT poses (honest)">
</p>

*LLFF fern, 9 training views, rendered along a path through the test cameras. Left: COLMAP poses from all
photos (leaky). Right: VGGT poses from the 9 photos only (honest). Both start from the same VGGT point cloud.*

---

## Key findings

1. **The cost of honest poses grows with the number of views.**
   - PSNR cost (COLMAP poses minus VGGT poses, same VGGT init, test poses refined):
     - LLFF 3 / 6 / 9 views: −0.36 / +0.59 / +0.84 dB.
     - Mip-NeRF 360 12 / 24 / 48 views: +0.88 / +1.86 / +3.06 dB (48 views: seed 0; grows in 7 of 7 scenes).
     - DTU 3 / 6 / 9 views: −0.59 / +0.76 / +1.95 dB.
   - FSGS shows the same pattern, and so does DTU geometry: Chamfer cost +0.25 / +0.33 / +0.50 mm (3 seeds).
   - A second and a third pose estimator (Depth Anything 3, MASt3R) show the same growth with views.
   - This is the cost of **feed-forward** pose estimators. COLMAP run on the training photos alone, where it
     registers every view, costs only 0.1–0.6 dB (Mip-NeRF 360 48 views: 0.46 vs VGGT's 3.10 dB). But it
     registered only 2 of 7 Mip-NeRF 360 scenes even at 48 views (1 of 7 at 12 and 24), and 7–8 of 8 on LLFF.
     Caveat: the reference and test cameras also come from COLMAP, which may favour it.
2. **Evaluation choices hide most of that cost.**
   - Without test-pose refinement the cost is 2 to 3 times larger.
   - With it, part of the gain is image fitting. On the unseen half of each test image (the NeRF-W split
     protocol), VGGT keeps only 42–87 % of its refinement gain.
   - The apparent 3-view win of honest poses on LLFF disappears on the unseen half and with FSGS (it holds on
     DTU).
3. **Image metrics and geometry disagree.**
   - On DTU, the monocular depth prior adds 2–4 dB of PSNR but makes the geometry worse (all settings and 3 seeds;
     8–12 of 13 scans).
   - FSGS beats our 3DGS in PSNR but has worse geometry.
   - At 3 views, VGGT poses win in PSNR but lose in Chamfer.
4. **VGGT's pose errors cost far less than random errors of the same size.**
   - At LLFF 9 views: −0.84 dB for VGGT's 0.23° vs −2.82 dB for random 0.3°.
   - A correlated-noise control shows that a shared focal error is almost free. But agreement between cameras
     does not explain the rotation and translation part.
   - Pose-geometry consistency is rejected too. The cost follows image-space error better than degrees, but
     the question stays open (see [Open question](#open-question)).
5. **Training-pose refinement removes most of what remains.** At Mip-NeRF 360 24 views the gap shrinks from 1.78
   to 0.53 dB (48 views: 3.06 to 0.97, so it still grows). On DTU, with refinement for both pose sources, VGGT is ahead in PSNR (+0.30 to +0.67 dB, 3 seeds) but behind
   in Chamfer at every view count. An honest recipe fixed before the run (VGGT poses + init, training-pose refinement, VGGT depth)
   matches or beats the usual leaky protocol in 7 of 8 settings and has the best DTU geometry.
6. **Depth priors.**
   - Monocular and multi-view (VGGT) depth tie on PSNR once the weight is tuned. VGGT depth is better on SSIM
     and LPIPS.
   - Weighting VGGT depth by its own confidence hurts. A diagnostic (inverted and shuffled weights) supports
     the explanation: confidence is high where views already overlap.
7. **Baselines.**
   - InstantSplat, rerun on our splits, is 0.2 dB above our best tuned 3-view LLFF setting at its default
     1,000 iterations. At 10,000 iterations it gets worse everywhere (Mip-NeRF 360 24 views 18.42 → 15.71 dB).
   - AnySplat (feed-forward, pose-free) is below the honest 3DGS pipeline in every setting and does not
     improve with more views.

## Pictures

Each panel shows ground truth, then COLMAP poses + VGGT init (leaky), then VGGT poses + VGGT init (honest), with
rendered inverse depth underneath. The scenes were chosen by a rule fixed before looking: the median-gap and the
largest-gap scene per dataset. DTU PSNR is the object-masked score. All 18 panels and the captions:
[results page](docs/results/2026-12-28_iccv_runs.md#visual-examples).

<p>
<img src="docs/results/figures/iccv/mipnerf360_stump_24v.jpg" width="49%" alt="Mip-NeRF 360 stump, 24 views">
<img src="docs/results/figures/iccv/dtu_scan55_9v.jpg" width="49%" alt="DTU scan55, 9 views">
</p>

![Mip-NeRF 360 garden, 24 views: exact poses vs 0.3 and 1 degree rotation noise](docs/results/figures/iccv/noise_mipnerf360_garden_24v.jpg)

*Mip-NeRF 360 garden, 24 views: exact COLMAP poses vs 0.3° and 1° of random rotation error per camera.*

## The problem

Give 3D Gaussian Splatting (3DGS) 100 photos of a room and it renders new views that look like photographs.
Give it 3 photos and it falls apart. Few-view papers add a **depth prior** to fill the gap. But almost all of
them get their camera poses by running COLMAP on **all** the photos of the scene (often 20 to 300) and then
keep only 3. Geometry from the held-out photos leaks into the poses and usually into the initial point cloud.
We call this the **leaky protocol**.

The **honest protocol** estimates poses, intrinsics and the initial points from the training views alone, with
a multi-view foundation model (VGGT). Test cameras are mapped into that frame with a Sim(3) fitted on the
training cameras, then refined photometrically with the Gaussians frozen. Scores before and after that
refinement are both stored, and on the held-out half of each test image as well.

```mermaid
flowchart LR
    A[3 to 24 input photos] --> B{Pose source}
    B -->|leaky: COLMAP on ALL photos| C[poses + SfM points]
    B -->|honest: VGGT on the input photos only| D[poses + depth + confidence]
    C --> E[3D Gaussian Splatting<br/>per-scene optimisation]
    D --> E
    P{Depth prior} -->|none / monocular / multi-view| E
    E --> F[Render held-out views]
    F --> G[PSNR / SSIM / LPIPS, Chamfer on DTU<br/>refined and unrefined test poses]
```

## Datasets

| Dataset | Scenes | Setting used |
|---|---|---|
| **LLFF** (Mildenhall et al., 2019) | 8 forward-facing scenes | 3, 6 and 9 training views, 1/8 resolution |
| **Mip-NeRF 360** (Barron et al., 2022) | 7 unbounded 360° scenes | 12 and 24 training views, 1/8 resolution |
| **DTU** (Jensen et al., 2014) | the 15 RegNeRF test scans | 3, 6 and 9 views, object-masked image metrics, Chamfer with the official ground truth and the DTUeval protocol (13 scans: two plane files are missing from the official archive) |
| Synthetic (in this repo) | one generated scene | tests only, never reported |

## Results pages

The README keeps only the summary. Every number above comes from these pages:

| Page | What is on it |
|---|---|
| [2026-12-28 pre-ICCV runs](docs/results/2026-12-28_iccv_runs.md) | DTU image + geometry, FSGS, AnySplat, pose noise and correlated control, split-image audit, confidence diagnostic, honest recipe, seeds, panels, and **the list of earlier claims that changed** |
| [2026-12-27 reviewer checks](docs/results/2026-12-27_reviewer_da3_lambda.md) | Depth Anything 3 as a second pose estimator, depth-prior weight (λ) ablation, InstantSplat |
| [2026-12-27 Mip-NeRF 360, 24 views](docs/results/2026-12-27_mipnerf360_24v_poseopt.md) | training-pose refinement at 24 views, test-camera misregistration check |
| [2026-12-24 more views](docs/results/2026-12-24_poseopt_and_views.md) | LLFF 6/9 and Mip-NeRF 360 24 views, all priors; training-pose refinement |
| [2026-12-24 Mip-NeRF 360, 12 views](docs/results/2026-12-24_mipnerf360_12views.md) | pose source × depth prior, renders |
| [2026-12-23 LLFF, 3 views](docs/results/2026-12-23_milestone_c_llff_3views.md) · [baseline](docs/results/2026-12-23_milestone_b_llff.md) | the first grid and the plain-3DGS baseline |
| [README results as of 27 Dec](docs/results/README_results_2026-12-27.md) | the previous, longer results section (partly superseded) |
| [Protocol flips](docs/results/protocol_flips.md) | 46 paired comparisons, 14 of which change sign with one protocol choice |

The plan for the 28 Dec run was fixed before it ran, including what would count against each claim. It is in
[docs/ICCV_EXPERIMENTS.md](docs/ICCV_EXPERIMENTS.md).

### Open question

Why do VGGT's real pose errors cost so much less than random ones of the same size? Two explanations were
tested and **rejected** with criteria fixed in advance:
- errors that agree across cameras (true only for a shared focal error);
- pose-geometry consistency: making the init agree with the noisy cameras leaves the cost unchanged.

A post-hoc, exploratory check finds that the cost follows image-space (epipolar) error much better than
degrees. That explains part of VGGT's advantage on LLFF, but not all of it, and not on Mip-NeRF 360
([details](docs/results/2026-12-28_iccv_runs.md#post-hoc-does-image-space-error-predict-the-cost)).

## How this differs from existing work

| Work | Poses for training | Prior | What this project adds |
|---|---|---|---|
| 3DGS (Kerbl et al., 2023) | full-view COLMAP | none | The baseline, in both protocols |
| FSGS, SparseGS, DNGaussian (2024) | full-view COLMAP | monocular depth | FSGS rerun under honest poses: the same view-count trend |
| InstantSplat, CF-3DGS (2024) | estimated from the input views | DUSt3R geometry / none | The same honest idea. They propose a pipeline; we measure what the protocol changes |
| SPARF (2023), SPARS3R (2025) | various | various | They refine test poses for every method they compare; we measure how much that refinement hides |
| AnySplat (2025) | none (feed-forward) | learned | Rerun under our protocol: below per-scene optimisation everywhere, flat with views |

## Running it

Check the install on a CPU (about 4 minutes, no data needed):

```bash
pip install -e ".[dev]"
python -m pytest
python scripts/demo_synthetic.py
```

Real experiments need an NVIDIA GPU. Commands for Kaggle and Colab are in
[docs/RUNNING_ON_GPU.md](docs/RUNNING_ON_GPU.md). The whole 28 Dec study runs from one script on a rented
8-GPU machine ([docs/RENTED_GPU_ICCV.md](docs/RENTED_GPU_ICCV.md)). One run:

```bash
python scripts/train.py --dataset llff --scenes fern --n-views 3 --pose-source vggt --depth-prior vggt
```

Every option of `ExperimentConfig` (`fewview3d/experiment.py`) is a command-line flag.

## What is verified, and how

- **CPU tests** (about 110, run by GitHub Actions) cover:
  - splits and the COLMAP reader;
  - Sim(3) and SE(3) maths;
  - the depth losses;
  - a reference rasteriser with gradients;
  - both protocols end to end, with the leak guards;
  - pose perturbation;
  - DTU Chamfer (checked for exact equality against an unbounded reference);
  - the FSGS, AnySplat and InstantSplat adapters;
  - the aggregation tables, built on real result files.
- **On GPU:**
  - Full-view LLFF fern gives 25.74 dB, and plain 3DGS at 3 LLFF views gives 15.53 dB (DNGaussian reports
    15.52).
  - AnySplat's Gaussians rendered by our renderer match AnySplat's own decoder to 126 dB.
  - VGGT's training poses are checked against full-view COLMAP for every scene.
- **Problems found and fixed along the way** (a gsplat opacity-reset bug, no gradient for the intrinsics in
  gsplat, a background mismatch with AnySplat, and more) are in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md)
  and on the results pages.

## Repository layout

```
fewview3d/   library: splits, COLMAP loading, geometry, losses, rendering, experiment (protocols, training,
             evaluation), priors (VGGT, Depth Anything V2/3), DTU geometry, FSGS / AnySplat / InstantSplat
             adapters, aggregation
scripts/     command-line tools (splits, priors, train, sweeps, aggregate, figures, visuals, geometry scoring)
             and the one-paste rented-GPU scripts (run_all_*.sh, iccv_runs.py)
tests/       CPU tests, run by GitHub Actions
docs/        guides, plans (ICCV_EXPERIMENTS.md, REVIEWER_EXPERIMENTS.md), research log, results/
paper/       LaTeX source of the paper draft
```

## References

- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023
- Ye et al., *gsplat*, 2024
- Mildenhall et al., *Local Light Field Fusion*, SIGGRAPH 2019 (LLFF)
- Barron et al., *Mip-NeRF 360*, CVPR 2022
- Jensen et al., *Large Scale Multi-view Stereopsis Evaluation*, CVPR 2014 (DTU)
- Niemeyer et al., *RegNeRF*, CVPR 2022 (few-view split protocol)
- Martin-Brualla et al., *NeRF in the Wild*, CVPR 2021 (split-image evaluation)
- Zhu et al., *FSGS*, ECCV 2024; Li et al., *DNGaussian*, CVPR 2024; Xiong et al., *SparseGS*, 2023
- Fan et al., *InstantSplat*, 2024; Fu et al., *COLMAP-Free 3D Gaussian Splatting*, CVPR 2024
- Wang et al., *DUSt3R*, CVPR 2024; Wang et al., *VGGT*, CVPR 2025
- Yang et al., *Depth Anything V2*, NeurIPS 2024; *Depth Anything 3*, arXiv 2511.10647
- Jiang et al., *AnySplat*, arXiv 2505.23716

Model licences: the original VGGT-1B checkpoint is for non-commercial use. Check each model's and dataset's
terms before redistributing outputs.
