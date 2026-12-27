# Mip-NeRF 360, 24 views: refining the training poses, and a misregistration check (27 Dec 2026)

84 runs on a rented GPU.ai 8× RTX 4090: 7 scenes × 3 seeds × {VGGT poses, COLMAP poses with the VGGT start} × {training poses fixed, refined during optimisation}, no depth prior, 10k steps. All 84 finished without errors. Afterwards every saved run was re-scored with longer test-pose refinement. Raw tables: [RESULTS.md](raw/poseopt_mipnerf360_24v_RESULTS.md), [REEVAL.md](raw/reeval_mipnerf360_24v_REEVAL.md) (first re-score; its focal column is invalid), [corrected focal REEVAL.md](raw/reeval_focal_seed0_REEVAL.md) and [per-image focal data](raw/focal_reeval_seed0/).

## Training-pose refinement closes most of the gap at 24 views

PSNR, mean over 7 scenes and 3 seeds; in brackets without test-pose refinement.

| Setting | Training poses fixed | Training poses refined | Gain |
|---|---|---|---|
| COLMAP poses, VGGT init | 22.10 (22.05) | 22.25 (21.71) | +0.15 |
| VGGT poses, VGGT init | 20.32 (17.34) | 21.72 (18.07) | +1.40 |
| **Gap** | **1.78** | **0.53** | |

![Training poses fixed vs refined, Mip-NeRF 360 24 views](figures/poseopt_mipnerf360_24v_poseopt.png)

- Refinement removes about 70% of the honest-pose cost at 24 views (1.78 → 0.53 dB), more than at 12 views (0.87 → 0.29 dB, also about 67%).
- As at 12 views, the refined VGGT cameras barely move towards COLMAP's: mean rotation error 0.64° → 0.56°. They become consistent with the reconstruction rather than with COLMAP.
- Seed spread is small: ±0.03 dB on the fixed-pose cells.
- The fixed-pose numbers reproduce the 24 Dec session (22.10 vs 22.15, and 20.32 vs 20.33).
- Without test-pose refinement, refined COLMAP training poses score lower (21.71 vs 22.05). Moving the training cameras moves the reconstruction's frame away from the COLMAP test cameras, so the test cameras need refinement to line up again.

Per scene (PSNR, test poses refined, mean of 3 seeds):

| Scene | COLMAP fixed | COLMAP refined | VGGT fixed | VGGT refined | Gap fixed | Gap refined |
|---|---|---|---|---|---|---|
| bicycle | 20.90 | 21.32 | 18.72 | 20.71 | 2.18 | 0.61 |
| bonsai | 19.99 | 20.29 | 19.56 | 21.07 | 0.43 | −0.78 |
| counter | 22.42 | 22.55 | 20.94 | 22.31 | 1.48 | 0.23 |
| garden | 23.23 | 23.45 | 21.45 | 22.82 | 1.78 | 0.63 |
| kitchen | 21.63 | 21.29 | 19.62 | 20.33 | 2.01 | 0.95 |
| room | 24.23 | 24.25 | 22.05 | 23.29 | 2.18 | 0.96 |
| stump | 22.33 | 22.62 | 19.85 | 21.47 | 2.47 | 1.16 |

Refinement helps VGGT poses in every scene (+1.2 to +2.0 dB). On bonsai, refined VGGT poses beat refined COLMAP poses. Kitchen is the one scene where refinement lowers COLMAP poses (−0.34 dB).

VGGT pose error at 24 views (rotation °, centre error relative to camera spread): bicycle 0.40/0.011, bonsai 0.78/0.019, counter 0.73/0.010, garden 0.31/0.008, kitchen 0.63/0.012, room 0.85/0.016, stump 0.82/0.019.

## Longer test-pose refinement

| Run (3 seeds × 7 scenes) | No test-pose refinement | Standard (200 steps) | Long (600 steps) |
|---|---|---|---|
| COLMAP poses, VGGT init | 22.05 | 22.10 | 22.10 |
| COLMAP poses, VGGT init, training poses refined | 21.71 | 22.25 | 22.26 |
| VGGT poses | 17.34 | 20.32 | 20.32 |
| VGGT poses, training poses refined | 18.07 | 21.72 | 21.73 |

Refining test poses 3× longer adds at most 0.01 dB. The standard 200 steps already converge, so the remaining gap is not under-refined test cameras.

## Focal-length check: test-camera misregistration explains about 0.1 dB

The test cameras use COLMAP's geometry with VGGT's mean focal length. VGGT's focal differs from COLMAP's by 2.2% on average. To see how much this costs, each test camera was re-scored with its focal length tuned along with its pose: seed 0, 28 runs, 300 steps.

The first attempt was invalid. Its focal scale was exactly 1.0000 everywhere, because gsplat 1.5.3 returns no gradient for the intrinsics K, and the CPU reference rasteriser used by the tests does differentiate K. The fix tunes the focal through the view matrix, diag(f, f, 1, 1) @ w2c, with K fixed, which renders the same image. On the GPU a self-check recovered a known 2% focal error (0.9804) before the re-score. A test now fails if K gets no gradient.

| Run (seed 0, 7 scenes) | No test-pose refinement | Standard (200 steps) | Pose + focal (300 steps) | Mean focal scale found |
|---|---|---|---|---|
| COLMAP poses, VGGT init | 22.02 | 22.07 | 22.08 | 1.0007 |
| COLMAP poses, VGGT init, training poses refined | 21.69 | 22.23 | 22.26 | 1.0009 |
| VGGT poses | 17.31 | 20.29 | 20.41 | 1.0026 |
| VGGT poses, training poses refined | 18.03 | 21.71 | 21.86 | 1.0018 |

| Honest-pose gap (seed 0) | Standard | Pose + focal |
|---|---|---|
| Training poses fixed | 1.78 | 1.67 |
| Training poses refined | 0.52 | 0.40 |

- Tuning the focal closes about 0.1 dB of the gap in both settings. Longer pose-only refinement adds at most 0.01 dB, so this 0.1 dB comes from the focal, not from the extra steps.
- The remaining gap, 1.67 dB with fixed training poses and 0.40 dB with refined ones, comes from the reconstruction itself, not from how the test camera is placed.
- The tuned focal moves by only 0.2% to 0.3% on average, far less than VGGT's 2.2% focal error against COLMAP. The reconstruction seems to be built consistently with VGGT's focal, so the test camera does not need COLMAP's.
- The means do not hide opposite signs. In 27 of the 28 runs the mean focal scale per scene is between 1.0000 and 1.0052; the exception is 0.9992 (kitchen, COLMAP poses refined). Over all 824 test images the scale ranges from 0.959 to 1.049, and the mean absolute change is 0.46%.
- The per-scene focal scale does not follow VGGT's per-scene focal error. Bonsai has the largest focal error (6.2%) but its focal moves by only 0.4% to 0.5%. Counter has the smallest error (0.2%) and moves by less than 0.1%.
- Under VGGT poses the gain from focal tuning is largest in room (+0.26 dB with fixed training poses, +0.41 dB refined) and kitchen (+0.28 / +0.15). In every other scene it is below 0.15 dB. Under COLMAP poses it is at most 0.07 dB.

Per scene, VGGT poses (seed 0): PSNR standard → pose + focal, mean focal scale

| Scene | VGGT focal error | Fixed training poses | Refined training poses |
|---|---|---|---|
| bicycle | 1.2% | 18.75 → 18.77 (1.0014) | 20.67 → 20.71 (1.0004) |
| bonsai | 6.2% | 19.60 → 19.68 (1.0052) | 21.17 → 21.27 (1.0039) |
| counter | 0.2% | 20.91 → 20.98 (1.0006) | 22.30 → 22.42 (1.0007) |
| garden | 1.6% | 21.46 → 21.52 (1.0008) | 22.77 → 22.91 (1.0006) |
| kitchen | 1.9% | 19.42 → 19.70 (1.0031) | 20.18 → 20.33 (1.0014) |
| room | 2.6% | 22.06 → 22.32 (1.0022) | 23.38 → 23.79 (1.0024) |
| stump | 1.9% | 19.83 → 19.89 (1.0048) | 21.49 → 21.61 (1.0034) |
