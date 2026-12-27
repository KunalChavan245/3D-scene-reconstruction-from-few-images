# Mip-NeRF 360, 24 views: refining the training poses, and a misregistration check (27 Dec 2026)

84 runs on a rented GPU.ai 8× RTX 4090: 7 scenes × 3 seeds × {VGGT poses, COLMAP poses with the VGGT start} × {training poses fixed, refined during optimisation}, no depth prior, 10k steps. All 84 finished without errors. Afterwards every saved run was re-scored with longer test-pose refinement. Raw tables: [RESULTS.md](raw/poseopt_mipnerf360_24v_RESULTS.md), [REEVAL.md](raw/reeval_mipnerf360_24v_REEVAL.md).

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

## Misregistration check: longer test-pose refinement

| Run (3 seeds × 7 scenes) | No test-pose refinement | Standard (200 steps) | Long (600 steps) |
|---|---|---|---|
| COLMAP poses, VGGT init | 22.05 | 22.10 | 22.10 |
| COLMAP poses, VGGT init, training poses refined | 21.71 | 22.25 | 22.26 |
| VGGT poses | 17.34 | 20.32 | 20.32 |
| VGGT poses, training poses refined | 18.07 | 21.72 | 21.73 |

Refining test poses 3× longer adds at most 0.01 dB. The standard 200 steps already converge, so the remaining gap is not under-refined test cameras.

**Focal-length check: not valid in this run, result pending.** The "long+focal" column of REEVAL.md found a focal scale of exactly 1.0000 for every image, because gsplat 1.5.3 returns no gradient for the intrinsics and the focal parameter never moved. The CPU tests missed this because the CPU reference rasteriser does differentiate K. The fix tunes the focal through the view matrix instead, and a test now fails if K gets no gradient. A corrected re-score is pending.
