# Results

<!-- Copied verbatim from the RESULTS.md that aggregate.py wrote after the 1,164-run session (2026-12-24, GPU.ai 8x RTX 4090), from kunal's summary.zip. scripts/plot_results.py reads this file. -->

42 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 12 | vggt | mono | 17.65 ± 0.01 | 0.437 ± 0.001 | 0.417 ± 0.000 | 7 | 3 |
| mipnerf360 | 12 | vggt | none | 17.44 ± 0.00 | 0.430 ± 0.001 | 0.422 ± 0.000 | 7 | 3 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | PSNR COLMAP poses | PSNR honest poses | Gap |
|---|---|---|---|---|---|

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 12 | COLMAP poses, VGGT init | none | 18.31 ± 0.03 | 0.509 ± 0.001 | 0.382 ± 0.001 | — | 7 | 3 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | mono | 18.54 ± 0.01 | 0.518 ± 0.000 | 0.375 ± 0.000 | +0.23 | 7 | 3 |
| mipnerf360 | 12 | VGGT poses, VGGT init | none | 17.44 ± 0.00 | 0.430 ± 0.001 | 0.422 ± 0.000 | — | 7 | 3 |
| mipnerf360 | 12 | VGGT poses, VGGT init | mono | 17.65 ± 0.01 | 0.437 ± 0.001 | 0.417 ± 0.000 | +0.21 | 7 | 3 |

## Refining the training poses during optimisation

| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error (deg) | Scenes |
|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 12 | COLMAP poses, VGGT init | none | fixed | 18.31 | — | 18.24 | — | 7 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | none | refined | 18.40 | +0.09 | 18.13 | 0.12 | 7 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | mono | fixed | 18.54 | — | 18.46 | — | 7 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | mono | refined | 18.63 | +0.09 | 18.34 | 0.11 | 7 |
| mipnerf360 | 12 | VGGT poses, VGGT init | none | fixed | 17.44 | — | 15.98 | 0.77 | 7 |
| mipnerf360 | 12 | VGGT poses, VGGT init | none | refined | 18.11 | +0.67 | 16.42 | 0.69 | 7 |
| mipnerf360 | 12 | VGGT poses, VGGT init | none | refined (lr 0.001) | 17.79 | +0.35 | 16.31 | 1.27 | 7 |
| mipnerf360 | 12 | VGGT poses, VGGT init | mono | fixed | 17.65 | — | 16.12 | 0.77 | 7 |
| mipnerf360 | 12 | VGGT poses, VGGT init | mono | refined | 18.34 | +0.69 | 16.56 | 0.69 | 7 |

## Where does a prior help or hurt? (by scene type)

| Dataset | Views | Poses | Depth prior | Scene type | ΔPSNR vs no prior | Scenes | Hurt |
|---|---|---|---|---|---|---|---|
| mipnerf360 | 12 | vggt | mono | foliage | +0.22 | 3 | 0 |
| mipnerf360 | 12 | vggt | mono | indoor | +0.21 | 4 | 1 |
| mipnerf360 | 12 | vggt | mono | outdoor | +0.22 | 3 | 0 |
| mipnerf360 | 12 | vggt | mono | reflective | +0.25 | 2 | 0 |
| mipnerf360 | 12 | vggt | mono | textured | +0.05 | 1 | 0 |
| mipnerf360 | 12 | vggt | mono | textureless | -0.02 | 1 | 1 |
| mipnerf360 | 12 | vggt | mono | thin-structures | +0.30 | 2 | 0 |

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|
| mipnerf360 | 12 | vggt | mono | bicycle | +0.25 |
| mipnerf360 | 12 | vggt | mono | bonsai | +0.35 |
| mipnerf360 | 12 | vggt | mono | counter | +0.27 |
| mipnerf360 | 12 | vggt | mono | garden | +0.05 |
| mipnerf360 | 12 | vggt | mono | kitchen | +0.23 |
| mipnerf360 | 12 | vggt | mono | room | -0.02 |
| mipnerf360 | 12 | vggt | mono | stump | +0.35 |

## Honest pose accuracy (estimated training poses vs full-view COLMAP)

| Dataset | Views | Scene | Rotation error (deg) | Centre error (rel. to camera spread) |
|---|---|---|---|---|
| mipnerf360 | 12 | bicycle | 0.63 | 0.017 |
| mipnerf360 | 12 | bonsai | 0.64 | 0.022 |
| mipnerf360 | 12 | counter | 0.85 | 0.009 |
| mipnerf360 | 12 | garden | 0.30 | 0.009 |
| mipnerf360 | 12 | kitchen | 0.62 | 0.010 |
| mipnerf360 | 12 | room | 0.92 | 0.031 |
| mipnerf360 | 12 | stump | 1.44 | 0.041 |
