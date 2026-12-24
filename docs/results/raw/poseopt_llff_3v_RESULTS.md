# Results

<!-- Copied verbatim from the RESULTS.md that aggregate.py wrote after the 1,164-run session (2026-12-24, GPU.ai 8x RTX 4090), from kunal's summary.zip. scripts/plot_results.py reads this file. -->

48 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| llff | 3 | vggt | mono | 17.90 ± 0.02 | 0.597 ± 0.001 | 0.304 ± 0.001 | 8 | 3 |
| llff | 3 | vggt | none | 17.04 ± 0.03 | 0.577 ± 0.001 | 0.319 ± 0.001 | 8 | 3 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | PSNR COLMAP poses | PSNR honest poses | Gap |
|---|---|---|---|---|---|

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| llff | 3 | COLMAP poses, VGGT init | none | 16.78 ± 0.04 | 0.541 ± 0.000 | 0.343 ± 0.001 | — | 8 | 3 |
| llff | 3 | COLMAP poses, VGGT init | mono | 17.76 ± 0.03 | 0.566 ± 0.001 | 0.323 ± 0.001 | +0.98 | 8 | 3 |
| llff | 3 | VGGT poses, VGGT init | none | 17.04 ± 0.03 | 0.577 ± 0.001 | 0.319 ± 0.001 | — | 8 | 3 |
| llff | 3 | VGGT poses, VGGT init | mono | 17.90 ± 0.02 | 0.597 ± 0.001 | 0.304 ± 0.001 | +0.86 | 8 | 3 |

## Refining the training poses during optimisation

| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error (deg) | Scenes |
|---|---|---|---|---|---|---|---|---|---|
| llff | 3 | COLMAP poses, VGGT init | none | fixed | 16.78 | — | 16.65 | — | 8 |
| llff | 3 | COLMAP poses, VGGT init | none | refined | 17.10 | +0.32 | 16.51 | 0.13 | 8 |
| llff | 3 | COLMAP poses, VGGT init | mono | fixed | 17.76 | — | 17.61 | — | 8 |
| llff | 3 | COLMAP poses, VGGT init | mono | refined | 18.16 | +0.40 | 17.36 | 0.14 | 8 |
| llff | 3 | VGGT poses, VGGT init | none | fixed | 17.04 | — | 15.96 | 0.20 | 8 |
| llff | 3 | VGGT poses, VGGT init | none | refined | 17.40 | +0.35 | 16.13 | 0.20 | 8 |
| llff | 3 | VGGT poses, VGGT init | none | refined (lr 0.001) | 17.48 | +0.44 | 16.16 | 0.25 | 8 |
| llff | 3 | VGGT poses, VGGT init | mono | fixed | 17.90 | — | 16.65 | 0.20 | 8 |
| llff | 3 | VGGT poses, VGGT init | mono | refined | 18.26 | +0.37 | 16.76 | 0.20 | 8 |

## Where does a prior help or hurt? (by scene type)

| Dataset | Views | Poses | Depth prior | Scene type | ΔPSNR vs no prior | Scenes | Hurt |
|---|---|---|---|---|---|---|---|
| llff | 3 | vggt | mono | foliage | +0.56 | 4 | 0 |
| llff | 3 | vggt | mono | indoor | +1.73 | 2 | 0 |
| llff | 3 | vggt | mono | lambertian | +0.64 | 1 | 0 |
| llff | 3 | vggt | mono | reflective | +1.01 | 2 | 0 |
| llff | 3 | vggt | mono | textured | +0.64 | 1 | 0 |
| llff | 3 | vggt | mono | textureless | +1.95 | 1 | 0 |
| llff | 3 | vggt | mono | thin-structures | +0.80 | 5 | 0 |

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|
| llff | 3 | vggt | mono | fern | +1.03 |
| llff | 3 | vggt | mono | flower | +0.28 |
| llff | 3 | vggt | mono | fortress | +0.64 |
| llff | 3 | vggt | mono | horns | +0.51 |
| llff | 3 | vggt | mono | leaves | +0.59 |
| llff | 3 | vggt | mono | orchids | +0.34 |
| llff | 3 | vggt | mono | room | +1.95 |
| llff | 3 | vggt | mono | trex | +1.51 |

## Honest pose accuracy (estimated training poses vs full-view COLMAP)

| Dataset | Views | Scene | Rotation error (deg) | Centre error (rel. to camera spread) |
|---|---|---|---|---|
| llff | 3 | fern | 0.09 | 0.026 |
| llff | 3 | flower | 0.17 | 0.072 |
| llff | 3 | fortress | 0.18 | 0.023 |
| llff | 3 | horns | 0.18 | 0.023 |
| llff | 3 | leaves | 0.33 | 0.036 |
| llff | 3 | orchids | 0.33 | 0.018 |
| llff | 3 | room | 0.04 | 0.011 |
| llff | 3 | trex | 0.26 | 0.055 |
