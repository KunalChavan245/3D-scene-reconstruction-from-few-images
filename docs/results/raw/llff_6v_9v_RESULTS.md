# Results

<!-- Copied verbatim from the RESULTS.md that aggregate.py wrote after the 1,164-run session (2026-12-24, GPU.ai 8x RTX 4090), from kunal's summary.zip. scripts/plot_results.py reads this file. -->

336 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| llff | 6 | colmap | mono | 21.45 ± 0.08 | 0.729 ± 0.001 | 0.226 ± 0.001 | 8 | 3 |
| llff | 6 | colmap | none | 20.19 ± 0.19 | 0.684 ± 0.004 | 0.263 ± 0.005 | 8 | 3 |
| llff | 6 | colmap | vggt_conf | 20.58 ± 0.01 | 0.700 ± 0.002 | 0.249 ± 0.001 | 8 | 3 |
| llff | 6 | vggt | mono | 20.55 ± 0.04 | 0.684 ± 0.001 | 0.253 ± 0.001 | 8 | 3 |
| llff | 6 | vggt | none | 20.04 ± 0.07 | 0.675 ± 0.001 | 0.261 ± 0.001 | 8 | 3 |
| llff | 6 | vggt | vggt | 20.47 ± 0.03 | 0.686 ± 0.004 | 0.249 ± 0.000 | 8 | 3 |
| llff | 6 | vggt | vggt_conf | 20.16 ± 0.03 | 0.679 ± 0.000 | 0.257 ± 0.001 | 8 | 3 |
| llff | 9 | colmap | mono | 23.02 ± 0.05 | 0.794 ± 0.001 | 0.185 ± 0.002 | 8 | 3 |
| llff | 9 | colmap | none | 22.13 ± 0.22 | 0.768 ± 0.006 | 0.211 ± 0.005 | 8 | 3 |
| llff | 9 | colmap | vggt_conf | 22.25 ± 0.08 | 0.770 ± 0.003 | 0.206 ± 0.002 | 8 | 3 |
| llff | 9 | vggt | mono | 21.92 ± 0.02 | 0.730 ± 0.001 | 0.222 ± 0.000 | 8 | 3 |
| llff | 9 | vggt | none | 21.61 ± 0.07 | 0.721 ± 0.001 | 0.231 ± 0.002 | 8 | 3 |
| llff | 9 | vggt | vggt | 21.78 ± 0.01 | 0.730 ± 0.000 | 0.222 ± 0.000 | 8 | 3 |
| llff | 9 | vggt | vggt_conf | 21.69 ± 0.03 | 0.724 ± 0.001 | 0.227 ± 0.001 | 8 | 3 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | PSNR COLMAP poses | PSNR honest poses | Gap |
|---|---|---|---|---|---|
| llff | 6 | mono | 21.45 | 20.55 | +0.91 |
| llff | 6 | none | 20.19 | 20.04 | +0.15 |
| llff | 6 | vggt_conf | 20.58 | 20.16 | +0.42 |
| llff | 9 | mono | 23.02 | 21.92 | +1.10 |
| llff | 9 | none | 22.13 | 21.61 | +0.52 |
| llff | 9 | vggt_conf | 22.25 | 21.69 | +0.55 |

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|
| llff | 6 | COLMAP poses, SfM init | 20.19 | 20.12 | 8 |
| llff | 6 | COLMAP poses, VGGT init | 20.67 | 20.55 | 8 |
| llff | 6 | VGGT poses, VGGT init | 20.04 | 18.22 | 8 |
| llff | 9 | COLMAP poses, SfM init | 22.13 | 21.99 | 8 |
| llff | 9 | COLMAP poses, VGGT init | 22.54 | 22.39 | 8 |
| llff | 9 | VGGT poses, VGGT init | 21.61 | 19.46 | 8 |

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| llff | 6 | COLMAP poses, VGGT init | none | 20.67 ± 0.04 | 0.692 ± 0.001 | 0.241 ± 0.001 | — | 8 | 3 |
| llff | 6 | COLMAP poses, VGGT init | mono | 21.37 ± 0.04 | 0.706 ± 0.000 | 0.231 ± 0.000 | +0.70 | 8 | 3 |
| llff | 6 | COLMAP poses, VGGT init | vggt | 20.98 ± 0.06 | 0.698 ± 0.001 | 0.238 ± 0.002 | +0.32 | 8 | 3 |
| llff | 6 | COLMAP poses, VGGT init | vggt_conf | 20.88 ± 0.06 | 0.700 ± 0.001 | 0.236 ± 0.001 | +0.21 | 8 | 3 |
| llff | 6 | VGGT poses, VGGT init | none | 20.04 ± 0.07 | 0.675 ± 0.001 | 0.261 ± 0.001 | — | 8 | 3 |
| llff | 6 | VGGT poses, VGGT init | mono | 20.55 ± 0.04 | 0.684 ± 0.001 | 0.253 ± 0.001 | +0.51 | 8 | 3 |
| llff | 6 | VGGT poses, VGGT init | vggt | 20.47 ± 0.03 | 0.686 ± 0.004 | 0.249 ± 0.000 | +0.43 | 8 | 3 |
| llff | 6 | VGGT poses, VGGT init | vggt_conf | 20.16 ± 0.03 | 0.679 ± 0.000 | 0.257 ± 0.001 | +0.12 | 8 | 3 |
| llff | 9 | COLMAP poses, VGGT init | none | 22.54 ± 0.07 | 0.752 ± 0.000 | 0.202 ± 0.001 | — | 8 | 3 |
| llff | 9 | COLMAP poses, VGGT init | mono | 22.86 ± 0.01 | 0.760 ± 0.000 | 0.194 ± 0.000 | +0.33 | 8 | 3 |
| llff | 9 | COLMAP poses, VGGT init | vggt | 22.68 ± 0.04 | 0.755 ± 0.000 | 0.198 ± 0.000 | +0.14 | 8 | 3 |
| llff | 9 | COLMAP poses, VGGT init | vggt_conf | 22.63 ± 0.02 | 0.755 ± 0.000 | 0.199 ± 0.000 | +0.09 | 8 | 3 |
| llff | 9 | VGGT poses, VGGT init | none | 21.61 ± 0.07 | 0.721 ± 0.001 | 0.231 ± 0.002 | — | 8 | 3 |
| llff | 9 | VGGT poses, VGGT init | mono | 21.92 ± 0.02 | 0.730 ± 0.001 | 0.222 ± 0.000 | +0.31 | 8 | 3 |
| llff | 9 | VGGT poses, VGGT init | vggt | 21.78 ± 0.01 | 0.730 ± 0.000 | 0.222 ± 0.000 | +0.17 | 8 | 3 |
| llff | 9 | VGGT poses, VGGT init | vggt_conf | 21.69 ± 0.03 | 0.724 ± 0.001 | 0.227 ± 0.001 | +0.08 | 8 | 3 |

## Refining the training poses during optimisation

| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error (deg) | Scenes |
|---|---|---|---|---|---|---|---|---|---|

## Where does a prior help or hurt? (by scene type)

| Dataset | Views | Poses | Depth prior | Scene type | ΔPSNR vs no prior | Scenes | Hurt |
|---|---|---|---|---|---|---|---|
| llff | 6 | colmap | mono | foliage | +0.49 | 4 | 0 |
| llff | 6 | colmap | mono | indoor | +2.44 | 2 | 0 |
| llff | 6 | colmap | mono | lambertian | +0.27 | 1 | 0 |
| llff | 6 | colmap | mono | reflective | +2.26 | 2 | 0 |
| llff | 6 | colmap | mono | textured | +0.27 | 1 | 0 |
| llff | 6 | colmap | mono | textureless | +3.38 | 1 | 0 |
| llff | 6 | colmap | mono | thin-structures | +1.20 | 5 | 0 |
| llff | 6 | colmap | vggt_conf | foliage | +0.14 | 4 | 0 |
| llff | 6 | colmap | vggt_conf | indoor | +0.67 | 2 | 1 |
| llff | 6 | colmap | vggt_conf | lambertian | -0.24 | 1 | 1 |
| llff | 6 | colmap | vggt_conf | reflective | +0.66 | 2 | 1 |
| llff | 6 | colmap | vggt_conf | textured | -0.24 | 1 | 1 |
| llff | 6 | colmap | vggt_conf | textureless | +1.52 | 1 | 0 |
| llff | 6 | colmap | vggt_conf | thin-structures | +0.35 | 5 | 1 |
| llff | 6 | vggt | mono | foliage | +0.32 | 4 | 0 |
| llff | 6 | vggt | mono | indoor | +0.94 | 2 | 0 |
| llff | 6 | vggt | mono | lambertian | +0.69 | 1 | 0 |
| llff | 6 | vggt | mono | reflective | +0.45 | 2 | 0 |
| llff | 6 | vggt | mono | textured | +0.69 | 1 | 0 |
| llff | 6 | vggt | mono | textureless | +1.19 | 1 | 0 |
| llff | 6 | vggt | mono | thin-structures | +0.36 | 5 | 0 |
| llff | 6 | vggt | vggt | foliage | +0.35 | 4 | 0 |
| llff | 6 | vggt | vggt | indoor | +0.71 | 2 | 0 |
| llff | 6 | vggt | vggt | lambertian | +0.45 | 1 | 0 |
| llff | 6 | vggt | vggt | reflective | +0.23 | 2 | 0 |
| llff | 6 | vggt | vggt | textured | +0.45 | 1 | 0 |
| llff | 6 | vggt | vggt | textureless | +1.16 | 1 | 0 |
| llff | 6 | vggt | vggt | thin-structures | +0.23 | 5 | 0 |
| llff | 6 | vggt | vggt_conf | foliage | +0.05 | 4 | 0 |
| llff | 6 | vggt | vggt_conf | indoor | +0.41 | 2 | 0 |
| llff | 6 | vggt | vggt_conf | lambertian | -0.09 | 1 | 1 |
| llff | 6 | vggt | vggt_conf | reflective | +0.04 | 2 | 0 |
| llff | 6 | vggt | vggt_conf | textured | -0.09 | 1 | 1 |
| llff | 6 | vggt | vggt_conf | textureless | +0.79 | 1 | 0 |
| llff | 6 | vggt | vggt_conf | thin-structures | +0.05 | 5 | 0 |
| llff | 9 | colmap | mono | foliage | +0.27 | 4 | 0 |
| llff | 9 | colmap | mono | indoor | +1.68 | 2 | 0 |
| llff | 9 | colmap | mono | lambertian | +0.45 | 1 | 0 |
| llff | 9 | colmap | mono | reflective | +1.37 | 2 | 0 |
| llff | 9 | colmap | mono | textured | +0.45 | 1 | 0 |
| llff | 9 | colmap | mono | textureless | +2.87 | 1 | 0 |
| llff | 9 | colmap | mono | thin-structures | +0.72 | 5 | 0 |
| llff | 9 | colmap | vggt_conf | foliage | +0.01 | 4 | 2 |
| llff | 9 | colmap | vggt_conf | indoor | +0.41 | 2 | 1 |
| llff | 9 | colmap | vggt_conf | lambertian | +0.32 | 1 | 0 |
| llff | 9 | colmap | vggt_conf | reflective | -0.36 | 2 | 2 |
| llff | 9 | colmap | vggt_conf | textured | +0.32 | 1 | 0 |
| llff | 9 | colmap | vggt_conf | textureless | +1.29 | 1 | 0 |
| llff | 9 | colmap | vggt_conf | thin-structures | -0.14 | 5 | 3 |
| llff | 9 | vggt | mono | foliage | +0.24 | 4 | 0 |
| llff | 9 | vggt | mono | indoor | +0.38 | 2 | 0 |
| llff | 9 | vggt | mono | lambertian | +0.69 | 1 | 0 |
| llff | 9 | vggt | mono | reflective | +0.43 | 2 | 0 |
| llff | 9 | vggt | mono | textured | +0.69 | 1 | 0 |
| llff | 9 | vggt | mono | textureless | +0.02 | 1 | 0 |
| llff | 9 | vggt | mono | thin-structures | +0.30 | 5 | 0 |
| llff | 9 | vggt | vggt | foliage | +0.17 | 4 | 0 |
| llff | 9 | vggt | vggt | indoor | +0.06 | 2 | 1 |
| llff | 9 | vggt | vggt | lambertian | +0.52 | 1 | 0 |
| llff | 9 | vggt | vggt | reflective | +0.12 | 2 | 0 |
| llff | 9 | vggt | vggt | textured | +0.52 | 1 | 0 |
| llff | 9 | vggt | vggt | textureless | -0.05 | 1 | 1 |
| llff | 9 | vggt | vggt | thin-structures | +0.13 | 5 | 0 |
| llff | 9 | vggt | vggt_conf | foliage | +0.05 | 4 | 0 |
| llff | 9 | vggt | vggt_conf | indoor | +0.15 | 2 | 0 |
| llff | 9 | vggt | vggt_conf | lambertian | +0.12 | 1 | 0 |
| llff | 9 | vggt | vggt_conf | reflective | +0.04 | 2 | 0 |
| llff | 9 | vggt | vggt_conf | textured | +0.12 | 1 | 0 |
| llff | 9 | vggt | vggt_conf | textureless | +0.27 | 1 | 0 |
| llff | 9 | vggt | vggt_conf | thin-structures | +0.04 | 5 | 0 |

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|
| llff | 6 | colmap | mono | fern | +0.76 |
| llff | 6 | colmap | mono | flower | +0.48 |
| llff | 6 | colmap | mono | fortress | +0.27 |
| llff | 6 | colmap | mono | horns | +3.01 |
| llff | 6 | colmap | mono | leaves | +0.40 |
| llff | 6 | colmap | mono | orchids | +0.33 |
| llff | 6 | colmap | mono | room | +3.38 |
| llff | 6 | colmap | mono | trex | +1.51 |
| llff | 6 | colmap | vggt_conf | fern | +0.14 |
| llff | 6 | colmap | vggt_conf | flower | +0.11 |
| llff | 6 | colmap | vggt_conf | fortress | -0.24 |
| llff | 6 | colmap | vggt_conf | horns | +1.50 |
| llff | 6 | colmap | vggt_conf | leaves | +0.19 |
| llff | 6 | colmap | vggt_conf | orchids | +0.12 |
| llff | 6 | colmap | vggt_conf | room | +1.52 |
| llff | 6 | colmap | vggt_conf | trex | -0.18 |
| llff | 6 | vggt | mono | fern | +0.46 |
| llff | 6 | vggt | mono | flower | +0.35 |
| llff | 6 | vggt | mono | fortress | +0.69 |
| llff | 6 | vggt | mono | horns | +0.21 |
| llff | 6 | vggt | mono | leaves | +0.22 |
| llff | 6 | vggt | mono | orchids | +0.24 |
| llff | 6 | vggt | mono | room | +1.19 |
| llff | 6 | vggt | mono | trex | +0.69 |
| llff | 6 | vggt | vggt | fern | +0.23 |
| llff | 6 | vggt | vggt | flower | +0.72 |
| llff | 6 | vggt | vggt | fortress | +0.45 |
| llff | 6 | vggt | vggt | horns | +0.20 |
| llff | 6 | vggt | vggt | leaves | +0.33 |
| llff | 6 | vggt | vggt | orchids | +0.12 |
| llff | 6 | vggt | vggt | room | +1.16 |
| llff | 6 | vggt | vggt | trex | +0.25 |
| llff | 6 | vggt | vggt_conf | fern | +0.03 |
| llff | 6 | vggt | vggt_conf | flower | +0.04 |
| llff | 6 | vggt | vggt_conf | fortress | -0.09 |
| llff | 6 | vggt | vggt_conf | horns | +0.05 |
| llff | 6 | vggt | vggt_conf | leaves | +0.11 |
| llff | 6 | vggt | vggt_conf | orchids | +0.03 |
| llff | 6 | vggt | vggt_conf | room | +0.79 |
| llff | 6 | vggt | vggt_conf | trex | +0.03 |
| llff | 9 | colmap | mono | fern | +0.31 |
| llff | 9 | colmap | mono | flower | +0.19 |
| llff | 9 | colmap | mono | fortress | +0.45 |
| llff | 9 | colmap | mono | horns | +2.25 |
| llff | 9 | colmap | mono | leaves | +0.37 |
| llff | 9 | colmap | mono | orchids | +0.20 |
| llff | 9 | colmap | mono | room | +2.87 |
| llff | 9 | colmap | mono | trex | +0.48 |
| llff | 9 | colmap | vggt_conf | fern | -0.16 |
| llff | 9 | colmap | vggt_conf | flower | -0.02 |
| llff | 9 | colmap | vggt_conf | fortress | +0.32 |
| llff | 9 | colmap | vggt_conf | horns | -0.25 |
| llff | 9 | colmap | vggt_conf | leaves | +0.18 |
| llff | 9 | colmap | vggt_conf | orchids | +0.02 |
| llff | 9 | colmap | vggt_conf | room | +1.29 |
| llff | 9 | colmap | vggt_conf | trex | -0.47 |
| llff | 9 | vggt | mono | fern | +0.33 |
| llff | 9 | vggt | mono | flower | +0.30 |
| llff | 9 | vggt | mono | fortress | +0.69 |
| llff | 9 | vggt | mono | horns | +0.12 |
| llff | 9 | vggt | mono | leaves | +0.14 |
| llff | 9 | vggt | mono | orchids | +0.18 |
| llff | 9 | vggt | mono | room | +0.02 |
| llff | 9 | vggt | mono | trex | +0.74 |
| llff | 9 | vggt | vggt | fern | +0.08 |
| llff | 9 | vggt | vggt | flower | +0.29 |
| llff | 9 | vggt | vggt | fortress | +0.52 |
| llff | 9 | vggt | vggt | horns | +0.06 |
| llff | 9 | vggt | vggt | leaves | +0.22 |
| llff | 9 | vggt | vggt | orchids | +0.12 |
| llff | 9 | vggt | vggt | room | -0.05 |
| llff | 9 | vggt | vggt | trex | +0.18 |
| llff | 9 | vggt | vggt_conf | fern | +0.05 |
| llff | 9 | vggt | vggt_conf | flower | +0.08 |
| llff | 9 | vggt | vggt_conf | fortress | +0.12 |
| llff | 9 | vggt | vggt_conf | horns | +0.04 |
| llff | 9 | vggt | vggt_conf | leaves | +0.04 |
| llff | 9 | vggt | vggt_conf | orchids | +0.03 |
| llff | 9 | vggt | vggt_conf | room | +0.27 |
| llff | 9 | vggt | vggt_conf | trex | +0.03 |

## Honest pose accuracy (estimated training poses vs full-view COLMAP)

| Dataset | Views | Scene | Rotation error (deg) | Centre error (rel. to camera spread) |
|---|---|---|---|---|
| llff | 6 | fern | 0.14 | 0.018 |
| llff | 6 | flower | 0.18 | 0.030 |
| llff | 6 | fortress | 0.20 | 0.026 |
| llff | 6 | horns | 0.20 | 0.022 |
| llff | 6 | leaves | 0.20 | 0.054 |
| llff | 6 | orchids | 0.84 | 0.020 |
| llff | 6 | room | 0.04 | 0.008 |
| llff | 6 | trex | 0.18 | 0.029 |
| llff | 9 | fern | 0.08 | 0.012 |
| llff | 9 | flower | 0.15 | 0.031 |
| llff | 9 | fortress | 0.25 | 0.024 |
| llff | 9 | horns | 0.22 | 0.014 |
| llff | 9 | leaves | 0.24 | 0.069 |
| llff | 9 | orchids | 0.64 | 0.016 |
| llff | 9 | room | 0.06 | 0.011 |
| llff | 9 | trex | 0.22 | 0.024 |
