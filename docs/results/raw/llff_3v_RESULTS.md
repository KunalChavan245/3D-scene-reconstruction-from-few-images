# Results

<!-- Copied verbatim from the RESULTS.md that aggregate.py printed after the 264 LLFF runs (2026-12-24), without the by-scene-type table. scripts/plot_results.py reads this file. -->

168 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| llff | 3 | colmap | mono | 17.20 ± 0.07 | 0.543 ± 0.005 | 0.364 ± 0.005 | 8 | 3 |
| llff | 3 | colmap | none | 15.89 ± 0.10 | 0.480 ± 0.003 | 0.410 ± 0.003 | 8 | 3 |
| llff | 3 | colmap | vggt_conf | 16.50 ± 0.10 | 0.517 ± 0.008 | 0.383 ± 0.007 | 8 | 3 |
| llff | 3 | vggt | mono | 17.85 ± 0.04 | 0.596 ± 0.001 | 0.304 ± 0.001 | 8 | 3 |
| llff | 3 | vggt | none | 17.17 ± 0.05 | 0.578 ± 0.001 | 0.318 ± 0.001 | 8 | 3 |
| llff | 3 | vggt | vggt | 17.71 ± 0.04 | 0.604 ± 0.001 | 0.298 ± 0.001 | 8 | 3 |
| llff | 3 | vggt | vggt_conf | 17.37 ± 0.04 | 0.589 ± 0.001 | 0.309 ± 0.001 | 8 | 3 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | PSNR COLMAP poses | PSNR honest poses | Gap |
|---|---|---|---|---|---|
| llff | 3 | mono | 17.20 | 17.85 | -0.65 |
| llff | 3 | none | 15.89 | 17.17 | -1.29 |
| llff | 3 | vggt_conf | 16.50 | 17.37 | -0.87 |

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|
| llff | 3 | COLMAP poses, SfM init | 15.89 | 15.79 | 8 |
| llff | 3 | COLMAP poses, VGGT init | 16.80 | 16.67 | 8 |
| llff | 3 | VGGT poses, VGGT init | 17.17 | 16.07 | 8 |

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| llff | 3 | COLMAP poses, VGGT init | none | 16.80 ± 0.06 | 0.539 ± 0.001 | 0.345 ± 0.001 | — | 8 | 3 |
| llff | 3 | COLMAP poses, VGGT init | mono | 17.77 ± 0.01 | 0.566 ± 0.001 | 0.324 ± 0.001 | +0.96 | 8 | 3 |
| llff | 3 | COLMAP poses, VGGT init | vggt | 17.53 ± 0.06 | 0.554 ± 0.001 | 0.334 ± 0.003 | +0.73 | 8 | 3 |
| llff | 3 | COLMAP poses, VGGT init | vggt_conf | 17.25 ± 0.08 | 0.556 ± 0.002 | 0.333 ± 0.002 | +0.45 | 8 | 3 |
| llff | 3 | VGGT poses, VGGT init | none | 17.17 ± 0.05 | 0.578 ± 0.001 | 0.318 ± 0.001 | — | 8 | 3 |
| llff | 3 | VGGT poses, VGGT init | mono | 17.85 ± 0.04 | 0.596 ± 0.001 | 0.304 ± 0.001 | +0.67 | 8 | 3 |
| llff | 3 | VGGT poses, VGGT init | vggt | 17.71 ± 0.04 | 0.604 ± 0.001 | 0.298 ± 0.001 | +0.54 | 8 | 3 |
| llff | 3 | VGGT poses, VGGT init | vggt_conf | 17.37 ± 0.04 | 0.589 ± 0.001 | 0.309 ± 0.001 | +0.19 | 8 | 3 |

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|
| llff | 3 | colmap | mono | fern | +1.54 |
| llff | 3 | colmap | mono | flower | +0.38 |
| llff | 3 | colmap | mono | fortress | +0.79 |
| llff | 3 | colmap | mono | horns | +1.88 |
| llff | 3 | colmap | mono | leaves | +0.81 |
| llff | 3 | colmap | mono | orchids | +0.83 |
| llff | 3 | colmap | mono | room | +1.46 |
| llff | 3 | colmap | mono | trex | +2.82 |
| llff | 3 | colmap | vggt_conf | fern | +0.28 |
| llff | 3 | colmap | vggt_conf | flower | +0.32 |
| llff | 3 | colmap | vggt_conf | fortress | +0.07 |
| llff | 3 | colmap | vggt_conf | horns | +1.30 |
| llff | 3 | colmap | vggt_conf | leaves | +0.41 |
| llff | 3 | colmap | vggt_conf | orchids | +0.66 |
| llff | 3 | colmap | vggt_conf | room | +0.12 |
| llff | 3 | colmap | vggt_conf | trex | +1.75 |
| llff | 3 | vggt | mono | fern | +1.06 |
| llff | 3 | vggt | mono | flower | +0.33 |
| llff | 3 | vggt | mono | fortress | +0.58 |
| llff | 3 | vggt | mono | horns | +0.43 |
| llff | 3 | vggt | mono | leaves | +0.56 |
| llff | 3 | vggt | mono | orchids | +0.32 |
| llff | 3 | vggt | mono | room | +1.14 |
| llff | 3 | vggt | mono | trex | +0.97 |
| llff | 3 | vggt | vggt | fern | +0.41 |
| llff | 3 | vggt | vggt | flower | +0.38 |
| llff | 3 | vggt | vggt | fortress | +0.39 |
| llff | 3 | vggt | vggt | horns | +0.39 |
| llff | 3 | vggt | vggt | leaves | +0.65 |
| llff | 3 | vggt | vggt | orchids | +0.16 |
| llff | 3 | vggt | vggt | room | +1.18 |
| llff | 3 | vggt | vggt | trex | +0.72 |
| llff | 3 | vggt | vggt_conf | fern | +0.05 |
| llff | 3 | vggt | vggt_conf | flower | +0.12 |
| llff | 3 | vggt | vggt_conf | fortress | +0.09 |
| llff | 3 | vggt | vggt_conf | horns | -0.02 |
| llff | 3 | vggt | vggt_conf | leaves | +0.18 |
| llff | 3 | vggt | vggt_conf | orchids | +0.00 |
| llff | 3 | vggt | vggt_conf | room | +0.83 |
| llff | 3 | vggt | vggt_conf | trex | +0.31 |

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
