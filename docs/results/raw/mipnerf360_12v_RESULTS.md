# Results

<!-- Copied verbatim from the RESULTS.md that aggregate.py printed after the 231 Mip-NeRF 360 runs (2026-12-24), without the by-scene-type table. scripts/plot_results.py reads this file. -->

147 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 12 | colmap | mono | 18.44 ± 0.10 | 0.525 ± 0.001 | 0.387 ± 0.001 | 7 | 3 |
| mipnerf360 | 12 | colmap | none | 18.07 ± 0.04 | 0.510 ± 0.001 | 0.399 ± 0.002 | 7 | 3 |
| mipnerf360 | 12 | colmap | vggt_conf | 18.29 ± 0.04 | 0.523 ± 0.001 | 0.390 ± 0.001 | 7 | 3 |
| mipnerf360 | 12 | vggt | mono | 17.66 ± 0.02 | 0.436 ± 0.000 | 0.417 ± 0.001 | 7 | 3 |
| mipnerf360 | 12 | vggt | none | 17.42 ± 0.01 | 0.428 ± 0.001 | 0.424 ± 0.000 | 7 | 3 |
| mipnerf360 | 12 | vggt | vggt | 17.51 ± 0.03 | 0.436 ± 0.001 | 0.415 ± 0.001 | 7 | 3 |
| mipnerf360 | 12 | vggt | vggt_conf | 17.45 ± 0.03 | 0.434 ± 0.001 | 0.417 ± 0.001 | 7 | 3 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | PSNR COLMAP poses | PSNR honest poses | Gap |
|---|---|---|---|---|---|
| mipnerf360 | 12 | mono | 18.44 | 17.66 | +0.78 |
| mipnerf360 | 12 | none | 18.07 | 17.42 | +0.65 |
| mipnerf360 | 12 | vggt_conf | 18.29 | 17.45 | +0.84 |

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|
| mipnerf360 | 12 | COLMAP poses, SfM init | 18.07 | 18.03 | 7 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | 18.30 | 18.23 | 7 |
| mipnerf360 | 12 | VGGT poses, VGGT init | 17.42 | 15.96 | 7 |

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 12 | COLMAP poses, VGGT init | none | 18.30 ± 0.04 | 0.509 ± 0.001 | 0.382 ± 0.001 | — | 7 | 3 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | mono | 18.53 ± 0.04 | 0.518 ± 0.001 | 0.375 ± 0.001 | +0.23 | 7 | 3 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | vggt | 18.44 ± 0.02 | 0.515 ± 0.001 | 0.380 ± 0.001 | +0.14 | 7 | 3 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | vggt_conf | 18.32 ± 0.01 | 0.515 ± 0.000 | 0.377 ± 0.001 | +0.02 | 7 | 3 |
| mipnerf360 | 12 | VGGT poses, VGGT init | none | 17.42 ± 0.01 | 0.428 ± 0.001 | 0.424 ± 0.000 | — | 7 | 3 |
| mipnerf360 | 12 | VGGT poses, VGGT init | mono | 17.66 ± 0.02 | 0.436 ± 0.000 | 0.417 ± 0.001 | +0.24 | 7 | 3 |
| mipnerf360 | 12 | VGGT poses, VGGT init | vggt | 17.51 ± 0.03 | 0.436 ± 0.001 | 0.415 ± 0.001 | +0.09 | 7 | 3 |
| mipnerf360 | 12 | VGGT poses, VGGT init | vggt_conf | 17.45 ± 0.03 | 0.434 ± 0.001 | 0.417 ± 0.001 | +0.03 | 7 | 3 |

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|
| mipnerf360 | 12 | colmap | mono | bicycle | +0.76 |
| mipnerf360 | 12 | colmap | mono | bonsai | +0.07 |
| mipnerf360 | 12 | colmap | mono | counter | +0.84 |
| mipnerf360 | 12 | colmap | mono | garden | +0.13 |
| mipnerf360 | 12 | colmap | mono | kitchen | +0.46 |
| mipnerf360 | 12 | colmap | mono | room | +0.36 |
| mipnerf360 | 12 | colmap | mono | stump | -0.07 |
| mipnerf360 | 12 | colmap | vggt_conf | bicycle | +0.33 |
| mipnerf360 | 12 | colmap | vggt_conf | bonsai | -0.05 |
| mipnerf360 | 12 | colmap | vggt_conf | counter | +0.38 |
| mipnerf360 | 12 | colmap | vggt_conf | garden | +0.17 |
| mipnerf360 | 12 | colmap | vggt_conf | kitchen | +0.25 |
| mipnerf360 | 12 | colmap | vggt_conf | room | +0.64 |
| mipnerf360 | 12 | colmap | vggt_conf | stump | -0.19 |
| mipnerf360 | 12 | vggt | mono | bicycle | +0.28 |
| mipnerf360 | 12 | vggt | mono | bonsai | +0.40 |
| mipnerf360 | 12 | vggt | mono | counter | +0.24 |
| mipnerf360 | 12 | vggt | mono | garden | +0.04 |
| mipnerf360 | 12 | vggt | mono | kitchen | +0.32 |
| mipnerf360 | 12 | vggt | mono | room | -0.02 |
| mipnerf360 | 12 | vggt | mono | stump | +0.41 |
| mipnerf360 | 12 | vggt | vggt | bicycle | +0.04 |
| mipnerf360 | 12 | vggt | vggt | bonsai | +0.04 |
| mipnerf360 | 12 | vggt | vggt | counter | -0.06 |
| mipnerf360 | 12 | vggt | vggt | garden | +0.07 |
| mipnerf360 | 12 | vggt | vggt | kitchen | +0.36 |
| mipnerf360 | 12 | vggt | vggt | room | +0.10 |
| mipnerf360 | 12 | vggt | vggt | stump | +0.06 |
| mipnerf360 | 12 | vggt | vggt_conf | bicycle | +0.07 |
| mipnerf360 | 12 | vggt | vggt_conf | bonsai | +0.00 |
| mipnerf360 | 12 | vggt | vggt_conf | counter | -0.10 |
| mipnerf360 | 12 | vggt | vggt_conf | garden | +0.04 |
| mipnerf360 | 12 | vggt | vggt_conf | kitchen | +0.03 |
| mipnerf360 | 12 | vggt | vggt_conf | room | +0.15 |
| mipnerf360 | 12 | vggt | vggt_conf | stump | +0.03 |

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
