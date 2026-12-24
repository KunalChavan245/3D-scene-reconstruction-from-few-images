# Results

<!-- Copied verbatim from the RESULTS.md that aggregate.py wrote after the 1,164-run session (2026-12-24, GPU.ai 8x RTX 4090), from kunal's summary.zip. scripts/plot_results.py reads this file. -->

147 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 24 | colmap | mono | 22.97 ± 0.03 | 0.728 ± 0.000 | 0.244 ± 0.000 | 7 | 3 |
| mipnerf360 | 24 | colmap | none | 22.53 ± 0.04 | 0.718 ± 0.001 | 0.253 ± 0.001 | 7 | 3 |
| mipnerf360 | 24 | colmap | vggt_conf | 22.82 ± 0.07 | 0.727 ± 0.002 | 0.246 ± 0.001 | 7 | 3 |
| mipnerf360 | 24 | vggt | mono | 20.50 ± 0.04 | 0.572 ± 0.001 | 0.321 ± 0.001 | 7 | 3 |
| mipnerf360 | 24 | vggt | none | 20.33 ± 0.05 | 0.567 ± 0.001 | 0.324 ± 0.001 | 7 | 3 |
| mipnerf360 | 24 | vggt | vggt | 20.46 ± 0.02 | 0.573 ± 0.001 | 0.318 ± 0.000 | 7 | 3 |
| mipnerf360 | 24 | vggt | vggt_conf | 20.35 ± 0.04 | 0.570 ± 0.001 | 0.322 ± 0.001 | 7 | 3 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | PSNR COLMAP poses | PSNR honest poses | Gap |
|---|---|---|---|---|---|
| mipnerf360 | 24 | mono | 22.97 | 20.50 | +2.47 |
| mipnerf360 | 24 | none | 22.53 | 20.33 | +2.20 |
| mipnerf360 | 24 | vggt_conf | 22.82 | 20.35 | +2.47 |

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|
| mipnerf360 | 24 | COLMAP poses, SfM init | 22.53 | 22.48 | 7 |
| mipnerf360 | 24 | COLMAP poses, VGGT init | 22.15 | 22.08 | 7 |
| mipnerf360 | 24 | VGGT poses, VGGT init | 20.33 | 17.36 | 7 |

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 24 | COLMAP poses, VGGT init | none | 22.15 ± 0.08 | 0.704 ± 0.002 | 0.250 ± 0.001 | — | 7 | 3 |
| mipnerf360 | 24 | COLMAP poses, VGGT init | mono | 22.26 ± 0.04 | 0.708 ± 0.000 | 0.247 ± 0.000 | +0.11 | 7 | 3 |
| mipnerf360 | 24 | COLMAP poses, VGGT init | vggt | 22.16 ± 0.03 | 0.705 ± 0.000 | 0.249 ± 0.001 | +0.01 | 7 | 3 |
| mipnerf360 | 24 | COLMAP poses, VGGT init | vggt_conf | 22.10 ± 0.03 | 0.705 ± 0.000 | 0.249 ± 0.001 | -0.05 | 7 | 3 |
| mipnerf360 | 24 | VGGT poses, VGGT init | none | 20.33 ± 0.05 | 0.567 ± 0.001 | 0.324 ± 0.001 | — | 7 | 3 |
| mipnerf360 | 24 | VGGT poses, VGGT init | mono | 20.50 ± 0.04 | 0.572 ± 0.001 | 0.321 ± 0.001 | +0.17 | 7 | 3 |
| mipnerf360 | 24 | VGGT poses, VGGT init | vggt | 20.46 ± 0.02 | 0.573 ± 0.001 | 0.318 ± 0.000 | +0.13 | 7 | 3 |
| mipnerf360 | 24 | VGGT poses, VGGT init | vggt_conf | 20.35 ± 0.04 | 0.570 ± 0.001 | 0.322 ± 0.001 | +0.03 | 7 | 3 |

## Refining the training poses during optimisation

| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error (deg) | Scenes |
|---|---|---|---|---|---|---|---|---|---|

## Where does a prior help or hurt? (by scene type)

| Dataset | Views | Poses | Depth prior | Scene type | ΔPSNR vs no prior | Scenes | Hurt |
|---|---|---|---|---|---|---|---|
| mipnerf360 | 24 | colmap | mono | foliage | +0.24 | 3 | 0 |
| mipnerf360 | 24 | colmap | mono | indoor | +0.60 | 4 | 0 |
| mipnerf360 | 24 | colmap | mono | outdoor | +0.24 | 3 | 0 |
| mipnerf360 | 24 | colmap | mono | reflective | +0.50 | 2 | 0 |
| mipnerf360 | 24 | colmap | mono | textured | +0.08 | 1 | 0 |
| mipnerf360 | 24 | colmap | mono | textureless | +0.76 | 1 | 0 |
| mipnerf360 | 24 | colmap | mono | thin-structures | +0.44 | 2 | 0 |
| mipnerf360 | 24 | colmap | vggt_conf | foliage | +0.13 | 3 | 0 |
| mipnerf360 | 24 | colmap | vggt_conf | indoor | +0.42 | 4 | 0 |
| mipnerf360 | 24 | colmap | vggt_conf | outdoor | +0.13 | 3 | 0 |
| mipnerf360 | 24 | colmap | vggt_conf | reflective | +0.25 | 2 | 0 |
| mipnerf360 | 24 | colmap | vggt_conf | textured | +0.03 | 1 | 0 |
| mipnerf360 | 24 | colmap | vggt_conf | textureless | +0.68 | 1 | 0 |
| mipnerf360 | 24 | colmap | vggt_conf | thin-structures | +0.38 | 2 | 0 |
| mipnerf360 | 24 | vggt | mono | foliage | +0.12 | 3 | 0 |
| mipnerf360 | 24 | vggt | mono | indoor | +0.21 | 4 | 0 |
| mipnerf360 | 24 | vggt | mono | outdoor | +0.12 | 3 | 0 |
| mipnerf360 | 24 | vggt | mono | reflective | +0.28 | 2 | 0 |
| mipnerf360 | 24 | vggt | mono | textured | +0.09 | 1 | 0 |
| mipnerf360 | 24 | vggt | mono | textureless | +0.08 | 1 | 0 |
| mipnerf360 | 24 | vggt | mono | thin-structures | +0.17 | 2 | 0 |
| mipnerf360 | 24 | vggt | vggt | foliage | +0.09 | 3 | 1 |
| mipnerf360 | 24 | vggt | vggt | indoor | +0.16 | 4 | 0 |
| mipnerf360 | 24 | vggt | vggt | outdoor | +0.09 | 3 | 1 |
| mipnerf360 | 24 | vggt | vggt | reflective | +0.25 | 2 | 0 |
| mipnerf360 | 24 | vggt | vggt | textured | +0.19 | 1 | 0 |
| mipnerf360 | 24 | vggt | vggt | textureless | +0.11 | 1 | 0 |
| mipnerf360 | 24 | vggt | vggt | thin-structures | +0.09 | 2 | 0 |
| mipnerf360 | 24 | vggt | vggt_conf | foliage | +0.04 | 3 | 0 |
| mipnerf360 | 24 | vggt | vggt_conf | indoor | +0.02 | 4 | 1 |
| mipnerf360 | 24 | vggt | vggt_conf | outdoor | +0.04 | 3 | 0 |
| mipnerf360 | 24 | vggt | vggt_conf | reflective | +0.01 | 2 | 1 |
| mipnerf360 | 24 | vggt | vggt_conf | textured | +0.01 | 1 | 0 |
| mipnerf360 | 24 | vggt | vggt_conf | textureless | +0.04 | 1 | 0 |
| mipnerf360 | 24 | vggt | vggt_conf | thin-structures | +0.05 | 2 | 0 |

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|
| mipnerf360 | 24 | colmap | mono | bicycle | +0.23 |
| mipnerf360 | 24 | colmap | mono | bonsai | +0.64 |
| mipnerf360 | 24 | colmap | mono | counter | +0.53 |
| mipnerf360 | 24 | colmap | mono | garden | +0.08 |
| mipnerf360 | 24 | colmap | mono | kitchen | +0.46 |
| mipnerf360 | 24 | colmap | mono | room | +0.76 |
| mipnerf360 | 24 | colmap | mono | stump | +0.41 |
| mipnerf360 | 24 | colmap | vggt_conf | bicycle | +0.25 |
| mipnerf360 | 24 | colmap | vggt_conf | bonsai | +0.50 |
| mipnerf360 | 24 | colmap | vggt_conf | counter | +0.26 |
| mipnerf360 | 24 | colmap | vggt_conf | garden | +0.03 |
| mipnerf360 | 24 | colmap | vggt_conf | kitchen | +0.25 |
| mipnerf360 | 24 | colmap | vggt_conf | room | +0.68 |
| mipnerf360 | 24 | colmap | vggt_conf | stump | +0.12 |
| mipnerf360 | 24 | vggt | mono | bicycle | +0.17 |
| mipnerf360 | 24 | vggt | mono | bonsai | +0.18 |
| mipnerf360 | 24 | vggt | mono | counter | +0.23 |
| mipnerf360 | 24 | vggt | mono | garden | +0.09 |
| mipnerf360 | 24 | vggt | mono | kitchen | +0.33 |
| mipnerf360 | 24 | vggt | mono | room | +0.08 |
| mipnerf360 | 24 | vggt | mono | stump | +0.11 |
| mipnerf360 | 24 | vggt | vggt | bicycle | +0.12 |
| mipnerf360 | 24 | vggt | vggt | bonsai | +0.05 |
| mipnerf360 | 24 | vggt | vggt | counter | +0.11 |
| mipnerf360 | 24 | vggt | vggt | garden | +0.19 |
| mipnerf360 | 24 | vggt | vggt | kitchen | +0.40 |
| mipnerf360 | 24 | vggt | vggt | room | +0.11 |
| mipnerf360 | 24 | vggt | vggt | stump | -0.05 |
| mipnerf360 | 24 | vggt | vggt_conf | bicycle | +0.08 |
| mipnerf360 | 24 | vggt | vggt_conf | bonsai | +0.01 |
| mipnerf360 | 24 | vggt | vggt_conf | counter | +0.07 |
| mipnerf360 | 24 | vggt | vggt_conf | garden | +0.01 |
| mipnerf360 | 24 | vggt | vggt_conf | kitchen | -0.05 |
| mipnerf360 | 24 | vggt | vggt_conf | room | +0.04 |
| mipnerf360 | 24 | vggt | vggt_conf | stump | +0.02 |

## Honest pose accuracy (estimated training poses vs full-view COLMAP)

| Dataset | Views | Scene | Rotation error (deg) | Centre error (rel. to camera spread) |
|---|---|---|---|---|
| mipnerf360 | 24 | bicycle | 0.40 | 0.011 |
| mipnerf360 | 24 | bonsai | 0.78 | 0.019 |
| mipnerf360 | 24 | counter | 0.73 | 0.010 |
| mipnerf360 | 24 | garden | 0.31 | 0.008 |
| mipnerf360 | 24 | kitchen | 0.63 | 0.012 |
| mipnerf360 | 24 | room | 0.85 | 0.016 |
| mipnerf360 | 24 | stump | 0.82 | 0.019 |
