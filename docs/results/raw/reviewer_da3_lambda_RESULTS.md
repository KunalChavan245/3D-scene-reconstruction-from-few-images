# Results

68 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| llff | 3 | da3 | none | 16.58 ± 0.00 | 0.522 ± 0.000 | 0.355 ± 0.000 | 8 | 1 |
| llff | 3 | instantsplat | none | 18.30 ± 0.00 | 0.622 ± 0.000 | 0.321 ± 0.000 | 8 | 1 |
| llff | 3 | vggt | mono | 17.91 ± 0.00 | 0.598 ± 0.000 | 0.303 ± 0.000 | 8 | 1 |
| llff | 3 | vggt | vggt | 17.73 ± 0.00 | 0.603 ± 0.000 | 0.297 ± 0.000 | 8 | 1 |
| llff | 9 | da3 | none | 20.96 ± 0.00 | 0.677 ± 0.000 | 0.261 ± 0.000 | 8 | 1 |
| mipnerf360 | 12 | da3 | none | 17.21 ± 0.00 | 0.410 ± 0.000 | 0.444 ± 0.000 | 7 | 1 |
| mipnerf360 | 12 | instantsplat | none | 17.46 ± 0.00 | 0.414 ± 0.000 | 0.463 ± 0.000 | 7 | 1 |
| mipnerf360 | 24 | da3 | none | 19.87 ± 0.00 | 0.527 ± 0.000 | 0.356 ± 0.000 | 7 | 1 |
| mipnerf360 | 24 | instantsplat | none | 18.42 ± 0.00 | 0.460 ± 0.000 | 0.442 ± 0.000 | 7 | 1 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | Honest poses from | PSNR COLMAP poses | PSNR honest poses | Gap | Scenes |
|---|---|---|---|---|---|---|---|

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|
| llff | 3 | COLMAP poses, DA3 init | 16.62 | 16.54 | 8 |
| llff | 3 | DA3 poses, DA3 init | 16.58 | 15.62 | 8 |
| llff | 9 | COLMAP poses, DA3 init | 21.93 | 21.84 | 8 |
| llff | 9 | DA3 poses, DA3 init | 20.96 | 19.36 | 8 |
| mipnerf360 | 12 | COLMAP poses, DA3 init | 18.04 | 17.98 | 7 |
| mipnerf360 | 12 | DA3 poses, DA3 init | 17.21 | 16.30 | 7 |
| mipnerf360 | 24 | COLMAP poses, DA3 init | 21.74 | 21.67 | 7 |
| mipnerf360 | 24 | DA3 poses, DA3 init | 19.87 | 18.29 | 7 |

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| llff | 3 | VGGT poses, VGGT init | mono | 17.91 ± 0.00 | 0.598 ± 0.000 | 0.303 ± 0.000 | n/a | 8 | 1 |
| llff | 3 | VGGT poses, VGGT init | vggt | 17.73 ± 0.00 | 0.603 ± 0.000 | 0.297 ± 0.000 | n/a | 8 | 1 |

## Refining the training poses during optimisation

| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error (deg) | Scenes |
|---|---|---|---|---|---|---|---|---|---|

## Depth-prior weight (λ_depth) ablation

| Dataset | Views | Poses | Depth prior | λ_depth | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| llff | 3 | vggt | mono | 0.0125 | 17.64 ± 0.01 | 0.591 ± 0.001 | 0.307 ± 0.000 | n/a | 8 | 3 |
| llff | 3 | vggt | mono | 0.05 | 17.91 ± 0.00 | 0.598 ± 0.000 | 0.303 ± 0.000 | n/a | 8 | 1 |
| llff | 3 | vggt | mono | 0.2 | 18.02 ± 0.02 | 0.597 ± 0.000 | 0.304 ± 0.001 | n/a | 8 | 3 |
| llff | 3 | vggt | mono | 0.8 | 18.18 ± 0.04 | 0.594 ± 0.001 | 0.309 ± 0.001 | n/a | 8 | 3 |
| llff | 3 | vggt | mono | 3.2 | 18.04 ± 0.02 | 0.576 ± 0.001 | 0.324 ± 0.000 | n/a | 8 | 3 |
| llff | 3 | vggt | vggt | 0.0125 | 17.44 ± 0.03 | 0.590 ± 0.001 | 0.307 ± 0.000 | n/a | 8 | 3 |
| llff | 3 | vggt | vggt | 0.05 | 17.73 ± 0.00 | 0.603 ± 0.000 | 0.297 ± 0.000 | n/a | 8 | 1 |
| llff | 3 | vggt | vggt | 0.2 | 17.97 ± 0.02 | 0.617 ± 0.000 | 0.289 ± 0.000 | n/a | 8 | 3 |
| llff | 3 | vggt | vggt | 0.8 | 18.11 ± 0.03 | 0.625 ± 0.001 | 0.287 ± 0.000 | n/a | 8 | 3 |
| llff | 3 | vggt | vggt | 3.2 | 18.04 ± 0.03 | 0.620 ± 0.001 | 0.295 ± 0.000 | n/a | 8 | 3 |

## Where does a prior help or hurt? (by scene type)

| Dataset | Views | Poses | Depth prior | Scene type | ΔPSNR vs no prior | Scenes | Hurt |
|---|---|---|---|---|---|---|---|

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|

## Honest pose accuracy (estimated training poses vs full-view COLMAP)

| Dataset | Views | Model | Scene | Rotation error (deg) | Centre error (rel. to camera spread) |
|---|---|---|---|---|---|
| llff | 3 | DA3 | fern | 0.04 | 0.027 |
| llff | 3 | DA3 | flower | 0.46 | 0.044 |
| llff | 3 | DA3 | fortress | 0.14 | 0.010 |
| llff | 3 | DA3 | horns | 0.21 | 0.008 |
| llff | 3 | DA3 | leaves | 0.21 | 0.199 |
| llff | 3 | DA3 | orchids | 0.69 | 0.020 |
| llff | 3 | DA3 | room | 0.04 | 0.005 |
| llff | 3 | DA3 | trex | 0.19 | 0.029 |
| llff | 3 | InstantSplat | fern | 0.17 | 0.020 |
| llff | 3 | InstantSplat | flower | 0.27 | 0.103 |
| llff | 3 | InstantSplat | fortress | 0.30 | 0.007 |
| llff | 3 | InstantSplat | horns | 0.21 | 0.005 |
| llff | 3 | InstantSplat | leaves | 0.26 | 0.074 |
| llff | 3 | InstantSplat | orchids | 0.63 | 0.021 |
| llff | 3 | InstantSplat | room | 0.16 | 0.011 |
| llff | 3 | InstantSplat | trex | 0.32 | 0.017 |
| llff | 3 | VGGT | fern | 0.09 | 0.026 |
| llff | 3 | VGGT | flower | 0.17 | 0.072 |
| llff | 3 | VGGT | fortress | 0.18 | 0.023 |
| llff | 3 | VGGT | horns | 0.18 | 0.023 |
| llff | 3 | VGGT | leaves | 0.33 | 0.036 |
| llff | 3 | VGGT | orchids | 0.33 | 0.018 |
| llff | 3 | VGGT | room | 0.04 | 0.011 |
| llff | 3 | VGGT | trex | 0.26 | 0.055 |
| llff | 9 | DA3 | fern | 0.08 | 0.011 |
| llff | 9 | DA3 | flower | 0.27 | 0.052 |
| llff | 9 | DA3 | fortress | 0.19 | 0.008 |
| llff | 9 | DA3 | horns | 0.18 | 0.005 |
| llff | 9 | DA3 | leaves | 0.23 | 0.192 |
| llff | 9 | DA3 | orchids | 0.77 | 0.027 |
| llff | 9 | DA3 | room | 0.05 | 0.003 |
| llff | 9 | DA3 | trex | 0.15 | 0.011 |
| mipnerf360 | 12 | DA3 | bicycle | 0.34 | 0.005 |
| mipnerf360 | 12 | DA3 | bonsai | 0.52 | 0.006 |
| mipnerf360 | 12 | DA3 | counter | 0.45 | 0.003 |
| mipnerf360 | 12 | DA3 | garden | 0.29 | 0.003 |
| mipnerf360 | 12 | DA3 | kitchen | 0.32 | 0.003 |
| mipnerf360 | 12 | DA3 | room | 0.41 | 0.007 |
| mipnerf360 | 12 | DA3 | stump | 1.43 | 0.051 |
| mipnerf360 | 12 | InstantSplat | bicycle | 1.83 | 0.043 |
| mipnerf360 | 12 | InstantSplat | bonsai | 1.26 | 0.059 |
| mipnerf360 | 12 | InstantSplat | counter | 0.95 | 0.010 |
| mipnerf360 | 12 | InstantSplat | garden | 0.84 | 0.016 |
| mipnerf360 | 12 | InstantSplat | kitchen | 0.54 | 0.006 |
| mipnerf360 | 12 | InstantSplat | room | 0.58 | 0.014 |
| mipnerf360 | 12 | InstantSplat | stump | 3.48 | 0.121 |
| mipnerf360 | 24 | DA3 | bicycle | 0.42 | 0.007 |
| mipnerf360 | 24 | DA3 | bonsai | 0.37 | 0.006 |
| mipnerf360 | 24 | DA3 | counter | 0.29 | 0.003 |
| mipnerf360 | 24 | DA3 | garden | 0.26 | 0.003 |
| mipnerf360 | 24 | DA3 | kitchen | 0.31 | 0.003 |
| mipnerf360 | 24 | DA3 | room | 0.32 | 0.004 |
| mipnerf360 | 24 | DA3 | stump | 0.99 | 0.011 |
| mipnerf360 | 24 | InstantSplat | bicycle | 1.44 | 0.040 |
| mipnerf360 | 24 | InstantSplat | bonsai | 1.41 | 0.083 |
| mipnerf360 | 24 | InstantSplat | counter | 0.80 | 0.011 |
| mipnerf360 | 24 | InstantSplat | garden | 0.50 | 0.010 |
| mipnerf360 | 24 | InstantSplat | kitchen | 0.41 | 0.005 |
| mipnerf360 | 24 | InstantSplat | room | 0.86 | 0.013 |
| mipnerf360 | 24 | InstantSplat | stump | 1.36 | 0.030 |
