# Results

37 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| llff | 3 | mast3r | none | 17.02 ± 0.00 | 0.557 ± 0.000 | 0.326 ± 0.000 | 8 | 1 |
| llff | 9 | mast3r | none | 20.69 ± 0.00 | 0.677 ± 0.000 | 0.270 ± 0.000 | 8 | 1 |
| mipnerf360 | 12 | mast3r | none | 17.07 ± 0.00 | 0.405 ± 0.000 | 0.446 ± 0.000 | 7 | 1 |
| mipnerf360 | 24 | mast3r | none | 19.67 ± 0.00 | 0.519 ± 0.000 | 0.356 ± 0.000 | 7 | 1 |
| mipnerf360 | 48 | vggt | none | 22.06 ± 0.00 | 0.619 ± 0.000 | 0.291 ± 0.000 | 7 | 1 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | Honest poses from | PSNR COLMAP poses | PSNR honest poses | Gap | Scenes |
|---|---|---|---|---|---|---|---|

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|
| mipnerf360 | 48 | COLMAP poses, VGGT init | 25.12 | 25.02 | 7 |
| mipnerf360 | 48 | VGGT poses, VGGT init | 22.06 | 18.18 | 7 |
| llff | 3 | COLMAP poses, MASt3R init | 15.98 | 15.67 | 8 |
| llff | 3 | MASt3R poses, MASt3R init | 17.02 | 15.62 | 8 |
| llff | 9 | COLMAP poses, MASt3R init | 20.86 | 20.70 | 8 |
| llff | 9 | MASt3R poses, MASt3R init | 20.69 | 18.33 | 8 |
| mipnerf360 | 12 | COLMAP poses, MASt3R init | 17.55 | 17.43 | 7 |
| mipnerf360 | 12 | MASt3R poses, MASt3R init | 17.07 | 15.68 | 7 |
| mipnerf360 | 24 | COLMAP poses, MASt3R init | 21.37 | 21.31 | 7 |
| mipnerf360 | 24 | MASt3R poses, MASt3R init | 19.67 | 17.16 | 7 |

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 48 | COLMAP poses, VGGT init | none | 25.12 ± 0.00 | 0.799 ± 0.000 | 0.186 ± 0.000 | — | 7 | 1 |
| mipnerf360 | 48 | VGGT poses, VGGT init | none | 22.06 ± 0.00 | 0.619 ± 0.000 | 0.291 ± 0.000 | — | 7 | 1 |

## Refining the training poses during optimisation

| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error (deg) | Scenes |
|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 48 | COLMAP poses, VGGT init | none | fixed | 25.12 | — | 25.02 | — | 7 |
| mipnerf360 | 48 | COLMAP poses, VGGT init | none | refined | 25.10 | -0.03 | 24.25 | 0.10 | 7 |
| mipnerf360 | 48 | VGGT poses, VGGT init | none | fixed | 22.06 | — | 18.18 | 0.62 | 7 |
| mipnerf360 | 48 | VGGT poses, VGGT init | none | refined | 24.13 | +2.07 | 18.98 | 0.51 | 7 |

## Depth-prior weight (λ_depth) ablation

| Dataset | Views | Poses | Depth prior | λ_depth | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|

## Controlled pose perturbation (COLMAP poses + VGGT init, known training-pose errors)

| Dataset | Views | Training poses | Rotation error (deg) | Centre error | Focal error | PSNR, test poses refined | Δ vs exact poses | PSNR, not refined | Δ vs exact poses | Scenes |
|---|---|---|---|---|---|---|---|---|---|---|

## Why do VGGT's pose errors cost less? Pose-geometry consistency test

| Dataset | Views | Case | PSNR | Δ, refined | Δ, not refined | Pairs |
|---|---|---|---|---|---|---|

## Other reconstruction methods under both pose sources

| Dataset | Views | Method | PSNR COLMAP poses | PSNR VGGT poses | Honest-pose gap | PSNR COLMAP, not refined | PSNR VGGT, not refined | Gap, not refined | Scenes |
|---|---|---|---|---|---|---|---|---|---|

## Split-image audit of test-pose refinement

| Dataset | Views | Setting | PSNR seen | PSNR held-out | PSNR none | Inflation (dB) | Refinement gain kept | SSIM seen | SSIM held-out | Scenes |
|---|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 48 | VGGT poses, prior none | 22.29 | 21.42 | 18.33 | +0.87 | 78% | 0.622 | 0.559 | 7 |
| mipnerf360 | 48 | reference poses, prior none, VGGT init | 25.47 | 25.12 | 25.37 | +0.35 | n/a (gain < 0.25 dB) | 0.800 | 0.778 | 7 |

## Confidence-weighting diagnostic (inverted / shuffled weights at the same mean)

| Dataset | Views | Poses | Depth-loss weights | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Δ PSNR vs unweighted | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|

## Honest baseline recipe (settings fixed before the run)

| Dataset | Views | Setting | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR not refined | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|

## DTU: image quality and geometry (reference poses = robot-arm calibration)

| Views | Setting | PSNR (masked) ↑ | SSIM ↑ | LPIPS ↓ | PSNR (full image) | Accuracy (mm) ↓ | Completeness (mm) ↓ | Chamfer (mm) ↓ | Scans | Geo scans |
|---|---|---|---|---|---|---|---|---|---|---|

## Where does a prior help or hurt? (by scene type)

| Dataset | Views | Poses | Depth prior | Scene type | ΔPSNR vs no prior | Scenes | Hurt |
|---|---|---|---|---|---|---|---|

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|

## Honest pose accuracy (estimated training poses vs full-view COLMAP)

| Dataset | Views | Model | Scene | Rotation error (deg) | Centre error (rel. to camera spread) |
|---|---|---|---|---|---|
| llff | 3 | MASt3R | fern | 0.22 | 0.034 |
| llff | 3 | MASt3R | flower | 0.34 | 0.109 |
| llff | 3 | MASt3R | fortress | 0.39 | 0.021 |
| llff | 3 | MASt3R | horns | 0.23 | 0.013 |
| llff | 3 | MASt3R | leaves | 0.22 | 0.134 |
| llff | 3 | MASt3R | orchids | 0.69 | 0.058 |
| llff | 3 | MASt3R | room | 0.16 | 0.013 |
| llff | 3 | MASt3R | trex | 0.25 | 0.017 |
| llff | 9 | MASt3R | fern | 0.22 | 0.020 |
| llff | 9 | MASt3R | flower | 0.48 | 0.112 |
| llff | 9 | MASt3R | fortress | 0.48 | 0.030 |
| llff | 9 | MASt3R | horns | 0.26 | 0.016 |
| llff | 9 | MASt3R | leaves | 0.33 | 0.160 |
| llff | 9 | MASt3R | orchids | 0.64 | 0.099 |
| llff | 9 | MASt3R | room | 0.14 | 0.018 |
| llff | 9 | MASt3R | trex | 0.29 | 0.032 |
| mipnerf360 | 12 | MASt3R | bicycle | 2.03 | 0.044 |
| mipnerf360 | 12 | MASt3R | bonsai | 1.45 | 0.041 |
| mipnerf360 | 12 | MASt3R | counter | 0.72 | 0.010 |
| mipnerf360 | 12 | MASt3R | garden | 1.03 | 0.017 |
| mipnerf360 | 12 | MASt3R | kitchen | 0.43 | 0.006 |
| mipnerf360 | 12 | MASt3R | room | 0.65 | 0.015 |
| mipnerf360 | 12 | MASt3R | stump | 3.18 | 0.126 |
| mipnerf360 | 24 | MASt3R | bicycle | 1.61 | 0.034 |
| mipnerf360 | 24 | MASt3R | bonsai | 1.63 | 0.084 |
| mipnerf360 | 24 | MASt3R | counter | 0.62 | 0.014 |
| mipnerf360 | 24 | MASt3R | garden | 0.60 | 0.011 |
| mipnerf360 | 24 | MASt3R | kitchen | 0.44 | 0.006 |
| mipnerf360 | 24 | MASt3R | room | 0.88 | 0.014 |
| mipnerf360 | 24 | MASt3R | stump | 1.45 | 0.031 |
| mipnerf360 | 48 | VGGT | bicycle | 0.56 | 0.018 |
| mipnerf360 | 48 | VGGT | bonsai | 0.76 | 0.021 |
| mipnerf360 | 48 | VGGT | counter | 0.76 | 0.009 |
| mipnerf360 | 48 | VGGT | garden | 0.24 | 0.008 |
| mipnerf360 | 48 | VGGT | kitchen | 0.66 | 0.011 |
| mipnerf360 | 48 | VGGT | room | 0.67 | 0.013 |
| mipnerf360 | 48 | VGGT | stump | 0.70 | 0.035 |
