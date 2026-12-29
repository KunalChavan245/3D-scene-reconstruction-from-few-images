# Results

26 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| llff | 3 | colmaptrain | none | 17.37 ± 0.00 | 0.562 ± 0.000 | 0.329 ± 0.000 | 7 | 1 |
| llff | 6 | colmaptrain | none | 21.17 ± 0.00 | 0.726 ± 0.000 | 0.223 ± 0.000 | 7 | 1 |
| llff | 9 | colmaptrain | none | 21.98 ± 0.00 | 0.729 ± 0.000 | 0.219 ± 0.000 | 8 | 1 |
| mipnerf360 | 12 | colmaptrain | none | 18.81 ± 0.00 | 0.485 ± 0.000 | 0.342 ± 0.000 | 1 | 1 |
| mipnerf360 | 24 | colmaptrain | none | 23.12 ± 0.00 | 0.759 ± 0.000 | 0.170 ± 0.000 | 1 | 1 |
| mipnerf360 | 48 | colmaptrain | none | 25.06 ± 0.00 | 0.839 ± 0.000 | 0.127 ± 0.000 | 2 | 1 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | Honest poses from | PSNR COLMAP poses | PSNR honest poses | Gap | Scenes |
|---|---|---|---|---|---|---|---|

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|

## Refining the training poses during optimisation

| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error (deg) | Scenes |
|---|---|---|---|---|---|---|---|---|---|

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
| llff | 3 | COLMAP-train poses, prior none | 17.51 | 17.24 | 16.45 | +0.28 | 74% | 0.565 | 0.527 | 7 |
| llff | 6 | COLMAP-train poses, prior none | 21.39 | 21.12 | 19.35 | +0.27 | 87% | 0.728 | 0.708 | 7 |
| llff | 9 | COLMAP-train poses, prior none | 22.15 | 21.72 | 19.62 | +0.43 | 83% | 0.731 | 0.704 | 8 |
| mipnerf360 | 12 | COLMAP-train poses, prior none | 18.93 | 18.56 | 16.96 | +0.37 | 81% | 0.488 | 0.437 | 1 |
| mipnerf360 | 24 | COLMAP-train poses, prior none | 23.20 | 22.77 | 21.05 | +0.44 | 80% | 0.760 | 0.719 | 1 |
| mipnerf360 | 48 | COLMAP-train poses, prior none | 25.41 | 24.60 | 21.56 | +0.82 | 79% | 0.840 | 0.781 | 2 |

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
| llff | 3 | COLMAP (training views) | fern | 0.53 | 0.048 |
| llff | 3 | COLMAP (training views) | flower | 0.26 | 0.042 |
| llff | 3 | COLMAP (training views) | fortress | 0.13 | 0.004 |
| llff | 3 | COLMAP (training views) | horns | 0.18 | 0.011 |
| llff | 3 | COLMAP (training views) | orchids | 0.22 | 0.002 |
| llff | 3 | COLMAP (training views) | room | 0.26 | 0.027 |
| llff | 3 | COLMAP (training views) | trex | 0.08 | 0.017 |
| llff | 6 | COLMAP (training views) | fern | 0.14 | 0.010 |
| llff | 6 | COLMAP (training views) | flower | 0.11 | 0.014 |
| llff | 6 | COLMAP (training views) | fortress | 0.12 | 0.003 |
| llff | 6 | COLMAP (training views) | horns | 0.20 | 0.007 |
| llff | 6 | COLMAP (training views) | orchids | 0.65 | 0.010 |
| llff | 6 | COLMAP (training views) | room | 0.14 | 0.009 |
| llff | 6 | COLMAP (training views) | trex | 0.14 | 0.020 |
| llff | 9 | COLMAP (training views) | fern | 0.06 | 0.008 |
| llff | 9 | COLMAP (training views) | flower | 0.10 | 0.010 |
| llff | 9 | COLMAP (training views) | fortress | 0.12 | 0.004 |
| llff | 9 | COLMAP (training views) | horns | 0.05 | 0.004 |
| llff | 9 | COLMAP (training views) | leaves | 1.15 | 1.357 |
| llff | 9 | COLMAP (training views) | orchids | 0.70 | 0.011 |
| llff | 9 | COLMAP (training views) | room | 0.38 | 0.013 |
| llff | 9 | COLMAP (training views) | trex | 0.09 | 0.012 |
| mipnerf360 | 12 | COLMAP (training views) | garden | 0.56 | 0.006 |
| mipnerf360 | 24 | COLMAP (training views) | garden | 0.12 | 0.002 |
| mipnerf360 | 48 | COLMAP (training views) | garden | 0.07 | 0.001 |
| mipnerf360 | 48 | COLMAP (training views) | kitchen | 0.30 | 0.004 |
