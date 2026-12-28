# Results

282 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| dtu | 3 | vggt | mono | 22.80 ± 0.00 | 0.799 ± 0.000 | 0.158 ± 0.000 | 15 | 1 |
| dtu | 3 | vggt | none | 20.33 ± 0.00 | 0.780 ± 0.000 | 0.181 ± 0.000 | 15 | 1 |
| dtu | 6 | vggt | mono | 24.47 ± 0.00 | 0.821 ± 0.000 | 0.139 ± 0.000 | 15 | 1 |
| dtu | 6 | vggt | none | 21.20 ± 0.00 | 0.793 ± 0.000 | 0.169 ± 0.000 | 15 | 1 |
| dtu | 9 | vggt | mono | 25.63 ± 0.00 | 0.836 ± 0.000 | 0.125 ± 0.000 | 15 | 1 |
| dtu | 9 | vggt | none | 23.67 ± 0.00 | 0.821 ± 0.000 | 0.141 ± 0.000 | 15 | 1 |
| llff | 3 | anysplat | none | 16.99 ± 0.00 | 0.509 ± 0.000 | 0.333 ± 0.000 | 8 | 1 |
| llff | 3 | vggt | none | 17.18 ± 0.11 | 0.579 ± 0.001 | 0.317 ± 0.001 | 8 | 3 |
| llff | 3 | vggt | vggt | 17.71 ± 0.03 | 0.603 ± 0.001 | 0.298 ± 0.001 | 8 | 3 |
| llff | 3 | vggt | vggt_conf | 17.41 ± 0.05 | 0.589 ± 0.001 | 0.309 ± 0.002 | 8 | 3 |
| llff | 6 | anysplat | none | 17.19 ± 0.00 | 0.502 ± 0.000 | 0.352 ± 0.000 | 8 | 1 |
| llff | 6 | vggt | none | 19.97 ± 0.00 | 0.673 ± 0.000 | 0.261 ± 0.000 | 8 | 1 |
| llff | 9 | anysplat | none | 17.34 ± 0.00 | 0.498 ± 0.000 | 0.358 ± 0.000 | 8 | 1 |
| llff | 9 | vggt | none | 21.67 ± 0.07 | 0.722 ± 0.001 | 0.230 ± 0.001 | 8 | 3 |
| mipnerf360 | 12 | anysplat | none | 15.09 ± 0.00 | 0.289 ± 0.000 | 0.575 ± 0.000 | 7 | 1 |
| mipnerf360 | 12 | vggt | none | 17.41 ± 0.01 | 0.428 ± 0.001 | 0.423 ± 0.001 | 7 | 3 |
| mipnerf360 | 12 | vggt | vggt | 17.55 ± 0.00 | 0.437 ± 0.000 | 0.414 ± 0.000 | 7 | 1 |
| mipnerf360 | 12 | vggt | vggt_conf | 17.43 ± 0.00 | 0.433 ± 0.000 | 0.418 ± 0.000 | 7 | 1 |
| mipnerf360 | 24 | anysplat | none | 16.39 ± 0.00 | 0.237 ± 0.000 | 0.558 ± 0.000 | 1 | 1 |
| mipnerf360 | 24 | vggt | none | 20.30 ± 0.02 | 0.565 ± 0.001 | 0.327 ± 0.001 | 7 | 3 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | Honest poses from | PSNR COLMAP poses | PSNR honest poses | Gap | Scenes |
|---|---|---|---|---|---|---|---|

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|
| dtu | 3 | COLMAP poses, VGGT init | 19.74 | 19.82 | 15 |
| dtu | 3 | VGGT poses, VGGT init | 20.33 | 19.13 | 15 |
| dtu | 6 | COLMAP poses, VGGT init | 21.96 | 21.94 | 15 |
| dtu | 6 | VGGT poses, VGGT init | 21.20 | 19.79 | 15 |
| dtu | 9 | COLMAP poses, VGGT init | 25.62 | 25.56 | 15 |
| dtu | 9 | VGGT poses, VGGT init | 23.67 | 21.35 | 15 |
| llff | 3 | COLMAP poses, VGGT init | 16.82 | 16.68 | 8 |
| llff | 3 | VGGT poses, VGGT init | 17.18 | 16.08 | 8 |
| llff | 6 | COLMAP poses, VGGT init | 20.56 | 20.45 | 8 |
| llff | 6 | VGGT poses, VGGT init | 19.97 | 18.15 | 8 |
| llff | 9 | COLMAP poses, VGGT init | 22.51 | 22.35 | 8 |
| llff | 9 | VGGT poses, VGGT init | 21.67 | 19.49 | 8 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | 18.29 | 18.22 | 7 |
| mipnerf360 | 12 | VGGT poses, VGGT init | 17.41 | 15.97 | 7 |
| mipnerf360 | 24 | COLMAP poses, VGGT init | 22.16 | 22.10 | 7 |
| mipnerf360 | 24 | VGGT poses, VGGT init | 20.30 | 17.33 | 7 |

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| dtu | 3 | COLMAP poses, VGGT init | none | 19.74 ± 0.00 | 0.764 ± 0.000 | 0.188 ± 0.000 | — | 15 | 1 |
| dtu | 3 | COLMAP poses, VGGT init | mono | 22.39 ± 0.00 | 0.790 ± 0.000 | 0.161 ± 0.000 | +2.66 | 15 | 1 |
| dtu | 3 | VGGT poses, VGGT init | none | 20.33 ± 0.00 | 0.780 ± 0.000 | 0.181 ± 0.000 | — | 15 | 1 |
| dtu | 3 | VGGT poses, VGGT init | mono | 22.80 ± 0.00 | 0.799 ± 0.000 | 0.158 ± 0.000 | +2.47 | 15 | 1 |
| dtu | 6 | COLMAP poses, VGGT init | none | 21.96 ± 0.00 | 0.833 ± 0.000 | 0.140 ± 0.000 | — | 15 | 1 |
| dtu | 6 | COLMAP poses, VGGT init | mono | 25.50 ± 0.00 | 0.863 ± 0.000 | 0.110 ± 0.000 | +3.54 | 15 | 1 |
| dtu | 6 | VGGT poses, VGGT init | none | 21.20 ± 0.00 | 0.793 ± 0.000 | 0.169 ± 0.000 | — | 15 | 1 |
| dtu | 6 | VGGT poses, VGGT init | mono | 24.47 ± 0.00 | 0.821 ± 0.000 | 0.139 ± 0.000 | +3.27 | 15 | 1 |
| dtu | 9 | COLMAP poses, VGGT init | none | 25.62 ± 0.00 | 0.903 ± 0.000 | 0.090 ± 0.000 | — | 15 | 1 |
| dtu | 9 | COLMAP poses, VGGT init | mono | 28.71 ± 0.00 | 0.922 ± 0.000 | 0.070 ± 0.000 | +3.09 | 15 | 1 |
| dtu | 9 | VGGT poses, VGGT init | none | 23.67 ± 0.00 | 0.821 ± 0.000 | 0.141 ± 0.000 | — | 15 | 1 |
| dtu | 9 | VGGT poses, VGGT init | mono | 25.63 ± 0.00 | 0.836 ± 0.000 | 0.125 ± 0.000 | +1.97 | 15 | 1 |
| llff | 3 | COLMAP poses, VGGT init | none | 16.82 ± 0.11 | 0.541 ± 0.002 | 0.344 ± 0.003 | — | 8 | 3 |
| llff | 3 | VGGT poses, VGGT init | none | 17.18 ± 0.11 | 0.579 ± 0.001 | 0.317 ± 0.001 | — | 8 | 3 |
| llff | 3 | VGGT poses, VGGT init | vggt | 17.71 ± 0.03 | 0.603 ± 0.001 | 0.298 ± 0.001 | +0.53 | 8 | 3 |
| llff | 3 | VGGT poses, VGGT init | vggt_conf | 17.41 ± 0.05 | 0.589 ± 0.001 | 0.309 ± 0.002 | +0.23 | 8 | 3 |
| llff | 6 | COLMAP poses, VGGT init | none | 20.56 ± 0.00 | 0.692 ± 0.000 | 0.243 ± 0.000 | — | 8 | 1 |
| llff | 6 | VGGT poses, VGGT init | none | 19.97 ± 0.00 | 0.673 ± 0.000 | 0.261 ± 0.000 | — | 8 | 1 |
| llff | 9 | COLMAP poses, VGGT init | none | 22.51 ± 0.04 | 0.751 ± 0.001 | 0.202 ± 0.001 | — | 8 | 3 |
| llff | 9 | VGGT poses, VGGT init | none | 21.67 ± 0.07 | 0.722 ± 0.001 | 0.230 ± 0.001 | — | 8 | 3 |
| mipnerf360 | 12 | COLMAP poses, VGGT init | none | 18.29 ± 0.02 | 0.508 ± 0.001 | 0.382 ± 0.001 | — | 7 | 3 |
| mipnerf360 | 12 | VGGT poses, VGGT init | none | 17.41 ± 0.01 | 0.428 ± 0.001 | 0.423 ± 0.001 | — | 7 | 3 |
| mipnerf360 | 12 | VGGT poses, VGGT init | vggt | 17.55 ± 0.00 | 0.437 ± 0.000 | 0.414 ± 0.000 | +0.14 | 7 | 1 |
| mipnerf360 | 12 | VGGT poses, VGGT init | vggt_conf | 17.43 ± 0.00 | 0.433 ± 0.000 | 0.418 ± 0.000 | +0.02 | 7 | 1 |
| mipnerf360 | 24 | COLMAP poses, VGGT init | none | 22.16 ± 0.05 | 0.704 ± 0.001 | 0.250 ± 0.001 | — | 7 | 3 |
| mipnerf360 | 24 | VGGT poses, VGGT init | none | 20.30 ± 0.02 | 0.565 ± 0.001 | 0.327 ± 0.001 | — | 7 | 3 |

## Refining the training poses during optimisation

| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error (deg) | Scenes |
|---|---|---|---|---|---|---|---|---|---|
| dtu | 3 | COLMAP poses, VGGT init | none | fixed | 19.74 | — | 19.82 | — | 15 |
| dtu | 3 | COLMAP poses, VGGT init | none | refined | 19.87 | +0.13 | 19.74 | 0.09 | 15 |
| dtu | 3 | VGGT poses, VGGT init | none | fixed | 20.33 | — | 19.13 | 0.32 | 15 |
| dtu | 3 | VGGT poses, VGGT init | none | refined | 20.66 | +0.32 | 19.28 | 0.35 | 15 |
| dtu | 6 | COLMAP poses, VGGT init | none | fixed | 21.96 | — | 21.94 | — | 15 |
| dtu | 6 | COLMAP poses, VGGT init | none | refined | 21.97 | +0.01 | 21.54 | 0.08 | 15 |
| dtu | 6 | VGGT poses, VGGT init | none | fixed | 21.20 | — | 19.79 | 0.33 | 15 |
| dtu | 6 | VGGT poses, VGGT init | none | refined | 22.25 | +1.06 | 19.81 | 0.38 | 15 |
| dtu | 9 | COLMAP poses, VGGT init | none | fixed | 25.62 | — | 25.56 | — | 15 |
| dtu | 9 | COLMAP poses, VGGT init | none | refined | 25.82 | +0.21 | 24.12 | 0.09 | 15 |
| dtu | 9 | VGGT poses, VGGT init | none | fixed | 23.67 | — | 21.35 | 0.31 | 15 |
| dtu | 9 | VGGT poses, VGGT init | none | refined | 26.15 | +2.48 | 21.60 | 0.36 | 15 |

## Depth-prior weight (λ_depth) ablation

| Dataset | Views | Poses | Depth prior | λ_depth | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| dtu | 3 | vggt (poseopt) | vggt | 0.8 | 22.94 ± 0.00 | 0.830 ± 0.000 | 0.143 ± 0.000 | +2.28 | 15 | 1 |
| dtu | 6 | vggt (poseopt) | vggt | 0.8 | 23.69 ± 0.00 | 0.857 ± 0.000 | 0.122 ± 0.000 | +1.44 | 15 | 1 |
| dtu | 9 | vggt (poseopt) | vggt | 0.8 | 26.24 ± 0.00 | 0.904 ± 0.000 | 0.088 ± 0.000 | +0.09 | 15 | 1 |
| llff | 3 | vggt (poseopt) | vggt | 0.8 | 18.43 ± 0.03 | 0.657 ± 0.005 | 0.260 ± 0.002 | n/a | 8 | 3 |
| llff | 6 | vggt (poseopt) | vggt | 0.8 | 21.77 ± 0.00 | 0.766 ± 0.000 | 0.187 ± 0.000 | n/a | 8 | 1 |
| llff | 9 | vggt (poseopt) | vggt | 0.8 | 22.81 ± 0.00 | 0.791 ± 0.000 | 0.165 ± 0.000 | n/a | 8 | 1 |
| mipnerf360 | 12 | vggt (poseopt) | vggt | 0.8 | 18.36 ± 0.06 | 0.507 ± 0.003 | 0.370 ± 0.001 | n/a | 7 | 3 |
| mipnerf360 | 24 | vggt (poseopt) | vggt | 0.8 | 21.91 ± 0.00 | 0.674 ± 0.000 | 0.260 ± 0.000 | n/a | 7 | 1 |

## Controlled pose perturbation (COLMAP poses + VGGT init, known training-pose errors)

| Dataset | Views | Training poses | Rotation error (deg) | Centre error | Focal error | PSNR, test poses refined | Δ vs exact poses | PSNR, not refined | Δ vs exact poses | Scenes |
|---|---|---|---|---|---|---|---|---|---|---|
| llff | 3 | exact (COLMAP) | 0.00 | 0.000 | 0.000 | 16.82 | — | 16.68 | — | 8 |
| llff | 3 | noise f0.02 | 0.00 | 0.000 | 0.020 | 15.28 | -1.54 | 14.98 | -1.70 | 8 |
| llff | 3 | noise r0.1 | 0.09 | 0.000 | 0.000 | 16.88 | +0.06 | 16.65 | -0.04 | 8 |
| llff | 3 | noise r0.3 | 0.16 | 0.002 | 0.000 | 16.44 | -0.38 | 16.07 | -0.61 | 8 |
| llff | 3 | noise r1 | 0.90 | 0.004 | 0.000 | 15.17 | -1.65 | 14.36 | -2.32 | 8 |
| llff | 3 | noise t0.01 | 0.00 | 0.006 | 0.000 | 16.74 | -0.08 | 16.56 | -0.12 | 8 |
| llff | 3 | noise t0.03 | 0.00 | 0.018 | 0.000 | 16.42 | -0.39 | 16.16 | -0.53 | 8 |
| llff | 3 | noise r1, refined during training | 0.71 | 0.011 | 0.000 | 16.43 | -0.39 | 15.48 | -1.20 | 8 |
| llff | 3 | noise t0.03, refined during training | 0.13 | 0.010 | 0.000 | 17.13 | +0.32 | 16.54 | -0.14 | 8 |
| llff | 3 | honest VGGT poses (reference) | 0.20 | 0.033 | 0.063 | 17.18 | +0.36 | 16.08 | -0.60 | 8 |
| llff | 6 | exact (COLMAP) | 0.00 | 0.000 | 0.000 | 20.56 | — | 20.45 | — | 8 |
| llff | 6 | noise f0.02 | 0.00 | 0.000 | 0.020 | 16.47 | -4.09 | 16.18 | -4.27 | 8 |
| llff | 6 | noise f0.02, correlated | 0.00 | 0.000 | 0.020 | 20.47 | -0.10 | 20.30 | -0.15 | 8 |
| llff | 6 | noise r0.1 | 0.09 | 0.000 | 0.000 | 19.82 | -0.75 | 19.41 | -1.03 | 8 |
| llff | 6 | noise r0.3 | 0.25 | 0.001 | 0.000 | 18.38 | -2.18 | 17.74 | -2.70 | 8 |
| llff | 6 | noise r0.3, correlated | 0.30 | 0.000 | 0.000 | 17.94 | -2.62 | 16.95 | -3.49 | 8 |
| llff | 6 | noise r1 | 0.90 | 0.004 | 0.000 | 16.04 | -4.52 | 14.87 | -5.57 | 8 |
| llff | 6 | noise r1, correlated | 1.00 | 0.000 | 0.000 | 15.79 | -4.77 | 14.39 | -6.06 | 8 |
| llff | 6 | noise t0.01 | 0.00 | 0.007 | 0.000 | 20.01 | -0.56 | 19.78 | -0.66 | 8 |
| llff | 6 | noise t0.03 | 0.00 | 0.026 | 0.000 | 18.51 | -2.05 | 17.82 | -2.62 | 8 |
| llff | 6 | noise r1, refined during training | 0.48 | 0.011 | 0.000 | 19.09 | -1.48 | 17.82 | -2.63 | 8 |
| llff | 6 | noise t0.03, refined during training | 0.15 | 0.009 | 0.000 | 21.15 | +0.59 | 19.75 | -0.70 | 8 |
| llff | 6 | honest VGGT poses (reference) | 0.25 | 0.026 | 0.044 | 19.97 | -0.59 | 18.15 | -2.30 | 8 |
| llff | 9 | exact (COLMAP) | 0.00 | 0.000 | 0.000 | 22.51 | — | 22.35 | — | 8 |
| llff | 9 | noise f0.02 | 0.00 | 0.000 | 0.020 | 20.83 | -1.68 | 20.01 | -2.35 | 8 |
| llff | 9 | noise f0.02, correlated | 0.00 | 0.000 | 0.020 | 22.36 | -0.15 | 22.12 | -0.23 | 8 |
| llff | 9 | noise r0.1 | 0.10 | 0.000 | 0.000 | 21.32 | -1.19 | 21.01 | -1.35 | 8 |
| llff | 9 | noise r0.3 | 0.27 | 0.001 | 0.000 | 19.69 | -2.82 | 18.84 | -3.52 | 8 |
| llff | 9 | noise r0.3, correlated | 0.30 | 0.000 | 0.000 | 19.41 | -3.10 | 18.28 | -4.07 | 8 |
| llff | 9 | noise r1 | 0.97 | 0.002 | 0.000 | 16.79 | -5.72 | 15.84 | -6.51 | 8 |
| llff | 9 | noise r1, correlated | 1.00 | 0.000 | 0.000 | 17.01 | -5.50 | 15.61 | -6.74 | 8 |
| llff | 9 | noise t0.01 | 0.00 | 0.009 | 0.000 | 21.43 | -1.08 | 20.91 | -1.44 | 8 |
| llff | 9 | noise t0.03 | 0.00 | 0.028 | 0.000 | 19.34 | -3.16 | 18.57 | -3.78 | 8 |
| llff | 9 | noise r1, refined during training | 0.36 | 0.009 | 0.000 | 20.88 | -1.62 | 19.14 | -3.21 | 8 |
| llff | 9 | noise t0.03, refined during training | 0.16 | 0.009 | 0.000 | 23.03 | +0.52 | 20.77 | -1.59 | 8 |
| llff | 9 | honest VGGT poses (reference) | 0.23 | 0.025 | 0.046 | 21.67 | -0.84 | 19.49 | -2.86 | 8 |
| mipnerf360 | 12 | exact (COLMAP) | 0.00 | 0.000 | 0.000 | 18.29 | — | 18.22 | — | 7 |
| mipnerf360 | 12 | noise f0.02 | 0.00 | 0.000 | 0.020 | 16.99 | -1.30 | 16.53 | -1.69 | 7 |
| mipnerf360 | 12 | noise f0.02, correlated | 0.00 | 0.000 | 0.020 | 17.68 | -0.62 | 17.38 | -0.84 | 7 |
| mipnerf360 | 12 | noise r0.1 | 0.10 | 0.000 | 0.000 | 17.88 | -0.41 | 17.63 | -0.60 | 7 |
| mipnerf360 | 12 | noise r0.3 | 0.28 | 0.001 | 0.000 | 17.23 | -1.07 | 16.64 | -1.58 | 7 |
| mipnerf360 | 12 | noise r0.3, correlated | 0.30 | 0.000 | 0.000 | 17.56 | -0.74 | 16.79 | -1.44 | 7 |
| mipnerf360 | 12 | noise r1 | 0.98 | 0.002 | 0.000 | 16.29 | -2.00 | 15.29 | -2.93 | 7 |
| mipnerf360 | 12 | noise r1, correlated | 1.00 | 0.000 | 0.000 | 16.60 | -1.70 | 15.36 | -2.86 | 7 |
| mipnerf360 | 12 | noise t0.01 | 0.00 | 0.009 | 0.000 | 16.74 | -1.55 | 16.01 | -2.22 | 7 |
| mipnerf360 | 12 | noise t0.03 | 0.00 | 0.027 | 0.000 | 15.76 | -2.53 | 14.96 | -3.26 | 7 |
| mipnerf360 | 12 | noise r1, refined during training | 0.73 | 0.005 | 0.000 | 17.32 | -0.97 | 16.17 | -2.06 | 7 |
| mipnerf360 | 12 | noise t0.03, refined during training | 0.32 | 0.026 | 0.000 | 16.30 | -1.99 | 15.46 | -2.77 | 7 |
| mipnerf360 | 12 | honest VGGT poses (reference) | 0.77 | 0.020 | 0.030 | 17.41 | -0.88 | 15.97 | -2.25 | 7 |
| mipnerf360 | 24 | exact (COLMAP) | 0.00 | 0.000 | 0.000 | 22.16 | — | 22.10 | — | 7 |
| mipnerf360 | 24 | noise f0.02 | 0.00 | 0.000 | 0.020 | 19.17 | -2.99 | 18.26 | -3.83 | 7 |
| mipnerf360 | 24 | noise f0.02, correlated | 0.00 | 0.000 | 0.020 | 20.77 | -1.39 | 20.37 | -1.73 | 7 |
| mipnerf360 | 24 | noise r0.1 | 0.10 | 0.000 | 0.000 | 20.94 | -1.22 | 20.53 | -1.57 | 7 |
| mipnerf360 | 24 | noise r0.3 | 0.29 | 0.001 | 0.000 | 19.56 | -2.60 | 18.57 | -3.52 | 7 |
| mipnerf360 | 24 | noise r0.3, correlated | 0.30 | 0.000 | 0.000 | 20.20 | -1.96 | 18.59 | -3.51 | 7 |
| mipnerf360 | 24 | noise r1 | 1.00 | 0.001 | 0.000 | 17.82 | -4.34 | 16.58 | -5.51 | 7 |
| mipnerf360 | 24 | noise r1, correlated | 1.00 | 0.000 | 0.000 | 18.57 | -3.59 | 16.57 | -5.52 | 7 |
| mipnerf360 | 24 | noise t0.01 | 0.00 | 0.010 | 0.000 | 18.92 | -3.24 | 17.89 | -4.21 | 7 |
| mipnerf360 | 24 | noise t0.03 | 0.00 | 0.029 | 0.000 | 17.26 | -4.90 | 16.17 | -5.93 | 7 |
| mipnerf360 | 24 | noise r1, refined during training | 0.54 | 0.005 | 0.000 | 20.43 | -1.73 | 18.98 | -3.12 | 7 |
| mipnerf360 | 24 | noise t0.03, refined during training | 0.34 | 0.021 | 0.000 | 19.01 | -3.14 | 17.56 | -4.53 | 7 |
| mipnerf360 | 24 | honest VGGT poses (reference) | 0.64 | 0.014 | 0.022 | 20.30 | -1.86 | 17.33 | -4.77 | 7 |

## Why do VGGT's pose errors cost less? Pose-geometry consistency test

| Dataset | Views | Case | PSNR | Δ, refined | Δ, not refined | Pairs |
|---|---|---|---|---|---|---|
| llff | 3 | noise r0.3, init via model (aligned to exact poses) | 16.25 | -0.71 | -1.03 | 8 |
| llff | 3 | noise r0.3, init via noisy training cameras | 16.28 | -0.74 | -1.06 | 8 |
| llff | 3 | control: exact poses, init via exact cameras vs via model | 17.02 | +0.06 | +0.02 | 8 |
| llff | 3 | reference: VGGT poses (own init) vs exact poses (init via model) | 17.11 | +0.14 | -0.80 | 8 |
| llff | 9 | noise r0.3, init via model (aligned to exact poses) | 19.15 | -3.41 | -3.92 | 8 |
| llff | 9 | noise r0.3, init via noisy training cameras | 19.14 | -3.32 | -3.83 | 8 |
| llff | 9 | noise t0.03, init via model (aligned to exact poses) | 19.37 | -3.19 | -3.89 | 8 |
| llff | 9 | noise t0.03, init via noisy training cameras | 19.37 | -3.09 | -3.83 | 8 |
| llff | 9 | control: exact poses, init via exact cameras vs via model | 22.46 | -0.10 | -0.11 | 8 |
| llff | 9 | reverse: VGGT poses, init via exact COLMAP cameras vs VGGT's own | 21.47 | -0.22 | -0.10 | 8 |
| llff | 9 | reference: VGGT poses (own init) vs exact poses (init via model) | 21.69 | -0.87 | -2.90 | 8 |
| mipnerf360 | 12 | noise r0.3, init via model (aligned to exact poses) | 17.26 | -1.02 | -1.58 | 7 |
| mipnerf360 | 12 | noise r0.3, init via noisy training cameras | 17.08 | -1.08 | -1.61 | 7 |
| mipnerf360 | 12 | control: exact poses, init via exact cameras vs via model | 18.16 | -0.12 | -0.12 | 7 |
| mipnerf360 | 12 | reference: VGGT poses (own init) vs exact poses (init via model) | 17.43 | -0.85 | -2.22 | 7 |
| mipnerf360 | 24 | noise r0.3, init via model (aligned to exact poses) | 19.47 | -2.63 | -3.55 | 7 |
| mipnerf360 | 24 | noise r0.3, init via noisy training cameras | 19.46 | -2.66 | -3.53 | 7 |
| mipnerf360 | 24 | noise t0.03, init via model (aligned to exact poses) | 17.23 | -4.87 | -5.86 | 7 |
| mipnerf360 | 24 | noise t0.03, init via noisy training cameras | 17.10 | -5.01 | -5.96 | 7 |
| mipnerf360 | 24 | control: exact poses, init via exact cameras vs via model | 22.11 | +0.01 | -0.00 | 7 |
| mipnerf360 | 24 | reverse: VGGT poses, init via exact COLMAP cameras vs VGGT's own | 20.14 | -0.18 | -0.04 | 7 |
| mipnerf360 | 24 | reference: VGGT poses (own init) vs exact poses (init via model) | 20.32 | -1.78 | -4.71 | 7 |

## Other reconstruction methods under both pose sources

| Dataset | Views | Method | PSNR COLMAP poses | PSNR VGGT poses | Honest-pose gap | PSNR COLMAP, not refined | PSNR VGGT, not refined | Gap, not refined | Scenes |
|---|---|---|---|---|---|---|---|---|---|
| dtu | 3 | ours (3DGS, gsplat) | 19.74 | 20.33 | -0.59 | 19.82 | 19.13 | +0.69 | 15 |
| dtu | 3 | FSGS | 20.36 | 21.30 | -0.95 | 20.29 | 19.66 | +0.63 | 15 |
| llff | 3 | ours (3DGS, gsplat) | 16.82 | 17.18 | -0.36 | 16.68 | 16.08 | +0.60 | 8 |
| llff | 3 | FSGS | 19.60 | 18.95 | +0.64 | 19.41 | 17.51 | +1.90 | 8 |
| llff | 9 | ours (3DGS, gsplat) | 22.51 | 21.67 | +0.84 | 22.35 | 19.49 | +2.86 | 8 |
| llff | 9 | FSGS | 24.24 | 23.00 | +1.24 | 24.05 | 20.36 | +3.69 | 8 |
| mipnerf360 | 12 | ours (3DGS, gsplat) | 18.29 | 17.41 | +0.88 | 18.22 | 15.97 | +2.25 | 7 |
| mipnerf360 | 12 | FSGS | 18.76 | 18.00 | +0.76 | 18.67 | 16.44 | +2.22 | 7 |
| mipnerf360 | 24 | ours (3DGS, gsplat) | 22.16 | 20.30 | +1.86 | 22.10 | 17.33 | +4.77 | 7 |
| mipnerf360 | 24 | FSGS | 22.50 | 20.92 | +1.57 | 22.44 | 17.67 | +4.76 | 7 |

## Split-image audit of test-pose refinement

| Dataset | Views | Setting | PSNR seen | PSNR held-out | PSNR none | Inflation (dB) | Refinement gain kept | SSIM seen | SSIM held-out | Scenes |
|---|---|---|---|---|---|---|---|---|---|---|
| dtu | 3 | VGGT poses, prior none | 20.95 | 20.79 | 19.73 | +0.16 | 87% | 0.783 | 0.764 | 15 |
| dtu | 3 | reference poses, prior none, VGGT init | 20.32 | 20.28 | 20.51 | +0.04 | nan% | 0.767 | 0.757 | 15 |
| dtu | 6 | VGGT poses, prior none | 22.01 | 21.76 | 20.50 | +0.25 | 83% | 0.796 | 0.779 | 15 |
| dtu | 6 | reference poses, prior none, VGGT init | 22.89 | 22.81 | 22.88 | +0.08 | -417% | 0.835 | 0.832 | 15 |
| dtu | 9 | VGGT poses, prior none | 24.45 | 24.03 | 21.99 | +0.42 | 83% | 0.824 | 0.806 | 15 |
| dtu | 9 | reference poses, prior none, VGGT init | 26.72 | 26.66 | 26.67 | +0.06 | -24% | 0.905 | 0.902 | 15 |
| llff | 3 | VGGT poses, prior none | 17.34 | 16.66 | 16.18 | +0.67 | 42% | 0.582 | 0.513 | 8 |
| llff | 3 | reference poses, prior none, VGGT init | 16.95 | 16.72 | 16.81 | +0.23 | -69% | 0.544 | 0.513 | 8 |
| llff | 6 | VGGT poses, prior none | 20.15 | 19.37 | 18.26 | +0.78 | 59% | 0.676 | 0.610 | 8 |
| llff | 6 | reference poses, prior none, VGGT init | 20.75 | 20.49 | 20.63 | +0.26 | -117% | 0.694 | 0.674 | 8 |
| llff | 9 | VGGT poses, prior none | 21.78 | 20.90 | 19.57 | +0.88 | 60% | 0.724 | 0.665 | 8 |
| llff | 9 | reference poses, prior none, VGGT init | 22.68 | 22.33 | 22.51 | +0.35 | -109% | 0.753 | 0.733 | 8 |
| mipnerf360 | 12 | VGGT poses, prior none | 17.65 | 17.15 | 16.11 | +0.50 | 68% | 0.432 | 0.379 | 7 |
| mipnerf360 | 12 | reference poses, prior none, VGGT init | 18.57 | 18.41 | 18.50 | +0.17 | -135% | 0.511 | 0.493 | 7 |
| mipnerf360 | 24 | VGGT poses, prior none | 20.55 | 19.86 | 17.46 | +0.69 | 78% | 0.568 | 0.508 | 7 |
| mipnerf360 | 24 | reference poses, prior none, VGGT init | 22.51 | 22.29 | 22.46 | +0.22 | -280% | 0.706 | 0.686 | 7 |

## Confidence-weighting diagnostic (inverted / shuffled weights at the same mean)

| Dataset | Views | Poses | Depth-loss weights | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Δ PSNR vs unweighted | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| llff | 3 | vggt | unweighted (vggt) | 17.71 ± 0.03 | 0.603 ± 0.001 | 0.298 ± 0.001 | +0.00 | 8 | 3 |
| llff | 3 | vggt | confidence (vggt_conf) | 17.41 ± 0.05 | 0.589 ± 0.001 | 0.309 ± 0.002 | -0.31 | 8 | 3 |
| llff | 3 | vggt | confidence inverted | 17.79 ± 0.02 | 0.605 ± 0.000 | 0.296 ± 0.001 | +0.08 | 8 | 3 |
| llff | 3 | vggt | confidence shuffled | 17.73 ± 0.02 | 0.603 ± 0.000 | 0.298 ± 0.000 | +0.02 | 8 | 3 |
| mipnerf360 | 12 | vggt | unweighted (vggt) | 17.55 ± 0.00 | 0.437 ± 0.000 | 0.414 ± 0.000 | +0.00 | 7 | 1 |
| mipnerf360 | 12 | vggt | confidence (vggt_conf) | 17.43 ± 0.00 | 0.433 ± 0.000 | 0.418 ± 0.000 | -0.12 | 7 | 1 |
| mipnerf360 | 12 | vggt | confidence inverted | 17.58 ± 0.00 | 0.436 ± 0.000 | 0.414 ± 0.000 | +0.03 | 7 | 1 |
| mipnerf360 | 12 | vggt | confidence shuffled | 17.53 ± 0.00 | 0.435 ± 0.000 | 0.414 ± 0.000 | -0.02 | 7 | 1 |

## Honest baseline recipe (settings fixed before the run)

| Dataset | Views | Setting | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR not refined | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| dtu | 3 | honest recipe (VGGT poses+init, train-pose refinement, VGGT depth) | 22.94 ± 0.00 | 0.830 ± 0.000 | 0.143 ± 0.000 | 20.81 | 15 | 1 |
| dtu | 3 | honest plain (VGGT poses+init) | 20.33 ± 0.00 | 0.780 ± 0.000 | 0.181 ± 0.000 | 19.13 | 15 | 1 |
| dtu | 3 | leaky (COLMAP/reference poses, VGGT init) | 19.74 ± 0.00 | 0.764 ± 0.000 | 0.188 ± 0.000 | 19.82 | 15 | 1 |
| dtu | 6 | honest recipe (VGGT poses+init, train-pose refinement, VGGT depth) | 23.69 ± 0.00 | 0.857 ± 0.000 | 0.122 ± 0.000 | 20.67 | 15 | 1 |
| dtu | 6 | honest plain (VGGT poses+init) | 21.20 ± 0.00 | 0.793 ± 0.000 | 0.169 ± 0.000 | 19.79 | 15 | 1 |
| dtu | 6 | leaky (COLMAP/reference poses, VGGT init) | 21.96 ± 0.00 | 0.833 ± 0.000 | 0.140 ± 0.000 | 21.94 | 15 | 1 |
| dtu | 9 | honest recipe (VGGT poses+init, train-pose refinement, VGGT depth) | 26.24 ± 0.00 | 0.904 ± 0.000 | 0.088 ± 0.000 | 21.76 | 15 | 1 |
| dtu | 9 | honest plain (VGGT poses+init) | 23.67 ± 0.00 | 0.821 ± 0.000 | 0.141 ± 0.000 | 21.35 | 15 | 1 |
| dtu | 9 | leaky (COLMAP/reference poses, VGGT init) | 25.62 ± 0.00 | 0.903 ± 0.000 | 0.090 ± 0.000 | 25.56 | 15 | 1 |
| llff | 3 | honest recipe (VGGT poses+init, train-pose refinement, VGGT depth) | 18.43 ± 0.03 | 0.657 ± 0.005 | 0.260 ± 0.002 | 16.79 | 8 | 3 |
| llff | 3 | honest plain (VGGT poses+init) | 17.18 ± 0.11 | 0.579 ± 0.001 | 0.317 ± 0.001 | 16.08 | 8 | 3 |
| llff | 3 | leaky (COLMAP/reference poses, VGGT init) | 16.82 ± 0.11 | 0.541 ± 0.002 | 0.344 ± 0.003 | 16.68 | 8 | 3 |
| llff | 6 | honest recipe (VGGT poses+init, train-pose refinement, VGGT depth) | 21.77 ± 0.00 | 0.766 ± 0.000 | 0.187 ± 0.000 | 19.29 | 8 | 1 |
| llff | 6 | honest plain (VGGT poses+init) | 19.97 ± 0.00 | 0.673 ± 0.000 | 0.261 ± 0.000 | 18.15 | 8 | 1 |
| llff | 6 | leaky (COLMAP/reference poses, VGGT init) | 20.56 ± 0.00 | 0.692 ± 0.000 | 0.243 ± 0.000 | 20.45 | 8 | 1 |
| llff | 9 | honest recipe (VGGT poses+init, train-pose refinement, VGGT depth) | 22.81 ± 0.00 | 0.791 ± 0.000 | 0.165 ± 0.000 | 20.27 | 8 | 1 |
| llff | 9 | honest plain (VGGT poses+init) | 21.67 ± 0.07 | 0.722 ± 0.001 | 0.230 ± 0.001 | 19.49 | 8 | 3 |
| llff | 9 | leaky (COLMAP/reference poses, VGGT init) | 22.51 ± 0.04 | 0.751 ± 0.001 | 0.202 ± 0.001 | 22.35 | 8 | 3 |
| mipnerf360 | 12 | honest recipe (VGGT poses+init, train-pose refinement, VGGT depth) | 18.36 ± 0.06 | 0.507 ± 0.003 | 0.370 ± 0.001 | 16.60 | 7 | 3 |
| mipnerf360 | 12 | honest plain (VGGT poses+init) | 17.41 ± 0.01 | 0.428 ± 0.001 | 0.423 ± 0.001 | 15.97 | 7 | 3 |
| mipnerf360 | 12 | leaky (COLMAP/reference poses, VGGT init) | 18.29 ± 0.02 | 0.508 ± 0.001 | 0.382 ± 0.001 | 18.22 | 7 | 3 |
| mipnerf360 | 24 | honest recipe (VGGT poses+init, train-pose refinement, VGGT depth) | 21.91 ± 0.00 | 0.674 ± 0.000 | 0.260 ± 0.000 | 18.32 | 7 | 1 |
| mipnerf360 | 24 | honest plain (VGGT poses+init) | 20.30 ± 0.02 | 0.565 ± 0.001 | 0.327 ± 0.001 | 17.33 | 7 | 3 |
| mipnerf360 | 24 | leaky (COLMAP/reference poses, VGGT init) | 22.16 ± 0.05 | 0.704 ± 0.001 | 0.250 ± 0.001 | 22.10 | 7 | 3 |

## DTU: image quality and geometry (reference poses = robot-arm calibration)

| Views | Setting | PSNR (masked) ↑ | SSIM ↑ | LPIPS ↓ | PSNR (full image) | Accuracy (mm) ↓ | Completeness (mm) ↓ | Chamfer (mm) ↓ | Scans | Geo scans |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | VGGT poses, prior mono | 22.80 | 0.799 | 0.158 | 16.19 | 6.95 | 1.42 | 4.19 | 15 | 13 |
| 3 | VGGT poses, prior none | 20.33 | 0.780 | 0.181 | 13.62 | 6.00 | 1.39 | 3.69 | 15 | 13 |
| 3 | VGGT poses, prior none, method fsgs | 21.30 | 0.785 | 0.189 | 15.32 | 7.81 | 1.63 | 4.72 | 15 | 13 |
| 3 | VGGT poses, prior none, train-pose refinement | 20.66 | 0.808 | 0.164 | 13.62 | 5.94 | 1.40 | 3.67 | 15 | 13 |
| 3 | VGGT poses, prior vggt, ld0.8, train-pose refinement | 22.94 | 0.830 | 0.143 | 15.15 | 4.89 | 1.31 | 3.10 | 15 | 13 |
| 3 | anysplat, prior none, bgwhite | 19.71 | 0.705 | 0.211 | 10.03 | 5.10 | 2.70 | 3.90 | 15 | 13 |
| 3 | reference poses, prior mono, VGGT init | 22.39 | 0.790 | 0.161 | 16.29 | 6.73 | 1.23 | 3.98 | 15 | 13 |
| 3 | reference poses, prior none, VGGT init | 19.74 | 0.764 | 0.188 | 13.40 | 5.74 | 1.16 | 3.45 | 15 | 13 |
| 3 | reference poses, prior none, VGGT init, method fsgs | 20.36 | 0.777 | 0.206 | 13.66 | 7.34 | 1.58 | 4.46 | 15 | 13 |
| 3 | reference poses, prior none, VGGT init, train-pose refinement | 19.87 | 0.770 | 0.186 | 13.46 | 5.72 | 1.24 | 3.48 | 15 | 13 |
| 6 | VGGT poses, prior mono | 24.47 | 0.821 | 0.139 | 18.13 | 6.49 | 1.22 | 3.86 | 15 | 13 |
| 6 | VGGT poses, prior none | 21.20 | 0.793 | 0.169 | 15.26 | 5.87 | 1.02 | 3.45 | 15 | 13 |
| 6 | VGGT poses, prior none, train-pose refinement | 22.25 | 0.848 | 0.132 | 15.71 | 5.92 | 1.12 | 3.52 | 15 | 13 |
| 6 | VGGT poses, prior vggt, ld0.8, train-pose refinement | 23.69 | 0.857 | 0.122 | 16.83 | 4.80 | 1.16 | 2.98 | 15 | 13 |
| 6 | anysplat, prior none, bgwhite | 19.91 | 0.698 | 0.223 | 13.12 | 6.08 | 2.44 | 4.26 | 15 | 13 |
| 6 | reference poses, prior mono, VGGT init | 25.50 | 0.863 | 0.110 | 18.69 | 6.25 | 0.96 | 3.61 | 15 | 13 |
| 6 | reference poses, prior none, VGGT init | 21.96 | 0.833 | 0.140 | 15.58 | 5.40 | 0.83 | 3.11 | 15 | 13 |
| 6 | reference poses, prior none, VGGT init, train-pose refinement | 21.97 | 0.834 | 0.140 | 15.59 | 5.56 | 0.88 | 3.22 | 15 | 13 |
| 9 | VGGT poses, prior mono | 25.63 | 0.836 | 0.125 | 20.59 | 6.10 | 1.16 | 3.63 | 15 | 13 |
| 9 | VGGT poses, prior none | 23.67 | 0.821 | 0.141 | 18.41 | 5.76 | 0.97 | 3.37 | 15 | 13 |
| 9 | VGGT poses, prior none, train-pose refinement | 26.15 | 0.907 | 0.086 | 19.55 | 5.83 | 1.17 | 3.50 | 15 | 13 |
| 9 | VGGT poses, prior vggt, ld0.8, train-pose refinement | 26.24 | 0.904 | 0.088 | 19.86 | 4.17 | 1.07 | 2.62 | 15 | 13 |
| 9 | anysplat, prior none, bgwhite | 20.34 | 0.703 | 0.224 | 13.70 | 5.58 | 2.75 | 4.16 | 15 | 13 |
| 9 | reference poses, prior mono, VGGT init | 28.71 | 0.922 | 0.070 | 22.06 | 5.51 | 0.89 | 3.20 | 15 | 13 |
| 9 | reference poses, prior none, VGGT init | 25.62 | 0.903 | 0.090 | 19.30 | 5.04 | 0.71 | 2.88 | 15 | 13 |
| 9 | reference poses, prior none, VGGT init, train-pose refinement | 25.82 | 0.904 | 0.090 | 19.36 | 5.41 | 0.85 | 3.13 | 15 | 13 |

## Where does a prior help or hurt? (by scene type)

| Dataset | Views | Poses | Depth prior | Scene type | ΔPSNR vs no prior | Scenes | Hurt |
|---|---|---|---|---|---|---|---|
| dtu | 3 | vggt | mono | untagged | +2.47 | 15 | 1 |
| dtu | 6 | vggt | mono | untagged | +3.27 | 15 | 0 |
| dtu | 9 | vggt | mono | untagged | +1.97 | 15 | 0 |
| llff | 3 | vggt | vggt | foliage | +0.36 | 4 | 0 |
| llff | 3 | vggt | vggt | indoor | +1.00 | 2 | 0 |
| llff | 3 | vggt | vggt | lambertian | +0.49 | 1 | 0 |
| llff | 3 | vggt | vggt | reflective | +0.65 | 2 | 0 |
| llff | 3 | vggt | vggt | textured | +0.49 | 1 | 0 |
| llff | 3 | vggt | vggt | textureless | +1.04 | 1 | 0 |
| llff | 3 | vggt | vggt | thin-structures | +0.48 | 5 | 0 |
| llff | 3 | vggt | vggt_conf | foliage | +0.06 | 4 | 1 |
| llff | 3 | vggt | vggt_conf | indoor | +0.69 | 2 | 0 |
| llff | 3 | vggt | vggt_conf | lambertian | +0.22 | 1 | 0 |
| llff | 3 | vggt | vggt_conf | reflective | +0.25 | 2 | 1 |
| llff | 3 | vggt | vggt_conf | textured | +0.22 | 1 | 0 |
| llff | 3 | vggt | vggt_conf | textureless | +0.86 | 1 | 0 |
| llff | 3 | vggt | vggt_conf | thin-structures | +0.14 | 5 | 2 |
| mipnerf360 | 12 | vggt | vggt | foliage | +0.07 | 3 | 0 |
| mipnerf360 | 12 | vggt | vggt | indoor | +0.19 | 4 | 1 |
| mipnerf360 | 12 | vggt | vggt | outdoor | +0.07 | 3 | 0 |
| mipnerf360 | 12 | vggt | vggt | reflective | +0.26 | 2 | 1 |
| mipnerf360 | 12 | vggt | vggt | textured | +0.09 | 1 | 0 |
| mipnerf360 | 12 | vggt | vggt | textureless | +0.07 | 1 | 0 |
| mipnerf360 | 12 | vggt | vggt | thin-structures | +0.14 | 2 | 0 |
| mipnerf360 | 12 | vggt | vggt_conf | foliage | -0.01 | 3 | 2 |
| mipnerf360 | 12 | vggt | vggt_conf | indoor | +0.04 | 4 | 1 |
| mipnerf360 | 12 | vggt | vggt_conf | outdoor | -0.01 | 3 | 2 |
| mipnerf360 | 12 | vggt | vggt_conf | reflective | +0.02 | 2 | 1 |
| mipnerf360 | 12 | vggt | vggt_conf | textured | -0.01 | 1 | 1 |
| mipnerf360 | 12 | vggt | vggt_conf | textureless | +0.07 | 1 | 0 |
| mipnerf360 | 12 | vggt | vggt_conf | thin-structures | +0.05 | 2 | 0 |

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|
| dtu | 3 | vggt | mono | scan103 | +3.57 |
| dtu | 3 | vggt | mono | scan110 | +2.16 |
| dtu | 3 | vggt | mono | scan114 | +0.80 |
| dtu | 3 | vggt | mono | scan21 | +0.66 |
| dtu | 3 | vggt | mono | scan30 | +4.32 |
| dtu | 3 | vggt | mono | scan31 | +2.14 |
| dtu | 3 | vggt | mono | scan34 | +1.65 |
| dtu | 3 | vggt | mono | scan38 | -0.38 |
| dtu | 3 | vggt | mono | scan40 | +1.37 |
| dtu | 3 | vggt | mono | scan41 | +0.87 |
| dtu | 3 | vggt | mono | scan45 | +2.42 |
| dtu | 3 | vggt | mono | scan55 | +1.46 |
| dtu | 3 | vggt | mono | scan63 | +8.24 |
| dtu | 3 | vggt | mono | scan8 | +0.03 |
| dtu | 3 | vggt | mono | scan82 | +7.68 |
| dtu | 6 | vggt | mono | scan103 | +8.55 |
| dtu | 6 | vggt | mono | scan110 | +2.72 |
| dtu | 6 | vggt | mono | scan114 | +3.88 |
| dtu | 6 | vggt | mono | scan21 | +0.34 |
| dtu | 6 | vggt | mono | scan30 | +2.11 |
| dtu | 6 | vggt | mono | scan31 | +2.14 |
| dtu | 6 | vggt | mono | scan34 | +3.56 |
| dtu | 6 | vggt | mono | scan38 | +1.28 |
| dtu | 6 | vggt | mono | scan40 | +2.24 |
| dtu | 6 | vggt | mono | scan41 | +2.34 |
| dtu | 6 | vggt | mono | scan45 | +2.00 |
| dtu | 6 | vggt | mono | scan55 | +2.64 |
| dtu | 6 | vggt | mono | scan63 | +5.38 |
| dtu | 6 | vggt | mono | scan8 | +2.43 |
| dtu | 6 | vggt | mono | scan82 | +7.45 |
| dtu | 9 | vggt | mono | scan103 | +3.82 |
| dtu | 9 | vggt | mono | scan110 | +1.89 |
| dtu | 9 | vggt | mono | scan114 | +3.33 |
| dtu | 9 | vggt | mono | scan21 | +0.17 |
| dtu | 9 | vggt | mono | scan30 | +0.47 |
| dtu | 9 | vggt | mono | scan31 | +2.19 |
| dtu | 9 | vggt | mono | scan34 | +1.54 |
| dtu | 9 | vggt | mono | scan38 | +1.00 |
| dtu | 9 | vggt | mono | scan40 | +1.39 |
| dtu | 9 | vggt | mono | scan41 | +2.18 |
| dtu | 9 | vggt | mono | scan45 | +0.74 |
| dtu | 9 | vggt | mono | scan55 | +2.11 |
| dtu | 9 | vggt | mono | scan63 | +1.53 |
| dtu | 9 | vggt | mono | scan8 | +2.12 |
| dtu | 9 | vggt | mono | scan82 | +5.01 |
| llff | 3 | vggt | vggt | fern | +0.39 |
| llff | 3 | vggt | vggt | flower | +0.34 |
| llff | 3 | vggt | vggt | fortress | +0.49 |
| llff | 3 | vggt | vggt | horns | +0.33 |
| llff | 3 | vggt | vggt | leaves | +0.58 |
| llff | 3 | vggt | vggt | orchids | +0.14 |
| llff | 3 | vggt | vggt | room | +1.04 |
| llff | 3 | vggt | vggt | trex | +0.96 |
| llff | 3 | vggt | vggt_conf | fern | +0.02 |
| llff | 3 | vggt | vggt_conf | flower | +0.07 |
| llff | 3 | vggt | vggt_conf | fortress | +0.22 |
| llff | 3 | vggt | vggt_conf | horns | -0.03 |
| llff | 3 | vggt | vggt_conf | leaves | +0.17 |
| llff | 3 | vggt | vggt_conf | orchids | -0.00 |
| llff | 3 | vggt | vggt_conf | room | +0.86 |
| llff | 3 | vggt | vggt_conf | trex | +0.53 |
| mipnerf360 | 12 | vggt | vggt | bicycle | +0.12 |
| mipnerf360 | 12 | vggt | vggt | bonsai | +0.16 |
| mipnerf360 | 12 | vggt | vggt | counter | -0.00 |
| mipnerf360 | 12 | vggt | vggt | garden | +0.09 |
| mipnerf360 | 12 | vggt | vggt | kitchen | +0.52 |
| mipnerf360 | 12 | vggt | vggt | room | +0.07 |
| mipnerf360 | 12 | vggt | vggt | stump | +0.01 |
| mipnerf360 | 12 | vggt | vggt_conf | bicycle | +0.03 |
| mipnerf360 | 12 | vggt | vggt_conf | bonsai | +0.07 |
| mipnerf360 | 12 | vggt | vggt_conf | counter | -0.03 |
| mipnerf360 | 12 | vggt | vggt_conf | garden | -0.01 |
| mipnerf360 | 12 | vggt | vggt_conf | kitchen | +0.07 |
| mipnerf360 | 12 | vggt | vggt_conf | room | +0.07 |
| mipnerf360 | 12 | vggt | vggt_conf | stump | -0.06 |

## Honest pose accuracy (estimated training poses vs full-view COLMAP)

| Dataset | Views | Model | Scene | Rotation error (deg) | Centre error (rel. to camera spread) |
|---|---|---|---|---|---|
| dtu | 3 | VGGT | scan103 | 0.28 | 0.005 |
| dtu | 3 | VGGT | scan110 | 0.25 | 0.006 |
| dtu | 3 | VGGT | scan114 | 0.19 | 0.004 |
| dtu | 3 | VGGT | scan21 | 0.26 | 0.005 |
| dtu | 3 | VGGT | scan30 | 0.41 | 0.007 |
| dtu | 3 | VGGT | scan31 | 0.30 | 0.005 |
| dtu | 3 | VGGT | scan34 | 0.30 | 0.005 |
| dtu | 3 | VGGT | scan38 | 0.37 | 0.008 |
| dtu | 3 | VGGT | scan40 | 1.05 | 0.015 |
| dtu | 3 | VGGT | scan41 | 0.29 | 0.005 |
| dtu | 3 | VGGT | scan45 | 0.12 | 0.004 |
| dtu | 3 | VGGT | scan55 | 0.27 | 0.006 |
| dtu | 3 | VGGT | scan63 | 0.26 | 0.007 |
| dtu | 3 | VGGT | scan8 | 0.31 | 0.005 |
| dtu | 3 | VGGT | scan82 | 0.17 | 0.003 |
| dtu | 6 | VGGT | scan103 | 0.33 | 0.006 |
| dtu | 6 | VGGT | scan110 | 0.34 | 0.004 |
| dtu | 6 | VGGT | scan114 | 0.26 | 0.004 |
| dtu | 6 | VGGT | scan21 | 0.19 | 0.004 |
| dtu | 6 | VGGT | scan30 | 0.52 | 0.006 |
| dtu | 6 | VGGT | scan31 | 0.34 | 0.005 |
| dtu | 6 | VGGT | scan34 | 0.24 | 0.003 |
| dtu | 6 | VGGT | scan38 | 0.24 | 0.006 |
| dtu | 6 | VGGT | scan40 | 0.75 | 0.012 |
| dtu | 6 | VGGT | scan41 | 0.29 | 0.006 |
| dtu | 6 | VGGT | scan45 | 0.21 | 0.004 |
| dtu | 6 | VGGT | scan55 | 0.26 | 0.004 |
| dtu | 6 | VGGT | scan63 | 0.26 | 0.005 |
| dtu | 6 | VGGT | scan8 | 0.26 | 0.004 |
| dtu | 6 | VGGT | scan82 | 0.52 | 0.005 |
| dtu | 9 | VGGT | scan103 | 0.22 | 0.006 |
| dtu | 9 | VGGT | scan110 | 0.28 | 0.004 |
| dtu | 9 | VGGT | scan114 | 0.17 | 0.003 |
| dtu | 9 | VGGT | scan21 | 0.20 | 0.005 |
| dtu | 9 | VGGT | scan30 | 0.52 | 0.008 |
| dtu | 9 | VGGT | scan31 | 0.29 | 0.006 |
| dtu | 9 | VGGT | scan34 | 0.30 | 0.007 |
| dtu | 9 | VGGT | scan38 | 0.35 | 0.008 |
| dtu | 9 | VGGT | scan40 | 0.44 | 0.006 |
| dtu | 9 | VGGT | scan41 | 0.40 | 0.008 |
| dtu | 9 | VGGT | scan45 | 0.18 | 0.005 |
| dtu | 9 | VGGT | scan55 | 0.27 | 0.004 |
| dtu | 9 | VGGT | scan63 | 0.21 | 0.008 |
| dtu | 9 | VGGT | scan8 | 0.31 | 0.006 |
| dtu | 9 | VGGT | scan82 | 0.46 | 0.005 |
| llff | 3 | AnySplat | fern | 0.15 | 0.051 |
| llff | 3 | AnySplat | flower | 0.46 | 0.072 |
| llff | 3 | AnySplat | fortress | 0.67 | 0.055 |
| llff | 3 | AnySplat | horns | 0.77 | 0.047 |
| llff | 3 | AnySplat | leaves | 0.61 | 0.105 |
| llff | 3 | AnySplat | orchids | 0.43 | 0.039 |
| llff | 3 | AnySplat | room | 0.56 | 0.022 |
| llff | 3 | AnySplat | trex | 0.48 | 0.051 |
| llff | 3 | VGGT | fern | 0.09 | 0.026 |
| llff | 3 | VGGT | flower | 0.17 | 0.072 |
| llff | 3 | VGGT | fortress | 0.18 | 0.023 |
| llff | 3 | VGGT | horns | 0.18 | 0.023 |
| llff | 3 | VGGT | leaves | 0.33 | 0.036 |
| llff | 3 | VGGT | orchids | 0.33 | 0.018 |
| llff | 3 | VGGT | room | 0.04 | 0.011 |
| llff | 3 | VGGT | trex | 0.26 | 0.055 |
| llff | 6 | AnySplat | fern | 0.39 | 0.041 |
| llff | 6 | AnySplat | flower | 0.60 | 0.062 |
| llff | 6 | AnySplat | fortress | 0.49 | 0.057 |
| llff | 6 | AnySplat | horns | 0.59 | 0.044 |
| llff | 6 | AnySplat | leaves | 0.40 | 0.094 |
| llff | 6 | AnySplat | orchids | 1.47 | 0.046 |
| llff | 6 | AnySplat | room | 0.41 | 0.031 |
| llff | 6 | AnySplat | trex | 0.49 | 0.023 |
| llff | 6 | VGGT | fern | 0.14 | 0.018 |
| llff | 6 | VGGT | flower | 0.18 | 0.030 |
| llff | 6 | VGGT | fortress | 0.20 | 0.026 |
| llff | 6 | VGGT | horns | 0.20 | 0.022 |
| llff | 6 | VGGT | leaves | 0.20 | 0.054 |
| llff | 6 | VGGT | orchids | 0.84 | 0.020 |
| llff | 6 | VGGT | room | 0.04 | 0.008 |
| llff | 6 | VGGT | trex | 0.18 | 0.029 |
| llff | 9 | AnySplat | fern | 0.34 | 0.039 |
| llff | 9 | AnySplat | flower | 0.61 | 0.059 |
| llff | 9 | AnySplat | fortress | 0.66 | 0.048 |
| llff | 9 | AnySplat | horns | 0.53 | 0.036 |
| llff | 9 | AnySplat | leaves | 0.34 | 0.079 |
| llff | 9 | AnySplat | orchids | 1.11 | 0.046 |
| llff | 9 | AnySplat | room | 0.34 | 0.038 |
| llff | 9 | AnySplat | trex | 0.52 | 0.020 |
| llff | 9 | VGGT | fern | 0.08 | 0.012 |
| llff | 9 | VGGT | flower | 0.15 | 0.031 |
| llff | 9 | VGGT | fortress | 0.25 | 0.024 |
| llff | 9 | VGGT | horns | 0.22 | 0.014 |
| llff | 9 | VGGT | leaves | 0.24 | 0.069 |
| llff | 9 | VGGT | orchids | 0.64 | 0.016 |
| llff | 9 | VGGT | room | 0.06 | 0.011 |
| llff | 9 | VGGT | trex | 0.22 | 0.024 |
| mipnerf360 | 12 | AnySplat | bicycle | 2.45 | 0.053 |
| mipnerf360 | 12 | AnySplat | bonsai | 2.81 | 0.052 |
| mipnerf360 | 12 | AnySplat | counter | 1.43 | 0.054 |
| mipnerf360 | 12 | AnySplat | garden | 1.71 | 0.057 |
| mipnerf360 | 12 | AnySplat | kitchen | 1.48 | 0.050 |
| mipnerf360 | 12 | AnySplat | room | 2.33 | 0.076 |
| mipnerf360 | 12 | AnySplat | stump | 5.85 | 0.120 |
| mipnerf360 | 12 | VGGT | bicycle | 0.63 | 0.017 |
| mipnerf360 | 12 | VGGT | bonsai | 0.64 | 0.022 |
| mipnerf360 | 12 | VGGT | counter | 0.85 | 0.009 |
| mipnerf360 | 12 | VGGT | garden | 0.30 | 0.009 |
| mipnerf360 | 12 | VGGT | kitchen | 0.62 | 0.010 |
| mipnerf360 | 12 | VGGT | room | 0.92 | 0.031 |
| mipnerf360 | 12 | VGGT | stump | 1.44 | 0.041 |
| mipnerf360 | 24 | AnySplat | bicycle | 1.89 | 0.051 |
| mipnerf360 | 24 | VGGT | bicycle | 0.40 | 0.011 |
| mipnerf360 | 24 | VGGT | bonsai | 0.78 | 0.019 |
| mipnerf360 | 24 | VGGT | counter | 0.73 | 0.010 |
| mipnerf360 | 24 | VGGT | garden | 0.31 | 0.008 |
| mipnerf360 | 24 | VGGT | kitchen | 0.63 | 0.012 |
| mipnerf360 | 24 | VGGT | room | 0.85 | 0.016 |
| mipnerf360 | 24 | VGGT | stump | 0.82 | 0.019 |
