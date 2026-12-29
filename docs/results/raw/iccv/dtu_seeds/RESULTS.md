# Results

180 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| dtu | 3 | vggt | mono | 22.65 ± 0.03 | 0.798 ± 0.000 | 0.160 ± 0.000 | 15 | 2 |
| dtu | 3 | vggt | none | 20.26 ± 0.04 | 0.778 ± 0.000 | 0.182 ± 0.001 | 15 | 2 |
| dtu | 6 | vggt | mono | 24.52 ± 0.04 | 0.822 ± 0.000 | 0.139 ± 0.000 | 15 | 2 |
| dtu | 6 | vggt | none | 21.16 ± 0.11 | 0.793 ± 0.001 | 0.168 ± 0.001 | 15 | 2 |
| dtu | 9 | vggt | mono | 25.72 ± 0.01 | 0.837 ± 0.000 | 0.123 ± 0.000 | 15 | 2 |
| dtu | 9 | vggt | none | 23.62 ± 0.09 | 0.821 ± 0.001 | 0.141 ± 0.001 | 15 | 2 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | Honest poses from | PSNR COLMAP poses | PSNR honest poses | Gap | Scenes |
|---|---|---|---|---|---|---|---|

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|
| dtu | 3 | COLMAP poses, VGGT init | 19.54 | 19.67 | 15 |
| dtu | 3 | VGGT poses, VGGT init | 20.26 | 19.08 | 15 |
| dtu | 6 | COLMAP poses, VGGT init | 21.90 | 21.89 | 15 |
| dtu | 6 | VGGT poses, VGGT init | 21.16 | 19.75 | 15 |
| dtu | 9 | COLMAP poses, VGGT init | 25.42 | 25.37 | 15 |
| dtu | 9 | VGGT poses, VGGT init | 23.62 | 21.33 | 15 |

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| dtu | 3 | COLMAP poses, VGGT init | none | 19.54 ± 0.10 | 0.763 ± 0.001 | 0.190 ± 0.001 | — | 15 | 2 |
| dtu | 3 | COLMAP poses, VGGT init | mono | 22.44 ± 0.03 | 0.790 ± 0.000 | 0.161 ± 0.000 | +2.90 | 15 | 2 |
| dtu | 3 | VGGT poses, VGGT init | none | 20.26 ± 0.04 | 0.778 ± 0.000 | 0.182 ± 0.001 | — | 15 | 2 |
| dtu | 3 | VGGT poses, VGGT init | mono | 22.65 ± 0.03 | 0.798 ± 0.000 | 0.160 ± 0.000 | +2.39 | 15 | 2 |
| dtu | 6 | COLMAP poses, VGGT init | none | 21.90 ± 0.22 | 0.833 ± 0.003 | 0.141 ± 0.003 | — | 15 | 2 |
| dtu | 6 | COLMAP poses, VGGT init | mono | 25.58 ± 0.02 | 0.864 ± 0.000 | 0.109 ± 0.000 | +3.68 | 15 | 2 |
| dtu | 6 | VGGT poses, VGGT init | none | 21.16 ± 0.11 | 0.793 ± 0.001 | 0.168 ± 0.001 | — | 15 | 2 |
| dtu | 6 | VGGT poses, VGGT init | mono | 24.52 ± 0.04 | 0.822 ± 0.000 | 0.139 ± 0.000 | +3.36 | 15 | 2 |
| dtu | 9 | COLMAP poses, VGGT init | none | 25.42 ± 0.12 | 0.904 ± 0.001 | 0.090 ± 0.001 | — | 15 | 2 |
| dtu | 9 | COLMAP poses, VGGT init | mono | 28.68 ± 0.03 | 0.923 ± 0.000 | 0.070 ± 0.000 | +3.26 | 15 | 2 |
| dtu | 9 | VGGT poses, VGGT init | none | 23.62 ± 0.09 | 0.821 ± 0.001 | 0.141 ± 0.001 | — | 15 | 2 |
| dtu | 9 | VGGT poses, VGGT init | mono | 25.72 ± 0.01 | 0.837 ± 0.000 | 0.123 ± 0.000 | +2.10 | 15 | 2 |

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
| dtu | 3 | VGGT poses, prior none | 20.89 | 20.74 | 19.69 | +0.14 | 88% | 0.781 | 0.763 | 15 |
| dtu | 3 | reference poses, prior none, VGGT init | 20.11 | 20.05 | 20.35 | +0.06 | n/a (gain < 0.25 dB) | 0.766 | 0.755 | 15 |
| dtu | 6 | VGGT poses, prior none | 21.96 | 21.73 | 20.45 | +0.23 | 85% | 0.796 | 0.780 | 15 |
| dtu | 6 | reference poses, prior none, VGGT init | 22.85 | 22.75 | 22.85 | +0.10 | n/a (gain < 0.25 dB) | 0.835 | 0.831 | 15 |
| dtu | 9 | VGGT poses, prior none | 24.48 | 24.05 | 22.01 | +0.43 | 83% | 0.823 | 0.805 | 15 |
| dtu | 9 | reference poses, prior none, VGGT init | 26.65 | 26.56 | 26.60 | +0.08 | n/a (gain < 0.25 dB) | 0.905 | 0.903 | 15 |

## Confidence-weighting diagnostic (inverted / shuffled weights at the same mean)

| Dataset | Views | Poses | Depth-loss weights | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Δ PSNR vs unweighted | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|

## Honest baseline recipe (settings fixed before the run)

| Dataset | Views | Setting | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR not refined | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|

## DTU: image quality and geometry (reference poses = robot-arm calibration)

| Views | Setting | PSNR (masked) ↑ | SSIM ↑ | LPIPS ↓ | PSNR (full image) | Accuracy (mm) ↓ | Completeness (mm) ↓ | Chamfer (mm) ↓ | Scans | Geo scans |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | VGGT poses, prior mono | 22.65 | 0.798 | 0.160 | 16.17 | 6.99 | 1.36 | 4.18 | 15 | 13 |
| 3 | VGGT poses, prior none | 20.26 | 0.778 | 0.182 | 13.60 | 5.99 | 1.39 | 3.69 | 15 | 13 |
| 3 | reference poses, prior mono, VGGT init | 22.44 | 0.790 | 0.161 | 16.39 | 6.72 | 1.22 | 3.97 | 15 | 13 |
| 3 | reference poses, prior none, VGGT init | 19.54 | 0.763 | 0.190 | 13.35 | 5.70 | 1.18 | 3.44 | 15 | 13 |
| 6 | VGGT poses, prior mono | 24.52 | 0.822 | 0.139 | 18.24 | 6.47 | 1.21 | 3.84 | 15 | 13 |
| 6 | VGGT poses, prior none | 21.16 | 0.793 | 0.168 | 15.32 | 5.82 | 1.02 | 3.42 | 15 | 13 |
| 6 | reference poses, prior mono, VGGT init | 25.58 | 0.864 | 0.109 | 18.68 | 6.21 | 1.00 | 3.60 | 15 | 13 |
| 6 | reference poses, prior none, VGGT init | 21.90 | 0.833 | 0.141 | 15.59 | 5.36 | 0.82 | 3.09 | 15 | 13 |
| 9 | VGGT poses, prior mono | 25.72 | 0.837 | 0.123 | 20.71 | 6.05 | 1.16 | 3.60 | 15 | 13 |
| 9 | VGGT poses, prior none | 23.62 | 0.821 | 0.141 | 18.36 | 5.77 | 0.99 | 3.38 | 15 | 13 |
| 9 | reference poses, prior mono, VGGT init | 28.68 | 0.923 | 0.070 | 22.14 | 5.51 | 0.86 | 3.19 | 15 | 13 |
| 9 | reference poses, prior none, VGGT init | 25.42 | 0.904 | 0.090 | 19.10 | 5.05 | 0.72 | 2.88 | 15 | 13 |

## Where does a prior help or hurt? (by scene type)

| Dataset | Views | Poses | Depth prior | Scene type | ΔPSNR vs no prior | Scenes | Hurt |
|---|---|---|---|---|---|---|---|
| dtu | 3 | vggt | mono | untagged | +2.39 | 15 | 0 |
| dtu | 6 | vggt | mono | untagged | +3.36 | 15 | 0 |
| dtu | 9 | vggt | mono | untagged | +2.10 | 15 | 0 |

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|
| dtu | 3 | vggt | mono | scan103 | +1.74 |
| dtu | 3 | vggt | mono | scan110 | +2.03 |
| dtu | 3 | vggt | mono | scan114 | +1.73 |
| dtu | 3 | vggt | mono | scan21 | +0.62 |
| dtu | 3 | vggt | mono | scan30 | +3.82 |
| dtu | 3 | vggt | mono | scan31 | +2.20 |
| dtu | 3 | vggt | mono | scan34 | +1.39 |
| dtu | 3 | vggt | mono | scan38 | +0.31 |
| dtu | 3 | vggt | mono | scan40 | +1.81 |
| dtu | 3 | vggt | mono | scan41 | +0.46 |
| dtu | 3 | vggt | mono | scan45 | +2.46 |
| dtu | 3 | vggt | mono | scan55 | +1.47 |
| dtu | 3 | vggt | mono | scan63 | +7.53 |
| dtu | 3 | vggt | mono | scan8 | +0.07 |
| dtu | 3 | vggt | mono | scan82 | +8.23 |
| dtu | 6 | vggt | mono | scan103 | +7.91 |
| dtu | 6 | vggt | mono | scan110 | +2.22 |
| dtu | 6 | vggt | mono | scan114 | +4.22 |
| dtu | 6 | vggt | mono | scan21 | +0.40 |
| dtu | 6 | vggt | mono | scan30 | +1.92 |
| dtu | 6 | vggt | mono | scan31 | +2.22 |
| dtu | 6 | vggt | mono | scan34 | +3.82 |
| dtu | 6 | vggt | mono | scan38 | +1.15 |
| dtu | 6 | vggt | mono | scan40 | +2.08 |
| dtu | 6 | vggt | mono | scan41 | +2.49 |
| dtu | 6 | vggt | mono | scan45 | +2.05 |
| dtu | 6 | vggt | mono | scan55 | +2.60 |
| dtu | 6 | vggt | mono | scan63 | +5.35 |
| dtu | 6 | vggt | mono | scan8 | +2.56 |
| dtu | 6 | vggt | mono | scan82 | +9.46 |
| dtu | 9 | vggt | mono | scan103 | +4.15 |
| dtu | 9 | vggt | mono | scan110 | +1.94 |
| dtu | 9 | vggt | mono | scan114 | +3.31 |
| dtu | 9 | vggt | mono | scan21 | +0.24 |
| dtu | 9 | vggt | mono | scan30 | +0.63 |
| dtu | 9 | vggt | mono | scan31 | +2.09 |
| dtu | 9 | vggt | mono | scan34 | +1.77 |
| dtu | 9 | vggt | mono | scan38 | +0.77 |
| dtu | 9 | vggt | mono | scan40 | +1.82 |
| dtu | 9 | vggt | mono | scan41 | +2.39 |
| dtu | 9 | vggt | mono | scan45 | +0.87 |
| dtu | 9 | vggt | mono | scan55 | +2.26 |
| dtu | 9 | vggt | mono | scan63 | +1.79 |
| dtu | 9 | vggt | mono | scan8 | +2.11 |
| dtu | 9 | vggt | mono | scan82 | +5.30 |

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
