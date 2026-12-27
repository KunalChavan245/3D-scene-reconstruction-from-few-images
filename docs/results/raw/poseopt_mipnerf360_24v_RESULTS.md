# Results

21 runs.

## Main table

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 24 | vggt | none | 20.32 ± 0.03 | 0.568 ± 0.001 | 0.326 ± 0.000 | 7 | 3 |

## Pose leakage: full-view COLMAP poses vs honest poses (test poses refined in both)

| Dataset | Views | Depth prior | PSNR COLMAP poses | PSNR honest poses | Gap |
|---|---|---|---|---|---|

## Pose leakage controls: pose source vs initialisation vs refinement

| Dataset | Views | Setting | PSNR, test poses refined | PSNR, not refined | Scenes |
|---|---|---|---|---|---|

## Depth priors with matched initialisation (both pose sources start from the VGGT point cloud)

| Dataset | Views | Setting | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR vs no prior | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 24 | COLMAP poses, VGGT init | none | 22.10 ± 0.03 | 0.703 ± 0.001 | 0.250 ± 0.002 | — | 7 | 3 |
| mipnerf360 | 24 | VGGT poses, VGGT init | none | 20.32 ± 0.03 | 0.568 ± 0.001 | 0.326 ± 0.000 | — | 7 | 3 |

## Refining the training poses during optimisation

| Dataset | Views | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error (deg) | Scenes |
|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | 24 | COLMAP poses, VGGT init | none | fixed | 22.10 | — | 22.05 | — | 7 |
| mipnerf360 | 24 | COLMAP poses, VGGT init | none | refined | 22.25 | +0.15 | 21.71 | 0.09 | 7 |
| mipnerf360 | 24 | VGGT poses, VGGT init | none | fixed | 20.32 | — | 17.34 | 0.64 | 7 |
| mipnerf360 | 24 | VGGT poses, VGGT init | none | refined | 21.72 | +1.40 | 18.07 | 0.56 | 7 |

## Where does a prior help or hurt? (by scene type)

| Dataset | Views | Poses | Depth prior | Scene type | ΔPSNR vs no prior | Scenes | Hurt |
|---|---|---|---|---|---|---|---|

## Per-scene gain of each prior

| Dataset | Views | Poses | Depth prior | Scene | ΔPSNR vs no prior |
|---|---|---|---|---|---|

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
