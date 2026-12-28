# Post hoc: does image-space error predict the PSNR cost? (exploratory)

Spearman rho of predictor vs cost over all (scene, camera set) points of a setting, and the mean absolute error (dB) of a line fitted on the noise sets alone when it predicts VGGT's cost.

| Setting | rho rot_deg | rho centre | rho epi_px | rho reproj_px | VGGT MAE rot_deg | VGGT MAE centre | VGGT MAE epi_px | VGGT MAE reproj_px | VGGT cost | VGGT epi px | noise r0.3 epi px |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llff 3v | +0.06 | -0.28 | +0.72 | +0.41 | 1.12 | 0.80 | 0.91 | 4.63 | -0.14 | 0.62 | 1.46 |
| llff 6v | +0.49 | -0.23 | +0.83 | +0.40 | 1.77 | 0.63 | 0.97 | 4.40 | +0.59 | 0.68 | 1.66 |
| llff 9v | +0.58 | +0.07 | +0.77 | +0.26 | 1.75 | 1.97 | 1.09 | 5.07 | +0.87 | 0.63 | 1.54 |
| mipnerf360 12v | +0.07 | +0.28 | +0.63 | +0.42 | 0.75 | 1.33 | 0.57 | 1.25 | +0.85 | 2.25 | 1.73 |
| mipnerf360 24v | +0.05 | +0.37 | +0.83 | +0.63 | 1.48 | 1.86 | 0.61 | 1.57 | +1.78 | 1.68 | 1.84 |

Image-space (epipolar) error has the highest rho in 5 of 5 settings; its VGGT prediction error is at most half the rotation fit's in 1 of 5, and not lower in 0 of 5. Pre-set verdict: **PARTIAL**.
