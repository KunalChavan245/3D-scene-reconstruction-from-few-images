# Re-scored with stronger test-pose refinement

| Run (all seeds) | Runs | PSNR, no test-pose refinement | PSNR, standard (200 steps) | PSNR, long | PSNR, long+focal | Focal scale found (mean) | Focal error of the estimate (mean) |
|---|---|---|---|---|---|---|---|
| pose-colmap_prior-none_24v_init-prior | 21 | 22.05 | 22.10 | 22.10 | 22.10 | 1.0000 | — |
| pose-colmap_prior-none_24v_init-prior_poseopt | 21 | 21.71 | 22.25 | 22.26 | 22.26 | 1.0000 | — |
| pose-vggt_prior-none_24v | 21 | 17.34 | 20.32 | 20.32 | 20.32 | 1.0000 | 0.0222 |
| pose-vggt_prior-none_24v_poseopt | 21 | 18.07 | 21.72 | 21.73 | 21.73 | 1.0000 | 0.0222 |
