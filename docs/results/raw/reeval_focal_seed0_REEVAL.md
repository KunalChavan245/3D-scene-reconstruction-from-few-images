# Re-scored with stronger test-pose refinement

| Run (all seeds) | Runs | PSNR, no test-pose refinement | PSNR, standard (200 steps) | PSNR, long+focal | Focal scale found (mean) | Focal error of the estimate (mean) |
|---|---|---|---|---|---|---|
| pose-colmap_prior-none_24v_init-prior | 7 | 22.02 | 22.07 | 22.08 | 1.0007 | — |
| pose-colmap_prior-none_24v_init-prior_poseopt | 7 | 21.69 | 22.23 | 22.26 | 1.0009 | — |
| pose-vggt_prior-none_24v | 7 | 17.31 | 20.29 | 20.41 | 1.0026 | 0.0222 |
| pose-vggt_prior-none_24v_poseopt | 7 | 18.03 | 21.71 | 21.86 | 1.0018 | 0.0222 |
