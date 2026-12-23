# Milestone B: vanilla 3DGS on LLFF at 3, 6 and 9 views (leaky protocol)

Run by kunal on a Kaggle T4, finished 2026-12-23. Code at commit `0d0e867` (main after PR #3).
Command: `python scripts/run_sweep.py --dataset llff --views 3 6 9 --seeds 0 1 2 --cells colmap:none`
(full-view COLMAP poses, `init=sfm_train`, no depth prior, 10k steps, LLFF at 1/8 resolution, raw images as pinhole).
72 runs, about 6 to 8 minutes each. Numbers are copied from the `RESULTS.md` and the run log kunal sent back; nothing here is estimated.

## Main table (from `results/RESULTS.md`)

Mean over the 8 scenes within each seed, then mean ± std across the 3 seeds.

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Scenes | Seeds |
|---|---|---|---|---|---|---|---|---|
| llff | 3 | colmap | none | 15.53 ± 0.20 | 0.465 ± 0.004 | 0.420 ± 0.005 | 8 | 3 |
| llff | 6 | colmap | none | 20.11 ± 0.19 | 0.678 ± 0.006 | 0.265 ± 0.005 | 8 | 3 |
| llff | 9 | colmap | none | 22.07 ± 0.16 | 0.761 ± 0.004 | 0.213 ± 0.004 | 8 | 3 |

## Per-scene PSNR (from the run log)

Mean over seeds 0, 1, 2, with the lowest and highest seed in brackets.

| Scene | 3 views | 6 views | 9 views |
|---|---|---|---|
| fern | 17.22 (17.16 to 17.27) | 22.21 (22.11 to 22.26) | 24.40 (24.33 to 24.50) |
| flower | 18.41 (18.34 to 18.49) | 24.05 (24.04 to 24.06) | 25.89 (25.81 to 25.93) |
| fortress | 19.77 (19.33 to 20.18) | 24.27 (24.17 to 24.36) | 27.27 (27.16 to 27.46) |
| horns | 14.42 (14.32 to 14.54) | 16.70 (16.40 to 16.98) | 19.97 (19.42 to 20.56) |
| leaves | 13.56 (13.53 to 13.59) | 16.04 (16.02 to 16.07) | 17.41 (17.33 to 17.51) |
| orchids | 14.39 (14.33 to 14.48) | 16.43 (16.38 to 16.47) | 17.61 (17.57 to 17.66) |
| room | 13.04 (12.02 to 14.91) | 22.86 (21.25 to 24.36) | 22.15 (20.28 to 23.36) |
| trex | 13.45 (12.95 to 14.39) | 18.30 (18.22 to 18.41) | 21.85 (20.98 to 22.53) |

Per-seed room PSNR: 3 views 12.02 / 14.91 / 12.18; 6 views 22.97 / 24.36 / 21.25; 9 views 20.28 / 23.36 / 22.81.

## Notes

- **Room is the only scene where 9 views score below 6 views, and its seeds vary most.** Read as split geometry plus optimisation variance, not a bug:
  - The split is deterministic (every 8th image held out, training views evenly spaced over the rest, the RegNeRF/FSGS convention). Room has 41 images, test views 0, 8, 16, 24, 32, 40. The 6-view training set is 1, 9, 17, 23, 31, 39: every test view has a training view exactly one frame away. The 9-view set (1, 5, 10, 15, 20, 25, 30, 35, 39) is 1.33 frames away on average. Fortress has the same pattern (1.00 vs 1.67) and still gains with 9 views, so the split alone does not explain room; room is also much less constrained (large textureless walls).
  - Seeds change only the random part of the Gaussian initialisation and the order training views are sampled in; the split and the SfM points are identical. Room's spread across seeds is about 1.3 to 1.6 dB at 6 and 9 views, so the 0.7 dB 6-vs-9 difference is within it. 9 views seed 0 (20.28) is the low outlier; the other two seeds (23.36, 22.81) are at the 6-view level.
  - Training converged in every room run (final rgb loss 0.003 to 0.017). At 3 views the best seed (seed 1, 14.91 dB) ended with a higher training loss (0.0067) than the two low seeds (0.0031 and 0.0032): the low seeds fit the 3 training images more tightly and generalise worse, the usual overfitting pattern when a few textureless views leave the geometry free (floaters).
  - Not yet checked: per-test-image PSNR in each run's `results.json` and the renders, which would show whether one test view or the whole set drives the low seeds.
- Seeds matter for room and trex at 3 views; report mean ± std over seeds and per-scene spread in the paper, not single runs.
