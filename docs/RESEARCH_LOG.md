# Research log

One entry per working session: what was run, the exact command, the result, and what it means.

## 2026-11-15: code base written and CPU-tested

- Wrote the library, scripts and tests (see README section 8).
- `python -m pytest`: 43 tests pass on CPU (PyTorch 2.15, gsplat 1.5.3, Python 3.13).
- `python scripts/demo_synthetic.py`: both protocols run end to end on the synthetic scene and produce `assets/sandbox_check.png`. Synthetic data with simulated priors; not a result.
- Not yet run: the gsplat CUDA path, VGGT inference, Depth Anything V2 inference, any real dataset.
- Design decisions worth remembering:
  - Scene scale is the extent of the *training* cameras in both protocols, so learning rates and densification thresholds do not depend on held-out cameras.
  - The Sim(3) between the COLMAP frame and the estimated frame uses averaged relative rotations plus the spread of camera centres, because three forward-facing cameras can be nearly collinear and a centres-only (Umeyama) fit is then ill-posed.
  - VGGT input is a pure resize to a 518-pixel longest side with both sides multiples of 14 (no crop or padding), so its intrinsics rescale exactly to the training resolution.
  - Default `init` under COLMAP poses is `sfm_train` (points seen by at least 2 training views). `sfm_all` remains available because it is what many papers use.

## 2026-12-22: first GPU run (Milestone A) came out low; two causes fixed

- kunal ran Milestone A on a Kaggle T4 (gsplat 1.5.3, Python 3.13): full-view fern, `--init sfm_all`, 30k steps, resumed once from the step-8000 checkpoint. Result: PSNR 20.27, SSIM 0.816, LPIPS 0.183, 1,225,250 Gaussians. Far below the ~25 dB NeRF reports on fern, while SSIM and LPIPS looked reasonable.
- Cause 1 (protocol and ground truth): `nerf_llff_data` has `SIMPLE_RADIAL` cameras. The loader undistorted every image with `cv2.remap` and the original K, which leaves a pure-black border for one sign of the distortion. That border is in the training images and in the test ground truth, at the same pixels in every view, so no scene can render it. Now LLFF images are used raw as pinhole (the published protocol), and when undistortion is on (Mip-NeRF 360) the result is cropped to the valid region.
- Cause 2 (densification): gsplat 1.5.3's `DefaultStrategy` tests `step % reset_every == 0 & step > 0`, which Python parses as a chained comparison that is always False, so opacity was never reset. That lets floaters and the Gaussian count grow (3DGS relies on the reset to prune them). The training loop now resets opacity itself every `reset_every` steps until densification stops. Fixed upstream on gsplat `main`, not in the 1.5.3 release.
- Rerun (kunal, Kaggle T4, same command plus `--tag fix1`, fresh start, no resume): **PSNR 25.74, SSIM 0.858, LPIPS 0.135**, 952,609 Gaussians, final rgb loss 0.014. That is +5.5 dB over the first run and in line with published full-view LLFF fern numbers (NeRF reports about 25 dB). Milestone A passed; the GPU path is validated.
- The two fixes changed together, so their separate shares are not measured. A CPU reproduction with fern's camera (k1 = 0.01975) put about 1% of pixels pure black and 1% darkened under the old loader.

## Next

Milestone B in `docs/RUNNING_ON_GPU.md`: vanilla 3DGS at 3/6/9 views on all LLFF scenes (leaky protocol), 3 seeds.
