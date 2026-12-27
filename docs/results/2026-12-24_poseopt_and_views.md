# Training-pose refinement and view counts (1,164 runs, 2026-12-24)

One GPU.ai session (8× RTX 4090, 05:35 to 12:09 machine time, about 6 h of training), run by kunal with `docs/RENTED_GPU_POSEOPT_VIEWS.md`. All 1,164 runs finished with no errors. 3 seeds per cell, 10k steps, test poses refined on every run. Raw tables (verbatim from kunal's summary.zip): [poseopt LLFF 3v](raw/poseopt_llff_3v_RESULTS.md), [poseopt Mip-NeRF 360 12v](raw/poseopt_mipnerf360_12v_RESULTS.md), [LLFF 6v / 9v](raw/llff_6v_9v_RESULTS.md), [Mip-NeRF 360 24v](raw/mipnerf360_24v_RESULTS.md); VGGT pose errors per scene: [raw/poseopt_views_vggt_pose_errors.txt](raw/poseopt_views_vggt_pose_errors.txt).

- **Part A (405 runs):** training poses fixed vs refined during optimisation, LLFF at 3 views and Mip-NeRF 360 at 12 views.
- **Part B (759 runs):** the full 11-cell grid at LLFF 6 and 9 views and Mip-NeRF 360 at 24 views.

## Headline: the cost of honest poses grows with the number of views

![Cost of honest poses across datasets and view counts](figures/pose_cost_vs_views.png)

PSNR with COLMAP poses minus PSNR with VGGT poses, both starting from the VGGT point cloud, no depth prior (from the "pose leakage controls" tables; LLFF 3v and Mip-NeRF 360 12v from the earlier sessions):

| Dataset | Views | COLMAP poses, VGGT init | VGGT poses, VGGT init | Cost, test poses refined | Cost, not refined | VGGT rotation error, mean over scenes |
|---|---|---|---|---|---|---|
| LLFF | 3 | 16.80 | 17.17 | −0.37 | +0.60 | 0.20° |
| LLFF | 6 | 20.67 | 20.04 | +0.63 | +2.33 | 0.25° |
| LLFF | 9 | 22.54 | 21.61 | +0.93 | +2.93 | 0.23° |
| Mip-NeRF 360 | 12 | 18.30 | 17.42 | +0.88 | +2.27 | 0.77° |
| Mip-NeRF 360 | 24 | 22.15 | 20.33 | +1.82 | +4.72 | 0.65° |

(This session's reruns of LLFF 3v and Mip-NeRF 360 12v give −0.26 and +0.87.)

Reading:
- **The earlier claim that honest poses are free on forward-facing scenes holds only at 3 views.** At 6 and 9 views LLFF loses 0.63 and 0.93 dB, and the loss before test-pose refinement is 2.3 to 2.9 dB.
- **VGGT's pose error does not grow with views, but its cost does.** The mean rotation error stays about the same from 3 to 9 views on LLFF (0.20° to 0.25°) and from 12 to 24 views on Mip-NeRF 360 (0.77° to 0.65°). A fixed angular error costs more as the rest of the reconstruction gets sharper: with 3 views the reconstruction is blurry enough that 0.2° hardly shows.
- **Test-pose refinement hides most of the cost everywhere**: 60% or more of the unrefined gap disappears once each test camera is tuned on its own test image.

## Training-pose refinement (Part A)

![Training poses fixed vs refined, Mip-NeRF 360, 12 views](figures/mipnerf360_12v_poseopt_poseopt.png)
![Training poses fixed vs refined, LLFF, 3 views](figures/llff_3v_poseopt_poseopt.png)

| Dataset | Setting | Depth prior | Training poses | PSNR, test poses refined | ΔPSNR | PSNR, not refined | Rotation error |
|---|---|---|---|---|---|---|---|
| Mip-NeRF 360 12v | COLMAP poses, VGGT init | none | fixed | 18.31 | — | 18.24 | — |
| | | | refined | 18.40 | +0.09 | 18.13 | 0.12° |
| | | mono | fixed | 18.54 | — | 18.46 | — |
| | | | refined | 18.63 | +0.09 | 18.34 | 0.11° |
| | VGGT poses, VGGT init | none | fixed | 17.44 | — | 15.98 | 0.77° |
| | | | refined | **18.11** | **+0.67** | 16.42 | 0.69° |
| | | | refined, lr 1e-3 | 17.79 | +0.35 | 16.31 | 1.27° |
| | | mono | fixed | 17.65 | — | 16.12 | 0.77° |
| | | | refined | **18.34** | **+0.69** | 16.56 | 0.69° |
| LLFF 3v | COLMAP poses, VGGT init | none | fixed / refined | 16.78 / 17.10 | +0.32 | 16.65 / 16.51 | — / 0.13° |
| | | mono | fixed / refined | 17.76 / 18.16 | +0.40 | 17.61 / 17.36 | — / 0.14° |
| | VGGT poses, VGGT init | none | fixed / refined | 17.04 / 17.40 | +0.35 | 15.96 / 16.13 | 0.20° / 0.20° |
| | | none | refined, lr 1e-3 | 17.48 | +0.44 | 16.16 | 0.25° |
| | | mono | fixed / refined | 17.90 / 18.26 | +0.37 | 16.65 / 16.76 | 0.20° / 0.20° |

Rotation error is the training cameras' error against full-view COLMAP; for COLMAP poses "refined" is how far refinement moved them away from COLMAP.

Reading:
- **On Mip-NeRF 360 at 12 views, refinement removes most of the honest-pose cost.** VGGT poses gain 0.67 dB (no prior) and 0.69 dB (mono), COLMAP poses 0.09 dB. With both refined the gap falls from 0.87 to 0.29 dB (18.40 vs 18.11; mono 18.63 vs 18.34). The default learning rate (1e-4) beats 10× (1e-3) there.
- **On LLFF at 3 views, refinement helps both pose sources by the same amount** (+0.32 to +0.40 dB), so there it is a general gain, not a fix for pose errors.
- **The refined cameras do not get closer to COLMAP.** At 12 views the rotation error only drops from 0.77° to 0.69°, and at 10× the learning rate it rises to 1.27° while PSNR still gains 0.35 dB. Refined COLMAP cameras move 0.11° to 0.14° away from COLMAP and gain PSNR too. Refinement makes the cameras agree with the reconstruction; it does not recover COLMAP's poses. COLMAP itself is not exact at the 0.1° level.
- **The PSNR before test-pose refinement barely improves** (15.98 → 16.42 at 12 views), so most of what the honest protocol loses is still recovered only by tuning the test cameras.
- **Not run at 24 views**, where the cost is largest (1.82 dB).

## Depth priors at more views (Part B)

Matched initialisation (both pose sources start from the VGGT point cloud), ΔPSNR against the same setting without a prior:

| Dataset | Views | Setting | mono | VGGT depth | VGGT depth, confidence-weighted |
|---|---|---|---|---|---|
| LLFF | 6 | COLMAP poses | +0.70 | +0.32 | +0.21 |
| LLFF | 6 | VGGT poses | +0.51 | +0.43 | +0.12 |
| LLFF | 9 | COLMAP poses | +0.33 | +0.14 | +0.09 |
| LLFF | 9 | VGGT poses | +0.31 | +0.17 | +0.08 |
| Mip-NeRF 360 | 24 | COLMAP poses | +0.11 | +0.01 | −0.05 |
| Mip-NeRF 360 | 24 | VGGT poses | +0.17 | +0.13 | +0.03 |

- **Mono depth stays the best prior on PSNR in every setting**, and the ranking mono > VGGT depth > confidence-weighted VGGT depth holds everywhere except a tie in SSIM at LLFF 6v (VGGT depth 0.686 vs mono 0.684).
- **Prior gains shrink with views**: under VGGT poses, mono gives +0.86 (LLFF 3v, this session), +0.51 (6v), +0.31 (9v); +0.21 (Mip-NeRF 360 12v) and +0.17 (24v).
- **Confidence weighting is again the weakest**, and slightly negative under COLMAP poses at Mip-NeRF 360 24v.

### Main tables

| Dataset | Views | Poses | Depth prior | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|---|
| LLFF | 6 | COLMAP | none | 20.19 ± 0.19 | 0.684 ± 0.004 | 0.263 ± 0.005 |
| LLFF | 6 | COLMAP | mono | **21.45 ± 0.08** | **0.729 ± 0.001** | **0.226 ± 0.001** |
| LLFF | 6 | COLMAP | vggt_conf | 20.58 ± 0.01 | 0.700 ± 0.002 | 0.249 ± 0.001 |
| LLFF | 6 | VGGT | none | 20.04 ± 0.07 | 0.675 ± 0.001 | 0.261 ± 0.001 |
| LLFF | 6 | VGGT | mono | 20.55 ± 0.04 | 0.684 ± 0.001 | 0.253 ± 0.001 |
| LLFF | 6 | VGGT | vggt | 20.47 ± 0.03 | 0.686 ± 0.004 | 0.249 ± 0.000 |
| LLFF | 6 | VGGT | vggt_conf | 20.16 ± 0.03 | 0.679 ± 0.000 | 0.257 ± 0.001 |
| LLFF | 9 | COLMAP | none | 22.13 ± 0.22 | 0.768 ± 0.006 | 0.211 ± 0.005 |
| LLFF | 9 | COLMAP | mono | **23.02 ± 0.05** | **0.794 ± 0.001** | **0.185 ± 0.002** |
| LLFF | 9 | COLMAP | vggt_conf | 22.25 ± 0.08 | 0.770 ± 0.003 | 0.206 ± 0.002 |
| LLFF | 9 | VGGT | none | 21.61 ± 0.07 | 0.721 ± 0.001 | 0.231 ± 0.002 |
| LLFF | 9 | VGGT | mono | 21.92 ± 0.02 | 0.730 ± 0.001 | 0.222 ± 0.000 |
| LLFF | 9 | VGGT | vggt | 21.78 ± 0.01 | 0.730 ± 0.000 | 0.222 ± 0.000 |
| LLFF | 9 | VGGT | vggt_conf | 21.69 ± 0.03 | 0.724 ± 0.001 | 0.227 ± 0.001 |
| Mip-NeRF 360 | 24 | COLMAP | none | 22.53 ± 0.04 | 0.718 ± 0.001 | 0.253 ± 0.001 |
| Mip-NeRF 360 | 24 | COLMAP | mono | **22.97 ± 0.03** | **0.728 ± 0.000** | **0.244 ± 0.000** |
| Mip-NeRF 360 | 24 | COLMAP | vggt_conf | 22.82 ± 0.07 | 0.727 ± 0.002 | 0.246 ± 0.001 |
| Mip-NeRF 360 | 24 | VGGT | none | 20.33 ± 0.05 | 0.567 ± 0.001 | 0.324 ± 0.001 |
| Mip-NeRF 360 | 24 | VGGT | mono | 20.50 ± 0.04 | 0.572 ± 0.001 | 0.321 ± 0.001 |
| Mip-NeRF 360 | 24 | VGGT | vggt | 20.46 ± 0.02 | 0.573 ± 0.001 | 0.318 ± 0.000 |
| Mip-NeRF 360 | 24 | VGGT | vggt_conf | 20.35 ± 0.04 | 0.570 ± 0.001 | 0.322 ± 0.001 |

COLMAP poses start from SfM points, VGGT poses from the VGGT point cloud. In the main tables (where the initialisations differ) honest poses lose 0.15 to 1.10 dB on LLFF 6/9v and 2.20 to 2.47 dB on Mip-NeRF 360 24v.

![LLFF 6 views: depth priors](figures/llff_6v_priors_psnr.png)
![LLFF 9 views: depth priors](figures/llff_9v_priors_psnr.png)
![Mip-NeRF 360 24 views: depth priors](figures/mipnerf360_24v_priors_psnr.png)

## Other observations

- **The VGGT point cloud stops helping COLMAP poses at 24 views on Mip-NeRF 360**: 22.15 with VGGT init vs 22.53 with SfM init. At every other setting VGGT init helped COLMAP poses (LLFF 6v +0.48, 9v +0.41, Mip-NeRF 360 12v +0.23). With 24 views COLMAP's own sparse points are dense enough.
- **Reruns reproduce the earlier sessions** within 0.13 dB: LLFF 3v VGGT no prior 17.04 (earlier 17.17), mono 17.90 (17.85), COLMAP + VGGT init 16.78 (16.80); Mip-NeRF 360 12v 17.44 (17.42) and 18.31 (18.30); LLFF COLMAP no prior 6v 20.19 (Milestone B 20.11), 9v 22.13 (22.07).
- **VGGT pose error per scene** at LLFF 6/9v is 0.04° to 0.84° (orchids worst, 0.84° and 0.64°) and at Mip-NeRF 360 24v 0.31° to 0.85°.

![LLFF 6 views: pose source vs initialisation vs refinement](figures/llff_6v_controls.png)
![LLFF 9 views: pose source vs initialisation vs refinement](figures/llff_9v_controls.png)
![Mip-NeRF 360 24 views: pose source vs initialisation vs refinement](figures/mipnerf360_24v_controls.png)

## Render comparisons

One test view per scene (the middle test view, seed 0), made by `scripts/make_figures.py` on the GPU machine. Rows: COLMAP poses with SfM init, COLMAP poses with VGGT init, VGGT poses with VGGT init. Columns: ground truth, then each depth prior, with the rendered inverse depth under each render and that image's PSNR in its label. Single-view PSNRs differ from the scene means; read them as examples.

What they show:
- **The PSNR lost to VGGT poses is mostly not visible as blur.** In Mip-NeRF 360 garden at 24 views, the VGGT-pose renders look as sharp as the COLMAP-pose renders, yet score about 2.2 dB lower (25.05 vs 27.24, no prior, same VGGT init). Small sub-pixel shifts against the ground-truth image cost PSNR without visible damage, which fits the large gap before test-pose refinement. *Later result (27 Dec):* tuning each test camera's pose and focal length closes only about 0.1 dB of the gap at 24 views, so the cost comes from the reconstruction rather than test-camera misalignment ([details](2026-12-27_mipnerf360_24v_poseopt.md#focal-length-check-test-camera-misregistration-explains-about-01-db)).
- **Mono depth cleans up geometry where COLMAP's sparse start leaves floaters**: LLFF horns at 9 views, 20.19 → 22.59 dB, with a much cleaner depth map.

### Mip-NeRF 360, 24 views

![Mip-NeRF 360 24 views, bicycle](figures/mipnerf360_24v_bicycle_renders.jpg)
![Mip-NeRF 360 24 views, bonsai](figures/mipnerf360_24v_bonsai_renders.jpg)
![Mip-NeRF 360 24 views, counter](figures/mipnerf360_24v_counter_renders.jpg)
![Mip-NeRF 360 24 views, garden](figures/mipnerf360_24v_garden_renders.jpg)
![Mip-NeRF 360 24 views, kitchen](figures/mipnerf360_24v_kitchen_renders.jpg)
![Mip-NeRF 360 24 views, room](figures/mipnerf360_24v_room_renders.jpg)
![Mip-NeRF 360 24 views, stump](figures/mipnerf360_24v_stump_renders.jpg)

### LLFF, 6 views

![LLFF 6 views, fern](figures/llff_6v_fern_renders.jpg)
![LLFF 6 views, flower](figures/llff_6v_flower_renders.jpg)
![LLFF 6 views, fortress](figures/llff_6v_fortress_renders.jpg)
![LLFF 6 views, horns](figures/llff_6v_horns_renders.jpg)
![LLFF 6 views, leaves](figures/llff_6v_leaves_renders.jpg)
![LLFF 6 views, orchids](figures/llff_6v_orchids_renders.jpg)
![LLFF 6 views, room](figures/llff_6v_room_renders.jpg)
![LLFF 6 views, trex](figures/llff_6v_trex_renders.jpg)

### LLFF, 9 views

![LLFF 9 views, fern](figures/llff_9v_fern_renders.jpg)
![LLFF 9 views, flower](figures/llff_9v_flower_renders.jpg)
![LLFF 9 views, fortress](figures/llff_9v_fortress_renders.jpg)
![LLFF 9 views, horns](figures/llff_9v_horns_renders.jpg)
![LLFF 9 views, leaves](figures/llff_9v_leaves_renders.jpg)
![LLFF 9 views, orchids](figures/llff_9v_orchids_renders.jpg)
![LLFF 9 views, room](figures/llff_9v_room_renders.jpg)
![LLFF 9 views, trex](figures/llff_9v_trex_renders.jpg)

