# Related-work search for draft v4 (27 Dec 2026)

Goal: check whether any work through Dec 2026 already makes the paper's main claim:
the cost of honest (training-view-only) poses in few-view 3DGS, measured with matched
initialisation and controlled test-pose refinement, and how it grows with view count.

**Verdict: nothing found makes the main claim.** Several papers question or adjust the
pose protocol (SPARF, SPARS3R, NoPoSplat, Gaussian Scenes), but none measures the cost
across view counts or separates poses from initialisation and test-time refinement.
The novelty sentence in Sec. 2 was narrowed to exactly that, and the papers below are cited.

## Queries (web search, Dec 2026)
- SPARF sparse noisy poses (CVPR 2023) and papers building on it
- pose-free feed-forward Gaussian splatting evaluation protocol, test-view pose alignment (NoPoSplat etc.)
- rethinking evaluation / benchmark for sparse-view novel view synthesis, ground-truth poses from all views
- COLMAP-free few-view 3DGS 2025-2026, sparse unposed images, gap vs ground-truth poses
- "test-time pose" / evaluation-pose alignment, unfair comparison, InstantSplat
- sparse-view 3DGS ground-truth poses from dense views, information leakage, unrealistic assumption
- (earlier in the thread) VGGT sparse-view 3DGS, pose benchmarking for NVS, pose probes

## Papers read and how they differ from ours
| Paper | What it does on poses/evaluation | How we differ |
|---|---|---|
| SPARF, Truong et al., CVPR 2023 | Few-view NeRF from noisy/identity poses; refines test poses for every method incl. fixed-pose baselines; Sim(3) pose error. Closest prior work. | NeRF, 3 views only; no view-count trend; no initialisation control; does not frame dense COLMAP poses as leakage. Cited. |
| SPARS3R, Tang et al., CVPR 2025 | Says dense-view calibration poses are "unrealistic" for sparse settings; says InstantSplat's alignment to GT test poses uses inaccessible information; refines test poses for all methods (500 steps). Fixed 12/24 views. | Proposes a method, does not measure the honest-pose cost, its view-count dependence, or the init/refinement split. Cited. |
| NoPoSplat, Ye et al., ICLR 2025 | Feed-forward, 2 views; optimises target pose with frozen Gaussians "to fairly compare" with GT-pose baselines; evaluation-only step. | Adopts a protocol; no measurement of what it hides. Cited as representative of feed-forward practice. |
| Gaussian Scenes, Paul et al., TMLR 2025 | Pose-free sparse-view with MASt3R poses; notes posed quality "does not directly translate" to pose-free, and that this limits fair comparison. | Qualitative remark, no controlled measurement. Cited. |
| VGGT-X, Liu et al., arXiv 2509.25191 | Dense views: COLMAP-init 3DGS 27.39 vs COLMAP-free 26.40 on Mip-NeRF 360 (~1 dB); test-pose tuning with frozen Gaussians. | Dense setting, whole pipelines, no leakage discussion. Cited. |
| Zaouali et al., arXiv 2612.17828 (Dec 2026) | VGGT + matching for pose-free sparse-view 3DGS on T&T/MVImgNet/LLFF, 3/6/12 views; compares only with InstantSplat; dense COLMAP only as pose reference. | No comparison with COLMAP-pose 3DGS, no leakage analysis. Cited. |
| CrossFit-GS, arXiv 2610.28190 | "Out-of-fold" pose estimation: each frame's pose estimated against a submap that never saw it. Sequences, not sparse views. | About pose estimation for video, not evaluation leakage. Not cited. |
| Benchmarking pose estimation for NVS, Meza et al., arXiv 2603.20428 | Dense captures, compares pose pipelines for NVS. | Dense, no leakage. Not cited. |
| Pose Probes, Gao et al., arXiv 2408.16690 | COLMAP fails at 3 views; uses dense-COLMAP pseudo-GT. | Method paper. Not cited. |
| Not relevant after reading | 2508.15457, 2610.25887, AirSplat 2603.25129, 2603.00697, AIM 2024 sparse challenge 2409.15041, 2610.23039 (abstract) | |

## Not fully read (abstract or not at all)
2604.28193; "Sparse-view pose estimation and reconstruction via analysis by generative synthesis" (NeurIPS 2024); SelfSplat, PF3plat, Splatt3R evaluation sections (assumed to follow NoPoSplat-style target-pose alignment; not verified one by one).

## Rebuttal line
"SPARF and SPARS3R refine test poses for every method, and SPARS3R calls dense calibration
unrealistic; we adopt that practice. What they do not do, and we do, is measure how large
the honest-pose cost is, how it grows from 3 to 24 views, and how much of it the initial
point cloud and test-time refinement account for, with matched controls."
