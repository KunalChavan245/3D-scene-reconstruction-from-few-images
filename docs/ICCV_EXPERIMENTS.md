# Pre-ICCV experiments: plan and analysis fixed before the runs

One script runs everything: `scripts/run_all_iccv.sh` (setup, installs, data) calls `scripts/iccv_runs.py`
(the parts below). How to run it on a rented machine: [RENTED_GPU_ICCV.md](RENTED_GPU_ICCV.md).

Every setting below is fixed in the code before any result exists. No part reads an earlier part's result
to decide what to run. For each part, this page states the claim it tests, the exact comparison, and
which result would count against us. Write-ups must report a result that counts against us as it is.

Noise floor for "a difference" (same rule as `scripts/protocol_flips.py`): larger than
max(0.02 dB, 2 x the largest seed standard deviation in the compared cells). With seed 0 only, a gap
under 0.10 dB PSNR is called a tie.

## Already done, no GPU: protocol flips in the existing results

`scripts/protocol_flips.py` reads the existing tables and lists every comparison whose winner changes
with one evaluation choice. Output: `docs/results/protocol_flips.md`. Result: 46 comparisons, 14 flips.
- Training-pose refinement: 5 of 10.
- Honest vs leaky poses: 3 of 11.
- VGGT init vs SfM init: 1 of 4.
- Mono vs VGGT depth: 5 of 21.

This is the core evidence for point 4: "evaluation protocol choices change scientific conclusions".
The new parts add flips measured under control.

## Parts, in run order (priority)

All parts use seed 0 unless stated. Settings: LLFF 3/6/9 views, Mip-NeRF 360 12/24 views, DTU 3/6/9 views
(15 scans, RegNeRF split, object masks for the image metrics).

### audit: split-image audit of test-pose refinement (friend's idea 1), plus the matched baselines (76 runs)

**Cells.**
- COLMAP poses + VGGT init (`colmap:none:prior`).
- VGGT poses (`vggt:none`).
- Run on LLFF 3/6/9 and 360 12/24, with `--split-eval`. Gaussians are saved (`gaussians_key.zip`).

**Protocol.** NeRF-W's appearance protocol, applied to pose:
- NeRF-W (Martin-Brualla et al., CVPR 2021, Sec. 4.3 / Fig. 5) "optimize[s] ℓ(a) ... using only the left
  half of each image" and evaluates "on only the right half of each image, so as to avoid information leakage".
- We do the same for the test camera pose: refine on one half (200 steps), score the other half, then swap
  halves and average.
- "seen" scores the full-image refined pose on the same half. "none" is the unrefined pose.

**Claim.** Test-pose refinement corrects the camera and does not fit the image content. So most of
its gain survives on the held-out half.

**Counts against us.**
- held-out ≤ none + noise floor in a setting: the refinement gain there is overfitting.
- More than half of the gain is lost (`kept < 50 %` in the table).

If that happens, every "refined" number in the paper must be re-reported with the held-out score,
which then becomes the protocol we recommend.

### noise: controlled pose perturbation (point 1) (304 runs)

**Setup.** COLMAP training cameras + VGGT init, with known errors. The errors are handled exactly
like estimated poses: test cameras are mapped through the same Sim(3), and the test pose is refined.

**Levels.**
- Rotation 0.1 / 0.3 / 1.0°.
- Translation 1 % / 3 % of the camera spread.
- Focal 2 %.
- Rotation 1.0° and translation 3 %, each again with training-pose refinement.

The VGGT rotation errors we measured (0.04–1.44°) are inside this range, so VGGT's real error can be
placed on the noise curve.

**Claim.**
1. The honest-pose cost grows with pose error, and faster with more views (the curve is steeper at 9v
   and 24v than at 3v).
2. Training-pose refinement recovers most of the injected rotation error.
3. Unrefined test scores exaggerate the cost.

**Counts against us.**
- No monotone drop with error.
- VGGT poses do worse than COLMAP + noise at the matching error level (then VGGT's cost is not
  explained by its pose error alone).
- The drop does not grow with view count.

### dtu: new dataset with ground-truth geometry (point 3) (225 runs + Chamfer)

**Cells, on DTU 3/6/9.**
- Reference (robot-arm) poses + VGGT init, and VGGT poses. Both with `--split-eval` and saved Gaussians.
- VGGT poses + training-pose refinement.
- Mono prior with each pose source.

**Metrics.** Masked PSNR/SSIM/LPIPS (unmasked PSNR is stored too). Chamfer / accuracy / completeness
in mm, using the official ground truth and the DTUeval-python protocol (ObsMask, Plane, 20 mm cap)
with 0.5 mm voxels.

**Claim.**
1. The pose-cost-vs-views trend from LLFF/360 also holds on a third dataset.
2. Geometry error tells the same story as image metrics. Or it does not, which is itself a protocol
   finding.

**Counts against us.**
- The honest-pose gap does not grow from 3 to 9 views on DTU.

Report it either way. Geometry is scored for every DTU run in part `geometry`.

### conf: why does confidence weighting hurt? (friend's idea 2) (124 runs + CPU table)

**Cells.** VGGT poses, VGGT depth: unweighted, confidence-weighted, inverted confidence, shuffled
confidence. LLFF 3v uses 3 seeds; 360 12v uses seed 0. `scripts/conf_visibility.py` gives mean
cross-view visibility per confidence quintile.

**Hypothesis.** VGGT's confidence is high where a point is seen by several views. Those pixels are
already constrained by photometric loss, so weighting by confidence moves the depth supervision
away from the pixels that need it.

**Predictions.**
- Visibility rises with confidence.
- inverted ≥ unweighted ≥ soft.
- shuffled ≈ unweighted (if shuffled ≈ soft, the harm comes from the lower total weight, not from
  where it falls).

**Counts against us.**
- Visibility is flat across quintiles, or inverted < soft. Then the hypothesis is wrong, and the paper
  says only "confidence weighting hurts; cause open".

This is correlational evidence plus an intervention, not proof.

### recipe: honest baseline recipe (friend's idea 3) (113 runs)

**Recipe, fixed before any run.**
- VGGT poses + VGGT init.
- Training-pose refinement (lr 1e-4).
- Test-pose refinement.
- Unweighted VGGT depth at λ = 0.8.

λ = 0.8 was chosen on LLFF 3v test scores in the reviewer runs. So LLFF 3v is not a held-out setting
for this recipe, and the paper must say so. The other 7 settings were never used to choose λ.

**Runs.** All 8 settings at seed 0, plus seeds 1–2 at LLFF 3v and 360 12v.

**Framing.** A baseline that future honest-protocol papers should beat, not a new method.
InstantSplat already combines dense init and pose optimisation.

**Counts against us.**
- The recipe is worse than the best existing honest cell in most of the 7 held-out settings.

### fsgs: a second reconstruction method (point 2) (90 runs)

**Setup.** FSGS (VITA-Group/FSGS @a536a64) gets our cameras, our VGGT init and a centred principal
point. It is scored by our evaluator.

**Cells.** COLMAP/reference poses vs VGGT poses, on LLFF 3/9, 360 12/24 and DTU 3.

**Claim.** The honest-pose gap, its growth with views, and the refined/unrefined flip are not
specific to vanilla 3DGS.

**Counts against us.**
- The FSGS gap at 9v / 24v is not larger than at 3v / 12v.
- Refinement does not change FSGS's ranking where it changed ours.

### anysplat: a feed-forward pose-free model (friend's idea 4) (98 runs)

**Setup.** AnySplat (OpenRobotLab @5f5e208, weights lhjiang/anysplat). It predicts its own poses from
the training images only, so it is honest by construction. It is scored with the same Sim(3) mapping
and test-pose refinement. Aspect-preserving input on all 8 settings. The official 448² square crop is
also run on LLFF 3v and 360 12v (scored inside the crop).

**Claim.** The same protocol choices (refined vs unrefined test poses) change how a feed-forward model
compares with per-scene optimisation.

**Counts against us.**
- AnySplat's refined − unrefined gap is about 0 while ours is large. Then refinement mostly matters
  for optimised models; say so.

### why: pose-geometry consistency test (added 2026-12-28, after the corr results; fixed before any run) (90 runs)

**Question.** Why do VGGT's real pose errors cost so much less than random errors of the same size? For example,
at LLFF 9v VGGT costs −0.84 dB, while random rotation 0.3° costs −2.82 dB. And why does the cost grow with views?
The corr part rejected inter-camera agreement as the main reason for rotation and translation (only a shared
focal error is nearly free). pose_consistency.py shows that VGGT's neighbour-relative errors are as large
as costly random noise.

**Hypothesis (pose-geometry consistency).** VGGT's poses and its point-cloud init come from one network and
agree with each other. In the noise part, the init stays aligned to the exact cameras while the training
cameras are perturbed, so every camera disagrees with the geometry it starts from. The cost of a pose error
depends mostly on that disagreement, not on the error itself.

**Cells** (COLMAP poses + VGGT init, seed 0; `init_through=train` unprojects each view's VGGT depth, in
COLMAP units, through that view's training camera, noisy or exact):
- LLFF 9v and 360 24v: exact, rotation 0.3°, translation 3 %, all with the init through the training cameras.
- LLFF 3v and 360 12v: exact and rotation 0.3°, the same.
- Reverse case, LLFF 9v and 360 24v: VGGT poses with VGGT depth unprojected through the exact COLMAP cameras
  (moved into VGGT's frame), `init_through=colmap`.
- Every Δ is paired by scene and seed against its own control. The fixed-init numbers come from the noise
  part (same perturbation seed). Table: "Why do VGGT's pose errors cost less?" in RESULTS.md.

**Predictions and what rejects the hypothesis.**
1. Main test, at 9v and 24v, rot 0.3° and trans 3 %: the noise cost with the init through the noisy cameras
   is at most half the cost with the init aligned to the exact poses, in at least 3 of these 4 cells.
   - Rejected if it is at least 0.75 of the fixed-init cost in at least 3 of 4.
   - In between: partial support, reported as such.
2. Reverse case: VGGT poses with an init that agrees with the exact cameras are at least 0.3 dB worse than
   with VGGT's own init, at both 9v and 24v. Rejected if the difference is under 0.15 dB, or the reverse init
   is better.
3. View count: if 1 holds, the benefit of a consistent init (fixed-init cost minus consistent-init cost, rot
   0.3°) is larger at 9v/24v than at 3v/12v. This only tests whether the hypothesis also explains the growth
   with views.
4. Control: exact poses with the init through the exact cameras vs the usual init. The two inits are not the
   same cloud (VGGT depth through COLMAP intrinsics), so all Δs use their own control. If the control
   differs by more than 0.5 dB, the inits differ in quality, which is a confound to report.

**Counts against us.** Prediction 1 rejected: then consistency is not the explanation either, and the paper
says the cause is open (the noise experiments still show that VGGT's error is not just a random error of
its size).

### matched: comparisons the claims need (added 2026-12-28) (45 runs)

DTU 3/6/9 reference poses + VGGT init + training-pose refinement. "VGGT + training-pose refinement beats
the reference poses" was compared only with unrefined reference poses. Geometry is scored for these runs
too.

### geometry (CPU)

Chamfer for every DTU run. This needs the DTU ground truth, fetched in the background during setup
(two 6.3 GB zips from the official server, read by range requests). If that fails, each run's
`geometry_points.npy` is kept, so it can be scored later.

### seeds: extra seeds (optional, runs last) (272 runs)

**Runs.**
- Seeds 1–2 of the audit cells at LLFF 3/9 and 360 12/24.
- Seeds 1–2 of noise rotation 0.3° and translation 3 % at all 5 settings.

This is the first part to be cut by the cost limit.

## Settings that must be retrained (old Gaussians were not kept)

The split-image audit needs the trained Gaussians. The earlier sessions did not keep them (`full.zip`
was lost). So part `audit` retrains `colmap:none:prior` and `vggt:none` at LLFF 3/6/9 and 360 12/24, and
part `dtu` trains its own. Every new comparison uses these new runs, never the old tables. They also
check that the old numbers reproduce: same code, same split, same seed.

`scripts/honest_eval.py` (friend's idea 5) re-scores any Inria-format `.ply` under this protocol on CPU
or GPU. Nothing in the run list depends on it.

## Time and cost (8x RTX 4090 at $3.20/h, 2 runs per GPU)

The minutes per run come from the earlier sessions. The test mode replaces them with measured
times (`test_report.md`).

| Part | Runs | Hours | Cost |
|---|---|---|---|
| setup + installs + priors | | 0.7 | $2.25 |
| smoke tests (one per part) | | 0.5 | $1.60 |
| audit | 76 | 0.55 | $1.78 |
| noise | 304 | 1.89 | $6.05 |
| dtu | 225 | 1.14 | $3.65 |
| conf | 124 | 0.61 | $1.95 |
| recipe | 113 | 0.66 | $2.10 |
| fsgs | 90 | 1.51 | $4.83 |
| anysplat | 98 | 0.62 | $1.99 |
| geometry | CPU | (overlaps) | |
| seeds (optional) | 272 | 1.84 | $5.90 |
| **total** | **1,302** | **about 10 h** | **about $32** |

Test mode first, on a 1-GPU machine: about 2.5 h, about $1–1.50.

Reserve for reruns: $10. **Total about $44: have $45 on GPU.ai before the test run.** That is $25 on
top of the current $20, within the $70 ceiling.

The FSGS speed is the least certain number (±50 %). With `--max-cost 38`, no new run starts after
about $38. The extra seeds are cut first, and summary.zip is always current.

## Queue 2 (added 2026-12-28, after the main run; written before any of these runs)

Run by `scripts/queue2_iccv.sh` after the DTU seed runs. Each item has its own smoke test and cost cap.

### export: raw files for the paper's figures (no training)
`scripts/export_paper_visuals.py`: DTU scan34 3v mono vs none (scan picked by a fixed rule: median mono-prior
PSNR gain at 3v under VGGT poses), with surface points and their distance to the ground truth; middle-view
renders of COLMAP vs VGGT poses for LLFF fern 3/9v, Mip-NeRF 360 garden 12/24v and stump 24v; training times
for every run; VGGT and mono-depth inference times (GPU, one scene per setting).

### lambda360: depth-prior weight at Mip-NeRF 360, 12 views (49 runs, seed 0)
VGGT poses, mono and VGGT depth, λ ∈ {0.05, 0.2, 0.8, 3.2} (VGGT depth at 0.05 comes from part conf).
- **Prediction** (from LLFF 3v): both priors peak at λ 0.2–0.8, their best PSNR is within 0.15 dB of each
  other, and VGGT depth is better or equal on SSIM/LPIPS.
- **Counts against "the priors tie at tuned weights"**: the best-λ PSNRs differ by more than 0.3 dB.
- Seed 0 only; the seed spread of scene means in this setting is about 0.05 dB.

### views48: Mip-NeRF 360 at 48 views (28 runs, seed 0)
COLMAP poses + VGGT init vs VGGT poses, each with fixed and refined training poses; VGGT on 48 frames.
- **Question**: does the honest-pose cost keep growing (+0.88 dB at 12v, +1.86 at 24v)?
- **Reading, fixed now**: gap(48) ≥ gap(24) + 0.3 dB = still growing; within ±0.3 dB = saturating; more than
  0.3 dB below = shrinking. Shrinking would weaken the "grows with views" claim at the high end; the paper
  must then say so. With training-pose refinement, the 24v gap was 0.53 dB; the same reading applies.

## Queue 3 (added 2026-12-28; written before any of these runs)

Run by `scripts/queue3_iccv.sh` after queue 2, within $10. InstantSplat and MASt3R get their own environment.

### mast3r: a third pose estimator from the pairwise-matching family (60 runs, seed 0)
MASt3R global alignment on the training views only (InstantSplat's settings: complete pair graph, 300 steps,
one shared focal), stored as our prior format. Cells: MASt3R poses + MASt3R points, and COLMAP poses + the same
MASt3R points, at LLFF 3/9v and Mip-NeRF 360 12/24v (the DA3 check's settings).
- **Prediction**: the honest-pose cost grows with views as for VGGT and DA3: LLFF 9v > 3v and 360 24v > 12v,
  each by at least 0.3 dB.
- **Counts against "not a VGGT-family artefact"**: the cost is flat (within 0.3 dB) or falls with views in both
  datasets. Larger absolute costs alone do not count against the trend (MASt3R's poses may simply be worse).

### InstantSplat at 10,000 iterations (22 scenes: 360 24v and 12v first, then LLFF 3v)
- **Question**: is InstantSplat's weak 24-view score (18.42 dB at 1,000 iterations) the iteration count?
- **Prediction**: 10k iterations raise 360 24v by at least 1 dB.
- **Counts against our "InstantSplat is below the honest 3DGS pipeline" reading**: at 10k it reaches or beats
  VGGT poses + training-pose refinement at the same setting (21.72 dB at 360 24v).

## COLMAP on the training views only (added 2026-12-29; written before any of these runs)

Run by `scripts/colmaptrain_on_dtu_machine.sh`. Reviewers' obvious question: at 24-48 views, why not run SfM on
the training photos instead of a feed-forward model? Poses from pycolmap on the training views only (SIFT tuned
for small images, exhaustive matching, incremental mapping, one shared SIMPLE_PINHOLE camera), at LLFF 3/6/9 and
Mip-NeRF 360 12/24/48 views, seed 0. Init: VGGT's depth unprojected through the COLMAP-train cameras (the same
kind of init as the VGGT cell), so only the poses and focal length differ. Test cameras mapped by Sim(3) and
refined, as for VGGT. A scene whose training views are not all registered is a failure: no run, counted.
Training-pose refinement added at 360 24/48v.

- **Comparison**: cost(COLMAP-train) = COLMAP-all poses + VGGT init (part `audit`, `views48`) minus COLMAP-train,
  on the scenes COLMAP-train reconstructed, next to the VGGT cost on the same scenes.
- **Prediction**: COLMAP-train registers every scene at 360 24/48v and LLFF 9v, and fails on some scenes at
  LLFF 3v and 360 12v. Where it registers, its rotation error is below VGGT's, and at 360 24/48v its cost is
  below VGGT's cost by at least half.
- **Reading, fixed now**: if the COLMAP-train cost at 360 48v is ≤ 0.5 dB, the paper says "at dense views,
  SfM on the training photos removes most of the cost; the cost we measure is that of feed-forward
  estimators, and it matters in the few-view regime where SfM fails or is worse". If it is ≥ 1.5 dB, the cost
  is general to honest poses, not specific to feed-forward models. In between: report as partial.
  Registration failures at low view counts are reported as results, not hidden.
