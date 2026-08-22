# Handoff: layered calibration fallback pipeline (RF-DETR -> PnLCalib), event-driven

**Status: every node in the DAG below is now built, verified, AND wired in
-- RANSAC consensus, the plausibility gate, cheap change detection (now
driving `LiveMatchPipeline`'s recalibration trigger, not just a standalone
module), and the PnLCalib async fallback. This doc originally handed off a
concrete architecture decision to a fresh session -- read
`docs/handoff_simpler_homography.md` in full first, especially its "Round
3" section, for the original context this built on (note: this doc's own
"Cheap change/cut detection" item below *corrects* one of Round 3's
conclusions -- the claimed "genuine camera cut" turned out, on closer
inspection, not to be a cut at all).**

## The problem this solves

`pitch_control/cv/calibrate_with_rfdetr.py` (fast, ~52-102ms) is wired into
`LiveMatchPipeline` for periodic recalibration, but has a confirmed,
unfixed failure mode: on a frame with few detected keypoints, a single
misclassified point can wreck the fit, and neither a geometric
cross-check nor a robust loss function fixes it (both built, both tested,
both correct on their own terms -- see `docs/handoff_simpler_homography.md`
Round 3 for the full, verified diagnosis: it's a structural
zero-redundancy problem at low point counts, not a tuning issue).
`pitch_control/cv/pnlcalib.py` (PnLCalib, 693ms MPS / 2.4s CPU per call,
GPL-2.0-isolated subprocess) is the older, slower, more sophisticated
path -- likely more robust on hard frames (it has its own internal
cross-validation machinery; see PnLCalib's `refine_sanity_check`,
`get_keypoints3_from_homography` in `third_party/PnLCalib/utils/
utils_keypoints.py`) but too slow to run every recalibration cycle.

Separately, recalibration currently fires on a blind fixed cadence
(`recalibrate_every_n_frames`), not in response to anything actually
changing in the footage -- this project's own earlier docs
(`docs/handoff_homography_calibration.md` round 6/7) flagged shot-cut
detection as "the next phase, not started" for multi-shot broadcast
robustness, and it still isn't.

This session's design (discussed with the user, not yet implemented):
layer cheap change-detection, a fast model, and a slow-but-robust
fallback model, so PnLCalib's real cost is paid rarely (only on actual
cuts, and only when the fast path fails validation on top of that) while
still getting its accuracy when it matters.

## The pipeline (DAG)

```mermaid
flowchart TD
    A[Frame arrives] --> B["Cheap change detection\n(frame vs last-calibrated reference,\nnot vs previous frame)\n-- BUILT and WIRED into LiveMatchPipeline"]
    B --> C{"Significant change detected?\n(OR periodic safety-net cadence\nas a backstop)"}
    C -->|No| Z["Use current self.homog\n(no recalibration this frame)"]
    C -->|Yes| D["RF-DETR keypoint detection\n~52-102ms -- BUILT"]
    D --> E["Geometric cross-check\nsign-consistency filter -- BUILT"]
    E --> F["RANSAC consensus\n-- BUILT"]
    F --> G["Robust refit\nloss='huber' -- BUILT"]
    G --> H["Plausibility gate\n-- BUILT"]
    H --> I{Passed validation?}
    I -->|Yes| J["Accept: update self.homog"]
    I -->|No| K["PnLCalib fallback\nASYNC subprocess, 693ms-2.4s\ndoesn't block the live pipeline\n-- BUILT"]
    K --> L{"PnLCalib result\npasses validation too?"}
    L -->|Yes, once async result ready| J
    L -->|No -- rare| M["Keep last known-good self.homog\n(existing safety net -- BUILT)"]
    J --> N["Output: self.homog used for\nthis frame's pixel_to_pitch calls"]
    Z --> N
    M --> N
```

Every node is labeled BUILT or NOT YET BUILT above -- take that literally,
it's the actual state as of this doc, not aspirational (updated in a
follow-up session from the original all-NOT-YET-BUILT state -- see the
"What's already built" section below for what changed and why).

## What's already built (verified, tested, don't redo)

- **RF-DETR keypoint detection**: `pitch_control/cv/calibrate_with_rfdetr.py`
  -- `RFDETRKeypointDetector.detect()`. Bypasses a real bug in Roboflow's
  own `inference` package (confirmed via direct testing, not assumed --
  see `docs/handoff_simpler_homography.md` Round 2).
- **Geometric cross-check**: `pitch_control/cv/pitch_keypoints.py::
  geometrically_consistent_detections`. Adapted from PnLCalib's
  `refine_sanity_check` (read directly from source). Verified correct on
  synthetic data (`tests/test_cv_pitch_keypoints.py`). Known limitation,
  not a bug: it's an ordinal check (which side of a reference line), so it
  can't catch a bad point that happens to land on the geometrically-correct
  side of every reference despite being far off in magnitude -- this is
  exactly why RANSAC is still needed on top of it, not instead of it.
- **Robust loss**: `Homography.from_constraints` now takes `loss`/
  `f_scale` (`pitch_control/cv/homography.py`); `calibrate_with_rfdetr.py`
  passes `loss='huber'`. `method='lm'` (the solver) only accepts
  `'linear'` loss -- confirmed from `scipy` source, the code switches to
  `method='trf'` automatically when a non-linear loss is requested. Tested
  across `f_scale` 20 down to 0.5 against the real frame-125 failure case
  (rendered at each setting, not just checked numerically) -- doesn't fix
  it, for a real structural reason (see above), not because the wrong
  `f_scale` was picked.
- **PnLCalib itself**: `pitch_control/cv/pnlcalib.py::calibrate_with_pnlcalib`.
  Already a real, working, tested calibration path -- just not currently
  wired in as a fallback for anything.
- **Fallback-to-last-known-good**: `LiveMatchPipeline._try_recalibrate`
  already catches any exception or too-few-points failure and keeps the
  previous homography. This is the `M` node in the DAG above -- already
  correct, just needs the new PnLCalib-fallback path (`K`/`L`) inserted
  before it's reached, not replaced.
- **RANSAC-style consensus** (`F` in the DAG): `pitch_control/cv/
  homography.py::ransac_filter_point_constraints`, wired into
  `pitch_keypoints.py::constraints_from_detections` (default on) and hence
  into both `calibrate_with_rfdetr.py` and `LiveMatchPipeline.
  _try_recalibrate`. Reuses `cv2.findHomography`'s own RANSAC for its
  inlier mask rather than hand-rolling minimal-subset sampling -- verified
  directly against the real frame-125 failure this doc originally
  diagnosed (`tests/test_cv_calibrate_with_rfdetr.py::
  test_ransac_filter_excludes_the_verified_frame_125_outlier`, run against
  real ONNX weights): correctly excludes the one bad point and the
  surviving 4 fit to <0.01m. Also fixed a real, separate gap found while
  wiring this in: `LiveMatchPipeline._try_recalibrate` was silently doing
  a plain-L2 fit, not the `loss='huber'` robust refit `calibrate_with_
  rfdetr.py` already used -- now fixed to match.
- **Plausibility gate** (`H` in the DAG): `pitch_control/cv/homography.py::
  is_plausible_homography`, wired into `LiveMatchPipeline._try_recalibrate`
  right before a new homography is accepted. Two checks: an extent/
  degeneracy check on the fit's own inlier points (catches NaN/Inf and a
  real, confirmed `cv2.perspectiveTransform` footgun -- a degenerate matrix
  can come back as a silent `(0, 0)` rather than NaN, so this checks the
  homogeneous divisor directly, not just `isfinite` on the output), and a
  jump check against the previous homography (default 10m, calibrated
  against real measured SNGS-078 drift, not guessed: 1-4m normal same-
  camera drift over ~10 frames, 15.5m at the real early pan, 39m/165m
  mean/max on frame 125's unstable 4-point fit). Deliberately does *not*
  reproject full image-frame corners for the extent check -- tried that
  first and rejected it after finding real SNGS-078 corners legitimately
  imply pitch positions >150m away (crowd/stands aren't on the ground
  plane), which would have false-rejected good fits.
- **Cheap change detection** (`B` in the DAG): `pitch_control/cv/
  scene_change.py` (`detect_change_events`/`SceneChangeDetector`).
  **Correction to this doc's original framing, and to
  `docs/handoff_simpler_homography.md` Round 3's "genuine camera cut"
  conclusion**: rendering the *intermediate* SNGS-078 frames (1, 10, 20,
  30, ... 73 -- not just the sparse before/after samples Round 3 checked)
  showed the frame ~0-75 "boundary" is not a cut at all -- it's a
  continuous, smooth camera pan/zoom (the goal frame grows and shifts
  gradually across every intermediate frame, no discrete jump anywhere;
  frame-to-frame difference scores confirm it, drifting smoothly with no
  spike). A frame-vs-*previous*-frame spike detector (the originally
  planned approach, and the first thing tried) has nothing to spike on and
  doesn't work on this footage. Fix: compare each frame against the frame
  at *last calibration* instead of the previous frame -- this catches a
  genuine hard cut (instant jump) and a gradual pan (steadily accumulating
  drift) with the same mechanism, and does keep triggering throughout a
  gradual pan (not just once) since drift keeps accumulating past
  threshold after each reset -- confirmed, not just designed for. Verified
  against all 200 real SNGS-078 frames: fires densely during the two
  actual panning stretches (~frames 1-96 and ~141-191) and fires *zero*
  times during the confirmed-stable middle stretch (~frames 97-141) -- see
  `tests/test_cv_scene_change.py`. Also checked whether player motion
  (rather than crowd texture) was the dominant noise source, since that
  would've motivated masking players out via a detector pass: on a stable-
  window pair, the crowd-only band (no players) scored *higher* (9.15) than
  the pitch-only band *with* players (4.84) -- crowd/compression noise
  dominates, not players, so player-masking wouldn't help and wasn't added.
  **Now wired into `LiveMatchPipeline`** (`change_detection_threshold`
  constructor arg, defaults on): `SceneChangeDetector.update()` runs on
  every frame; a `True` return triggers `_try_recalibrate` independently
  of (OR'd with) the pre-existing `recalibrate_every_n_frames` cadence,
  which now serves purely as a backstop rather than the sole trigger.
  Verified directly (not just "tests still pass"): a controlled big pixel
  change fires a recalibration attempt with `recalibrate_every_n_frames=
  None` (no cadence at all), and an unchanged frame does not re-fire --
  see `tests/test_cv_live.py`'s "event-driven recalibration" section.
  Also calibrated the threshold's real meaning this session: measured the
  actual pixel-score-to-homography-drift relationship on real SNGS-078
  footage (non-linear, not a fixed ratio) so `threshold=15` (the default)
  can be stated as "~4m of expected drift" rather than an arbitrary unit
  -- see the session transcript for the full curve.
- **PnLCalib async fallback** (`K`/`L` in the DAG): `LiveMatchPipeline.
  _maybe_trigger_pnlcalib_fallback`/`_poll_pnlcalib_fallback` (`pitch_
  control/cv/live.py`), enabled via the new `pnlcalib_dir`/`pnlcalib_device`/
  `pnlcalib_flip_x` constructor args (all optional; the fallback is fully
  inert, same as before, when `pnlcalib_dir` isn't given). Genuinely async:
  a single-worker `concurrent.futures.ThreadPoolExecutor`, at most one job
  in flight at a time, triggered whenever the fast RF-DETR path fails or
  its result fails the plausibility gate. The frame is written to a temp
  file (PnLCalib's subprocess CLI needs a real file path) and deleted by
  the background job once done. A later recalibration tick picks up the
  result (non-blocking `future.done()` check) and runs it through the same
  `is_plausible_homography` gate as the fast path -- but against a generic
  15%-inset 3x3 probe grid, not real detected keypoints, since PnLCalib's
  JSON output contract (`dump_params.py`) doesn't expose which keypoints it
  used internally; extending that contract was out of scope here. Tests
  (`tests/test_cv_live.py`, `pnlcalib` section) patch `PnLCalibWorker.
  calibrate` rather than exercising the real subprocess/third_party setup.
  **Updated in a later session**: the fallback now runs through a
  persistent `PnLCalibWorker` (`pnlcalib_worker.py`) held for the
  pipeline's lifetime, not a fresh one-shot `calibrate_with_pnlcalib`
  subprocess per trigger -- a real, measured ~2.9-9.2x per-call speedup
  on repeat triggers within the same match, since the one-shot path's
  dominant cost was reloading ~530MB of weights every call, not the
  inference itself. See `docs/handoff_faster_homography.md` for the full
  latency investigation. `LiveMatchPipeline.close()` (or context-manager
  use) shuts the worker down explicitly.

## Line detection: classical CV ruled out, PnLCalib's own line model extracted instead (built)

A follow-up session picked up "line detection, not just points" (the
former item 1 here). **Don't redo the classical-CV investigation below --
it was real, thorough, and the negative results are load-bearing.**

**Classical CV (white-line segmentation + Hough), tested rigorously,
mostly ruled out.** This project already tried this once before
(`pitch_control/cv/markings.py`, deleted -- see
`docs/handoff_simpler_homography.md` Round 1): Hough detection itself is
trivial, but no per-pixel classical signal (brightness-delta, HSV
saturation, morphological top-hat, cross-sectional width) could tell a
real painted line apart from a mowing-stripe seam. This session
re-verified that finding is still correct on fresh real pixels, then went
further with signals Round 1 never tried:
- **Grass-flanks-both-sides check**: fails outright -- a mowing-stripe
  seam has grass on both flanks *by construction* (it's a boundary
  between two shades of grass), so this can never reject it.
- **Structure-tensor coherence** (windowed gradient anisotropy): doesn't
  discriminate -- a soft grass-shade transition is just as anisotropic as
  a sharp painted ridge from a first-derivative standpoint (real line
  mean 0.90, mowing stripe mean 0.955, both far above pure-grass-texture's
  0.65). Would need a Hessian-based ridge filter (Frangi/Sato/Meijering,
  untried) to distinguish a "ridge" from a "step" -- ordinary gradient
  structure tensor can't.
- **Local Hough-accumulator periodicity**: genuinely promising in
  principle (mowing stripes recur at a regular real-world spacing; a real
  line is a one-off) but noisy in practice at a single-example scale, and
  the first attempt produced a false "clean win" (0.04 vs. 0.60
  regularity) that turned out to be entirely an artifact of an
  undetected player standing in the test crop -- caught only by rendering
  the actual Canny edge map, not by the suspiciously-good number. **Player
  masking via this project's own existing RF-DETR player detector
  (`pitch_control/cv/detect.py`, checkpoint already at
  `runs/rfdetr-nano-smoke/checkpoint_best_ema.pth`) is cheap and
  measurably removes this contamination** -- after masking, real
  periodicity signal remained (regularity 0.36 stripe vs. 0.42 real line)
  but modest, not decisive, on a single example pair. Any future classical
  attempt should mask players first and average over many example pairs,
  not trust one.

**What was actually built instead: `pitch_control/cv/pnlcalib_lines.py`
(real, tested, committed-ready).** PnLCalib already ships a *second*,
separately-trained HRNet-w48 (`model_l`, weights already downloaded at
`third_party/PnLCalib/weights/SV_lines`) that solves line disambiguation
via learning, not classical signals -- it outputs up to 2 endpoint
keypoints for each of 23 named real pitch lines (box edges, touchlines,
halfway line, goal frame). It was already being *used* internally (via
`--pnl_refine` inside `calibrate_with_pnlcalib`'s full camera-pose solve)
but never exposed as a standalone signal. `pnlcalib_lines.py` extracts
PnLCalib's raw `kp_dict`/`lines_dict` (via a new sibling subprocess script,
`third_party/PnLCalib/dump_raw_detections.py`, same GPL-2.0
subprocess-isolation boundary `pnlcalib.py` already established -- no
PnLCalib code imported into `pitch_control/`), explicitly excludes the 6
of 23 lines that describe the off-ground-plane goal frame (feeding an
off-plane point into a planar homography is a real correctness bug, not
noise), and converts the rest into ordinary `PointConstraint`s reusing the
existing RANSAC filter and `Homography.from_constraints` unchanged.

Validated on SNGS-078 frame 1, numerically and visually (rendered overlay,
not just reprojection numbers): mean 0.227m / max 0.494m disagreement
against the full PnLCalib solve on 28 shared points -- solidly inside this
project's established "good fit" band. **The real win is point count, not
speed**: 38 pre-RANSAC / 28 post-RANSAC correspondences on this frame vs.
RF-DETR's 11 -- a 2.5-3.5x increase that directly attacks the "too few
points, zero redundancy" failure RANSAC was originally built for (frame
125, Round 3 of `docs/handoff_simpler_homography.md`). **Speed is
honestly not a win**: both paths pay for the same two HRNet-w48 backbone
forward passes regardless of whether the camera-pose solve runs after
them (~730-840ms in-process either way, ~7s either way as a real
subprocess call) -- skipping `heuristic_voting` only saves the 100-190ms
the solve itself costs, not the dominant backbone cost. Don't market this
as "the fast path" -- it isn't one. It's a richer, more-inspectable point
source, valuable when RF-DETR's own vocabulary is too sparse (e.g. the
documented SNGS-001 gap: only 3 confident RF-DETR points) or for fusing
PnLCalib's disambiguated line endpoints with RF-DETR's own detections in
one combined fit.

**Not yet decided**: whether/how to wire `calibrate_with_pnlcalib_fast`
into the live pipeline. Given it's not faster, the case for it is
"use when RF-DETR alone is too sparse," which probably means: try RF-DETR
first, fall back to this (or PnLCalib's full solve) only when RF-DETR's
own point count is below some threshold -- not a blanket replacement.

## What's not built

1. **Per-stadium pitch-dimension variance** is unaddressed by both this
   project and PnLCalib (confirmed by reading PnLCalib's own source --
   its real calibration path hardcodes 105x68m, not just this project's).
   Researched the real distribution across 30 top-tier stadiums this
   session: 77% use exactly 105x68m, but real outliers exist up to 5m off
   (Fulham's Craven Cottage: 100x65m) -- within the "few metres" accuracy
   tolerance that actually matters for player positions. Not yet checked
   whether SNGS-078/001's specific stadium is standard or an outlier.
2. **`is_plausible_homography`'s threshold should probably be reframed**
   around "catch catastrophic failures" rather than "minimize disagreement
   with PnLCalib" -- given the actual downstream tolerance is a few
   metres of player-position error, frame 121/131's ~3.5-3.8m disagreement
   may already be acceptable, while only frame 125's ~48m is clearly not.
   The camera-pose diagnostic (`diagnose_camera_pose`) already matches
   this shape better than fine-grained accuracy-chasing would.

## What NOT to do

- Don't replace the robust loss or cross-check with RANSAC -- layer it on
  top (RANSAC picks the inlier set; huber loss still helps smooth residual
  noise within that set; the cross-check still cheaply rules out
  impossible points before RANSAC even samples them). All three are
  complementary, verified independently, not competing approaches.
- Don't assume PnLCalib always succeeds where RF-DETR fails -- it's more
  sophisticated, not infallible (a genuine close-up/replay/graphic-overlay
  frame could defeat both). The `L` decision node and the existing
  keep-last-good fallback (`M`) both need to stay real, not
  simplified away.
- Don't make the PnLCalib fallback synchronous "just to get it working
  first" -- see the async note above; a blocking 2.4s call in a live
  pipeline is a regression, not a simplification.
- Don't re-litigate the CPU-thread-count question -- already measured,
  both directions, neither PyTorch nor ONNX Runtime benefit from more
  threads on this hardware (`docs/handoff_simpler_homography.md` Round 3).

## Reusable context

- SNGS-078 now has 200 real frames locally (`data/soccernet/samples/
  SNGS-078/img1/`), spanning a continuous camera pan/zoom (not, as
  originally believed, a cut between distinct camera angles -- see the
  "Cheap change/cut detection" item above) with a mapped-out stable
  stretch (~frames 97-141) -- the natural test case for change/drift
  detection, already used by `tests/test_cv_scene_change.py`.
- `tests/test_cv_live.py`, `tests/test_cv_pipeline.py`,
  `tests/test_cv_pitch_keypoints.py`, `tests/test_cv_calibrate_with_rfdetr.py`
  are all real, passing test files with established fake-model/fake-detector
  patterns to extend rather than reinvent.
