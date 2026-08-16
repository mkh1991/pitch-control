# Handoff: is there a simpler solution to pitch-keypoint calibration?

**Status: working and wired in, with one known, honestly-unresolved
robustness gap. `pitch_control/cv/calibrate_with_rfdetr.py` is a real,
tested calibration path -- a fine-tuned RF-DETR-nano pitch-keypoint
detector (Apache-2.0, ~103MB ONNX) feeding this project's own
`Homography.from_constraints`, wired into `LiveMatchPipeline` for periodic
(not per-frame) recalibration. Validated to ~2px accuracy against ground
truth in-distribution and visually confirmed correct out-of-distribution on
SNGS-078's original reference frame. But a longer real run (200 fetched
SNGS-078 frames) surfaced a genuine, unfixed failure mode: a single
misclassified keypoint can wreck the fit when too few points are detected
in a frame (a real camera-cut region within SNGS-078, previously assumed
static -- it wasn't, verified by rendering). Two robustness fixes were
tried (a PnLCalib-inspired geometric cross-check, a robust loss function)
-- both are real, tested, and correct on their own terms, but neither
fixes this *specific* failure case, for a structural reason (see "Round
3"). RANSAC-style hard exclusion is the identified, not-yet-built next
step. See "Round 1" for why classical disambiguation (idea #1) hit a wall,
"Round 2" for the working RF-DETR resolution, "Round 3" for the live-
pipeline integration, batching/cadence work, and the open robustness gap.**

This is a distinct framing from `docs/handoff_faster_homography.md` (which
is about latency specifically) -- this doc is about whether the *whole
approach* can be simpler: fewer moving parts, less external dependency
weight, maybe no heavy neural net at all, not just "the same architecture
but faster." Read `docs/handoff_homography_calibration.md` in full first --
it's the complete history and this doc assumes that context. Skim
`docs/handoff_faster_homography.md` too; there's real overlap (a simpler
system is very likely also a faster one), but don't treat them as the same
task -- optimize for simplicity/elegance here, and treat speed as a nice
side effect rather than the primary metric.

## The actual problem, stated precisely

This project needs: given one frame of broadcast soccer footage, produce an
accurate pixel-to-pitch-metres homography. The current solution
(`pitch_control/cv/pnlcalib.py`) works well but is heavyweight: an external
GPL-2.0 model (PnLCalib) running two full HRNet-w48 backbones via an
isolated subprocess, 693ms-2.4s per call. That's a lot of machinery --
license isolation, a separate venv, a large pretrained model, subprocess
plumbing -- for what is, at its core, a geometry problem: find where a
known, rigid, standard-dimension pattern (the pitch markings) sits in one
image.

**The actual hard part, established firmly this session by direct
experience, not guesswork**: it is not "detect that there's a line" (cheap,
classical CV, done in milliseconds via `cv2.HoughLinesP`) and it is not
"solve for the best-fit homography given correspondences" (this project's
own `Homography.from_constraints` in `pitch_control/cv/homography.py`
handles that well, given correct input). **It is disambiguation**: correctly
figuring out *which* detected line/point corresponds to *which* real pitch
marking, robustly, under real-world confounds (shadows, crowd noise,
occlusion, and the specific failure mode this session hit hardest --
different real markings that look locally collinear from one specific
camera angle, e.g. a penalty-box edge and the halfway line). A hand-built
classical-CV pipeline built this session got the geometry-solving part
right and the disambiguation part wrong, repeatedly, in ways that produced
confidently-wrong answers rather than obvious failures -- see
`docs/handoff_homography_calibration.md` round 5/6 for the full, honest
blow-by-blow (a pitch-mask kernel bug, a merged-line bug, a degenerate
homography that passed its own reported numbers but was caught only by
rendering the actual image).

PnLCalib solves the disambiguation problem by having *learned* what a real
box edge looks like from thousands of labeled examples. That's effective
but heavy. The open question this doc is for: **is there a way to solve
disambiguation well enough without a large trained model** -- or with a much
smaller one, or with classical CV made genuinely smarter (not just more
hand-tuned) about the disambiguation step specifically?

## Concrete ideas worth investigating, roughly in order of how promising they seem

1. **Hypothesize-and-verify instead of greedy commitment.** The classical
   pipeline built this session made one deterministic choice at each step
   (which Hough-merged line is "the box edge") and never revisited it. A
   more robust classical approach: generate *several* plausible
   correspondence assignments (e.g. "this detected line could be the box
   edge, that one could be the halfway line" vs. the reverse), solve a
   candidate homography for each, and **verify each candidate against known
   physical constraints** before accepting one -- e.g. does the resulting
   homography imply a pitch of roughly the right real-world dimensions when
   you back-project the frame corners? Do independently-detected features
   (like the centre circle, if visible) come out at plausible sizes/
   positions under this candidate? This is standard practice in classical
   robust estimation (RANSAC-style hypothesize-and-verify, PnP ambiguity
   resolution in SLAM/structure-from-motion) but was never applied at the
   *correspondence* level in this session's hand-built attempt -- only at
   the point-inlier level (e.g. `ellipse_inliers` for the circle). Worth
   trying before reaching for anything learned: it directly targets the
   actual failure mode observed (a wrong-but-locally-consistent
   correspondence), and needs no new model or training data.

2. **A much smaller, purpose-built network for disambiguation specifically**,
   not full localization. Rather than a heavyweight heatmap regressor
   solving both "where exactly is this point" (needs sub-pixel precision,
   expensive) and "which point is this" (a classification problem, doesn't
   need HRNet-level spatial precision), consider decoupling them: keep
   classical CV (Hough, contour fitting -- already fast and already
   correctly finds *that* there's a line) for localization, and train a
   small, cheap classifier that only answers "given this detected line's
   position/shape/context in the frame, which known pitch marking is it" --
   a much easier, lower-dimensional problem than dense heatmap regression,
   plausibly solvable by a small CNN or even a lightweight
   gradient-boosted-tree on hand-engineered features (line angle, position,
   length, relation to other detected lines). This hasn't been tried, would
   need labeled training data (SoccerNet-Calibration has this) but could be
   dramatically smaller/faster than PnLCalib's dual HRNet-w48.

3. **Vanishing-point-based calibration** (a genuinely classical,
   pre-deep-learning technique from sports/architectural calibration
   literature): pitch markings have known parallelism/perpendicularity
   (touchlines parallel to each other, goal lines perpendicular to
   touchlines, etc.), so grouping detected line segments by shared
   vanishing point (rather than by raw pixel collinearity, which is what
   this session's Hough-merge step did and which is exactly what caused the
   box-edge/halfway-line confusion) is a well-established, purely geometric
   disambiguation signal that wasn't used at all this session. Worth
   researching the classical sports-calibration literature (pre-2020,
   before the field shifted to learned keypoints) for this specifically --
   search terms like "vanishing point soccer field calibration",
   "Manhattan world sports calibration". This could plausibly have caught
   the box-edge/halfway-line merge directly (they don't share a vanishing
   point with the box's other true edges) without needing any learned
   model.

4. **Re-examine the small end of the current spectrum more carefully.**
   `docs/handoff_faster_homography.md` covers distillation/quantization/
   resolution-reduction of PnLCalib itself, and flags that the Roboflow
   YOLOv8-Pose model's sparse output might work if fed through this
   project's own `Homography.from_constraints` as weighted seeds rather
   than trusted directly -- that's relevant here too, since a good-enough
   small model plus a smart classical refinement/verification layer (see
   idea #1) might be the actual "simple" answer, rather than either
   extreme (huge learned model, or pure classical).

## What NOT to do

- Don't rebuild `pitch_control/cv/markings.py` (the deleted hand-built Hough
  line detector) as a starting point -- it's gone for good reason (see
  `docs/handoff_homography_calibration.md` round 6). If classical CV is
  revisited (ideas #1 and #3 above), it should be built around genuinely
  new disambiguation logic (hypothesis verification, vanishing points), not
  more hand-tuned thresholds layered onto the same greedy-assignment
  approach that already failed multiple times.
- Don't lose the working baseline. `pitch_control/cv/pnlcalib.py` is real,
  validated, and committed -- any new approach should be benchmarked
  *against* it (same reference numbers: SNGS-001 arc distance ~9.15-9.23m
  from centre, SNGS-078 goalkeeper sanity check near the goal mouth), not
  developed in isolation and assumed better.
- Don't trust reported numbers without rendering and looking at the actual
  image. This is not optional advice -- this session hit multiple cases
  where a reported "good" number came from a homography that was visibly,
  obviously wrong once actually drawn on the frame. Every candidate
  approach in this doc should produce a visual overlay before being
  believed.

## Reusable building blocks already in the repo

- `pitch_control/cv/homography.py`: `PointConstraint`/`LineConstraint`/
  `CircleConstraint`/`Homography.from_constraints` -- a working, tested,
  general joint least-squares solver for any mix of point/line/circle
  correspondences. This is *not* the part that needs reinventing; reuse it
  for whatever correspondence data a new approach produces.
- `pitch_control/cv/pnlcalib.py`: the current working baseline to compare
  against, and a reference for the coordinate-conversion gotchas (origin,
  units, y-flip, x-axis gauge freedom) any new approach will also need to
  handle correctly.
- Reference frames already available locally: `data/soccernet/challenge/
  SNGS-001/img1/000001.jpg` (centre circle + halfway line only) and
  `data/soccernet/samples/SNGS-078/img1/000001.jpg` (full penalty box, six-
  yard box, goal -- the frame that broke the hand-built approach and is the
  right stress test for any new one).

## Round 1: idea #1 tried end-to-end on SNGS-078; new finding on why classical disambiguation is harder than expected

**All code from this round is scratch/exploratory, not committed** (lived
under a session scratchpad, not `pitch_control/`) -- nothing here is a
working pipeline component yet. What's real and worth keeping is the
findings below, especially the negative one.

**What was built**: a multi-candidate line detector (`cv2.HoughLinesP` over
a brightness-delta + HSV-green mask, clustered by pixel angle/offset, each
cluster refit via total-least-squares against every mask pixel within a
perpendicular band restricted to the cluster's own observed extent --
restricting to the observed extent mattered: without it, the refit's
support search follows the *infinite* line and pulls in unrelated,
merely-collinear pixels from elsewhere in the frame, e.g. crowd-hoarding
rows). This produces several ranked line candidates instead of one greedy
pick, per idea #1.

**A genuinely useful technique validated this round: use PnLCalib as a
ground-truth oracle for validating a classical pipeline's correspondence
assignment**, separate from using it as the production calibration path.
`pitch_control/cv/pnlcalib.py`'s `calibrate_with_pnlcalib` was run on
SNGS-078, and its resulting homography was used to back-project every
candidate line's own detected pixels into pitch space and check whether
they land on a tight constant-x or constant-y line (the two families real
pitch markings fall into). This immediately caught a real mistake: a line
candidate that looked, by eye, like the penalty box's front edge was
actually its *side* edge (PnLCalib put its pixels at a tight constant
pitch-y ~ -20.3, matching the box's real 20.16m half-width, not a constant
pitch-x); a second candidate believed to be the "far touchline" was
actually the *goal line* (constant pitch-x ~53.6, not constant pitch-y).
This is a stronger check than reprojection error or even a rendered overlay
by eye -- see below for why the overlay alone did not catch a second,
worse mistake.

**With the corrected assignment** (6 line families: box front edge, six-
yard edge, goal line, near touchline, box side edge, six-yard side edge --
all classically detected, seeded only with rough non-degenerate guesses,
same "seed-only, not trusted" pattern as round 5's far-corner fix), the
fitted homography agreed with PnLCalib to **mean 1.68m / median 1.42m**
over ~12k real detected pixels, and the rendered overlay visually tracked
the box/six-yard box/touchline. This looked like a real, promising result.

**It wasn't, on closer inspection -- caught by the user looking at the
rendered overlay closely, not by any of this session's own automated
checks.** Two of the six "line" candidates used in that fit were wrong:

- What was used as the box front edge (support pixels landing at a tight
  constant pitch-x ~34.5-35.4, close enough to the true 36 to look right)
  was actually tracking the **D-arc** -- the penalty arc's visible portion
  really does span pitch-x ~32.3-36, so it's close enough in *aggregate
  position* to pass a coarse constant-x check, while being the wrong
  *shape* entirely (curved, not straight) and, worse, partly following a
  player's boot where the arc's Hough-fit chord happened to pass near one.
- What was used as a box-side-edge constraint wasn't a pitch marking at
  all -- it was a **mowing-stripe seam** (the boundary between two bands of
  the pitch's cut-grass pattern), which happens to run roughly parallel to
  and not far from a real box edge in this frame.

**The actually damaging part: none of the obvious per-pixel classical
signals distinguish these from real painted lines in this frame.** All
tested directly, numerically, against confirmed-real lines (six-yard edge,
goal line, touchline) vs. the two false candidates:
- **Brightness-delta magnitude** (gray minus a 41px median blur, the
  existing detector's core signal): the mowing-stripe seam's mean delta
  (53) was *higher* than the real six-yard edge's (34.5) -- not lower,
  which would at least have been a usable (if inverted) signal.
- **HSV saturation** (the idea being that true white paint should be
  near-zero-saturation vs. green grass regardless of brightness): heavily
  overlapping ranges (mowing-stripe mean 58 vs. real lines' 54-70).
- **Morphological top-hat** (a 15x15-kernel white top-hat, the standard
  technique for isolating thin bright ridges against a varying
  background): mowing-stripe response (57.6) was again *higher* than the
  real six-yard edge's (35.6).
- **Cross-sectional width** (counting consecutive masked pixels
  perpendicular to the fitted line, expecting a true ~12cm painted stroke
  to be measurably narrower than a grass-shade transition): both came out
  1-4px wide -- no separation at all. The mowing-stripe boundary in this
  broadcast frame is apparently just as sharp as painted line, likely a
  mix of a real sharp mow-direction change plus video compression.

None of these are exotic checks -- they're the standard classical toolkit
for this exact problem, and each one either failed to separate the classes
or pointed the wrong direction. That's the actual finding of this round:
**idea #1's hypothesize-and-verify structure works and is worth keeping**
(it's how the mislabeled box-side/goal-line swap got caught at all), but
**the per-candidate features available to the "hypothesize" step to tell a
real line from stripe/arc/player noise are not there in simple classical
form** for this frame, at least not among the signals tried here. This is a
harder version of the disambiguation problem than "which known line is
this" (idea #1's original framing) -- it's "is this a line at all."

**Decision made this session, given the above**: don't keep iterating on
per-pixel classical discriminators -- treat this as real evidence that idea
#2 (a small trained classifier/detector) is the better-targeted next step,
since a learned model can plausibly use context (line thickness in
context, relationship to other lines, general "paint-like" texture over a
receptive field) that a single-pixel or single-line-cross-section feature
cannot. Two structural ideas that were *not* tried and might still rescue a
classical approach, worth a future round if idea #2 doesn't pan out: (a)
require candidate line *sets* to close into a topologically consistent
shape (box corners at right angles, matching the known box template)
rather than scoring each line in isolation -- a mowing-stripe seam or arc
segment is very unlikely to complete a consistent rectangle with other
already-trusted lines; (b) exploit that mowing stripes form a *periodic,
evenly-spaced family* across the whole pitch, unlike the rare, one-off real
markings -- checking a candidate against its neighbors for this periodicity
might reject it without needing any single-pixel feature to work.

**A concrete candidate for idea #2, found but not yet used**:
[roboflow.com/yoloxa/football-field-mdvk6-habbx](https://universe.roboflow.com/yoloxa/football-field-mdvk6-habbx)
-- an **RF-DETR-nano** object detector (same architecture/license,
Apache-2.0, as this project's existing player detector in
`pitch_control/cv/detect.py`) trained on 1,647 images to directly output 16
*semantically-named* pitch-marking classes (`penalty_box_goal_line_bot`,
`goal_area_field_side_top`, `center_circle_bot`, `penalty_arc_bot`, etc. --
critically, box-edge/six-yard-edge/goal-line and their "top"/"bot" sides are
already distinguished as separate classes, i.e. disambiguation solved by
construction). Reports 90.6% mAP@50 / 94.3% precision / 83.0% recall.
License on the dataset itself is Public Domain. The *dataset* (not just the
hosted model) is directly downloadable in YOLO/COCO/etc. export formats via
Roboflow's UI (confirmed: "Dataset" tab shows 1,647 images, 70/20/10
train/valid/test split, a "Download Dataset" button with format choices) --
this matches the existing `pitch_control/cv/detect.py::fine_tune` pattern
already used for the player detector (download a Roboflow-format dataset,
fine-tune RF-DETR-nano locally), so no new training infrastructure would be
needed. **Licensing, confirmed directly from Roboflow's own licensing page**:
RF-DETR Nano through Large (this model is `rfdetr-nano`) is listed under
"Default Permissive Licenses" -- Apache-2.0, no Roboflow commercial license
needed, full unrestricted rights, same as if trained locally. (Only RF-DETR
XL/2XL carry a different license, not relevant here.)

**Getting the weights, confirmed from Roboflow's docs** -- three real
options, not one:
1. **Fine-tune it yourself locally** (recommended, matches this project's
   existing pattern): the *dataset* (1,647 images, Public Domain, YOLO/COCO
   export) is a separate, ordinarily-free-tier download from the already-
   trained model weights -- this is the same `pitch_control/cv/
   detect.py::fine_tune` workflow already used for the player detector.
   Still needs the user to sign in to a (free) Roboflow account to actually
   trigger the dataset export; anonymous download did not work in this
   session's browser check.
2. **Roboflow Inference (their open-source local runtime)**: pointing it at
   this public model's ID auto-downloads and caches the trained weights
   locally on first request, after which everything runs offline, no
   images sent to the cloud -- free, no paid plan needed. Weights come in
   Roboflow's own runtime-packaged form, not a bare `.pt` usable directly
   with this project's plain RF-DETR/PyTorch code.
3. **Manual raw-`.pt` weights download** (what "download the model
   directly" most likely means): confirmed **paid-plan-only** ("Core plan
   or higher, or certain Enterprise customers" -- Roboflow's own docs,
   `docs.roboflow.com/deploy/download-roboflow-model-weights`). Not
   available on the free tier regardless of the model's own permissive
   license -- this is a Roboflow *platform* restriction, separate from the
   Apache-2.0 license governing what you could do with the weights once
   you have them.

Given this project's existing infra expects a locally-trained checkpoint
anyway, option 1 (download the dataset, fine-tune RF-DETR-nano locally, own
the resulting weights outright) sidesteps the paid-plan blocker entirely
and is the recommended path -- still needs the user's own free Roboflow
account/API key to pull the dataset export.

**Inspected the actual annotations directly (not just the class list) --
this is a keypoint dataset, not a real object-detection one.** Every
bounding box is tiny (median ~7x7px on the 384x384 export) and near-square,
and each of the 16 classes appears 0 or 1 times per image (a handful of
classes, e.g. `circle_side`/`corner_top`, occasionally 2-3 times, when
genuinely multiple instances are visible). A class like
`penalty_box_goal_line_top` isn't bounding the visible edge's extent --
it's a fixed-size marker at one specific point (that edge's top endpoint);
`..._bot` is the other endpoint. Roboflow's annotation tool represents a
point as a small fixed box because its format is bbox-only, not because the
underlying task is region localization. Practical upshot: treat RF-DETR
here as a point/keypoint detector (box centers = points), and expect to
feed pairs of named endpoints into `PointConstraint`/`LineConstraint` the
same way, rather than treating any box as bounding a whole line's extent.

Real remaining precision caveats vs. PnLCalib's dense per-pixel line
heatmaps (worth checking once real weights exist, not assumed): only 2
points per line (the two endpoints, no redundancy/averaging the way
hundreds of heatmap/Hough-detected points along a line provide -- shorter
visible segments will amplify endpoint error into more angular error); box
regression's inherent precision ceiling vs. a heatmap's sub-pixel peak
extraction (90.6% mAP@50 is a coarse metric, doesn't verify pixel-level
precision); and occasional multi-instance classes (`circle_side`,
`corner_top`) need a tie-break/selection step a single-channel heatmap
argmax wouldn't.

## Round 2: idea #2 built, wired in, and validated -- this is the resolution

**What's real and committed**: `pitch_control/cv/pitch_keypoints.py`
(shared name -> pitch-coordinate lookup table, `PointConstraint`/
`CircleConstraint` conversion) and `pitch_control/cv/calibrate_with_rfdetr.py`
(ONNX inference + end-to-end calibration), with tests in
`tests/test_cv_pitch_keypoints.py` and
`tests/test_cv_calibrate_with_rfdetr.py`. Full suite: 126 passed, 4 skipped
(pre-existing, optional-dependency-gated), 1 xfailed (pre-existing).

**The keypoint vocabulary turned out to already be a standard, cross-checked
one.** Inspecting `third_party/PnLCalib/sn_calibration/src/soccerpitch.py`
(read for its FIFA-dimension constants only -- GPL-2.0, not imported)
confirmed PnLCalib uses the *same* underlying pitch-keypoint concept as this
Roboflow dataset's 16 classes, just different string names (`"Big rect. left
top"` vs. `penalty_box_field_side_top`, etc.) and a finer 57-point schema.
Cross-checking coordinates independently derived this session (box
half-width 20.16m, six-yard half-width 9.16m, D-arc tangent depth/height
5.5m/7.3125m) against `SoccerPitch`'s own FIFA-constant-derived values
confirmed an exact match. `pitch_keypoints.py`'s `PITCH_KEYPOINTS`/
`CIRCLE_FEATURES` tables were built and tested against a synthetic known
homography (`tests/test_cv_pitch_keypoints.py`, 100% coverage), then
validated against **real annotated images** from the downloaded dataset
(ground-truth classes, not model predictions) -- this caught the
correct/wrong flip_x/flip_y orientation empirically (reprojection error is
identical across all 4 flip combinations by construction -- mirroring is
self-consistent -- so only rendering the overlay and looking distinguished
the correct one; the wrong `flip_x` collapsed the box outline to a
degenerate line, confirming the parameter genuinely matters).

**The model itself: trained on Roboflow's platform, real weights obtained
without any paid plan.** Fine-tuning via `Version.train(model_type=
"rfdetr-nano")` on the forked dataset (`mayukh-samanta/football-field-
mdvk6-habbx-tutfu-1-rfdetr-nano-t1`) completed successfully. Roboflow's
*raw* `.pt` weight download is confirmed paid-plan-only
(`docs.roboflow.com/deploy/download-roboflow-model-weights`), but **Roboflow
Inference** (their open-source local-caching runtime, free on any plan) auto
-downloaded and hash-verified the real ONNX weights (~103MB) on first
`get_model()` call.

**A real bug in Roboflow's own `inference`/`inference_models` packages was
found and worked around, not avoided.** Calling `.infer()` crashed
unconditionally on this (non-CUDA, MPS-only) Mac:
`inference_models/models/rfdetr/rfdetr_object_detection_onnx.py`'s
`pre_process`/`post_process` wrap themselves in `torch.cuda.stream(...)`
with no device gate, which chases into `torch.mps.current_device()` --
absent in this PyTorch version (2.7.1), raising `AttributeError`. Confirmed
this wasn't a missing config on our end by passing `device="cpu"` explicitly
to `get_model()` and hitting the identical crash at the identical line.
**Fix**: bypass `inference`/`inference_models` entirely. The downloaded
weights are content-addressed blobs under `/private/tmp/cache/shared-blobs/`
(ephemeral -- copied to `models/rfdetr_nano_pitch_keypoints_roboflow/`,
gitignored via the existing `*.onnx` pattern, `.json`/`.txt` config
committed since they're tiny and documented the exact preprocessing spec
needed). `calibrate_with_rfdetr.py` reimplements the actual pre/post-
processing directly against plain `onnxruntime` (already a light, standard,
Apache/MIT-licensed dependency, no GPU/CUDA baggage) -- ~150 lines: sigmoid
(not softmax) + argmax per query, cxcywh -> xyxy, denormalize by the
384x384 training resolution (no letterbox correction needed, since
`resize_mode` is `"stretch"`, matching RF-DETR-nano's own internal `Resize`
transform, verified from `rfdetr/datasets/_torchvision.py` -- direct
non-aspect-preserving resize, same behavior train and inference, no
mismatch).

**Preprocessing, resolved.** The cached `preprocessing_config.json`
(downloaded alongside the weights) explicitly documents Roboflow's
pipeline: auto-orient, **Contrast Stretching** (enabled), resize-stretch to
384x384, RGB, `/255` scaling, ImageNet mean/std normalization. The one gap
flagged earlier this session -- that Contrast Stretching wouldn't
automatically apply at inference time -- is resolved: `_contrast_stretch()`
implements the classical per-channel min-max stretch and is applied in
`calibrate_with_rfdetr.py`'s own preprocessing, gated on the config's
`enabled` flag. Roboflow's exact formula isn't publicly documented beyond
the name (own admission in the code's docstring: "best-effort... not a
guaranteed byte-exact match") -- but the ~2px-level agreement with ground
truth found during validation (below) suggests it's close enough in
practice.

**Validation, both in-distribution and out**:
- **In-distribution** (a real validation-split image, ground-truth
  annotations available): all 10 confident detections (conf 0.72-0.87)
  landed within ~2px of ground truth on a 384x384 image -- rendered and
  visually confirmed (green circle = ground truth, red cross = prediction;
  every cross sits on its circle), not just checked numerically.
- **Out-of-distribution** (SNGS-078 -- this model never saw SoccerNet
  footage): 11 of 16 classes detected (the visible ones -- box, six-yard
  box, goal line, corner arc; centre circle/halfway line aren't in this
  frame, consistent with round 5's finding). Reprojection error mean
  0.85m, max 2.66m. Goalkeeper sanity check (same pixel
  `docs/handoff_homography_calibration.md` round 6/7 used): `(50.37, 2.85)`
  vs. PnLCalib's own `(50.5, -2.46)` -- matches in magnitude closely (the
  y-sign difference is only this module's independent `flip_y` gauge
  freedom, not an error). Rendered overlay confirms the box/six-yard
  box/goal-line outline visually tracks the real markings.

**What's still open**:
- The `_contrast_stretch` approximation is unverified byte-exact against
  Roboflow's own formula -- works well empirically, not proven identical.
- No automatic `flip_x`/`flip_y` resolution -- same policy as
  `pnlcalib.py`, deliberately not guessed; the caller must resolve
  per-frame orientation some other way (a known reference point, multi-
  frame consistency, etc.).
- A parallel local-fine-tuning run was started as a from-scratch, no-
  Roboflow-dependency comparison point, then deliberately stopped
  (`TaskStop` on the agent, `kill` on the orphaned training subprocess
  it left running, `runs/football_field_keypoints/` removed) once the
  Roboflow-hosted ONNX path was confirmed working -- "we have what we
  need." Not resumed; if reopened later, note the orphaned-subprocess
  gotcha (stopping the orchestrating agent alone did not kill the actual
  `uv run python train_keypoints.py` process or its multiprocessing data-
  loader workers -- had to `ps aux`/`kill` them directly).
- **SNGS-001 confirmed NOT sufficient for this model** (see Round 3):
  only 3 confident point detections + 2 `circle_side` (below the 3 needed
  for a `CircleConstraint`) even down to confidence 0.1 -- below the
  4-point minimum, so recalibration on that clip would safely no-op
  every time, never actually calibrate. Real, verified gap versus
  PnLCalib, not yet closed.
- Latency not yet benchmarked end-to-end for the calibration path itself
  (individual pieces were: ONNX session.run ~52-102ms depending on
  threading, see Round 3 -- but not the full detect+decode+solve
  pipeline as one number).

## Round 3: live-pipeline integration, batching/cadence, and an honest unresolved robustness gap

**Wired into `LiveMatchPipeline`** (`pitch_control/cv/live.py`): optional
`keypoint_detector` + `recalibrate_every_n_frames` constructor args. If
given, periodically re-runs `RFDETRKeypointDetector` and refreshes
`self.homog`; `config.homography_points` still seeds the initial
homography unchanged, so nothing breaks for callers who don't use this.
Every failure mode (too few points, an exception) falls back to the
previous known-good homography rather than crashing or accepting a bad
fit -- 5 new tests in `tests/test_cv_live.py` cover cadence, success, and
both fallback paths. `examples/run_live_pipeline.py` got matching CLI args
(`--keypoint-weights-dir`, `--recalibrate-every`, etc.) and its overlay
video writer was fixed along the way -- it was using `cv2.VideoWriter`'s
default `'mp4v'` codec (MPEG-4 Part 2), which most browsers/players can't
decode; switched to the same `ffmpeg`+`libx264` subprocess pipeline
`render/video.py` already used for the pitch-control render (reused
`_open_ffmpeg` directly rather than duplicating it).

**Player-detector batching and cadence** (separate from the calibration
model above -- this is the every-frame player/ball/goalkeeper/referee
detector): `detect_batch()` added to `detect.py` (RF-DETR's own
`model.predict()` natively accepts a list and batches internally -- real
batching, not a Python loop). Wired into the *offline* pipeline only
(`pipeline.py::run_pipeline`) per an explicit scope decision -- the live
pipeline is genuinely streaming, nothing to batch across without adding
real latency. Separately, `detect_every_n_frames` (declared in
`VideoMatchConfig` since early in the project, never previously wired
anywhere) was wired into both pipelines: detection only runs every Nth
frame, skipped frames reuse the last real detection so the tracker still
runs every frame (stable IDs via consecutive IoU association) and the
velocity Kalman filter smooths over the staleness. Kinematically
justified, not arbitrary: the binding constraint is the *ball's*
discontinuous kick-moment velocity change (`ball_speed_gate=40m/s`), not
player top speed (`max_player_speed=12m/s`) -- a constant-velocity-
extrapolation error budget matching the pitch-control model's own
`sigma=0.45m` gives a ~387-577ms safe gap (using elite-player peak
acceleration ~3-8 m/s² as a working estimate, not a project-verified
constant), which lines up with the project's own pre-existing
`occlusion_gap_frames=10` (400ms) choice -- an independent consistency
check, not a coincidence engineered to match. Default stays 1 (unchanged
behaviour); a real regression test confirms this
(`test_cadence_default_of_one_matches_pre_batching_behavior`).
`tests/test_cv_pipeline.py` is new (the offline pipeline had no tests
before this round).

**CPU/GPU parallelism investigated and settled, empirically**: verified
(not assumed) that neither PyTorch (`torch.get_num_threads()`) nor ONNX
Runtime (`intra_op_num_threads`) benefit from more threads than their
defaults on this hardware (8-core Apple Silicon) -- explicitly forcing 8
threads was neutral-to-slightly-worse than the default 4 for both the
CPU-bound calibration ONNX model and the MPS-bound player detector (whose
compute is on the GPU regardless of CPU thread count). Real measured
numbers, both directions, in the session transcript. Conclusion: reducing
the *number* of detector calls (the cadence work above) is the effective
lever here, not thread tuning -- don't re-investigate this without new
evidence.

**Confirmed the calibration ONNX model cannot be batched** as currently
exported: patched the ONNX graph's declared batch dimension to dynamic
and it still fails partway through the DINOv2 backbone's positional-
embedding broadcast (a real error, not a declared-shape-only limitation)
-- the batch=1 assumption is baked in deeper than the input shape. Would
need the original PyTorch checkpoint and a fresh export with
`dynamic_axes` to fix; not available for the Roboflow-hosted model. Not
relevant in practice anyway since this model only runs once/second by
design.

**More SNGS-078 frames fetched** (200, frames 0-199) from SoccerNet's
SN-GSR-2025 "valid" split (11GB remote zip) via a lazy HTTP-range-reading
file object wrapped in stdlib `zipfile` (robust central-directory parsing,
avoids the fragile hand-rolled-byte-offset approach the original SNGS-001
fetch used) -- only ~50MB actually transferred, not the full 11GB. Saved
to `data/soccernet/samples/SNGS-078/img1/` (was previously just the single
reference frame).

**Real finding from that longer run: SNGS-078 is not single-camera-static
across 200 frames**, contradicting an assumption carried through the
entire earlier session unverified. Rendering (not just trusting numbers)
revealed frame 0 and frame 175 are on the original wide angle
(`Raiffeisen` boards); frames 75 and 125 are on a genuinely different,
closer camera (`LARAG`/`mettler2invest` boards) -- a real camera cut, the
same phenomenon SNGS-001 was already known to have. Worth remembering
before assuming any SoccerNet clip is single-camera without checking.

**The unresolved robustness gap, in full**: at frame 125 (the new camera
angle), the model detected 5 points, one of which
(`penalty_box_goal_line_top`) was confidently misclassified ~1500px from
its true position (near the crowd stands, not any real pitch marking).
Under plain L2, this produced a visibly degenerate homography (rendered
and confirmed, not assumed). Two fixes were built and tested:

1. **Geometric cross-check** (`pitch_keypoints.py::
   geometrically_consistent_detections`), adapted from PnLCalib's
   `refine_sanity_check` (read directly from `third_party/PnLCalib/utils/
   utils_keypoints.py`, not paraphrased from memory): a homography
   preserves the *sign* of the 2D cross product between vectors sharing a
   common origin, so a candidate point whose sign disagrees with the
   majority of independent pairwise checks is geometrically impossible
   and gets dropped -- no fitting required. **Caught a real bug during
   implementation**: the first version assumed cross-product sign is
   always preserved, but any homography with a reflection component
   (routine here -- image y increases downward, unlike this project's
   pitch-metre convention) flips it *consistently*, not randomly --
   confirmed by a 100%-consistent (0/85, not noisy) disagreement rate on
   a fully self-consistent synthetic test set. Fixed by determining the
   dataset's actual orientation convention empirically (global majority
   vote across all valid triples) rather than assuming one; now verified
   correct on synthetic data (15/15 survive) and tested
   (`tests/test_cv_pitch_keypoints.py`). **Does not catch the frame-125
   case** -- and this is an honest limitation, not a bug: sign-consistency
   is an *ordinal* check (which side of a reference line), not a
   magnitude check, and this particular bad point happens to land on the
   geometrically-correct side of every reference line despite being
   ~1500px off. Passing the check is necessary but not sufficient for
   correctness.
2. **Robust loss** (`Homography.from_constraints` gained `loss`/`f_scale`
   params, `calibrate_with_rfdetr.py` now passes `loss='huber'`).
   `method='lm'` (the previous hardcoded solver) only accepts `'linear'`
   loss -- a real `scipy` restriction, confirmed from source, not skipped
   -- so this switches to `method='trf'` automatically when a non-linear
   loss is requested. **Tested across `f_scale` from 20 down to 0.5** (an
   aggressive sweep, not just the first guess) on the real frame-125
   data, rendered at each setting, not just checked numerically: **doesn't
   fix it at any setting tried.** Root cause, verified: frame 125 only has
   5 detected points; excluding the bad one leaves exactly 4 good points
   = 8 equations for the homography's 8 degrees of freedom -- zero
   redundancy. Robust loss works by letting gradient pressure from
   *redundant* good data pull the fit away from an outlier; with zero
   redundancy among the good points alone, there's no such pressure
   available even in principle, and the DLT seed (built from all 5 points
   including the bad one) already lands somewhere that satisfies the bad
   point almost exactly (reprojection error as low as 0.00-0.04m on the
   *bad* point, while genuinely good points sat at 2-7m) -- local
   optimization from that seed never escapes.

**Conclusion, not yet built**: RANSAC-style hard exclusion (sample minimal
point subsets, score by consensus among the rest, refit on the winning
inlier set) is the identified next step -- soft down-weighting fundamentally
can't work here given the redundancy problem above; a genuinely-consistent
subset needs to be found and *excluded* to, not just down-weighted.
