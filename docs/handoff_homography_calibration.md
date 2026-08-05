# Handoff: homography calibration accuracy problem (round 7 -- PnLCalib wired in)

**Status: centre-circle calibration (round 4) remains resolved. The
hand-built straight-line/box detection path (round 5) has been superseded
and removed (round 6). PnLCalib is now wired into this project's own
`pitch_control/cv/pnlcalib.py` as a real, callable calibration path (round
7), not just a validated benchmark.**

## Round 7: PnLCalib wired in as `pitch_control.cv.pnlcalib.calibrate_with_pnlcalib`

`pitch_control/cv/pnlcalib.py` (new): `calibrate_with_pnlcalib(image_path,
pnlcalib_dir="third_party/PnLCalib", device="cpu", flip_x=False) ->
Homography` runs PnLCalib via subprocess (same isolation as round 6 -- own
venv, no PnLCalib module ever imported into `pitch_control/`) and returns
this project's own `Homography`, a drop-in for anything already consuming
that class.

**Coordinate conversion, precisely characterized** (a correction to round
6's characterization, which was wrong on one point): PnLCalib's own world
coordinates coming out of its projection matrix are **already centred at
the pitch centre and already in metres** -- not corner-origin/cm as round 6
guessed from indirect evidence; `third_party/PnLCalib/utils/utils_calib.py`
shifts its keypoint table by `(-52.5, -34)` before solving camera
parameters, so no origin/unit conversion is needed. Two real differences
remain: the **y-axis is sign-flipped** (corrected unconditionally, confirmed
against known +9.15/-9.15 circle points on both reference frames), and the
**x-axis sign is a per-frame gauge freedom** PnLCalib cannot resolve on its
own (confirmed: SNGS-001 needed no flip, SNGS-078 did). Policy: the function
does not guess -- it defaults to PnLCalib's raw x-sign and requires the
caller to pass `flip_x=True` explicitly when their footage needs the
opposite orientation to match this project's "home team on left" convention.
Silent guessing here is exactly the trap the hand-built approach (rounds
5-6) fell into repeatedly.

**Validation** (re-run and independently confirmed, not just the building
agent's own report):
- SNGS-001: this project's own ~4824 detected centre-circle arc pixels,
  mapped through `calibrate_with_pnlcalib`'s output, land at **9.226m +/-
  0.177m** from pitch centre (true radius 9.15m) -- matches round 6's
  direct-benchmark number (9.208m +/- 0.229m) within noise, confirming the
  wiring/coordinate-conversion is correct, not just "runs without crashing".
- SNGS-078: the visible goalkeeper (pixel (905, 315)) maps to **(50.5,
  -2.46)** with `flip_x=True` -- right at the goal line, close to centre,
  consistent with round 6's direct-benchmark number ((49.0, -3.98)) and the
  visible frame.

**Tests**: `tests/test_cv_pnlcalib.py` -- unit tests for the coordinate-
conversion math against a fabricated projection matrix (no PnLCalib/
subprocess dependency, always runs), plus a real end-to-end test gated on
`third_party/PnLCalib/.venv` existing (skipped in CI/other machines where
the isolated external clone isn't present).

**Still open**: the ONNX-export/license-boundary question (round 6) remains
unresolved. No lighter-weight comparably-accurate alternative exists yet
(round 6). PnLCalib is scoped to once-per-static-camera-clip use (693ms
MPS/2.4s CPU per call) -- the change-detection/trigger work to make this
viable for multi-shot broadcast footage is explicitly the next phase, not
started.

## Round 6: hand-built line detection discarded, PnLCalib integrated instead

Round 5 (below) built a generalized points/lines/circles constraint solver
(`PointConstraint`/`LineConstraint`/`CircleConstraint`/`Homography.from_constraints`
in `pitch_control/cv/homography.py` -- **this machinery is kept, it's
generic and doesn't depend on how the constraint data was sourced**) and
paired it with a hand-built Hough-based straight-line detector
(`pitch_control/cv/markings.py`) to calibrate SNGS-078's penalty box.

That detector is **removed as of this round** (`pitch_control/cv/markings.py`,
`tests/test_cv_markings.py`, `examples/sngs078_calibration.py`,
`assets/sngs078_overlay.png`). Reason: round 5's own validation, done
properly (checked against a held-out point -- the visible goalkeeper -- and
by actually looking at the rendered overlay, not just reprojection-error
numbers), repeatedly caught the detector confidently producing wrong
results: a pitch-mask morphology kernel bug that let crowd/hoarding noise
back in, and -- the one that mattered -- **the box's front edge and the
pitch's halfway line got merged into one detected line**, because they
happened to look collinear from that one camera's specific angle. The
constraint solver doesn't (can't) know this is wrong; it dutifully forces a
homography that's the best compromise fit to a garbage-in correspondence.
Multiple attempts to fix the far-corner ambiguity by hand (tighter ROIs,
alternate line candidates) never fully resolved it -- see the now-removed
round 5 section's full blow-by-blow, preserved in git history, for the
complete account.

This is a **correspondence/disambiguation problem, not an optimization
problem** -- the solver was never at fault. Fixing it requires actually
knowing what a real box edge looks like versus a coincidentally-collinear
different line, under real-world occlusion/lighting variation -- exactly
what a model trained on thousands of labeled examples has and a hand-tuned
brightness threshold does not.

**Replacement: PnLCalib** (Gutiérrez-Pérez & Agudo, "Sports Field
Registration via Points and Lines Optimization", CVIU 2026 /
[arXiv:2404.08401](https://arxiv.org/pdf/2404.08401)), an HRNet-based
keypoint+line heatmap detector with its own points+lines optimization
refinement -- architecturally the same idea as this project's own
`from_constraints`, but backed by a trained model instead of hand-tuned
classical CV. Integrated as a **license-isolated external component**
(PnLCalib is GPL-2.0; this project avoids copyleft in its own source tree,
same reasoning as the RF-DETR-over-Ultralytics-YOLO choice for the player
detector -- see `pitch_control/cv/detect.py`'s module docstring):

- `third_party/PnLCalib/` -- a separate git clone with its own venv, own
  dependencies, gitignored, **not** part of this project's `pyproject.toml`/
  `uv.lock`.
- Interaction only via subprocess / reading plain JSON+PNG files it writes
  to disk (`third_party/PnLCalib/dump_params.py`, a thin local wrapper that
  imports PnLCalib's own modules unchanged and just serializes its output --
  not a redistributed/modified copy of any PnLCalib source file).
- No PnLCalib module is ever imported into `pitch_control/`.

**Validation** (both frames, compared against this project's own previously
-validated numbers):

- SNGS-001: PnLCalib's own reprojection error 4.35px; mapping this
  project's own 4947 detected arc pixels through PnLCalib's derived
  homography gives arc-distance-from-centre **9.208m +/- 0.229m** (true
  radius 9.15m, median 9.151m) -- comparable to, median-wise slightly
  better than, this project's own **9.176m +/- 0.098m** (round 4).
- SNGS-078: reprojection error 2.24px. Forward-projecting this project's
  own hand-measured box corner pixel positions through PnLCalib's
  homography lands within ~10-15px of the actual hand-detected box-edge
  endpoints on *both* ends -- including the far corner, the exact point the
  hand-built Hough approach could never independently resolve. Goalkeeper
  sanity check: `(49.0, -3.98)` in this project's pitch convention -- right
  at the goal line just inside the post, and substantially tighter than the
  hand-built approach's own best attempt at the same check, `(53.4, -10.7)`.
- **Caveat for integration**: PnLCalib's y-axis is sign-flipped relative to
  this project's own pitch convention, and it freely chooses which end of
  the pitch is `+x` per frame (a gauge freedom, not an error) -- any code
  consuming its output needs to handle both explicitly.

**Latency** (measured directly on the dev machine -- M-series Mac, no
CUDA, MPS available): 693ms/frame (MPS) / 2404ms/frame (CPU), two full
HRNet-w48 backbones per frame (one for keypoints, one for lines) -- vs.
this project's own player detector, RF-DETR-nano, at 67.3ms/frame. Not
viable for per-frame use, but this project's actual calibration use case is
**once per static-camera clip**, not per-frame, so this is a non-issue as
scoped. A faster alternative (`roboflow/sports`'s YOLOv8-Pose pitch-keypoint
model, MIT-licensed wrapper / AGPL-3.0-via-`ultralytics` runtime, benchmarked
the same way in `third_party/roboflow-sports/`, not committed) was
~6.3-6.5x faster (104ms MPS / 382ms CPU) but 10-20x *worse* on accuracy
(SNGS-001: 13.99m +/- 0.43m vs. true 9.15m; SNGS-078: 1.2-2.0m mean
reprojection error vs. PnLCalib's 0.117m) -- its fixed 32-keypoint output is
too sparse/often-collinear to feed a plain point-correspondence homography
competitively, even though the underlying detections correctly distinguish
box edge from halfway line (same structural win as PnLCalib). Not adopted.

**What's still open**:
- PnLCalib is not yet wired into this project's actual calibration pipeline
  -- it's a validated, isolated benchmark, not something any pipeline code
  currently calls. That's the next step.
- ONNX export (to get PnLCalib's GPL-2.0 code path down to a one-time
  offline conversion, with `onnxruntime`-only inference afterward) was
  attempted and explicitly declined by the agent that tried it: porting
  PnLCalib's heatmap-decoding post-processing into new files was judged to
  be exactly the kind of GPL-2.0 derivative-work gray area that needs an
  actual decision, not an agent's unilateral guess. Unresolved; the current
  subprocess-per-call isolation stands as-is.
- No lighter-weight, comparably-accurate alternative to PnLCalib was found
  in this session's search of current (2026) literature -- the accuracy/
  speed tradeoff space at time of writing is PnLCalib-or-similar-HRNet-cost
  for real accuracy, or a large accuracy cliff for anything meaningfully
  faster (TacticalCalib, WACV 2026, claims better accuracy than PnLCalib
  but has no available public code to test).

## Round 5: generalized constraints + straight-line markings + SNGS-078 (this session)

**What changed:**

1. **`pitch_control/cv/homography.py`**: `Homography.from_conic_and_points`
   (round 3/4's "points + one circle, centred wherever" solve) is
   generalized to `Homography.from_constraints(constraints,
   seed_point_correspondences)` -- a list of `PointConstraint`,
   `LineConstraint`, and/or `CircleConstraint` objects, each contributing its
   own geometric residual (point-to-point, point-to-line, point-to-circle)
   to one joint `scipy.optimize.least_squares` call. `from_conic_and_points`
   is now a thin wrapper that builds a `CircleConstraint` + a list of
   `PointConstraint`s and calls `from_constraints` -- same numerical
   approach as before, no behavior change (confirmed: SNGS-001's numbers are
   byte-for-byte unchanged, see below). `CircleConstraint` also generalizes
   round 3/4's hardcoded `circle_center=(0, 0)` to an arbitrary centre (e.g.
   a D-arc centred on a penalty spot, not the pitch centre) -- exercised by
   a new synthetic test (`test_circle_constraint_with_non_origin_center`),
   since every prior circle test/use was centre-circle-at-the-origin only.
2. **`pitch_control/cv/markings.py`** (new): `detect_line_segments()` --
   the straight-line analogue of the centre-circle arc detector. Same
   brightness-delta-against-grass idea, ANDed with a coarse HSV green-pitch
   mask to exclude crowd/hoarding (the circle detector didn't need this,
   since its ROI was tightly cropped around the circle already; a
   penalty-box detector run more broadly does need it). The key finding,
   and the reason this isn't just "reuse the circle code path for lines":
   **a penalty box's markings are topologically connected** -- the box
   edge meets the six-yard edge meets the goal line at corners, and the
   D-arc is tangent to the box edge -- so a brightness/colour mask's
   connected components are usually *several distinct straight lines (+ a
   curve) glued into one blob*, not one shape. Fitting a single line (or
   ellipse) to that whole blob fails, the same way whole-connected-component
   fitting would fail on the box even before getting to the noise-rejection
   problem the circle case had. `cv2.HoughLinesP` sidesteps this entirely:
   it finds individual straight *chords* regardless of what they're
   topologically connected to in the raw mask. Once a chord is found, the
   real supporting point set is every raw mask pixel within a tight
   perpendicular band of the fitted line (refit via SVD/total-least-squares)
   -- not just Hough's own two endpoints -- exactly the same "detect
   candidates cheaply, then refit to the real support set" pattern
   `ellipse_inliers` uses for the circle.
3. **Pitch-mask closing-kernel bug, found and fixed during this work**: the
   first attempt at the HSV green mask used a 25x25 closing kernel (by
   analogy with the circle detector's own gap-bridging morphology). This
   was wrong here: a large kernel bridges across *any* thin excluded strip
   in the mask, including a real one -- e.g. a stadium ad-board only a few
   dozen pixels tall reads as "not grass" in HSV terms, and a 25x25 kernel
   re-includes the crowd/hoarding pixels behind it as if they were pitch,
   reintroducing exactly the noise the green mask was meant to exclude.
   Shrunk to 5x5 (`_PITCH_MASK_CLOSE_KERNEL`): still patches pixel-scale
   speckle and the few-pixel-wide gap a thin painted line itself punches in
   the green mask, but does not bridge anything wider. Verified directly in
   `tests/test_cv_markings.py`: a synthetic line drawn 2px thick (renders
   ~3px wide with antialiasing) is reliably detected; the same test with a
   3px-thick stroke (renders ~5px wide) is *not* bridged by a 5x5 kernel --
   confirming empirically where this kernel's bridging limit sits.
4. **`examples/sngs078_calibration.py`** (new): calibrates SNGS-078's frame
   1 (a wider-view frame than SNGS-001's, showing a full penalty box,
   six-yard box, goal, and goalkeeper) from real detected markings, no
   hand-picked correspondences at all beyond a low-weight, seed-only pair of
   eyeballed goalpost pixels (used only to give `cv2.findHomography` a
   non-degenerate initial DLT guess, never as a trusted constraint -- see
   the module docstring and `PointConstraint`'s docstring on why 2 points
   alone can't seed it).

**Approach on SNGS-078**: `detect_line_segments` run broadly over the box
area returns several candidate lines sorted by support-pixel count; the two
highest-support results were confirmed by inspection (annotating each
candidate and checking which real marking it tracks against a saved PNG) to
be the penalty-box front edge (2052 support pixels, pixel endpoints
~(796,512)-(1862,276) -- matching almost exactly the values found during
interactive exploration this session) and the six-yard-box front edge (576
support pixels). Assigned pitch lines `x=36` (16.5m box depth from the goal
line at `x=52.5`) and `x=47` (5.5m six-yard depth) respectively, sign
confirmed against where the goal appears in the frame (further from camera,
smaller pixel-y, larger pitch-x under this convention).

Two parallel `x=const` `LineConstraint`s alone can't fix position, scale, or
which way is `+x` (same reasoning as `PointConstraint`'s docstring) -- and
using a *hand-picked* point here would be exactly the cardinal-point fallacy
this whole line of work (rounds 1-3) has been moving away from. This frame's
box also shows its own *near* side edge (running perpendicular to the front
edges, close to the camera) well enough to detect with a tighter, targeted
ROI, giving a real, low-noise near-corner `PointConstraint` (the line-line
intersection of the box edge with the near side edge -- not a hand-measured
pixel, but the geometric intersection of two independently, robustly fit
lines, each backed by hundreds of raw mask pixels).

**The far corner does not have an equivalent independent detection, and
forcing one produced a badly broken fit -- this took two rounds of this
session's own work to catch and fix, worth recording in full:**

- The first attempt ran the same tight-ROI Hough search near the box's *far*
  corner and used whatever it returned as a second real `PointConstraint`,
  by analogy with the near corner. The resulting fit looked fine by its own
  reported numbers (corner reprojection errors ~0.01m) but the visual
  overlay was clearly wrong -- a huge distorted trapezoid spanning almost
  the entire frame width, not a compact penalty box. Numbers alone did not
  catch this; only rendering and looking at the overlay did.
- Diagnosis: every Hough candidate found near the far corner had direction
  cosine-similarity 0.94-1.0 with the box edge's *own* direction -- i.e.
  there is no independently-detectable side-edge line there in this frame,
  just re-detections of the box edge itself (most likely because that
  corner sits at the D-arc's tangent point with the box edge, the most
  compressed/lowest-contrast part of the visible box). The "far side edge"
  used in the first attempt was noise, and it was fed in as a
  heavily-weighted (`weight=10.0`) hard constraint, which is precisely why
  it wrecked the fit.
- The obvious fix -- just drop the far-corner constraint and keep only the
  near corner + the 2 front-edge lines -- turned out to be *worse*: a quick
  sanity check (map an unrelated visible pixel, the goalkeeper standing
  near mid-goal, through the fitted H) predicted pitch position
  `(53.5, -20.16)` -- a y-value suspiciously identical to the near corner's
  own y, indicating the homography matrix had collapsed into a genuinely
  degenerate solution, not just extrapolated poorly. With only one point
  anchor, the solver has no independent data pinning "how far along the box
  edge does a given pitch-y fall", and `scipy.optimize.least_squares(method
  ="lm")` happily converges to a degenerate matrix that satisfies the
  training residuals near the one anchor while being meaningless elsewhere.
- **The actual fix**: use the goalposts as real, moderate-weight
  `PointConstraint`s (`weight=3.0`, vs the near corner's `10.0` -- eyeballed
  pixels, not measured) instead of seed-only points. Their real-world
  positions (`(52.5, ±3.66)`) are well-known and, critically, span a
  *different* part of the goal-mouth than the near corner does, supplying
  the independent anchoring the system needed. One more correction that
  mattered here: the goalpost pixels must be the post's *base* (ground
  level, where it meets the pitch surface), not the crossbar corner used in
  the first pass -- the crossbar sits ~2.44m above the ground plane this
  homography assumes every point lies on, a real structural parallax error
  at this camera's shallow angle, not just measurement noise.
- After this fix: the goalkeeper sanity check moved to `(53.4, -10.7)` --
  no longer collapsed onto the near corner's y, and now in a plausible
  ballpark for a keeper standing left-of-centre in the goal mouth (visually
  consistent with the frame, though not independently confirmed to metre
  precision -- the goalpost pixel measurements themselves are eyeballed).
  The visual overlay is now a compact quadrilateral that tracks the box
  shape visible in the frame, not a degenerate trapezoid.

**Final constraint set**: near corner (`PointConstraint`, weight 10), left
and right goalpost (`PointConstraint`, weight 3 each), box edge / six-yard
edge / near-side-edge (`LineConstraint`, all real detected pixel data).
The far corner appears *only* as a rough seed point (for
`cv2.findHomography`'s initial DLT guess, never as a constraint).

**Validation** (from the corrected version):

- Near corner-point reprojection error: 0.117m (up from an initially-reported
  0.0095m under the *broken*, degenerate two-corner fit -- that earlier
  number was not real accuracy, it was the symptom of overfitting to a
  single point in an underdetermined system; this is the honest number
  for a well-conditioned fit).
- Line residual (mean / max, metres, mapping every one of that line's own
  raw supporting pixels through the fitted H and measuring perpendicular
  distance to its assigned pitch line):
  - box edge (`x=36`): n=2052, mean 0.055m, max 0.542m
  - six-yard edge (`x=47`): n=576, mean 0.152m, max 0.944m
  - near side edge (`y=-20.16`): n=430, mean 0.618m, max 2.110m
- **Visual overlay** (`assets/sngs078_overlay.png`, regenerated by running
  `examples/sngs078_calibration.py`): now a compact quadrilateral that
  visibly resembles the real penalty box in the frame -- a large
  qualitative improvement over the initial broken version, though not a
  pixel-perfect match; the near-side-edge residual (0.618m mean) is
  noticeably worse than the other lines, reflecting real tension between
  the near corner/goalpost point constraints and that line's own data,
  not a hidden problem.
- **Regression check**: `uv run python examples/sngs001_calibration.py`
  reproduces round 4's numbers exactly (arc distance-from-centre 9.176m +/-
  0.098m, shipped `HOMOGRAPHY_POINTS` reprojection mean 0.0494m max
  0.6672m) -- the generalization from `from_conic_and_points` to
  `from_constraints` is a pure refactor, confirmed byte-for-byte on the one
  real calibration that already existed.
- `uv run pytest tests/ -x --tb=short` passes in full: 114 passed, 4
  skipped, 1 xfailed (skips/xfail are pre-existing and unrelated to this
  work, e.g. optional-dependency-gated tests). New coverage added this
  session: `tests/test_cv_homography.py` gained
  `test_line_constraint_recovers_known_homography`,
  `test_circle_constraint_with_non_origin_center`, and
  `test_from_constraints_mixed_constraint_types` (all 3 constraint types
  jointly, synthetic); `tests/test_cv_markings.py` is new, covering
  `detect_line_segments` end to end against synthetic drawn-line images
  (single line, two distinct lines not merged, ROI restriction, support-count
  sorting, no-lines/missing-file edge cases).

**Lesson for future extensions of this approach, stated plainly**:
reported reprojection error on a single anchor point is not sufficient
validation for a projective fit -- a degenerate homography can satisfy a
lone point constraint perfectly while being meaningless everywhere else.
Always cross-check with (a) a second, independent, spatially-separated
anchor and (b) a sanity prediction on a point *not* used in the fit (here,
the visible goalkeeper), and (c) look at the rendered visual overlay itself,
not just summary statistics -- this session's own numbers looked fine right
up until the overlay was actually rendered and inspected.

**What's still open** (honest, same spirit as rounds 1-4's history below):

- **The D-arc was not attempted on SNGS-078.** It's tangent to the box edge
  (shares a point, not a whole overlapping region), which per this session's
  own Hough-based approach should in principle be separable the same way
  the box edge and six-yard edge were -- but it wasn't tried in the time
  available, per the task's own explicit scoping.
- **The box's own far-side edge has no reliable independent detection in
  this frame at all** (see above) -- not just "not attempted", genuinely
  not separable from the box edge's own direction with the methods tried.
  A wider-view frame, a different camera angle, or a more targeted detector
  for that specific corner would be needed to close this.
- **The six-yard box's own (narrower, 9.16m half-width) side edges were not
  detected/fit.** The visual overlay draws the six-yard edge as a single
  line at the *box's* width, not closed into its own rectangle, rather than
  extrapolate a shape with no backing data.
- **No independent real-player validation exists for SNGS-078** -- unlike
  SNGS-001's frame-31 check via `LiveMatchPipeline` (rounds 1-4 below), no
  tracking has been run on this sequence. Reprojection error, the goalkeeper
  sanity check, and the visual overlay are the only validation available
  here; this is explicitly a single-frame proof of concept, not a
  robustness-hardened general pitch-marking detector (e.g.
  `detect_line_segments`'s HSV thresholds and Hough parameters were tuned by
  hand against this one frame, the same caveat round 3/4's brightness
  thresholds carried for the centre circle).
- The near-side-edge line's larger residual (0.618m mean) suggests the
  overall fit, while no longer degenerate, is still only moderately accurate
  away from the near corner/goalposts -- consistent with having real
  constraint data concentrated on one side of the box and only two
  (eyeballed) points anchoring the rest.

## Round 4: simplify round 3's detection + fitting

Round 3 (below) worked and was numerically validated -- but once validated,
its detection/fitting path (`_detect_circle_arc_points`'s whole-ROI
brightness mask feeding `ransac_ellipse_inliers`'s 8-iteration trimmed
least-squares loop) turned out to be a lot more machinery than the actual
detection problem needed. Both real players clipping the circle in this
frame form small, compact, tall blobs; the two halves of the circle arc
form large, wide blobs -- separating them doesn't need an iterative robust
fit, it needs one size/shape filter.

**What changed**, all in `examples/sngs001_calibration.py` and
`pitch_control/cv/homography.py`:

1. `_detect_circle_arc_points()`: same brightness-delta mask as round 3
   (threshold nudged from 18 to 24, since the contour step now does the
   outlier rejection and a slightly cleaner mask helps it), but instead of
   handing all ~7-8k raw mask pixels to a robust ellipse fit, it now runs
   `cv2.findContours` and keeps only blobs with `area > 1000` and
   `width > height` -- the two circle-arc halves, both several hundred
   pixels wide. Everything else (player silhouettes: small, taller than
   wide) is dropped before any ellipse fitting happens. This one filter
   does almost all of the outlier rejection the old `ransac_ellipse_
   inliers` loop used to do.
2. `ransac_ellipse_inliers()` -> `ellipse_inliers()` (`homography.py`):
   still a small fit/trim loop (there's a real, if much smaller, synthetic
   test with scattered point-wise outliers that a single fit doesn't fully
   reject -- see `tests/test_cv_homography.py`), but now built on
   `cv2.fitEllipseAMS` instead of plain `cv2.fitEllipse`. `fitEllipseAMS`
   (and `fitEllipseDirect`, tried and found equivalent in accuracy here) is
   meaningfully more outlier-tolerant on its own, so 2 trim/refit passes at
   the 70th-percentile threshold do what 8 used to need. On the real
   calibration frame, contour filtering alone already removes essentially
   everything `ellipse_inliers` would otherwise trim -- it now barely
   changes the point count (4947 -> 4824 points) and exists mainly as a
   cheap final cleanup / safety net, not the primary outlier-rejection
   mechanism.
3. `Homography.from_conic_and_points()` and the conic-constraint solve are
   **unchanged** -- this was a detection/fitting simplification only, not a
   change to how H is actually solved.
4. Rough code-size comparison (detection + fitting path only, not counting
   the conic solve which didn't change): round 3 was ~120 lines across
   `_detect_circle_arc_points` (~15 lines) and `ransac_ellipse_inliers`
   (~75 lines including its lengthy docstring on why plain RANSAC
   diverged); round 4 is ~85 lines across the same two functions
   (`_detect_circle_arc_points` grew slightly to ~30 lines for the contour
   loop, `ellipse_inliers` shrank to ~40 lines with a 2-iteration loop and
   a much shorter docstring).

**Validation** (same checks as round 3, re-run against the simplified
pipeline):

- **Arc self-consistency**: ~4824 contour-filtered + `ellipse_inliers`-
  cleaned arc pixels sit at **9.176m +/- 0.098m** from centre (true radius
  9.15m) -- same ballpark as round 3's 9.147m +/- 0.137m, actually a
  tighter spread (contour filtering throws out far more contamination
  before the ellipse ever sees it, vs. round 3 which fed everything to the
  robust fit and relied on trimming alone).
- **Reprojection error** on the anchor points: `[0.672, 0.085, 0.291,
  0.272]` m -- comparable to round 3's `[0.856, 0.078, 0.241, 0.056]` m
  (the ~0.67-0.86m outlier in both is the centre-spot anchor, a
  measurement-target issue unrelated to this round's changes). Shipped
  `HOMOGRAPHY_POINTS` reprojection: mean 0.035m, max 0.840m -- unchanged
  from round 3 to 3 decimal places (both anchored by the same 4 anchor
  points + ~40 conic-consistent arc points, weighted the same way).
- **Real players** (frame 31, same tracks as round 3, via
  `LiveMatchPipeline` + `examples/run_live_pipeline.py`'s pattern): track
  15 8.87m (round 3: 8.95m), track 3 7.33m (round 3: 7.39m), track 5 9.35m
  (round 3: 9.29m), track 7 9.66m (round 3: 9.88m) -- all within ~0.3m of
  round 3's numbers, no regression.
- **Visual check**: fitting `cv2.fitEllipseAMS` to the filtered arc points
  and drawing it back over the frame shows the fitted ellipse tracking the
  painted circle line closely across its full visible extent, correctly
  excluding the two players standing on/near it.
- Reproduce: `uv run python examples/sngs001_calibration.py` prints the
  arc-consistency stats and reprojection errors on every run (refits from
  scratch against the real frame).

## Round 3: robust conic fit

**What changed**, all in `pitch_control/cv/homography.py` and
`examples/sngs001_calibration.py`:

1. `ransac_ellipse_inliers()` (`homography.py`): detects which of several
   thousand candidate arc pixels are consistent with one ellipse. Despite
   the name it's iterative trimmed least-squares, not minimal-sample
   RANSAC -- see its docstring for why the classic approach diverged on
   this real frame (an 8-point random sample routinely spans a narrow
   angular arc, and `cv2.fitEllipse` is poorly conditioned on a narrow arc,
   so "most inliers among garbage models" wasn't a useful signal).
   Iterative trimming (fit on everything, drop the worst-fitting 30%,
   refit, repeat ~6x) converges cleanly here because the true arc is the
   large majority of input pixels (contamination is two small
   player-occlusion clusters).
2. `Homography.from_conic_and_points()` (`homography.py`): solves H from
   many arc points (assumed to lie on the known 9.15m circle) plus a
   handful of ordinary point correspondences, via one joint
   `scipy.optimize.least_squares` call -- not by forming the conic matrix
   and solving `C_image = H^-T C_pitch H^-1` directly. See its docstring
   for the reasoning and why `seed_point_correspondences` is a separate
   parameter (the real anchor points -- centre spot + halfway line -- are
   all colinear at pitch-x=0 and can't seed a plain DLT alone).
3. `examples/sngs001_calibration.py`: `_detect_circle_arc_points()`
   (brightness-delta mask + morphological closing, chosen over Canny edges
   -- Canny doubles every point at the stroke's inner/outer boundary, which
   biased the ellipse fit towards whichever side of the ring had more
   pixels at a given camera distance) finds ~7600 candidate arc pixels on
   frame 1; `fit_calibration_homography()` runs the full detect -> robust
   fit -> conic-solve pipeline. `HOMOGRAPHY_POINTS` hardcodes that fit's
   output (a handful of real anchor points + 59 evenly-angularly-sampled
   arc points, each paired with its own fitted-H-implied pitch position) so
   importing the module doesn't require the frame image on disk or ~1s of
   `cv2` work -- run the file directly (`uv run python examples/
   sngs001_calibration.py`) to regenerate from scratch and see this
   printed.
4. `scipy.optimize.least_squares` was already available (`scipy` is an
   existing hard dependency); no new dependency was added.
   `skimage.measure.EllipseModel`/`ransac` (this doc's earlier suggestion)
   was deliberately not added -- the RANSAC/trimming loop needed here is
   short enough that pulling in a new package didn't earn its keep. This is
   a judgment call, not a hard constraint; revisit if `skimage` ends up
   needed for something else anyway.

**Validation**:

- **Arc self-consistency** (the real payoff of this round): mapping all
  ~7600 detected arc pixels through the fitted H, their distance from pitch
  centre is **9.147m +/- 0.137m** (true radius 9.15m). Checked against the
  *old* (round-2) homography on the *same* arc points: 9.121m +/- 0.292m --
  same mean, but more than 2x the spread. That is: under the old
  homography, the circle's own visible boundary computes to anywhere from
  8.35m to 10.27m from centre depending which part of the arc you check --
  it isn't self-consistent, it was only ever validated at the 4 cardinal
  points that were forced to match by construction. Under the round-3
  homography, essentially the *entire visible boundary* is close to 9.15m,
  which is the actual claim "this is a circle of the right radius" needs
  to be checking.
- **Real players** (frame 31, tracks identified via the fine-tuned detector
  + ByteTrack through `LiveMatchPipeline`, same tracks the round-2
  validation used): track 15 (left of centre, on/near the circle in the
  video) 8.93m -> 8.95m; track 3 (right of centre, on/near the circle)
  7.59m -> 7.39m; track 5 9.22m -> 9.29m; track 7 (top of circle) 9.43m ->
  9.88m. All were already plausible after round 2's halfway-line fix (the
  big qualitative jump -- 13-15m down to 8-11m -- happened in round 2, see
  below); round 3's improvement is mostly in *why* you should trust the
  number (whole-circle consistency, not 4 points), not a further large
  distance shift for these specific already-good points.
- **Reprojection error** on the shipped `HOMOGRAPHY_POINTS`: mean 0.035m,
  max 0.840m (that max is the centre-spot anchor -- consistent with round
  2's hypothesis that the ball wasn't placed exactly on the true centre
  mark; nothing round 3 can fix, since it's a measurement-target problem,
  not a fitting-method problem).
- Reproduce all of the above: `uv run python examples/
  sngs001_calibration.py` prints the arc-consistency stats and
  reprojection errors on every run (refits from scratch against the real
  frame, does not use the hardcoded `HOMOGRAPHY_POINTS`).

**What didn't change**: the round-2 halfway-line anchor points (centre
spot + 3 points along the halfway line at different heights, the lower two
with `pitch_y` estimated by extrapolating a projective curve through the
known-colinear points rather than independently measured -- see
`ANCHOR_POINTS`' comment in `sngs001_calibration.py`) are still used, now
purely to anchor position/orientation/seed the solver -- the 5 original
hand-picked circle-cardinal points (left/right/top/bottom) are no longer
trusted as correspondences at all, only used to seed the nonlinear solve
(`_SEED_POINTS`), and fall out of the fit once conic refinement takes over.

## Rounds 1-2 (original investigation, unchanged from before)

### The original problem

`examples/sngs001_calibration.py`'s homography (pixel -> pitch metres for
SNGS-001's static camera segment) was validated on paper (near-zero
reprojection error on its own calibration points, a plausible-looking
out-of-sample check) but was **visibly wrong** when checked against real
players in the video: a player standing right next to the centre circle in
the footage was computing 13-15m from pitch centre -- 4-6m past the 9.15m
circle radius, clearly outside it, when the video shows him basically on the
line.

### Investigation timeline (rounds 1-2)

1. **Original calibration** (5 points, all from the centre circle: centre
   spot + top/bottom/left/right of the circle, radius 9.15m). Reprojection
   error on those 5 points: ~3.6cm (looked great). But checked against two
   real players (`#5`, `#8`, identified via the fine-tuned detector +
   ByteTrack on frame 31 of SNGS-001): computed 13.08m and 15.16m from
   centre, when the video shows both of them very close to the circle
   (~9-10m). Root cause turned out to be bad manual pixel measurements, not
   a fundamental modeling problem -- see step 4.
2. **Added a 6th point**: the halfway-line/far-touchline intersection at
   pixel (1015,158) -> pitch (0, +34). Measurably helped (#5: 13.08->11.67m,
   #8: 15.16->13.01m) but reprojection error on the calibration set got
   *worse* (0.036m -> 0.85m).
3. **Tried automated circle detection** (HSV threshold + connected-component
   filtering + `cv2.fitEllipse`). Failed in the time available: fragmented
   mask, crude aspect-ratio filtering, and `cv2.fitEllipse`'s plain
   least-squares with no outlier robustness produced a degenerate fit.
   Resolved properly in round 3 above.
4. **Went back to careful manual measurement**, done properly: searched
   wide crops to find each extremum, then zoomed tightly on each. Found the
   original "left of circle" point was off by ~235 pixels. Corrected
   5-point measurements (frame 1,
   `data/soccernet/challenge/SNGS-001/img1/000001.jpg`):

   | pixel (x,y) | pitch (x,y) | what |
   |---|---|---|
   | (1007, 445) | (0, 0) | centre spot (ball at kickoff) |
   | (1010, 345) | (0, 9.15) | top of circle |
   | (1010, 606) | (0, -9.15) | bottom of circle |
   | (433, 479) | (-9.15, 0) | left of circle |
   | (1582, 478) | (9.15, 0) | right of circle |

   Result: #5 now computes 9.22m, #8 computes 11.57m. Real improvement, but
   reprojection error on these 5 points was still ~1.6m, for the reason
   diagnosed at the time (and confirmed correct in round 3): **the
   leftmost/rightmost/topmost/bottommost pixel of a projected circle does
   not, in general, correspond to the circle's true 0/90/180/270-degree
   points** -- that correspondence only holds in special axis-aligned
   camera cases. This was the dominant remaining error, fixed in round 3.
5. **Cheap fix** (halfway line, pinned pitch-x=0 at multiple heights):
   measured the halfway line's pixel-x position precisely at y=700 and
   y=1000 (clean, unoccluded rows) via brightness-centroid scanning, paired
   with `pitch_y` estimated by fitting a projective curve through the
   already-known colinear points (centre spot, circle top/bottom, far
   touchline) and extrapolating. This directly fixed the left/right
   centering error the user had observed: out-of-sample pitch-x along the
   halfway line went from a consistent ~7-9cm offset (round 2's 5-point fit)
   to under ~2cm (round-2-plus-halfway-line fit), before round 3's conic
   fit superseded this point set as primary evidence (kept only as anchor/
   seed points, see above).

## Also worth doing regardless (unchanged, still open)

- **Find a wider-view calibration frame.** This camera's whole static
  window (checked frames 1, 100, 375) never shows a penalty box, corner
  arc, or near touchline -- only the centre circle and halfway line. A
  frame (in this clip or another SN-GSR sequence) showing a penalty box or
  both touchlines would let calibration span the whole pitch and remove the
  extrapolation problem entirely, rather than mitigating it. Not attempted
  this session.
- **Re-run the real-player check periodically** as the pipeline evolves
  (`examples/run_live_pipeline.py`) -- it's what caught this bug in the
  first place and remains the trustworthy check; don't rely on reprojection
  error alone (round 2's 5-point fit had *worse* reprojection error than
  round 1's badly-wrong fit, precisely because it was honestly reporting
  the cardinal-point-correspondence problem rather than hiding it).
