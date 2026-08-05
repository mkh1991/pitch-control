# Handoff: is there a simpler solution to pitch-keypoint calibration?

**Status: not started. Research/exploration handoff for a fresh session.**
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
