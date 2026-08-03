"""Homography calibration for SoccerNet SNGS-001, frames ~1-300.

One-time calibration for this clip's static camera segment. See
``docs/handoff_homography_calibration.md`` for the full investigation
history. Summary of where this landed:

- **Round 1/2** (superseded): hand-picked the circle's leftmost/rightmost/
  topmost/bottommost *pixel* and paired each with the true circle's
  0/90/180/270-degree point. This is not a valid correspondence under a
  general projective transform -- that pairing only holds in special
  axis-aligned camera cases -- and was the dominant error source (~1.6m
  reprojection error, real players computing several metres past the
  circle they were standing on).
- **Round 3**: detects several thousand points along the visible
  centre-circle arc (brightness-delta mask + morphological closing --
  see ``_detect_circle_arc_points``'s docstring for why not Canny),
  robustly fits an ellipse to them (``ransac_ellipse_inliers``, iterative
  trimmed least-squares over ~8 iterations), and solves for the homography
  via ``Homography.from_conic_and_points`` -- the known circle radius
  directly constrains the fit, without ever assuming which pixel is which
  angle. A few manually-measured anchor points (centre spot, halfway line
  at multiple heights) fix the position/orientation the circle's image
  alone can't (see that method's docstring).
- **Round 4 (this one, simplification only)**: round 3's detection +
  robust-fit combo, once validated, turned out to be needlessly complex
  for what's actually an easy detection problem here. Replaced with the
  standard OpenCV recipe: ``cv2.findContours`` on the same brightness mask,
  keep the blobs that are large and wider-than-tall (the two circle-arc
  halves), reject the rest (player silhouettes -- small, tall/narrow) --
  see ``_detect_circle_arc_points``'s docstring. That one filter already
  does almost all the outlier rejection the old ``ransac_ellipse_inliers``
  loop did; what's left is fit with ``cv2.fitEllipseAMS`` (via
  ``ellipse_inliers``, now just 2 trim/refit passes instead of ~8 --
  ``fitEllipseAMS``/``fitEllipseDirect`` are themselves far more
  outlier-tolerant than plain ``cv2.fitEllipse``, so the loop barely has
  to do any work). No change to ``Homography.from_conic_and_points`` or
  the conic-constraint solve -- only how the arc points feeding it are
  produced. See ``docs/handoff_homography_calibration.md`` for the full
  round-4 writeup and numbers.

Real-player validation (frame 31, tracks identified via the fine-tuned
detector + ByteTrack, ``examples/run_live_pipeline.py``): two players
standing next to the circle computed 8.93m/7.59m from centre under round
2's calibration and 8.95m/7.39m under round 3 -- both already plausible in
round 2, but round 3's arc-consistency check is the real win: ~7600
robustly-detected arc points sat at 9.147m +/- 0.137m from centre when
mapped through the fitted H (vs 9.121m +/- 0.292m through the *old*
homography on the same points), matching the true 9.15m radius almost
exactly and consistently around the whole visible boundary, rather than
being assumed correct from 4 hand-picked correspondences. Round 4's
simplified detection reproduces this closely: track 15 8.87m, track 3
7.33m, track 5 9.35m, track 7 9.66m (all within ~0.3m of round 3's
numbers), and ~4800 contour-filtered arc points sit at 9.176m +/- 0.098m
from centre (tighter spread than round 3, since contour filtering throws
out far more contamination before the ellipse ever sees it). See
``fit_calibration_homography()``'s docstring and
``docs/handoff_homography_calibration.md`` for full before/after numbers.

**Remaining caveat**: everything here is still anchored to a single frame
and a single visible landmark family (the centre circle + halfway line);
no penalty box or touchline is ever visible in this camera's static window
(checked frames 1, 100, 375). Accuracy away from the centre circle is
extrapolation, not measurement -- see the handoff doc's "also worth doing"
section.
"""

import cv2
import numpy as np

from pitch_control.cv.config import VideoMatchConfig
from pitch_control.cv.homography import Homography, ellipse_inliers

PITCH_DIMENSIONS = (
    105.0,
    68.0,
)  # FIFA standard; exact Tourbillon dimensions unconfirmed

CALIBRATION_FRAME = "data/soccernet/challenge/SNGS-001/img1/000001.jpg"
CIRCLE_RADIUS_M = 9.15

# Manually-measured anchor points that are NOT subject to the cardinal-point
# fallacy (unlike "leftmost/rightmost/top/bottom of circle" -- see module
# docstring): the centre spot, and three points along the halfway line at
# different pixel heights (the halfway line is pitch-x=0 for *any* y, a hard
# geometric constraint independent of where exactly the ball/circle sits).
# The two lower points' pitch_y values aren't independently measured -- they
# are estimated by fitting a projective (Mobius) curve pixel_y -> pitch_y
# through the other known colinear points (centre spot + circle top/bottom,
# which all sit at pitch_x=0 too) and extrapolating down the frame. That
# makes them approximate, not ground truth, but they still pin down the
# *pixel-x* of the pitch_x=0 line at heights far from the circle, which is
# what actually fixes the left/right centering error (see the handoff doc's
# "immediate next step" section) -- precise pitch_y matters far less here
# than getting pixel_x right at multiple heights.
ANCHOR_POINTS = [
    ((1007.0, 445.0), (0.0, 0.0)),  # centre spot (ball at kickoff)
    ((1015.0, 158.0), (0.0, 34.0)),  # halfway line x far touchline
    ((1016.5, 700.0), (0.0, -13.51)),  # halfway line, lower frame (extrapolated y)
    ((1015.5, 1000.0), (0.0, -22.98)),  # halfway line, near bottom (extrapolated y)
]

# The original round-2 cardinal-point correspondences. Known-flawed (see
# module docstring) -- kept only to seed the nonlinear conic solve, which
# needs a non-degenerate point set (ANCHOR_POINTS alone are all colinear at
# pitch-x=0 and can't seed a plain DLT). They carry no weight in the actual
# fit once conic refinement takes over.
_SEED_POINTS = ANCHOR_POINTS + [
    ((1010.0, 345.0), (0.0, 9.15)),
    ((1010.0, 606.0), (0.0, -9.15)),
    ((433.0, 479.0), (-9.15, 0.0)),
    ((1582.0, 478.0), (9.15, 0.0)),
]

# Region of interest around the circle in the calibration frame (with
# margin), and the pixel-x band to exclude as "halfway line, not circle"
# before ellipse fitting -- both read off the frame by inspection once.
_ROI = (380, 300, 1650, 700)  # x0, y0, x1, y1
_HALFWAY_LINE_PX_X = (995.0, 1035.0)

# Precomputed output of fit_calibration_homography() below, run once against
# CALIBRATION_FRAME. Hardcoded (rather than re-running detection on every
# import) so importing this module doesn't require the SoccerNet frame to be
# on disk or spend ~1s on Canny/ellipse fitting every time a pipeline script
# starts -- same reasoning as the original hand-measured points being
# hardcoded. Regenerate by running this file directly (see __main__ below).
# Format matches ANCHOR_POINTS: [(pixel_xy, pitch_xy), ...], anchors first,
# then evenly-angularly-sampled points from the fitted circle arc (their
# pitch_xy is this fit's own output, i.e. "the point consistent with the
# solved H", not an independent measurement -- see from_conic_and_points).
HOMOGRAPHY_POINTS = ANCHOR_POINTS + [
    ((435.0, 463.0), (-9.1343, -0.826)),
    ((437.0, 473.0), (-8.9872, -1.5108)),
    ((440.0, 485.0), (-8.8062, -2.3098)),
    ((443.0, 497.0), (-8.6306, -3.0852)),
    ((459.0, 512.0), (-8.235, -4.0181)),
    ((473.0, 522.0), (-7.93, -4.6201)),
    ((497.0, 537.0), (-7.4425, -5.4952)),
    ((534.0, 549.0), (-6.8104, -6.1662)),
    ((585.0, 563.0), (-5.9852, -6.9224)),
    ((674.0, 580.0), (-4.6462, -7.7974)),
    ((721.0, 588.0), (-3.9644, -8.1953)),
    ((793.0, 598.0), (-2.9514, -8.6773)),
    ((833.0, 601.0), (-2.4054, -8.8125)),
    ((921.0, 607.0), (-1.2187, -9.0769)),
    ((991.0, 612.0), (-0.2869, -9.2957)),
    ((1036.0, 613.0), (0.307, -9.327)),
    ((1119.0, 611.0), (1.4034, -9.1967)),
    ((1183.0, 608.0), (2.2544, -9.0241)),
    ((1253.0, 603.0), (3.1962, -8.7487)),
    ((1314.0, 598.0), (4.0271, -8.4741)),
    ((1392.0, 582.0), (5.1551, -7.6225)),
    ((1427.0, 576.0), (5.6664, -7.2935)),
    ((1472.0, 562.0), (6.378, -6.5235)),
    ((1520.0, 541.0), (7.2113, -5.3306)),
    ((1541.0, 533.0), (7.578, -4.8601)),
    ((1557.0, 525.0), (7.8795, -4.3828)),
    ((1580.0, 508.0), (8.3773, -3.343)),
    ((1600.0, 486.0), (8.9049, -1.9373)),
    ((1600.0, 482.0), (8.9488, -1.6749)),
    ((1600.0, 468.0), (9.1059, -0.7358)),
    ((1594.0, 455.0), (9.1628, 0.1641)),
    ((1566.0, 433.0), (8.9757, 1.751)),
    ((1546.0, 419.0), (8.8149, 2.8093)),
    ((1539.0, 417.0), (8.7232, 2.9623)),
    ((1480.0, 397.0), (7.9634, 4.5441)),
    ((1464.0, 392.0), (7.7454, 4.9532)),
    ((1427.0, 383.0), (7.2029, 5.7018)),
    ((463.0, 435.0), (-9.0129, 1.2008)),
    ((447.0, 445.0), (-9.1549, 0.4578)),
]


def _detect_circle_arc_points(image_path: str = CALIBRATION_FRAME) -> np.ndarray:
    """Candidate ``(N, 2)`` pixel points on the visible centre-circle arc.

    Brightness-delta mask (line paint is much brighter than the surrounding
    grass, even under the grass's own mowing-stripe texture) rather than a
    plain intensity threshold, so it isn't thrown off by the light/dark
    stripe pattern; morphological closing bridges antialiasing/shadow gaps.
    This mask alone also catches player-body pixels (similar brightness
    delta against grass), so ``cv2.findContours`` + a size/shape filter
    -- keep blobs that are large and *wider than tall* -- comes next: the
    two halves of the circle arc are exactly that (each spans hundreds of
    pixels wide), while a player silhouette is a small, tall-and-narrow
    blob. This one cheap filter eliminates essentially all non-arc
    contamination (checked by eye against the two players who clip the
    circle in this frame), doing the job the old ``ransac_ellipse_inliers``
    iterative trimming loop used to do. ``ellipse_inliers`` still runs
    afterwards as a light final cleanup pass (see ``fit_calibration_
    homography``), but on this frame barely changes the point count.
    """
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    x0, y0, x1, y1 = _ROI
    roi = gray[y0:y1, x0:x1]

    background = cv2.GaussianBlur(roi, (31, 31), 0).astype(np.float64)
    bright = ((roi.astype(np.float64) - background) > 24).astype(np.uint8) * 255
    closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    keep_mask = np.zeros_like(closed)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if cv2.contourArea(contour) > 1000 and w > h:
            cv2.drawContours(keep_mask, [contour], -1, 255, thickness=cv2.FILLED)
    arc_mask = cv2.bitwise_and(closed, keep_mask)

    ys, xs = np.nonzero(arc_mask)
    points_roi = np.stack([xs, ys], axis=1).astype(np.float64)

    lo, hi = _HALFWAY_LINE_PX_X
    on_halfway_line = (points_roi[:, 0] > lo - x0) & (points_roi[:, 0] < hi - x0)
    points_roi = points_roi[~on_halfway_line]

    return points_roi + np.array([x0, y0])


def _subsample_by_angle(
    points_px: np.ndarray, homog: Homography, n_bins: int = 60, seed: int = 0
) -> np.ndarray:
    """One point per angular bin around the fitted circle, so
    ``HOMOGRAPHY_POINTS`` isn't dominated by whichever arc segment happened
    to have denser pixel detections (near-camera parts of the ellipse have
    a wider painted stroke and disproportionately more candidate pixels)."""
    rng = np.random.default_rng(seed)
    pitch = homog.pixel_to_pitch(points_px)
    angles = np.arctan2(pitch[:, 1], pitch[:, 0])
    bin_idx = ((angles + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    chosen = []
    for b in range(n_bins):
        candidates = np.where(bin_idx == b)[0]
        if len(candidates):
            chosen.append(candidates[rng.integers(len(candidates))])
    return points_px[chosen]


def fit_calibration_homography(
    image_path: str = CALIBRATION_FRAME,
) -> Homography:
    """The from-scratch version of what ``HOMOGRAPHY_POINTS`` hardcodes:
    detect arc points, robustly fit an ellipse, solve H from the conic
    constraint + anchor points. Re-run this (e.g. via ``__main__`` below) to
    regenerate ``HOMOGRAPHY_POINTS`` if the calibration frame or anchor
    measurements ever change.
    """
    arc_candidates = _detect_circle_arc_points(image_path)
    # threshold tuned by hand against this frame: the painted line's pixel
    # width varies a lot with camera distance (thick near the bottom/camera,
    # thin near the top/horizon), so a tight px threshold correctly excludes
    # outliers but also incorrectly excludes real arc points on the
    # thin/far side; 9px keeps essentially all real arc points (checked by
    # eye). Most of the actual outlier rejection already happened in
    # ``_detect_circle_arc_points``'s contour/size filter -- this is a
    # light cleanup pass on what's left.
    inliers = ellipse_inliers(arc_candidates, threshold_px=9.0)
    arc_points = arc_candidates[inliers]

    return Homography.from_conic_and_points(
        circle_points_px=arc_points,
        point_correspondences=ANCHOR_POINTS,
        circle_radius=CIRCLE_RADIUS_M,
        seed_point_correspondences=_SEED_POINTS,
    )


def calibration_config() -> VideoMatchConfig:
    return VideoMatchConfig(
        pitch_dimensions=PITCH_DIMENSIONS, homography_points=HOMOGRAPHY_POINTS
    )


if __name__ == "__main__":
    print("Refitting from scratch against", CALIBRATION_FRAME)
    homog = fit_calibration_homography()

    arc_candidates = _detect_circle_arc_points()
    inliers = ellipse_inliers(arc_candidates, threshold_px=9.0)
    arc_points = arc_candidates[inliers]
    arc_pitch = homog.pixel_to_pitch(arc_points)
    arc_dist = np.linalg.norm(arc_pitch, axis=1)
    print(
        f"arc points: {len(arc_points)}, distance from centre: "
        f"mean={arc_dist.mean():.3f}m std={arc_dist.std():.3f}m "
        f"(true radius {CIRCLE_RADIUS_M}m)"
    )

    anchor_config = VideoMatchConfig(
        pitch_dimensions=PITCH_DIMENSIONS, homography_points=ANCHOR_POINTS
    )
    errors = homog.reprojection_errors(anchor_config)
    print(f"anchor-point reprojection errors (m): {np.round(errors, 3)}")

    print()
    print("Using the precomputed HOMOGRAPHY_POINTS (as shipped):")
    config = calibration_config()
    homog_shipped = Homography.from_config(config)
    errors_shipped = homog_shipped.reprojection_errors(config)
    print(
        f"reprojection errors (m): mean={errors_shipped.mean():.4f} "
        f"max={errors_shipped.max():.4f}"
    )

    test_px = np.array([[1005, 250], [1004, 700], [1005, 950]])
    test_pitch = homog_shipped.pixel_to_pitch(test_px)
    print("halfway-line out-of-sample check (expect pitch x ~ 0):")
    for px, pt in zip(test_px, test_pitch):
        print(f"  pixel {px} -> pitch {pt}")
