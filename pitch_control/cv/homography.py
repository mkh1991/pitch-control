"""Pixel -> pitch-metres homography from a one-time point calibration.

Fixed/near-static camera only, per the milestone-1 scoping in
``docs/handoff_cv_object_detection.md``: a single homography matrix is fit
once from >=4 manually identified pixel<->pitch-metre correspondences and
reused for every frame in the clip. Per-frame/broadcast-camera calibration
(TVCalib-style) is explicitly out of scope here.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from .config import VideoMatchConfig


@dataclass
class PointConstraint:
    """An ordinary pixel<->pitch-metre correspondence. Residual: ``H(pixel)
    - pitch_xy`` (2 components). ``weight`` defaults high (10.0) because a
    handful of these are usually what fixes position/orientation/scale --
    the thing many-point line/circle constraints can't do on their own
    (e.g. two parallel box-edge lines don't know which way is +x)."""

    pixel_xy: Tuple[float, float]
    pitch_xy: Tuple[float, float]
    weight: float = 10.0


@dataclass
class LineConstraint:
    """Many pixel points known to lie on one straight pitch marking.
    ``pitch_line`` is ``(a, b, c)`` for ``a*x + b*y + c = 0`` in pitch
    metres (need not be pre-normalized -- the residual divides by
    ``hypot(a, b)`` itself). Residual per point: perpendicular distance
    from ``H(pixel)`` to that line -- exactly analogous to
    ``CircleConstraint``'s radial residual, just for a straight marking
    (a box edge, six-yard line, touchline, ...) instead of a circle."""

    pixel_points: np.ndarray
    pitch_line: Tuple[float, float, float]
    weight: float = 1.0


@dataclass
class CircleConstraint:
    """Many pixel points known to lie on one pitch circle/arc. Generalizes
    the old hardcoded ``circle_center=(0, 0)`` case (centre circle only) to
    any circle -- e.g. the D-arc centred on a penalty spot. Residual per
    point: ``|H(pixel) - pitch_center| - pitch_radius``."""

    pixel_points: np.ndarray
    pitch_center: Tuple[float, float]
    pitch_radius: float
    weight: float = 1.0


@dataclass
class ParallelConstraint:
    """Two pixel-space line segments (``a1``->``a2`` and ``b1``->``b2``)
    whose pitch-space lines are known to be parallel -- e.g. the penalty
    box's near side and the six-yard box's near side, both running along
    the pitch's long axis. Residual: the 2D cross product between the two
    lines' *pitch-space* unit directions (after both endpoints are mapped
    through the candidate homography), normalized by both lengths -- this
    is exactly ``sin(angle between them)``: 0 when parallel (or
    anti-parallel; direction sign doesn't matter here), growing with the
    angular disagreement otherwise.

    **Not redundant with the ``PointConstraint``s for the same 4
    endpoints**, despite each endpoint's pitch-space target already fixing
    the "correct" direction exactly when hit exactly. The reason: a SHORT
    baseline (e.g. the 5.5m six-yard-box edge) is far more sensitive to a
    given amount of pixel-detection noise than a LONG one (e.g. the 16.5m
    penalty-box edge) -- the same few pixels of noise swings the short
    line's implied direction by several degrees while barely moving the
    long line's. Plain per-point position residuals (in metres) can't
    distinguish "short baseline, so its implied direction is unreliable"
    from "long baseline, so trust its direction" -- both endpoints just
    look like ordinary points with ordinary noise to a residual that only
    measures distance-to-target. This residual measures the *directional*
    disagreement explicitly, which pushes the solver toward trusting the
    long, stable baseline's orientation over the short, noise-sensitive
    one, rather than blindly splitting the difference between them.

    Motivated by a real, confirmed case (SNGS-078 frame 121, see
    ``docs/handoff_calibration_robustness_pipeline.md``): the six-yard-box
    and full-box near-side lines disagreed by several degrees in direction
    despite no single point being an outlier RANSAC or the geometric
    cross-check would catch -- both of those check different things
    (gross magnitude, ordinal side) and had nothing to flag here. This
    constraint does mechanically do what it claims -- confirmed directly,
    adding it measurably shrank that frame's angular disagreement (-4.5
    degrees to -2.5 degrees). **It did not, however, fix that frame's
    actual accuracy** (cross-checked against PnLCalib: 3.53m mean
    disagreement before, 3.80m after -- slightly worse, not better; a
    stronger collinearity constraint on the same points, tried as a
    follow-up, made no measurable difference either: 3.53m either way).
    Net effect across a 10-frame sample was a wash to mildly positive (one
    frame improved 1.10m->0.48m, two got very slightly worse, the rest
    unchanged) -- kept on by default since it's real, cheap, and does no
    net harm, but it is not the fix for the underlying problem. That
    result is itself informative: it suggests frame 121's inaccuracy isn't
    explained by a missing *specific* geometric relationship so much as by
    the raw 8-DOF homography parametrization itself being poorly
    conditioned when fit from few, clustered points -- a structural
    argument for fitting actual camera parameters (fewer, physically-
    constrained DOF) instead of patching the unconstrained matrix fit with
    more residual terms.
    """

    pixel_a1: Tuple[float, float]
    pixel_a2: Tuple[float, float]
    pixel_b1: Tuple[float, float]
    pixel_b2: Tuple[float, float]
    weight: float = 50.0


class Homography:
    """A fitted pixel -> pitch-metres transform."""

    def __init__(self, matrix: np.ndarray):
        self.matrix = matrix

    @classmethod
    def from_config(cls, config: VideoMatchConfig) -> "Homography":
        """Fit from ``config.homography_points`` (already validated >=4 by
        ``VideoMatchConfig.__post_init__``).

        Uses RANSAC: with exactly 4 points it behaves like an exact DLT solve;
        with more (recommended -- span both visible pitch halves, see the
        milestone-1 plan) it's robust to one mis-clicked correspondence.
        """
        pixel_pts = np.array([p for p, _ in config.homography_points], dtype=np.float64)
        pitch_pts = np.array([m for _, m in config.homography_points], dtype=np.float64)
        matrix, _ = cv2.findHomography(pixel_pts, pitch_pts, method=cv2.RANSAC)
        if matrix is None:
            raise ValueError(
                "cv2.findHomography failed to solve for the given "
                f"{len(config.homography_points)} correspondences"
            )
        return cls(matrix)

    @classmethod
    def from_constraints(
        cls,
        constraints: list,
        seed_point_correspondences: list,
        loss: str = "linear",
        f_scale: float = 1.0,
    ) -> "Homography":
        """General constraint-based solve: dispatches each of
        ``PointConstraint``/``LineConstraint``/``CircleConstraint`` to its
        residual and concatenates them into one joint
        ``scipy.optimize.least_squares`` call, same numerical approach as
        the original circle-only ``from_conic_and_points`` (now a thin
        wrapper around this). Every residual is a geometric distance in
        pitch metres -- point-to-point, point-to-line, point-to-circle --
        rather than the textbook conic-matrix formulation; see the old
        method's docstring (preserved below on the wrapper) for why that's
        preferred here.

        ``seed_point_correspondences`` (plain ``[(pixel_xy, pitch_xy), ...]``
        pairs, *not* constraint objects) seeds the initial DLT via
        ``cv2.findHomography`` -- constraints alone may not form a
        non-degenerate point set (e.g. two parallel ``LineConstraint``s,
        like a penalty-box edge and six-yard edge, are both colinear-ish in
        the sense that neither pins position along its own direction), so
        this stays a required, separate argument exactly as before.

        ``loss``/``f_scale``: passed straight to ``scipy.optimize.
        least_squares`` -- ``'linear'`` (the default, unchanged behaviour)
        is plain L2, where one badly-wrong constraint can dominate the
        whole fit (confirmed this directly: a single misclassified RF-DETR
        keypoint ~1500px from where it should be produced a visibly
        degenerate homography under plain L2 -- see
        docs/handoff_simpler_homography.md). ``'huber'`` or ``'soft_l1'``
        down-weight residuals beyond ``f_scale`` instead of letting them
        dominate quadratically -- standard robust-regression technique, not
        bespoke. ``method='lm'`` (the default Levenberg-Marquardt solver)
        only supports ``'linear'`` loss (a real scipy restriction, not a
        detail to skip -- passing e.g. ``loss='huber'`` with the LM method
        raises), so this switches to ``method='trf'`` automatically
        whenever a non-linear loss is requested.
        """
        seed_pixel_pts = np.array(
            [p for p, _ in seed_point_correspondences], dtype=np.float64
        )
        seed_pitch_pts = np.array(
            [m for _, m in seed_point_correspondences], dtype=np.float64
        )
        matrix0, _ = cv2.findHomography(seed_pixel_pts, seed_pitch_pts, method=cv2.RANSAC)
        if matrix0 is None:
            raise ValueError(
                "initial cv2.findHomography (seed point correspondences) "
                "failed -- cannot seed the constraint solve"
            )
        matrix0 = matrix0 / matrix0[2, 2]

        def transform(h_flat: np.ndarray, pts: np.ndarray) -> np.ndarray:
            h = np.append(h_flat, 1.0).reshape(3, 3)
            ones = np.ones((pts.shape[0], 1))
            homog = np.hstack([pts, ones]) @ h.T
            return homog[:, :2] / homog[:, 2:3]

        def residuals(h_flat: np.ndarray) -> np.ndarray:
            parts = []
            for constraint in constraints:
                if isinstance(constraint, PointConstraint):
                    pred = transform(h_flat, np.array([constraint.pixel_xy]))
                    target = np.array([constraint.pitch_xy])
                    parts.append(constraint.weight * (pred - target).ravel())
                elif isinstance(constraint, LineConstraint):
                    pts = np.asarray(constraint.pixel_points, dtype=np.float64)
                    pred = transform(h_flat, pts)
                    a, b, c = constraint.pitch_line
                    norm = np.hypot(a, b)
                    line_res = (a * pred[:, 0] + b * pred[:, 1] + c) / norm
                    parts.append(constraint.weight * line_res)
                elif isinstance(constraint, CircleConstraint):
                    pts = np.asarray(constraint.pixel_points, dtype=np.float64)
                    pred = transform(h_flat, pts)
                    center = np.asarray(constraint.pitch_center, dtype=np.float64)
                    dist = np.linalg.norm(pred - center, axis=1)
                    parts.append(constraint.weight * (dist - constraint.pitch_radius))
                elif isinstance(constraint, ParallelConstraint):
                    endpoints = transform(
                        h_flat,
                        np.array(
                            [
                                constraint.pixel_a1,
                                constraint.pixel_a2,
                                constraint.pixel_b1,
                                constraint.pixel_b2,
                            ]
                        ),
                    )
                    d_a = endpoints[1] - endpoints[0]
                    d_b = endpoints[3] - endpoints[2]
                    norm_a = np.linalg.norm(d_a)
                    norm_b = np.linalg.norm(d_b)
                    # degenerate (coincident endpoints) -- contribute nothing
                    # rather than dividing by ~0
                    if norm_a < 1e-9 or norm_b < 1e-9:
                        parts.append(np.zeros(1))
                    else:
                        cross = (d_a[0] * d_b[1] - d_a[1] * d_b[0]) / (norm_a * norm_b)
                        parts.append(np.array([constraint.weight * cross]))
                else:
                    raise TypeError(f"unknown constraint type: {type(constraint)!r}")
            return np.concatenate(parts)

        method = "lm" if loss == "linear" else "trf"
        result = least_squares(
            residuals, matrix0.ravel()[:8], method=method, loss=loss, f_scale=f_scale
        )
        matrix = np.append(result.x, 1.0).reshape(3, 3)
        return cls(matrix)

    @classmethod
    def from_conic_and_points(
        cls,
        circle_points_px: np.ndarray,
        point_correspondences: list,
        circle_radius: float,
        circle_center: tuple = (0.0, 0.0),
        point_weight: float = 10.0,
        seed_point_correspondences: list = None,
    ) -> "Homography":
        """Fit H from many (robustly-selected) points along a known pitch
        circle's image, combined with a handful of ordinary point
        correspondences -- see ``docs/handoff_homography_calibration.md``
        ("recommended fix") for why this replaces hand-picked cardinal-point
        correspondences on the circle: the leftmost/rightmost/topmost/
        bottommost *pixel* of a projected circle does not, in general,
        correspond to the true 0/90/180/270-degree point under a general
        projective transform, so pairing them is a systematic error source,
        not just measurement noise.

        Thin wrapper around ``from_constraints`` (see its docstring for the
        general mechanism this now dispatches through): builds a
        ``PointConstraint`` per entry in ``point_correspondences`` (weighted
        by ``point_weight``) plus one ``CircleConstraint`` from
        ``circle_points_px``/``circle_radius``/``circle_center``, and solves
        them jointly. Kept for backward compatibility and because "one
        circle + a few points" is still a common, simple case that doesn't
        need the general constraint-list API.

        ``point_correspondences`` is the same ``[(pixel_xy, pitch_xy), ...]``
        format as ``VideoMatchConfig.homography_points``. It's deliberately
        separate from ``seed_point_correspondences``: the whole point of
        this method is that hand-picked circle cardinal points are *not*
        trustworthy correspondences (see the class docstring above), so they
        shouldn't be optimized against as ground truth -- but a plain DLT
        solve needs a non-degenerate point set to seed the nonlinear solver
        (e.g. centre-spot + halfway-line points are all colinear at
        pitch-x=0 and can't seed ``cv2.findHomography`` alone). Pass the
        old/approximate cardinal-point correspondences as
        ``seed_point_correspondences`` for that initial guess only; they
        fall out of the fit once conic refinement takes over.
        """
        constraints = [
            PointConstraint(pixel_xy=p, pitch_xy=m, weight=point_weight)
            for p, m in point_correspondences
        ] + [
            CircleConstraint(
                pixel_points=np.asarray(circle_points_px, dtype=np.float64),
                pitch_center=circle_center,
                pitch_radius=circle_radius,
            )
        ]
        seed_correspondences = seed_point_correspondences or point_correspondences
        return cls.from_constraints(
            constraints, seed_point_correspondences=seed_correspondences
        )

    def pixel_to_pitch(self, points_px: np.ndarray) -> np.ndarray:
        """``(N, 2)`` pixel points -> ``(N, 2)`` pitch-metre points."""
        pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, self.matrix)
        return out.reshape(-1, 2)

    def reprojection_errors(self, config: VideoMatchConfig) -> np.ndarray:
        """Metre error of each calibration point when passed back through the
        fitted matrix -- a quick self-consistency check on calibration quality
        (0 for all points when there are exactly 4, since that's an exact fit;
        meaningful once more points are supplied)."""
        pixel_pts = np.array([p for p, _ in config.homography_points])
        pitch_pts = np.array([m for _, m in config.homography_points])
        predicted = self.pixel_to_pitch(pixel_pts)
        errors: np.ndarray = np.linalg.norm(predicted - pitch_pts, axis=1)
        return errors


def ransac_filter_point_constraints(
    point_constraints: list,
    reproj_threshold_m: float = 2.0,
) -> list:
    """Robust inlier consensus over point correspondences: repeatedly fits a
    candidate homography from a minimal 4-point subset and scores every
    other point's reprojection error against it, keeping the subset with
    the largest consensus -- i.e. exactly ``cv2.findHomography``'s own
    ``method=cv2.RANSAC``, reused here for its inlier mask rather than
    hand-rolling an equivalent loop.

    This is the fix identified in ``docs/handoff_calibration_robustness_
    pipeline.md`` for the verified, structural frame-125 failure (see
    ``docs/handoff_simpler_homography.md`` Round 3): with only 4 good
    points among 5 total, there's zero redundancy for a robust *loss*
    (``Homography.from_constraints``'s ``loss='huber'``) to lean on -- the
    bad point has to be hard-excluded before the refit, not down-weighted.
    Both the geometric cross-check and the robust loss stay independently
    useful and are not replaced by this (see the handoff doc's "what NOT to
    do" section): the cross-check cheaply rules out points RANSAC would
    otherwise waste samples on, and huber loss still smooths residual noise
    *within* the surviving inlier set.

    ``reproj_threshold_m`` is in pitch metres (the fit's "dst" space) --
    2.0m sits comfortably above the 0.3-2m raw residual this project's own
    good fits produce (see ``calibrate_with_rfdetr.py``) and comfortably
    below the tens-of-metres error a genuinely misclassified keypoint
    produces.

    Needs >=4 points to identify an outlier at all; fewer are returned
    unfiltered. If filtering would leave fewer than 4 survivors (RANSAC
    found no self-consistent 4-point subset at all -- a genuinely
    ambiguous frame), also returns the unfiltered set: an over-aggressive
    filter that leaves too few points to seed a homography defeats the
    purpose, and downstream validation is better placed to catch this.
    """
    if len(point_constraints) < 4:
        return list(point_constraints)
    pixel_pts = np.array([c.pixel_xy for c in point_constraints], dtype=np.float64)
    pitch_pts = np.array([c.pitch_xy for c in point_constraints], dtype=np.float64)
    _, mask = cv2.findHomography(
        pixel_pts, pitch_pts, method=cv2.RANSAC, ransacReprojThreshold=reproj_threshold_m
    )
    if mask is None:
        return list(point_constraints)
    inliers = [c for c, keep in zip(point_constraints, mask.ravel()) if keep]
    return inliers if len(inliers) >= 4 else list(point_constraints)


def is_plausible_homography(
    candidate: "Homography",
    inlier_pixel_points: np.ndarray,
    pitch_dimensions: Tuple[float, float] = (105.0, 68.0),
    extent_margin_m: float = 100.0,
    previous: Optional["Homography"] = None,
    max_jump_m: float = 10.0,
) -> bool:
    """Final sanity gate before a newly fit homography replaces a known-good
    one -- the ``H`` node in ``docs/handoff_calibration_robustness_
    pipeline.md``'s DAG. Two independent checks, either can reject:

    1. **Extent check**: ``inlier_pixel_points`` (the points that actually
       determined this fit -- e.g. ``ransac_filter_point_constraints``'s
       survivors) must reproject to finite values within
       ``pitch_dimensions`` plus a generous margin. ``extent_margin_m``
       defaults loosely (100m) rather than tightly against the real ~105x68m
       pitch on purpose: an earlier version of this check tried reprojecting
       the full *image frame* corners instead, on the theory that a sane
       homography shouldn't imply an absurdly large pitch anywhere in view --
       tested directly against real SNGS-078 frames and rejected, because a
       broadcast camera's upper image corners are frequently crowd/stands,
       not ground plane, and a *correct* pitch-plane homography legitimately
       maps them tens to hundreds of metres away (measured: frame 1's own
       corners implied pitch-y as far as -157m under a homography that was
       otherwise fine). Restricting the check to the actual detected
       *pitch-marking* points side-steps that false-positive entirely, at
       the cost of this check now mainly catching outright degeneracy
       (NaN/Inf, an astronomically-large blowup) rather than tight
       geometric plausibility -- real, still worth having, just an honest
       description of what it catches.
    2. **Jump check** (only run when ``previous`` is given): reprojects
       ``inlier_pixel_points`` through both ``previous`` and ``candidate``
       and rejects if they disagree by more than ``max_jump_m`` on average.
       ``max_jump_m`` defaults to 10m, calibrated against real measurements
       on SNGS-078 (not guessed): same-camera drift over a ~10-frame
       recalibration gap measured 1-4m; the genuine camera cut at the
       frame ~0/75 boundary measured 15.5m; frame 125's unstable 4-point
       fit (see ``ransac_filter_point_constraints``'s docstring) measured
       39m mean/165m max against its neighbor. 10m sits cleanly above
       normal drift and below both failure modes this is meant to catch.
       A static/slow-panning camera's homography shouldn't jump this much
       between one recalibration cycle and the next -- a genuine camera cut
       is the one case this *should* legitimately happen, which is exactly
       why this stays a separate, skippable gate (``previous=None``) rather
       than a hardcoded "reject any large change": once cut-detection (see
       the handoff doc's still-not-built change-detection node) is wired
       in, that path can pass ``previous=None`` right after a detected cut
       to deliberately bypass this check, instead of this function having
       to guess whether a jump is a cut or a bad fit.
    """
    inlier_pixel_points = np.asarray(inlier_pixel_points, dtype=np.float64)

    # Check the homogeneous divisor directly, not just the already-divided
    # output: cv2.perspectiveTransform's 0/0 case comes back as a silent 0,
    # not NaN/Inf (confirmed directly -- see this project's own test suite),
    # so a `matrix[2] @ [x, y, 1] == 0` degeneracy (e.g. an all-zero bottom
    # row) would otherwise pass an isfinite-only check trivially, by masking
    # itself as "the origin" rather than "undefined."
    ones = np.ones((len(inlier_pixel_points), 1))
    w = np.hstack([inlier_pixel_points, ones]) @ candidate.matrix[2, :]
    if np.any(np.abs(w) < 1e-9):
        return False

    pitch_pts = candidate.pixel_to_pitch(inlier_pixel_points)
    if not np.all(np.isfinite(pitch_pts)):
        return False

    half_len, half_wid = pitch_dimensions[0] / 2.0, pitch_dimensions[1] / 2.0
    if np.any(np.abs(pitch_pts[:, 0]) > half_len + extent_margin_m):
        return False
    if np.any(np.abs(pitch_pts[:, 1]) > half_wid + extent_margin_m):
        return False

    if previous is not None:
        prev_pitch_pts = previous.pixel_to_pitch(inlier_pixel_points)
        jump = np.linalg.norm(pitch_pts - prev_pitch_pts, axis=1).mean()
        # NaN-safe on purpose: `nan > max_jump_m` is False in numpy, which
        # would silently *accept* a jump that couldn't actually be measured
        # (e.g. a degenerate `previous`) -- the opposite of what a sanity
        # gate should do on "can't tell".
        if not np.isfinite(jump) or jump > max_jump_m:
            return False

    return True


@dataclass
class CameraPoseDiagnostic:
    """Result of :func:`diagnose_camera_pose` -- a read-only report, not a
    fit to use for ``pixel_to_pitch``. See that function's docstring for
    why fitting camera parameters is deliberately not attempted here."""

    focal_length: float
    reprojection_errors: np.ndarray  # per input point, pixels
    camera_height_m: float
    camera_position_m: np.ndarray  # (3,) -- world XYZ, pitch-plane convention


def diagnose_camera_pose(
    pixel_pts: np.ndarray,
    pitch_pts: np.ndarray,
    image_size: Tuple[int, int],
    focal_length_guesses: Tuple[float, ...] = (1800.0, 2400.0, 3000.0, 3600.0, 4200.0),
) -> CameraPoseDiagnostic:
    """Cheap, non-fitting sanity check on a set of pixel<->pitch-metre
    correspondences, via a proper (if approximate) physical camera model --
    NOT a replacement for :meth:`Homography.from_constraints`. Jointly
    fitting camera parameters (position/orientation/focal length together)
    was tried this session as a *fitting* method and found to make things
    *worse* on sparse point sets: the focal-length/depth trade-off is a
    real ambiguity that a handful of clustered points can't resolve, and
    the optimizer wanders to physically-impossible focal lengths (found:
    284-1113, vs a real ~2000-4250 range measured on this project's own
    footage). See ``docs/handoff_calibration_robustness_pipeline.md`` for
    the full, verified negative result.

    This function sidesteps that failure mode by never jointly solving for
    focal length: it brackets a small set of plausible *fixed* focal
    lengths (the default range spans what's actually been measured on
    real SNGS-078 frames this session, both from this project's own fits
    and from PnLCalib's independently-solved values), solves pose at each
    via ``cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE)`` (6 DOF:
    position + orientation only), and keeps whichever candidate gives the
    lowest mean reprojection error.

    **Uses IPPE, not the more common ``SOLVEPNP_ITERATIVE``, for a real,
    caught-not-assumed reason**: our points are always coplanar (z=0) --
    exactly the classical "planar pose" case, which has a well-known
    two-fold ambiguity. Tried ``_ITERATIVE`` first; confirmed directly
    that its single converged solution is sensitive to input point
    *order* on a real near-degenerate case (SNGS-078 frame 125's 4
    RANSAC survivors) -- same 4 points, same real scenario, reordering
    them flipped the sign of the recovered camera height entirely (+29m
    vs -29m) and changed the per-point errors. IPPE is built for this
    exact ambiguity and explicitly returns both candidate solutions
    rather than silently converging to whichever one local search finds
    first; taking the lower-reprojection-error one is order-independent
    -- reverified directly after the fix (same frame, both orderings,
    identical result up to the point permutation).

    **Why this catches what RANSAC/the homography fit structurally can't**:
    a homography always fits exactly 4 points with zero residual --
    that's pure linear algebra (8 equations, 8 unknowns), true regardless
    of whether the points are individually correct. A camera model with a
    *fixed* focal length has only 6 free parameters, so 4 points (8
    equations) are already over-determined -- genuine inconsistency among
    the points has somewhere to show up as residual error. Verified
    against PnLCalib (an independent calibration path) across a 10-frame
    real-footage sample: mean reprojection error was 1.7-11.0px on every
    frame PnLCalib agreed was accurate (<1.1m position disagreement), and
    38.3-173.2px on every frame it disagreed with sharply (3.5m-48m
    disagreement) -- a clean gap, no overlap. On the worst case (frame
    125), this also independently flags via height: -3.4m, implausibly
    shallow for a broadcast camera vs. the tight -8.8 to -13m cluster
    every good frame in the sample gave.

    ``camera_height_m`` / ``camera_position_m``: for a physically valid
    fit, the camera must be *above* the pitch plane. **The sign convention
    here is empirically determined, not assumed**: with this function's
    object-point axis setup (pitch x/y, z=0) and pixel-space convention
    (y increasing downward), a camera above the pitch comes out with a
    *negative* z-coordinate -- confirmed directly by checking real,
    independently-verified-good SNGS-078 frames (consistently -8.8 to
    -13m, correct sign every time) before this was ever asserted as fact.
    Callers checking "is this camera plausible" should test
    ``camera_height_m < 0`` (and a plausible magnitude), not the more
    intuitive-looking ``> 0``. Note height alone is a coarse/backup
    signal, not the primary one -- it only clearly separated the worst
    sample frame (125); the moderately-bad ones (121, 131) had heights
    within the same plausible range as the good frames. Reprojection
    error is what actually does the discriminating.

    Requires >=4 points -- raises ``ValueError`` immediately for fewer
    (``cv2.solvePnPGeneric`` itself throws a raw, unfriendly C++
    assertion error for this rather than failing cleanly; checked
    directly rather than assumed, and guarded against here). Raises
    ``RuntimeError`` if every focal-length guess fails to produce a
    finite solution (found this really does happen silently, not just in
    theory: 4 exactly-collinear points return NaN pose/error from
    ``solvePnPGeneric`` rather than an error or a failed-``retval``, for
    *every* focal guess since the degeneracy is about point geometry, not
    focal length -- confirmed directly. Guarded with an explicit
    ``np.isfinite`` check on the candidate error before it can become
    ``best``; without it, a NaN result from the *first* guess would
    incorrectly "win" against every later, possibly-valid guess, since
    ``nan < x`` is always ``False`` -- the identical footgun already
    guarded against in ``is_plausible_homography``'s jump check)."""
    if len(pixel_pts) < 4:
        raise ValueError(
            f"diagnose_camera_pose needs >=4 point correspondences, got {len(pixel_pts)}"
        )
    width, height = image_size
    principal_point = (width / 2.0, height / 2.0)
    object_pts = np.array([[x, y, 0.0] for x, y in pitch_pts], dtype=np.float64)
    image_pts = np.asarray(pixel_pts, dtype=np.float64)

    best = None
    for focal in focal_length_guesses:
        K = np.array(
            [[focal, 0.0, principal_point[0]], [0.0, focal, principal_point[1]], [0.0, 0.0, 1.0]]
        )
        # SOLVEPNP_IPPE, not _ITERATIVE: our points are always coplanar
        # (z=0), which is exactly the classical "planar pose" case with a
        # well-known two-fold ambiguity. Confirmed directly (not assumed)
        # that _ITERATIVE's single converged solution is sensitive to
        # input point *order* on a real near-degenerate 4-point case --
        # same 4 points, same real scenario, different listed order
        # flipped the sign of the recovered camera height entirely. IPPE
        # is designed for this exact case and explicitly returns both
        # candidate solutions (not just whichever one iterative local
        # search happened to converge to); taking the lower-reprojection-
        # error one is order-independent -- verified directly.
        retval, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            object_pts, image_pts, K, None, flags=cv2.SOLVEPNP_IPPE
        )
        for i in range(retval):
            proj, _ = cv2.projectPoints(object_pts, rvecs[i], tvecs[i], K, None)
            errors = np.linalg.norm(proj.reshape(-1, 2) - image_pts, axis=1)
            mean_err = float(errors.mean())
            if np.isfinite(mean_err) and (best is None or mean_err < best[0]):
                rotation, _ = cv2.Rodrigues(rvecs[i])
                camera_position = (-rotation.T @ tvecs[i]).ravel()
                best = (mean_err, focal, errors, camera_position)

    if best is None:
        raise RuntimeError(
            "solvePnPGeneric found no finite solution for any "
            "focal_length_guesses candidate -- likely a degenerate/"
            "near-collinear point set"
        )

    _, focal, errors, camera_position = best
    return CameraPoseDiagnostic(
        focal_length=focal,
        reprojection_errors=errors,
        camera_height_m=float(camera_position[2]),
        camera_position_m=camera_position,
    )


def ellipse_inliers(
    points: np.ndarray,
    n_iters: int = 2,
    trim_percentile: float = 70.0,
    threshold_px: float = 9.0,
) -> np.ndarray:
    """Boolean inlier mask picking out the points consistent with *one*
    ellipse, fit via ``cv2.fitEllipseAMS`` -- notably more outlier-tolerant
    than plain ``cv2.fitEllipse`` (ordinary least-squares, no robustness),
    so cleaning up the residual noise left after upstream size/shape
    filtering (see ``examples/sngs001_calibration.py``'s
    ``_detect_circle_arc_points``, which does the heavy lifting of removing
    player blobs via contour selection) only takes a couple of fit/trim
    passes rather than a long RANSAC-style loop.

    Distance-to-ellipse is approximated by sampling the fitted ellipse's
    boundary densely and taking each point's nearest-sample distance --
    exact point-to-ellipse distance has no closed form, and 720 samples is
    accurate to well under a pixel for the arc sizes involved here.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 5:
        raise ValueError(f"need >= 5 points, got {len(points)}")

    theta = np.linspace(0, 2 * np.pi, 720, endpoint=False)

    def distances(pts: np.ndarray, ellipse) -> np.ndarray:
        (cx, cy), (ma, mb), angle_deg = ellipse
        a, b = ma / 2.0, mb / 2.0
        angle = np.deg2rad(angle_deg)
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        boundary = (rot @ np.stack([a * np.cos(theta), b * np.sin(theta)])).T
        boundary += np.array([cx, cy])
        return np.linalg.norm(pts[:, None, :] - boundary[None, :, :], axis=2).min(axis=1)

    live = points
    ellipse = cv2.fitEllipseAMS(live.astype(np.float32))
    for _ in range(n_iters):
        d = distances(live, ellipse)
        threshold = max(threshold_px, np.percentile(d, trim_percentile))
        keep = d < threshold
        if keep.sum() < 5:
            break
        live = live[keep]
        ellipse = cv2.fitEllipseAMS(live.astype(np.float32))

    return distances(points, ellipse) < threshold_px


def foot_point(xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of each ``(N, 4)`` xyxy box -> ``(N, 2)`` pixel point.

    This is the single biggest source of metre-scale position error (a
    truncated box bottom from occlusion shifts it by a player-height's worth
    of pixels) -- see the "Key parametrization decisions" section of the
    milestone-1 plan. Smoothing/outlier-rejection at the track level is left
    to the tracking/assembly stage, not this pure geometric helper.
    """
    xyxy = np.asarray(xyxy, dtype=np.float64)
    cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
    return np.stack([cx, xyxy[:, 3]], axis=1)
