"""Pixel -> pitch-metres homography from a one-time point calibration.

Fixed/near-static camera only, per the milestone-1 scoping in
``docs/handoff_cv_object_detection.md``: a single homography matrix is fit
once from >=4 manually identified pixel<->pitch-metre correspondences and
reused for every frame in the clip. Per-frame/broadcast-camera calibration
(TVCalib-style) is explicitly out of scope here.
"""

from dataclasses import dataclass
from typing import Tuple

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
                else:
                    raise TypeError(f"unknown constraint type: {type(constraint)!r}")
            return np.concatenate(parts)

        result = least_squares(residuals, matrix0.ravel()[:8], method="lm")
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
