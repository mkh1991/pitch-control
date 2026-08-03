"""Tests for the homography wrapper: pure math, no footage/model needed."""

import numpy as np
import pytest

from pitch_control.cv.config import VideoMatchConfig
from pitch_control.cv.homography import (
    CircleConstraint,
    Homography,
    LineConstraint,
    PointConstraint,
    ellipse_inliers,
    foot_point,
)


def _synthetic_pixel_to_pitch(px):
    """A stand-in ground-truth mapping: perspective-ish but easy to invert by
    hand for building known correspondences (scale + shear + a mild
    perspective term so it's a genuine homography, not just an affine map)."""
    x, y = px
    denom = 1.0 + 0.0006 * x
    pitch_x = (x / 12.0 - 52.5) / denom
    pitch_y = (34.0 - y / 12.0) / denom
    return (pitch_x, pitch_y)


CALIBRATION_PIXELS = [
    (0.0, 0.0),
    (1200.0, 0.0),
    (0.0, 800.0),
    (1200.0, 800.0),
    (600.0, 400.0),
    (300.0, 700.0),
]


def _config():
    points = [(px, _synthetic_pixel_to_pitch(px)) for px in CALIBRATION_PIXELS]
    return VideoMatchConfig(pitch_dimensions=(105.0, 68.0), homography_points=points)


def test_recovers_known_mapping_on_held_out_point():
    homog = Homography.from_config(_config())
    held_out_px = (450.0, 250.0)
    expected = _synthetic_pixel_to_pitch(held_out_px)
    got = homog.pixel_to_pitch(np.array([held_out_px]))[0]
    assert got == pytest.approx(expected, abs=0.05)


def test_reprojection_errors_near_zero_for_exact_correspondences():
    config = _config()
    homog = Homography.from_config(config)
    errors = homog.reprojection_errors(config)
    assert np.all(errors < 0.05)


def test_requires_at_least_four_points_upstream():
    with pytest.raises(ValueError):
        VideoMatchConfig(
            pitch_dimensions=(105.0, 68.0),
            homography_points=[((0.0, 0.0), (0.0, 0.0))],
        )


def test_foot_point_is_bottom_centre():
    xyxy = np.array([[10.0, 20.0, 30.0, 60.0]])
    pt = foot_point(xyxy)
    assert pt[0] == pytest.approx([20.0, 60.0])


# --- from_conic_and_points / ellipse_inliers ------------------------
#
# A known pixel->pitch homography, easy to invert (it's a plain 3x3 matrix)
# unlike the module-level _synthetic_pixel_to_pitch above -- generating
# synthetic circle points needs the inverse (pitch -> pixel) direction too.

_M_TRUE = np.array(
    [
        [0.05, 0.002, -50.0],
        [0.001, -0.04, 20.0],
        [0.00005, 0.00002, 1.0],
    ]
)


def _apply(matrix, points):
    points = np.asarray(points, dtype=np.float64)
    ones = np.ones((len(points), 1))
    out = np.hstack([points, ones]) @ matrix.T
    return out[:, :2] / out[:, 2:3]


def _pixel_to_pitch_true(points):
    return _apply(_M_TRUE, points)


def _pitch_to_pixel_true(points):
    return _apply(np.linalg.inv(_M_TRUE), points)


def _synthetic_circle_arc(radius, rng, n_points=150, outlier_frac=0.15):
    """Pixel-space points on a partial arc of a ``radius``-metre pitch
    circle at the origin, imaged through ``_M_TRUE``, with pixel noise and a
    minority of gross outliers -- stands in for real arc detection's
    antialiasing noise and player-occlusion contamination."""
    angles = np.linspace(0.2, 4.0, n_points)  # partial arc, not the whole circle
    circle_pitch = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    arc_px = _pitch_to_pixel_true(circle_pitch)
    arc_px += rng.normal(scale=0.7, size=arc_px.shape)
    n_outliers = int(outlier_frac * n_points)
    outlier_idx = rng.choice(n_points, n_outliers, replace=False)
    arc_px[outlier_idx] += rng.normal(scale=80, size=(n_outliers, 2))
    return arc_px, n_outliers, outlier_idx


def test_ellipse_inliers_rejects_gross_outliers():
    rng = np.random.default_rng(42)
    arc_px, n_outliers, outlier_idx = _synthetic_circle_arc(9.15, rng)

    inliers = ellipse_inliers(arc_px, threshold_px=4.0)

    # every true outlier correctly excluded, and most of the clean arc kept
    assert not np.any(inliers[outlier_idx])
    assert inliers.sum() >= 0.7 * (len(arc_px) - n_outliers)


def test_from_conic_and_points_recovers_known_homography():
    rng = np.random.default_rng(42)
    arc_px, _, outlier_idx = _synthetic_circle_arc(9.15, rng)
    inliers = ellipse_inliers(arc_px, threshold_px=4.0)

    # a handful of ordinary, non-degenerate point correspondences (not all
    # colinear, unlike the real calibration's centre-spot/halfway-line
    # anchors) -- enough to seed and anchor position/orientation
    anchor_pitch = [(0.0, 0.0), (0.0, 9.15), (-9.15, 0.0), (9.15, 0.0), (0.0, 34.0)]
    anchor_px = _pitch_to_pixel_true(anchor_pitch)
    anchor_px += rng.normal(scale=1.0, size=anchor_px.shape)
    point_correspondences = list(zip([tuple(p) for p in anchor_px], anchor_pitch))

    homog = Homography.from_conic_and_points(
        circle_points_px=arc_px[inliers],
        point_correspondences=point_correspondences,
        circle_radius=9.15,
    )

    held_out_px = np.array([[900.0, 500.0], [1200.0, 600.0], [700.0, 300.0]])
    expected = _pixel_to_pitch_true(held_out_px)
    got = homog.pixel_to_pitch(held_out_px)
    assert got == pytest.approx(expected, abs=0.2)


def test_from_conic_and_points_uses_separate_seed_correspondences():
    """The real calibration's anchor points (centre spot + halfway line) are
    all colinear at pitch-x=0 and can't seed a plain DLT alone -- this is
    exactly the degenerate case ``seed_point_correspondences`` exists for."""
    rng = np.random.default_rng(7)
    arc_px, _, _ = _synthetic_circle_arc(9.15, rng)
    inliers = ellipse_inliers(arc_px, threshold_px=4.0)

    colinear_pitch = [(0.0, 0.0), (0.0, 9.15), (0.0, -9.15), (0.0, 34.0)]
    colinear_px = _pitch_to_pixel_true(colinear_pitch)
    point_correspondences = list(zip([tuple(p) for p in colinear_px], colinear_pitch))

    non_degenerate_pitch = colinear_pitch + [(-9.15, 0.0), (9.15, 0.0)]
    seed_px = _pitch_to_pixel_true(non_degenerate_pitch)
    seed_correspondences = list(zip([tuple(p) for p in seed_px], non_degenerate_pitch))

    homog = Homography.from_conic_and_points(
        circle_points_px=arc_px[inliers],
        point_correspondences=point_correspondences,
        circle_radius=9.15,
        seed_point_correspondences=seed_correspondences,
    )

    held_out_px = np.array([[900.0, 500.0]])
    expected = _pixel_to_pitch_true(held_out_px)
    got = homog.pixel_to_pitch(held_out_px)
    assert got == pytest.approx(expected, abs=0.2)


# --- from_constraints: LineConstraint / CircleConstraint / mixed ----
#
# Exercises the general constraint-dispatch solve added this session --
# ``from_conic_and_points`` above only ever exercised a single hardcoded
# ``CircleConstraint`` (centre circle at the origin) via its wrapper; these
# tests hit ``LineConstraint`` and a non-origin ``CircleConstraint``
# directly, and a genuine mix of constraint types in one solve.


def _synthetic_line_points(pitch_line, rng, t_range=(-20.0, 20.0), n_points=120, noise_scale=0.5):
    """Pixel-space points along a known pitch line ``a*x + b*y + c = 0``,
    imaged through ``_M_TRUE`` with pixel noise -- the straight-line analogue
    of ``_synthetic_circle_arc`` above."""
    a, b, c = pitch_line
    direction = np.array([-b, a]) / np.hypot(a, b)
    point0 = np.array([0.0, -c / b]) if abs(b) > 1e-9 else np.array([-c / a, 0.0])
    ts = np.linspace(t_range[0], t_range[1], n_points)
    pitch_pts = point0 + ts[:, None] * direction
    px = _pitch_to_pixel_true(pitch_pts)
    px += rng.normal(scale=noise_scale, size=px.shape)
    return px


# A handful of ordinary, non-degenerate point correspondences -- used across
# these tests to anchor position/orientation/seed the solver, same role as
# ANCHOR_POINTS/_SEED_POINTS play in the real SNGS-001/SNGS-078 calibrations.
_ANCHOR_PITCH = [(0.0, 0.0), (0.0, 34.0), (-9.15, 0.0), (9.15, 0.0), (20.0, -10.0)]


def _anchor_correspondences(rng, noise_scale=1.0):
    anchor_px = _pitch_to_pixel_true(_ANCHOR_PITCH)
    anchor_px += rng.normal(scale=noise_scale, size=anchor_px.shape)
    return list(zip([tuple(p) for p in anchor_px], _ANCHOR_PITCH))


def test_line_constraint_recovers_known_homography():
    rng = np.random.default_rng(1)
    pitch_line = (1.0, 0.0, -36.0)  # pitch-x = 36, e.g. a penalty-box edge
    line_px = _synthetic_line_points(pitch_line, rng)
    anchors = _anchor_correspondences(rng)

    constraints = [
        LineConstraint(pixel_points=line_px, pitch_line=pitch_line),
    ] + [PointConstraint(pixel_xy=px, pitch_xy=pt, weight=10.0) for px, pt in anchors]

    homog = Homography.from_constraints(constraints, seed_point_correspondences=anchors)

    held_out_px = np.array([[900.0, 500.0], [700.0, 300.0]])
    expected = _pixel_to_pitch_true(held_out_px)
    got = homog.pixel_to_pitch(held_out_px)
    assert got == pytest.approx(expected, abs=0.3)

    # the line's own points should map back onto pitch-x=36
    line_pitch = homog.pixel_to_pitch(line_px)
    assert np.abs(line_pitch[:, 0] - 36.0).mean() < 0.3


def test_circle_constraint_with_non_origin_center():
    """Generalizes the old hardcoded ``circle_center=(0, 0)`` case (centre
    circle only) to an arbitrary circle -- e.g. a D-arc centred on a penalty
    spot away from the pitch centre."""
    rng = np.random.default_rng(2)
    center = (15.0, -5.0)
    radius = 9.15
    angles = np.linspace(0.3, 3.8, 150)
    circle_pitch = np.stack(
        [center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)], axis=1
    )
    arc_px = _pitch_to_pixel_true(circle_pitch)
    arc_px += rng.normal(scale=0.7, size=arc_px.shape)
    anchors = _anchor_correspondences(rng)

    constraints = [
        CircleConstraint(pixel_points=arc_px, pitch_center=center, pitch_radius=radius),
    ] + [PointConstraint(pixel_xy=px, pitch_xy=pt, weight=10.0) for px, pt in anchors]

    homog = Homography.from_constraints(constraints, seed_point_correspondences=anchors)

    held_out_px = np.array([[900.0, 500.0], [1100.0, 450.0]])
    expected = _pixel_to_pitch_true(held_out_px)
    got = homog.pixel_to_pitch(held_out_px)
    assert got == pytest.approx(expected, abs=0.3)

    arc_pitch = homog.pixel_to_pitch(arc_px)
    dist_from_center = np.linalg.norm(arc_pitch - np.array(center), axis=1)
    assert dist_from_center.mean() == pytest.approx(radius, abs=0.3)


def test_from_constraints_mixed_constraint_types():
    """A genuine mix of all three constraint types in one solve -- points,
    a straight line, and a (non-origin) circle -- jointly fit."""
    rng = np.random.default_rng(3)
    pitch_line = (1.0, 0.0, -47.0)  # e.g. a six-yard-box edge
    line_px = _synthetic_line_points(pitch_line, rng, t_range=(-9.0, 9.0), n_points=80)

    center = (41.5, 0.0)
    radius = 9.15
    angles = np.linspace(1.2, 2.0, 60)  # a narrow tangent-ish arc, like a D-arc
    circle_pitch = np.stack(
        [center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)], axis=1
    )
    circle_px = _pitch_to_pixel_true(circle_pitch)
    circle_px += rng.normal(scale=0.7, size=circle_px.shape)

    anchors = _anchor_correspondences(rng)

    constraints = (
        [PointConstraint(pixel_xy=px, pitch_xy=pt, weight=10.0) for px, pt in anchors]
        + [LineConstraint(pixel_points=line_px, pitch_line=pitch_line)]
        + [CircleConstraint(pixel_points=circle_px, pitch_center=center, pitch_radius=radius)]
    )
    homog = Homography.from_constraints(constraints, seed_point_correspondences=anchors)

    held_out_px = np.array([[900.0, 500.0], [1000.0, 400.0]])
    expected = _pixel_to_pitch_true(held_out_px)
    got = homog.pixel_to_pitch(held_out_px)
    assert got == pytest.approx(expected, abs=0.3)
