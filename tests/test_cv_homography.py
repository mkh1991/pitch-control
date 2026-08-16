"""Tests for the homography wrapper: pure math, no footage/model needed."""

from unittest.mock import patch

import cv2
import numpy as np
import pytest

from pitch_control.cv.config import VideoMatchConfig
from pitch_control.cv.homography import (
    CircleConstraint,
    Homography,
    LineConstraint,
    ParallelConstraint,
    PointConstraint,
    diagnose_camera_pose,
    ellipse_inliers,
    foot_point,
    is_plausible_homography,
    ransac_filter_point_constraints,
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


# --- ransac_filter_point_constraints ---------------------------------
#
# Regression coverage for the verified frame-125 failure (see
# docs/handoff_calibration_robustness_pipeline.md): a single badly-wrong
# point among few total points, which neither the geometric cross-check nor
# a robust loss function alone can fix (zero redundancy once exactly 4 good
# points remain -- see that doc for the full diagnosis). Fixture values are
# the *real*, verified pixel/pitch correspondences RF-DETR produced on
# SNGS-078 frame 125 (see test_cv_calibrate_with_rfdetr.py for the full
# real-detector version of this same regression, gated on real ONNX weights
# being present locally) -- not a freshly invented synthetic matrix: at
# exactly this minimal-plus-one point count (5 points, 8 DOF), an
# arbitrarily-chosen homography/point combination can land close enough to
# its own vanishing line to make cv2's RANSAC numerically unstable in a way
# that has nothing to do with the outlier-rejection logic under test (found
# and confirmed the hard way while writing this test -- see the session
# transcript). Real calibration data doesn't have this problem, so it's the
# more faithful fixture, not just a more convenient one.
_FRAME_125_GOOD_PX = [
    (1361.202507019043, 443.2540512084961),
    (775.9877014160156, 463.12809348106384),
    (1760.804443359375, 335.2867913246155),
    (1109.322738647461, 547.6486247777939),
]
_FRAME_125_GOOD_PITCH = [
    (47.0, 9.16),
    (52.5, 20.16),
    (52.5, -20.16),
    (36.0, 7.312489316231512),
]
# The confirmed bad detection (`goal_area_goal_line_bot`, misclassified far
# from its true position) that RANSAC must exclude.
_FRAME_125_BAD_PX = (1186.1993408203125, 408.4345257282257)
_FRAME_125_BAD_PITCH = (52.5, 9.16)


def _frame_125_good_constraints():
    return [
        PointConstraint(pixel_xy=px, pitch_xy=pt, weight=10.0)
        for px, pt in zip(_FRAME_125_GOOD_PX, _FRAME_125_GOOD_PITCH)
    ]


def test_ransac_filter_excludes_single_gross_outlier():
    good = _frame_125_good_constraints()
    bad = PointConstraint(
        pixel_xy=_FRAME_125_BAD_PX, pitch_xy=_FRAME_125_BAD_PITCH, weight=10.0
    )

    filtered = ransac_filter_point_constraints(good + [bad])

    assert len(filtered) == 4
    filtered_pixel_xys = {c.pixel_xy for c in filtered}
    assert bad.pixel_xy not in filtered_pixel_xys
    assert filtered_pixel_xys == {c.pixel_xy for c in good}


def test_ransac_filter_keeps_all_when_self_consistent():
    good = _frame_125_good_constraints()
    # A 5th point, self-consistent by construction: projected through the
    # homography the 4 good points alone determine, so RANSAC has no
    # outlier to find.
    homog = Homography.from_constraints(
        good, seed_point_correspondences=[(c.pixel_xy, c.pitch_xy) for c in good]
    )
    extra_pitch = (0.0, -34.0)  # halfway_touchline_top -- distinct from the above
    extra_px = tuple(
        cv2.perspectiveTransform(
            np.array([[extra_pitch]]), np.linalg.inv(homog.matrix)
        ).reshape(2)
    )
    extra = PointConstraint(pixel_xy=extra_px, pitch_xy=extra_pitch, weight=10.0)

    filtered = ransac_filter_point_constraints(good + [extra])
    assert len(filtered) == 5


def test_ransac_filter_passes_through_fewer_than_four_points():
    """Can't identify an outlier with only the minimal count to begin with
    -- nothing to robustly disambiguate against."""
    good = _frame_125_good_constraints()[:3]
    filtered = ransac_filter_point_constraints(good)
    assert len(filtered) == 3


def test_ransac_filter_falls_back_when_too_few_survivors():
    """If cv2's own inlier mask would leave fewer than 4 survivors, that's
    not enough to determine a homography's 8 DOF -- return the unfiltered
    set instead of an under-determined one; downstream validation is
    better placed to reject a frame this ambiguous."""
    points = [
        PointConstraint(
            pixel_xy=(float(i), float(i)), pitch_xy=(float(i), float(i)), weight=10.0
        )
        for i in range(5)
    ]
    sparse_mask = np.array([1, 1, 0, 0, 0], dtype=np.uint8).reshape(-1, 1)
    with patch(
        "pitch_control.cv.homography.cv2.findHomography",
        return_value=(np.eye(3), sparse_mask),
    ):
        filtered = ransac_filter_point_constraints(points)
    assert filtered == points


def test_ransac_filter_falls_back_when_no_homography_found():
    points = [
        PointConstraint(
            pixel_xy=(float(i), float(i)), pitch_xy=(float(i), float(i)), weight=10.0
        )
        for i in range(4)
    ]
    with patch(
        "pitch_control.cv.homography.cv2.findHomography", return_value=(None, None)
    ):
        filtered = ransac_filter_point_constraints(points)
    assert filtered == points


# --- ParallelConstraint --------------------------------------------------
#
# Mechanical verification of what this constraint actually does (pulls a
# fit toward directional agreement between two lines known to be parallel
# in pitch space) -- NOT a claim that it improves real-world calibration
# accuracy. It was added on exactly that premise, motivated by a real
# SNGS-078 frame-121 failure, and then cross-checked against PnLCalib:
# adding it shrank the frame's angular disagreement as designed but did
# NOT reduce (in fact slightly increased) its actual position error. See
# ParallelConstraint's own docstring in homography.py for the full,
# honest result. These tests cover the mechanism, which does work as
# documented, not the (unproven, and now known-insufficient-alone) claim
# that fixing this specific inconsistency fixes overall accuracy.


def test_parallel_constraint_reduces_angular_disagreement_from_noisy_points():
    rng = np.random.default_rng(5)
    anchors = _anchor_correspondences(rng, noise_scale=0.3)

    # Two genuinely-parallel pitch-space segments (both run in the same
    # "length" direction, same shape as the real box-side-line pair),
    # built from independently-noised pixel detections -- same structure
    # as the real frame-121 case.
    a1_pitch, a2_pitch = (30.0, 10.0), (10.0, 10.0)
    b1_pitch, b2_pitch = (30.0, 5.0), (15.0, 5.0)
    a1_px = tuple(_pitch_to_pixel_true([a1_pitch])[0] + rng.normal(scale=1.5, size=2))
    a2_px = tuple(_pitch_to_pixel_true([a2_pitch])[0] + rng.normal(scale=1.5, size=2))
    b1_px = tuple(_pitch_to_pixel_true([b1_pitch])[0] + rng.normal(scale=1.5, size=2))
    b2_px = tuple(_pitch_to_pixel_true([b2_pitch])[0] + rng.normal(scale=1.5, size=2))

    point_constraints = [
        PointConstraint(pixel_xy=a1_px, pitch_xy=a1_pitch, weight=10.0),
        PointConstraint(pixel_xy=a2_px, pitch_xy=a2_pitch, weight=10.0),
        PointConstraint(pixel_xy=b1_px, pitch_xy=b1_pitch, weight=10.0),
        PointConstraint(pixel_xy=b2_px, pitch_xy=b2_pitch, weight=10.0),
    ] + [PointConstraint(pixel_xy=px, pitch_xy=pt, weight=10.0) for px, pt in anchors]
    seeds = [(c.pixel_xy, c.pitch_xy) for c in point_constraints]
    parallel = ParallelConstraint(pixel_a1=a1_px, pixel_a2=a2_px, pixel_b1=b1_px, pixel_b2=b2_px)

    def angle_disagreement_degrees(homog):
        pts = homog.pixel_to_pitch(np.array([a1_px, a2_px, b1_px, b2_px]))
        d_a, d_b = pts[1] - pts[0], pts[3] - pts[2]
        cross = (d_a[0] * d_b[1] - d_a[1] * d_b[0]) / (
            np.linalg.norm(d_a) * np.linalg.norm(d_b)
        )
        return abs(np.degrees(np.arcsin(np.clip(cross, -1, 1))))

    homog_without = Homography.from_constraints(
        point_constraints, seed_point_correspondences=seeds
    )
    homog_with = Homography.from_constraints(
        point_constraints + [parallel], seed_point_correspondences=seeds
    )

    assert angle_disagreement_degrees(homog_with) < angle_disagreement_degrees(homog_without)


def test_parallel_constraint_no_op_when_already_consistent():
    """When the raw points are already perfectly consistent with the true
    homography (no noise), adding an already-satisfied ParallelConstraint
    shouldn't measurably change the fit."""
    rng = np.random.default_rng(6)
    anchors = _anchor_correspondences(rng, noise_scale=0.3)

    a1_pitch, a2_pitch = (30.0, 10.0), (10.0, 10.0)
    b1_pitch, b2_pitch = (30.0, 5.0), (15.0, 5.0)
    a1_px, a2_px, b1_px, b2_px = [
        tuple(p) for p in _pitch_to_pixel_true([a1_pitch, a2_pitch, b1_pitch, b2_pitch])
    ]

    point_constraints = [
        PointConstraint(pixel_xy=a1_px, pitch_xy=a1_pitch, weight=10.0),
        PointConstraint(pixel_xy=a2_px, pitch_xy=a2_pitch, weight=10.0),
        PointConstraint(pixel_xy=b1_px, pitch_xy=b1_pitch, weight=10.0),
        PointConstraint(pixel_xy=b2_px, pitch_xy=b2_pitch, weight=10.0),
    ] + [PointConstraint(pixel_xy=px, pitch_xy=pt, weight=10.0) for px, pt in anchors]
    seeds = [(c.pixel_xy, c.pitch_xy) for c in point_constraints]
    parallel = ParallelConstraint(pixel_a1=a1_px, pixel_a2=a2_px, pixel_b1=b1_px, pixel_b2=b2_px)

    homog_without = Homography.from_constraints(
        point_constraints, seed_point_correspondences=seeds
    )
    homog_with = Homography.from_constraints(
        point_constraints + [parallel], seed_point_correspondences=seeds
    )

    assert homog_with.matrix == pytest.approx(homog_without.matrix, abs=1e-3)


def test_parallel_constraint_handles_degenerate_coincident_points():
    """Coincident endpoints (zero-length segment) must not raise or
    divide by zero -- degrade to a no-contribution residual instead."""
    degenerate = ParallelConstraint(
        pixel_a1=(100.0, 100.0),
        pixel_a2=(100.0, 100.0),  # same point -- zero-length "line"
        pixel_b1=(200.0, 200.0),
        pixel_b2=(300.0, 250.0),
    )
    rng = np.random.default_rng(7)
    anchors = _anchor_correspondences(rng)
    point_constraints = [
        PointConstraint(pixel_xy=px, pitch_xy=pt, weight=10.0) for px, pt in anchors
    ]
    seeds = [(c.pixel_xy, c.pitch_xy) for c in point_constraints]
    homog = Homography.from_constraints(
        point_constraints + [degenerate], seed_point_correspondences=seeds
    )
    assert np.all(np.isfinite(homog.matrix))


# --- is_plausible_homography -------------------------------------------
#
# Same real frame-125-derived fixtures as the RANSAC tests above -- a
# genuine, well-conditioned homography to probe, rather than a freshly
# invented matrix (see the RANSAC section's note on why that mattered here:
# small hand-picked point sets can be numerically unstable in ways that
# have nothing to do with the logic under test).


def _frame_125_homography():
    good = _frame_125_good_constraints()
    seeds = [(c.pixel_xy, c.pitch_xy) for c in good]
    homog = Homography.from_constraints(good, seed_point_correspondences=seeds)
    inlier_px = np.array([c.pixel_xy for c in good])
    return homog, inlier_px


def test_plausible_accepts_well_conditioned_candidate_with_no_previous():
    homog, inlier_px = _frame_125_homography()
    assert is_plausible_homography(homog, inlier_px)


def test_plausible_rejects_nonfinite_candidate():
    # Rank-deficient matrix (all-zero bottom row): every pixel's
    # homogeneous "w" divides by zero.
    degenerate = Homography(
        np.array([[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
    )
    inlier_px = np.array([(1.0, 1.0), (2.0, 2.0), (3.0, 1.0), (1.0, 3.0)])
    assert not is_plausible_homography(degenerate, inlier_px)


def test_plausible_rejects_extent_blowup():
    homog, inlier_px = _frame_125_homography()
    # Scale x/y output 1000x while leaving the homogeneous row alone --
    # still finite, but implies pitch positions kilometres away.
    blown_up = Homography(homog.matrix * np.array([[1000.0], [1000.0], [1.0]]))
    assert not is_plausible_homography(blown_up, inlier_px)


def test_plausible_accepts_small_jump_vs_previous():
    homog, inlier_px = _frame_125_homography()
    # A "previous" fit fom the same 4 points nudged by a couple of pixels --
    # realistic same-camera drift over one recalibration cycle.
    nudged = [
        PointConstraint(pixel_xy=(px + 2.0, py + 2.0), pitch_xy=pt, weight=10.0)
        for (px, py), pt in zip(_FRAME_125_GOOD_PX, _FRAME_125_GOOD_PITCH)
    ]
    previous = Homography.from_constraints(
        nudged, seed_point_correspondences=[(c.pixel_xy, c.pitch_xy) for c in nudged]
    )
    assert is_plausible_homography(homog, inlier_px, previous=previous)


def test_plausible_rejects_large_jump_vs_previous():
    homog, inlier_px = _frame_125_homography()
    # A "previous" fit built from the same pixels but a reshuffled pitch
    # assignment -- real, well-conditioned homography, wildly different pose.
    reassigned = [
        PointConstraint(pixel_xy=px, pitch_xy=pt, weight=10.0)
        for px, pt in zip(_FRAME_125_GOOD_PX, reversed(_FRAME_125_GOOD_PITCH))
    ]
    previous = Homography.from_constraints(
        reassigned,
        seed_point_correspondences=[(c.pixel_xy, c.pitch_xy) for c in reassigned],
    )
    assert not is_plausible_homography(homog, inlier_px, previous=previous)


def test_plausible_rejects_when_previous_reprojection_is_nonfinite():
    """``nan > max_jump_m`` is False in numpy -- without an explicit
    isfinite check on the jump, a `previous` producing NaN would silently
    *pass* the gate rather than fail it. Can't trigger this through a real
    ``Homography``: confirmed ``cv2.perspectiveTransform`` substitutes a
    silent 0 for every degenerate division it hits, even fed an all-NaN
    matrix (this is exactly why the w-divisor check above exists, to catch
    that 0-substitution case on the *candidate* side) -- so this uses a
    minimal duck-typed stand-in to reach the branch at all."""
    homog, inlier_px = _frame_125_homography()

    class NonfiniteHomography:
        def pixel_to_pitch(self, points_px):
            return np.full((len(points_px), 2), np.nan)

    assert not is_plausible_homography(homog, inlier_px, previous=NonfiniteHomography())


# --- diagnose_camera_pose ------------------------------------------------
#
# A cheap, non-fitting sanity check (see its own docstring in homography.py
# for the full rationale and the negative result that motivated it: naive
# camera-parameter *fitting* was tried this session and made accuracy
# *worse* on sparse points -- this function is deliberately just a
# diagnostic on top of the existing homography fit, not a replacement for
# it). Verified against PnLCalib across a 10-frame real-footage sample
# (see docs/handoff_calibration_robustness_pipeline.md): clean separation,
# no overlap, between frames PnLCalib confirmed accurate (mean reprojection
# error 1.7-11.0px) and frames it sharply disagreed with (38.3-173.2px).


def test_diagnose_camera_pose_recovers_known_synthetic_camera():
    """A genuinely physical, self-consistent scenario (built via
    cv2.projectPoints from a hand-chosen camera, not an arbitrary 2D
    homography like _M_TRUE elsewhere in this file -- a random homography
    isn't guaranteed realizable by any real camera, so it wouldn't
    exercise this function meaningfully): reprojection error should come
    back ~0 and the recovered camera height/focal length should match the
    true ones almost exactly."""
    rvec_true = np.array([0.3, 0.05, 0.02])
    tvec_true = np.array([-5.0, 30.0, 45.0])
    focal_true = 3000.0
    K_true = np.array([[focal_true, 0, 960.0], [0, focal_true, 540.0], [0, 0, 1.0]])
    rotation_true, _ = cv2.Rodrigues(rvec_true)
    camera_position_true = (-rotation_true.T @ tvec_true).ravel()

    pitch_pts = [
        (52.5, 20.16), (52.5, -20.16), (36.0, 20.16),
        (36.0, -20.16), (30.0, 0.0), (45.0, 10.0),
    ]
    object_pts = np.array([[x, y, 0.0] for x, y in pitch_pts])
    proj, _ = cv2.projectPoints(object_pts, rvec_true, tvec_true, K_true, None)
    pixel_pts = [tuple(p) for p in proj.reshape(-1, 2)]

    diag = diagnose_camera_pose(
        pixel_pts, pitch_pts, image_size=(1920, 1080),
        focal_length_guesses=(2700.0, 3000.0, 3300.0),
    )

    assert diag.reprojection_errors == pytest.approx(np.zeros(6), abs=1e-6)
    assert diag.focal_length == focal_true
    assert diag.camera_height_m == pytest.approx(camera_position_true[2], abs=1e-6)


def test_diagnose_camera_pose_is_order_independent():
    """Real, previously-confirmed bug: cv2.SOLVEPNP_ITERATIVE's single
    converged solution was order-sensitive on this exact near-degenerate
    real 4-point case (same points, different order -> flipped camera-
    height sign entirely). SOLVEPNP_IPPE fixes this -- verify directly,
    don't just trust the module docstring's claim."""
    diag_a = diagnose_camera_pose(
        _FRAME_125_GOOD_PX, _FRAME_125_GOOD_PITCH, image_size=(1920, 1080)
    )
    reversed_px = list(reversed(_FRAME_125_GOOD_PX))
    reversed_pitch = list(reversed(_FRAME_125_GOOD_PITCH))
    diag_b = diagnose_camera_pose(reversed_px, reversed_pitch, image_size=(1920, 1080))

    assert diag_a.camera_height_m == pytest.approx(diag_b.camera_height_m, abs=1e-6)
    assert list(diag_a.reprojection_errors) == pytest.approx(
        list(reversed(diag_b.reprojection_errors)), abs=1e-6
    )


def test_diagnose_camera_pose_flags_real_frame_125_inconsistency():
    """Real, confirmed case (see docs/handoff_calibration_robustness_
    pipeline.md): frame 125's 4 RANSAC-surviving points include 2 that are
    genuinely well-placed and 2 that are meaningfully mislocalized
    (confirmed by rendering the real image -- one sits in open grass,
    nowhere near any marking). A homography fit through the same 4 points
    shows exactly 0 residual for all of them regardless (pure linear
    algebra at exactly 4 points) -- this function's more-constrained
    camera model does not."""
    diag = diagnose_camera_pose(
        _FRAME_125_GOOD_PX, _FRAME_125_GOOD_PITCH, image_size=(1920, 1080)
    )
    # headline finding, kept robust rather than asserting a fine-grained
    # per-point ranking: this frame is unambiguously inconsistent with any
    # single plausible camera, unlike the well-conditioned frames in the
    # real cross-check sample (1.7-11.0px mean error).
    assert diag.reprojection_errors.mean() > 80.0


def test_diagnose_camera_pose_requires_at_least_four_points():
    with pytest.raises(ValueError):
        diagnose_camera_pose(
            [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)],
            [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)],
            image_size=(1920, 1080),
        )


def test_diagnose_camera_pose_raises_on_degenerate_collinear_points():
    """cv2.solvePnPGeneric doesn't raise or fail cleanly for a degenerate
    (exactly collinear) point set -- confirmed directly, not assumed: it
    returns NaN pose/error for every focal-length guess, since the
    degeneracy is about point geometry, not the guessed focal length.
    Also exercises the NaN-safety fix (see the function's own docstring):
    without it, a NaN result from the *first* guess would incorrectly
    "win" and this would return garbage instead of raising."""
    with pytest.raises(RuntimeError):
        diagnose_camera_pose(
            [(100.0, 100.0), (200.0, 100.0), (300.0, 100.0), (400.0, 100.0)],
            [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0)],
            image_size=(1920, 1080),
        )
