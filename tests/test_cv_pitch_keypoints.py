"""Tests for the shared pitch-keypoint vocabulary and its conversion to
Homography.from_constraints inputs -- pure math against a synthetic known
homography, no footage/model needed (mirrors test_cv_homography.py's
pattern)."""

import numpy as np
import pytest

from pitch_control.cv.homography import CircleConstraint, Homography, PointConstraint
from pitch_control.cv.pitch_keypoints import (
    CENTER_CIRCLE_RADIUS,
    CIRCLE_FEATURES,
    PITCH_KEYPOINTS,
    constraints_from_detections,
)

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


def _pitch_to_pixel_true(points):
    return _apply(np.linalg.inv(_M_TRUE), points)


def _all_keypoint_detections(flip_x=False, flip_y=False):
    sign_x = -1.0 if flip_x else 1.0
    sign_y = -1.0 if flip_y else 1.0
    names = list(PITCH_KEYPOINTS.keys())
    pitch_pts = np.array(
        [(x * sign_x, y * sign_y) for x, y in PITCH_KEYPOINTS.values()]
    )
    pixel_pts = _pitch_to_pixel_true(pitch_pts)
    return list(zip(names, [tuple(p) for p in pixel_pts]))


def _circle_side_detections(n=8, flip_x=False, flip_y=False):
    sign_x = -1.0 if flip_x else 1.0
    sign_y = -1.0 if flip_y else 1.0
    center, radius = CIRCLE_FEATURES["circle_side"]
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pitch_pts = np.stack(
        [
            center[0] * sign_x + radius * np.cos(angles),
            center[1] * sign_y + radius * np.sin(angles),
        ],
        axis=1,
    )
    pixel_pts = _pitch_to_pixel_true(pitch_pts)
    return [("circle_side", tuple(p)) for p in pixel_pts]


def _fit(detections, flip_x=False, flip_y=False):
    constraints = constraints_from_detections(detections, flip_x=flip_x, flip_y=flip_y)
    point_constraints = [c for c in constraints if isinstance(c, PointConstraint)]
    seeds = [(c.pixel_xy, c.pitch_xy) for c in point_constraints]
    return Homography.from_constraints(constraints, seed_point_correspondences=seeds)


@pytest.mark.parametrize("flip_x", [False, True])
@pytest.mark.parametrize("flip_y", [False, True])
def test_recovers_known_homography_from_all_keypoints(flip_x, flip_y):
    detections = _all_keypoint_detections(flip_x=flip_x, flip_y=flip_y)
    homog = _fit(detections, flip_x=flip_x, flip_y=flip_y)

    held_out_pitch = (10.0, -15.0)
    if flip_x:
        held_out_pitch = (-held_out_pitch[0], held_out_pitch[1])
    if flip_y:
        held_out_pitch = (held_out_pitch[0], -held_out_pitch[1])
    held_out_px = _pitch_to_pixel_true([held_out_pitch])[0]

    got = homog.pixel_to_pitch(np.array([held_out_px]))[0]
    assert got == pytest.approx(held_out_pitch, abs=0.05)


def test_wrong_flip_does_not_match_true_mapping():
    """Sanity check that flip_x/flip_y actually matter -- fitting detections
    generated with one flip using the *wrong* flip parameter should NOT
    recover the true mapping (guards against a no-op bug in the sign
    handling)."""
    detections = _all_keypoint_detections(flip_x=True, flip_y=False)
    homog = _fit(detections, flip_x=False, flip_y=False)  # wrong flip on purpose

    held_out_px = _pitch_to_pixel_true([(-10.0, -15.0)])[0]
    got = homog.pixel_to_pitch(np.array([held_out_px]))[0]
    assert got != pytest.approx((-10.0, -15.0), abs=0.5)


def test_circle_side_contributes_circle_constraint():
    detections = _circle_side_detections(n=8)
    constraints = constraints_from_detections(detections)
    circle_constraints = [c for c in constraints if isinstance(c, CircleConstraint)]
    assert len(circle_constraints) == 1
    assert circle_constraints[0].pitch_radius == CENTER_CIRCLE_RADIUS
    assert circle_constraints[0].pitch_center == (0.0, 0.0)


def test_circle_side_dropped_when_fewer_than_three_points():
    detections = _circle_side_detections(n=2)
    constraints = constraints_from_detections(detections)
    assert constraints == []


def test_unknown_class_names_are_skipped():
    detections = [("some_future_detector_class", (100.0, 100.0))]
    constraints = constraints_from_detections(detections)
    assert constraints == []


def test_full_frame_mixes_points_and_circle():
    detections = _all_keypoint_detections() + _circle_side_detections(n=6)
    homog = _fit(detections)
    held_out_px = _pitch_to_pixel_true([(5.0, 5.0)])[0]
    got = homog.pixel_to_pitch(np.array([held_out_px]))[0]
    assert got == pytest.approx((5.0, 5.0), abs=0.05)
