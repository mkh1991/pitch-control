"""Tests for the homography wrapper: pure math, no footage/model needed."""

import numpy as np
import pytest

from pitch_control.cv.config import VideoMatchConfig
from pitch_control.cv.homography import Homography, foot_point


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
