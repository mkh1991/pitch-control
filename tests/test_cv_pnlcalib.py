"""Tests for pitch_control/cv/pnlcalib.py: the coordinate-conversion math is
covered against fabricated inputs (no PnLCalib subprocess, no third_party/
dependency -- these must pass in CI). An optional end-to-end test actually
shells out to PnLCalib and is skipped unless the local isolated clone/venv
exists (see docs/handoff_homography_calibration.md, Round 6/7)."""

import os

import numpy as np
import pytest

from pitch_control.cv.pnlcalib import (
    _ground_homography_from_projection_matrix,
    _projection_from_cam_params,
    calibrate_with_pnlcalib,
    homography_from_final_params_dict,
    homography_from_projection_matrix,
)


def _synthetic_world_to_pixel_matrix():
    """A made-up, easily-hand-invertible 3x3 world(XY)->pixel homography:
    scale by 3 in x, 2 in y, then translate -- no perspective term, so it's
    trivial to invert by eye for building known correspondences."""
    return np.array(
        [
            [3.0, 0.0, 100.0],
            [0.0, 2.0, 50.0],
            [0.0, 0.0, 1.0],
        ]
    )


def _synthetic_projection_matrix(world_to_pixel_ground):
    """Embeds a ground-plane (z=0) world->pixel homography into a 3x4 P with
    an arbitrary (irrelevant -- never used for z=0 points) third column."""
    p1 = world_to_pixel_ground[:, 0]
    p2 = world_to_pixel_ground[:, 1]
    p4 = world_to_pixel_ground[:, 2]
    p3 = np.array([7.0, -3.0, 0.5])  # arbitrary; must be dropped, not used
    return np.stack([p1, p2, p3, p4], axis=1)


def test_ground_homography_from_projection_matrix_inverts_ground_plane():
    world_to_pixel = _synthetic_world_to_pixel_matrix()
    P = _synthetic_projection_matrix(world_to_pixel)

    pixel_to_world = _ground_homography_from_projection_matrix(P)

    # world (X, Y) = (5, -4) -> pixel (3*5+100, 2*-4+50) = (115, 42)
    pixel_homog = np.array([115.0, 42.0, 1.0])
    world_homog = pixel_to_world @ pixel_homog
    world_homog /= world_homog[2]
    assert world_homog[:2] == pytest.approx([5.0, -4.0])


def test_homography_from_projection_matrix_flips_y_always_and_x_when_asked():
    world_to_pixel = _synthetic_world_to_pixel_matrix()
    P = _synthetic_projection_matrix(world_to_pixel)
    # PnLCalib-native world (X, Y) = (5, -4) -> pixel (115, 42), per above.
    pixel = np.array([[115.0, 42.0]])

    homog_no_flip = homography_from_projection_matrix(P, flip_x=False)
    got_no_flip = homog_no_flip.pixel_to_pitch(pixel)[0]
    assert got_no_flip == pytest.approx([5.0, 4.0])  # y flipped, x untouched

    homog_flip = homography_from_projection_matrix(P, flip_x=True)
    got_flip = homog_flip.pixel_to_pitch(pixel)[0]
    assert got_flip == pytest.approx([-5.0, 4.0])  # both flipped


def _synthetic_final_params_dict():
    """A camera looking straight down from height 10, identity rotation, so
    the projection collapses to a simple, hand-invertible scaled projection:
    pixel = (10*X + 50, 10*Y + 50) for a ground point (X, Y, 0). See the
    derivation in this test's calling test for why identity rotation +
    position (0, 0, -10) produces this."""
    return {
        "cam_params": {
            "x_focal_length": 100.0,
            "y_focal_length": 100.0,
            "principal_point": [50.0, 50.0],
            "position_meters": [0.0, 0.0, -10.0],
            "rotation_matrix": np.eye(3).tolist(),
        }
    }


def test_projection_from_cam_params_matches_hand_derivation():
    P = _projection_from_cam_params(_synthetic_final_params_dict())
    # World (X, Y, 0) -> camera coords (X, Y, 10) (position=(0,0,-10), R=I)
    # -> pixel (100*X/10 + 50, 100*Y/10 + 50) = (10X + 50, 10Y + 50).
    world_homog = np.array([2.0, 3.0, 0.0, 1.0])
    pixel_homog = P @ world_homog
    pixel_homog /= pixel_homog[2]
    assert pixel_homog[:2] == pytest.approx([70.0, 80.0])


def test_homography_from_final_params_dict_applies_conversion_policy():
    final_params_dict = _synthetic_final_params_dict()
    pixel = np.array([[70.0, 80.0]])  # <- PnLCalib-native world (2, 3)

    homog_no_flip = homography_from_final_params_dict(final_params_dict, flip_x=False)
    got = homog_no_flip.pixel_to_pitch(pixel)[0]
    assert got == pytest.approx([2.0, -3.0])  # y always flipped

    homog_flip = homography_from_final_params_dict(final_params_dict, flip_x=True)
    got_flip = homog_flip.pixel_to_pitch(pixel)[0]
    assert got_flip == pytest.approx([-2.0, -3.0])


def test_ground_homography_rejects_wrong_shape():
    with pytest.raises(ValueError):
        _ground_homography_from_projection_matrix(np.eye(3))


_PNLCALIB_VENV = os.path.join("third_party", "PnLCalib", ".venv")


@pytest.mark.skipif(
    not os.path.exists(_PNLCALIB_VENV),
    reason="third_party/PnLCalib is a local, gitignored clone not present in CI",
)
def test_calibrate_with_pnlcalib_end_to_end_on_sngs001():
    image_path = "data/soccernet/challenge/SNGS-001/img1/000001.jpg"
    if not os.path.exists(image_path):
        pytest.skip("SNGS-001 sample frame not present locally")

    homog = calibrate_with_pnlcalib(image_path, flip_x=False)

    # Centre spot, pixel-measured in examples/sngs001_calibration.py.
    centre = homog.pixel_to_pitch(np.array([[1007.0, 445.0]]))[0]
    assert np.linalg.norm(centre) < 2.0  # near pitch centre (0, 0)
