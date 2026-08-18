"""Tests for pitch_control/cv/pnlcalib_lines.py: the world-coordinate tables
and constraint-conversion math are covered against fabricated kp_dict/
lines_dict inputs (no PnLCalib subprocess, no third_party/ dependency --
these must pass in CI), mirroring test_cv_pnlcalib.py's own pattern. The
subprocess boundary (run_pnlcalib_raw_detections) is covered by mocking
subprocess.run so the command construction / JSON round-trip is exercised
without a real venv; a real end-to-end test is skipped unless the local
isolated clone/venv exists, same skipif pattern as test_cv_pnlcalib.py."""

import json
import os
from unittest.mock import patch

import numpy as np
import pytest

from pitch_control.cv.homography import PointConstraint
from pitch_control.cv.pitch_keypoints import PITCH_KEYPOINTS
from pitch_control.cv.pnlcalib_lines import (
    GROUND_PLANE_LINE_KEYS,
    _KEYPOINT_AUX_WORLD_COORDS,
    _KEYPOINT_WORLD_COORDS,
    _LINE_NAMES,
    _LINE_WORLD_COORDS,
    _OFF_PLANE_KEYPOINT_KEYS,
    _OFF_PLANE_LINE_KEYS,
    _keypoint_pitch_xy,
    calibrate_with_pnlcalib_fast,
    constraints_from_raw_detections,
    homography_from_raw_detections,
    point_constraints_from_keypoints_dict,
    point_constraints_from_lines_dict,
    run_pnlcalib_raw_detections,
)

# --------------------------------------------------------------------------- #
# Off-plane exclusion bookkeeping
# --------------------------------------------------------------------------- #


def test_exactly_17_ground_plane_lines_and_6_off_plane():
    assert len(_LINE_WORLD_COORDS) == 23
    assert len(GROUND_PLANE_LINE_KEYS) == 17
    assert _OFF_PLANE_LINE_KEYS == frozenset({7, 8, 9, 10, 11, 12})
    assert GROUND_PLANE_LINE_KEYS == frozenset(range(1, 24)) - _OFF_PLANE_LINE_KEYS
    # the 6 excluded names are exactly the goal-frame lines, including the
    # real trailing-space class name.
    off_plane_names = {_LINE_NAMES[k] for k in _OFF_PLANE_LINE_KEYS}
    assert off_plane_names == {
        "Goal left crossbar",
        "Goal left post left ",
        "Goal left post right",
        "Goal right crossbar",
        "Goal right post left",
        "Goal right post right",
    }


def test_keypoint_pitch_xy_excludes_off_plane_keys():
    for key in (12, 15, 16, 19):
        assert _keypoint_pitch_xy(key) is None


def test_keypoint_pitch_xy_covers_main_and_aux_tables():
    assert _keypoint_pitch_xy(1) == _KEYPOINT_WORLD_COORDS[0]
    assert _keypoint_pitch_xy(57) == _KEYPOINT_WORLD_COORDS[56]
    assert _keypoint_pitch_xy(58) == _KEYPOINT_AUX_WORLD_COORDS[0]
    assert _keypoint_pitch_xy(73) == _KEYPOINT_AUX_WORLD_COORDS[15]
    assert _keypoint_pitch_xy(74) is None  # out of range
    assert _keypoint_pitch_xy(0) is None


# --------------------------------------------------------------------------- #
# Numeric cross-check against this project's own independent PITCH_KEYPOINTS
# table (pitch_keypoints.py) -- the discipline this session's own handoff
# docs require: a cross-check needs its own sanity-check before being
# trusted. PnLCalib's raw world coords are y-flipped relative to this
# project's convention (unconditionally, per pnlcalib.py's own documented
# policy), so entries compare after negating y. PnLCalib's own "top"/
# "bottom" line-name suffixes describe *its* raw (pre-flip) y-ordering, so
# for the right-hand box family they end up matching this project's "_bot"/
# "_top" suffixes respectively (a pure naming artifact of the flip, not a
# numeric discrepancy -- confirmed directly, see the values compared below).
# --------------------------------------------------------------------------- #


def _flipped_endpoints(line_key):
    (x1, y1), (x2, y2) = _LINE_WORLD_COORDS[line_key]
    return {(round(x1, 6), round(-y1, 6)), (round(x2, 6), round(-y2, 6))}


def _rounded(pt):
    return (round(pt[0], 6), round(pt[1], 6))


@pytest.mark.parametrize(
    "line_key,keypoint_names",
    [
        (13, ("halfway_touchline_top", "halfway_touchline_bottom")),  # Middle line
        (22, ("goal_area_field_side_top", "goal_area_field_side_bot")),  # Small rect. right main
        (21, ("goal_area_field_side_top", "goal_area_goal_line_top")),  # Small rect. right bottom
        (23, ("goal_area_field_side_bot", "goal_area_goal_line_bot")),  # Small rect. right top
        (5, ("penalty_box_field_side_top", "penalty_box_field_side_bot")),  # Big rect. right main
        (4, ("penalty_box_field_side_top", "penalty_box_goal_line_top")),  # Big rect. right bottom
        (6, ("penalty_box_field_side_bot", "penalty_box_goal_line_bot")),  # Big rect. right top
    ],
)
def test_line_endpoints_coincide_with_pitch_keypoints_table(line_key, keypoint_names):
    got = _flipped_endpoints(line_key)
    expected = {_rounded(PITCH_KEYPOINTS[name]) for name in keypoint_names}
    assert got == expected, f"{_LINE_NAMES[line_key]!r} endpoints don't match {keypoint_names}"


# --------------------------------------------------------------------------- #
# point_constraints_from_keypoints_dict / point_constraints_from_lines_dict
# --------------------------------------------------------------------------- #


def test_point_constraints_from_keypoints_dict_applies_flip_and_skips_off_plane():
    # str keys, mirroring what json.load() actually hands back.
    kp_dict = {
        "1": {"x": 10.0, "y": 20.0, "p": 0.9},  # main table key 1 -> (-52.5, -34.0)
        "12": {"x": 30.0, "y": 40.0, "p": 0.9},  # off-plane, must be skipped
    }
    constraints = point_constraints_from_keypoints_dict(kp_dict, flip_x=False)
    assert len(constraints) == 1
    c = constraints[0]
    assert c.pixel_xy == (10.0, 20.0)
    assert c.pitch_xy == pytest.approx((-52.5, 34.0))  # y flipped

    constraints_flipped = point_constraints_from_keypoints_dict(kp_dict, flip_x=True)
    assert constraints_flipped[0].pitch_xy == pytest.approx((52.5, 34.0))


def test_point_constraints_from_lines_dict_skips_off_plane_and_emits_two_per_line():
    lines_dict = {
        "13": {"x_1": 1.0, "y_1": 2.0, "p_1": 0.9, "x_2": 3.0, "y_2": 4.0, "p_2": 0.9},  # Middle line
        "7": {"x_1": 5.0, "y_1": 6.0, "p_1": 0.9, "x_2": 7.0, "y_2": 8.0, "p_2": 0.9},  # off-plane
    }
    constraints = point_constraints_from_lines_dict(lines_dict, flip_x=False)
    assert len(constraints) == 2
    pixel_pts = sorted(c.pixel_xy for c in constraints)
    assert pixel_pts == [(1.0, 2.0), (3.0, 4.0)]
    # Middle line is (0,-34)<->(0,34) pre-flip; y always flips.
    pitch_pts = sorted(c.pitch_xy for c in constraints)
    assert pitch_pts == pytest.approx([(0.0, -34.0), (0.0, 34.0)])


# --------------------------------------------------------------------------- #
# End-to-end fit recovery against a synthetic known homography
# --------------------------------------------------------------------------- #

_M_TRUE = np.array(
    [
        [0.05, 0.002, -50.0],
        [0.001, -0.04, 20.0],
        [0.00005, 0.00002, 1.0],
    ]
)


def _pitch_to_pixel_true(points):
    points = np.asarray(points, dtype=np.float64)
    ones = np.ones((len(points), 1))
    homog = np.hstack([points, ones]) @ np.linalg.inv(_M_TRUE).T
    return homog[:, :2] / homog[:, 2:3]


def _synthetic_kp_and_lines_dict(flip_x=False):
    """Builds a self-consistent kp_dict/lines_dict (str keys, as if
    JSON-loaded) whose pixel positions are exactly what _M_TRUE's inverse
    predicts for each key's known (flip_x-adjusted) pitch position -- enough
    ground-plane keypoints and lines that the fit should recover _M_TRUE
    (up to floating point) with zero residual."""
    sign_x = -1.0 if flip_x else 1.0
    kp_dict = {}
    # a handful of main-table ground-plane keys spread around the pitch
    for key in [1, 2, 3, 24, 25, 26, 27, 28, 29, 30, 45, 51]:
        wx, wy = _KEYPOINT_WORLD_COORDS[key - 1]
        pitch_xy = (wx * sign_x, -wy)
        px, py = _pitch_to_pixel_true([pitch_xy])[0]
        kp_dict[str(key)] = {"x": float(px), "y": float(py), "p": 0.9}

    lines_dict = {}
    for key in sorted(GROUND_PLANE_LINE_KEYS)[:6]:
        (wx1, wy1), (wx2, wy2) = _LINE_WORLD_COORDS[key]
        p1 = (wx1 * sign_x, -wy1)
        p2 = (wx2 * sign_x, -wy2)
        px, py = _pitch_to_pixel_true([p1, p2])
        lines_dict[str(key)] = {
            "x_1": float(px[0]), "y_1": float(px[1]), "p_1": 0.9,
            "x_2": float(py[0]), "y_2": float(py[1]), "p_2": 0.9,
        }
    return kp_dict, lines_dict


@pytest.mark.parametrize("flip_x", [False, True])
def test_homography_from_raw_detections_recovers_known_homography(flip_x):
    kp_dict, lines_dict = _synthetic_kp_and_lines_dict(flip_x=flip_x)
    homog = homography_from_raw_detections(
        kp_dict, lines_dict, flip_x=flip_x, ransac_filter=False, loss="linear"
    )

    # _synthetic_kp_and_lines_dict already builds each pixel position from
    # its *final* (post flip_x/y-flip) project-convention pitch target via
    # _pitch_to_pixel_true directly -- i.e. _M_TRUE is the pixel->project-
    # pitch map end to end, with no further flip needed on either side of
    # this probe (confirmed directly: the fitted homog.matrix equals
    # _M_TRUE exactly for both flip_x values before this assertion was
    # written this way).
    probe_pitch = np.array([[10.0, 5.0], [-30.0, -15.0], [0.0, 0.0]])
    expected_pixels = _pitch_to_pixel_true(probe_pitch)

    got_pitch = homog.pixel_to_pitch(expected_pixels)
    assert got_pitch == pytest.approx(probe_pitch, abs=1e-3)


def test_constraints_from_raw_detections_combines_both_sources():
    kp_dict, lines_dict = _synthetic_kp_and_lines_dict()
    constraints = constraints_from_raw_detections(kp_dict, lines_dict, ransac_filter=False)
    assert all(isinstance(c, PointConstraint) for c in constraints)
    # 12 keypoints + 6 lines * 2 endpoints = 24
    assert len(constraints) == 12 + 6 * 2


def test_homography_from_raw_detections_rejects_too_few_points():
    kp_dict = {"1": {"x": 1.0, "y": 2.0, "p": 0.9}}
    with pytest.raises(ValueError):
        homography_from_raw_detections(kp_dict, {}, ransac_filter=False)


# --------------------------------------------------------------------------- #
# Subprocess boundary -- mocked, no real venv/weights needed for CI
# --------------------------------------------------------------------------- #


def test_run_pnlcalib_raw_detections_mocked_subprocess(tmp_path):
    fake_output = {
        "input_path": "some/frame.jpg",
        "frame_width": 1920,
        "frame_height": 1080,
        "keypoints_dict": {"1": {"x": 1.0, "y": 2.0, "p": 0.9}},
        "lines_dict": {},
    }

    venv_dir = tmp_path / "third_party" / "PnLCalib"
    (venv_dir / ".venv" / "bin").mkdir(parents=True)
    (venv_dir / ".venv" / "bin" / "python").touch()

    def fake_run(cmd, cwd, capture_output, text):
        # last two args are --output_json <path>
        output_json_path = cmd[cmd.index("--output_json") + 1]
        with open(output_json_path, "w") as fh:
            json.dump(fake_output, fh)

        class Result:
            returncode = 0
            stdout = ""
            stderr = ""

        return Result()

    with patch("pitch_control.cv.pnlcalib_lines.subprocess.run", side_effect=fake_run) as mock_run:
        result = run_pnlcalib_raw_detections("some/frame.jpg", pnlcalib_dir=str(venv_dir))

    assert result == fake_output
    assert mock_run.call_count == 1
    cmd = mock_run.call_args.args[0]
    assert "--weights_kp" in cmd
    assert "--weights_line" in cmd
    assert "--pnl_refine" not in cmd  # not applicable to the raw-detection path


def test_run_pnlcalib_raw_detections_raises_without_venv(tmp_path):
    with pytest.raises(RuntimeError, match="venv"):
        run_pnlcalib_raw_detections("some/frame.jpg", pnlcalib_dir=str(tmp_path / "missing"))


def test_calibrate_with_pnlcalib_fast_mocked_subprocess(tmp_path):
    kp_dict, lines_dict = _synthetic_kp_and_lines_dict()
    fake_output = {
        "input_path": "some/frame.jpg",
        "frame_width": 1920,
        "frame_height": 1080,
        "keypoints_dict": kp_dict,
        "lines_dict": lines_dict,
    }

    venv_dir = tmp_path / "third_party" / "PnLCalib"
    (venv_dir / ".venv" / "bin").mkdir(parents=True)
    (venv_dir / ".venv" / "bin" / "python").touch()

    def fake_run(cmd, cwd, capture_output, text):
        output_json_path = cmd[cmd.index("--output_json") + 1]
        with open(output_json_path, "w") as fh:
            json.dump(fake_output, fh)

        class Result:
            returncode = 0
            stdout = ""
            stderr = ""

        return Result()

    with patch("pitch_control.cv.pnlcalib_lines.subprocess.run", side_effect=fake_run):
        homog = calibrate_with_pnlcalib_fast("some/frame.jpg", pnlcalib_dir=str(venv_dir))

    center = homog.pixel_to_pitch(_pitch_to_pixel_true([[0.0, 0.0]]))[0]
    assert center == pytest.approx([0.0, 0.0], abs=1e-2)


# --------------------------------------------------------------------------- #
# Real end-to-end (skipped unless the local isolated clone/venv exists)
# --------------------------------------------------------------------------- #

_PNLCALIB_VENV = os.path.join("third_party", "PnLCalib", ".venv")


@pytest.mark.skipif(
    not os.path.exists(_PNLCALIB_VENV),
    reason="third_party/PnLCalib is a local, gitignored clone not present in CI",
)
def test_calibrate_with_pnlcalib_fast_end_to_end_on_sngs078():
    image_path = "data/soccernet/samples/SNGS-078/img1/000001.jpg"
    if not os.path.exists(image_path):
        pytest.skip("SNGS-078 sample frame not present locally")

    homog = calibrate_with_pnlcalib_fast(image_path, flip_x=True)

    # Visible goalkeeper, same pixel used in docs/handoff_homography_
    # calibration.md and test_cv_pnlcalib.py's own sanity check.
    goalkeeper = homog.pixel_to_pitch(np.array([[905.0, 315.0]]))[0]
    # Full-pipeline PnLCalib gives (50.5, -2.46) on this exact pixel;
    # RF-DETR (independent detector, y-sign gauge differs) gives (50.37,
    # 2.85). This fast path should land close to both.
    assert goalkeeper == pytest.approx([50.5, -2.46], abs=1.0)
