"""Tests for pitch_control/cv/pnlcalib_worker.py: the persistent-worker
client. Mirrors this project's existing pattern for PnLCalib-adjacent
tests (test_cv_pnlcalib.py, test_cv_pnlcalib_lines.py) -- pure-logic tests
need no real venv/weights/subprocess.

The subprocess boundary here is ``subprocess.Popen`` talking line-delimited
JSON over stdin/stdout to ``third_party/PnLCalib/worker.py`` (not
``subprocess.run`` like the one-shot paths), so instead of mocking
``subprocess.run`` the way test_cv_pnlcalib_lines.py does, most tests below
point ``PnLCalibWorker`` at a real (but tiny, torch/cv2-free) *fake* worker
script that speaks the exact protocol worker.py documents -- this actually
exercises the real process-management/IPC logic (startup handshake,
request/response id matching, timeouts, crash handling) rather than just
mocking it away, while staying fast and dependency-free. A real end-to-end
test against the genuine worker.py is skipped unless the local isolated
clone/venv exists, same skipif pattern as the other two files."""

import json
import os
import sys

import numpy as np
import pytest

from pitch_control.cv.pnlcalib import calibrate_with_pnlcalib, homography_from_projection_matrix
from pitch_control.cv.pnlcalib_lines import (
    GROUND_PLANE_LINE_KEYS,
    _KEYPOINT_WORLD_COORDS,
    _LINE_WORLD_COORDS,
    calibrate_with_pnlcalib_fast,
    homography_from_raw_detections,
)
from pitch_control.cv.pnlcalib_worker import PnLCalibWorker, PnLCalibWorkerError

# --------------------------------------------------------------------------- #
# Fake worker.py test double: same line-delimited JSON protocol as the real
# third_party/PnLCalib/worker.py, but pure stdlib (no torch/cv2/PnLCalib
# weights needed) so these tests run in CI with no local setup. Request
# fields prefixed "_test_" are fake-worker-only test hooks, never sent by
# PnLCalibWorker's own public API (only used here via the private
# `_request` method to reach edge cases the public API doesn't expose).
# --------------------------------------------------------------------------- #

_FAKE_WORKER_SRC = r"""
import json
import sys
import time

def send(resp):
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()

send({"id": None, "ok": True, "cmd": "ready"})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    cmd = req.get("cmd")

    if req.get("_test_sleep"):
        time.sleep(req["_test_sleep"])

    if cmd == "shutdown":
        send({"id": req_id, "ok": True, "shutting_down": True})
        break
    elif req.get("_test_error"):
        send({"id": req_id, "ok": False, "error": req["_test_error"]})
    elif cmd == "calibrate":
        input_path = req.get("input_path", "")
        if "no_calibration" in input_path:
            send({
                "id": req_id, "ok": True,
                "frame_width": 1920, "frame_height": 1080,
                "final_params_dict": None, "projection_matrix": None,
            })
        else:
            send({
                "id": req_id, "ok": True,
                "frame_width": 1920, "frame_height": 1080,
                "final_params_dict": {"cam_params": {}},
                "projection_matrix": json.loads(PROJECTION_MATRIX_JSON),
            })
    elif cmd == "raw_detections":
        send({
            "id": req_id, "ok": True,
            "frame_width": 1920, "frame_height": 1080,
            "keypoints_dict": json.loads(KP_DICT_JSON),
            "lines_dict": json.loads(LINES_DICT_JSON),
        })
    else:
        send({"id": req_id, "ok": False, "error": "unknown cmd %r" % (cmd,)})
"""

# A hand-invertible ground-plane projection matrix, same construction
# pattern as test_cv_pnlcalib.py's own _synthetic_projection_matrix:
# world(X,Y,0) -> pixel via [p1 p2 p4], p3 arbitrary (dropped for z=0).
_FAKE_WORLD_TO_PIXEL = np.array(
    [
        [3.0, 0.0, 100.0],
        [0.0, 2.0, 50.0],
        [0.0, 0.0, 1.0],
    ]
)
_FAKE_PROJECTION_MATRIX = np.stack(
    [
        _FAKE_WORLD_TO_PIXEL[:, 0],
        _FAKE_WORLD_TO_PIXEL[:, 1],
        np.array([7.0, -3.0, 0.5]),
        _FAKE_WORLD_TO_PIXEL[:, 2],
    ],
    axis=1,
)

# Synthetic kp_dict/lines_dict recovering a known homography, same
# construction as test_cv_pnlcalib_lines.py's own _synthetic_kp_and_lines_dict
# (flip_x=False only, kept minimal here).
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


def _synthetic_kp_and_lines_dict():
    kp_dict = {}
    for key in [1, 2, 3, 24, 25, 26, 27, 28, 29, 30, 45, 51]:
        wx, wy = _KEYPOINT_WORLD_COORDS[key - 1]
        pitch_xy = (wx, -wy)
        px, py = _pitch_to_pixel_true([pitch_xy])[0]
        kp_dict[str(key)] = {"x": float(px), "y": float(py), "p": 0.9}

    lines_dict = {}
    for key in sorted(GROUND_PLANE_LINE_KEYS)[:6]:
        (wx1, wy1), (wx2, wy2) = _LINE_WORLD_COORDS[key]
        p1 = (wx1, -wy1)
        p2 = (wx2, -wy2)
        px, py = _pitch_to_pixel_true([p1, p2])
        lines_dict[str(key)] = {
            "x_1": float(px[0]), "y_1": float(px[1]), "p_1": 0.9,
            "x_2": float(py[0]), "y_2": float(py[1]), "p_2": 0.9,
        }
    return kp_dict, lines_dict


_KP_DICT, _LINES_DICT = _synthetic_kp_and_lines_dict()


@pytest.fixture
def fake_pnlcalib_dir(tmp_path):
    """Builds a fake third_party/PnLCalib-shaped directory: `.venv/bin/python`
    is a symlink to the real interpreter running this test, and `worker.py`
    is the fake protocol implementation above (with its canned
    responses baked in as embedded JSON) -- so PnLCalibWorker's own
    subprocess-management code runs against a real (child) process without
    needing torch/cv2 or the real PnLCalib weights."""
    pnlcalib_dir = tmp_path / "third_party" / "PnLCalib"
    venv_bin = pnlcalib_dir / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    python_bin = venv_bin / "python"
    os.symlink(sys.executable, python_bin)

    script = _FAKE_WORKER_SRC.replace(
        "PROJECTION_MATRIX_JSON", repr(json.dumps(_FAKE_PROJECTION_MATRIX.tolist()))
    )
    script = script.replace("KP_DICT_JSON", repr(json.dumps(_KP_DICT)))
    script = script.replace("LINES_DICT_JSON", repr(json.dumps(_LINES_DICT)))
    (pnlcalib_dir / "worker.py").write_text(script)

    return str(pnlcalib_dir)


# --------------------------------------------------------------------------- #
# Lifecycle / process management
# --------------------------------------------------------------------------- #


def test_missing_venv_raises_without_spawning():
    worker = PnLCalibWorker(pnlcalib_dir="/nonexistent/pnlcalib", request_timeout=2.0)
    with pytest.raises(PnLCalibWorkerError, match="venv"):
        worker.calibrate("some/frame.jpg")


def test_worker_starts_lazily_and_is_reused_across_calls(fake_pnlcalib_dir):
    worker = PnLCalibWorker(pnlcalib_dir=fake_pnlcalib_dir, request_timeout=5.0)
    try:
        assert worker._proc is None  # not started yet

        worker.calibrate("frame1.jpg")
        pid_after_first = worker._proc.pid
        assert pid_after_first is not None

        for _ in range(3):
            worker.calibrate("frame1.jpg")
            assert worker._proc.pid == pid_after_first  # same process reused
    finally:
        worker.close()


def test_close_terminates_process_and_is_idempotent(fake_pnlcalib_dir):
    worker = PnLCalibWorker(pnlcalib_dir=fake_pnlcalib_dir, request_timeout=5.0)
    worker.calibrate("frame1.jpg")
    proc = worker._proc

    worker.close()
    assert proc.poll() is not None  # process actually exited
    assert worker._proc is None

    worker.close()  # no-op, must not raise


def test_close_on_never_started_worker_is_a_noop():
    worker = PnLCalibWorker(pnlcalib_dir="/nonexistent/pnlcalib")
    worker.close()  # must not raise


def test_context_manager_closes_worker(fake_pnlcalib_dir):
    with PnLCalibWorker(pnlcalib_dir=fake_pnlcalib_dir, request_timeout=5.0) as worker:
        worker.calibrate("frame1.jpg")
        proc = worker._proc
    assert proc.poll() is not None


def test_request_timeout_kills_worker_and_raises(fake_pnlcalib_dir):
    worker = PnLCalibWorker(
        pnlcalib_dir=fake_pnlcalib_dir, request_timeout=0.3, startup_timeout=5.0
    )
    with pytest.raises(PnLCalibWorkerError, match="did not respond"):
        worker._request({"cmd": "calibrate", "input_path": "x", "_test_sleep": 2.0})
    assert worker._proc is None  # cleaned up, not left hanging


def test_worker_error_response_raised_as_exception(fake_pnlcalib_dir):
    worker = PnLCalibWorker(pnlcalib_dir=fake_pnlcalib_dir, request_timeout=5.0)
    try:
        with pytest.raises(PnLCalibWorkerError, match="boom"):
            worker._request({"cmd": "calibrate", "input_path": "x", "_test_error": "boom"})
    finally:
        worker.close()


# --------------------------------------------------------------------------- #
# Public calibration API -- correctness of the conversion + payload shaping
# --------------------------------------------------------------------------- #


def test_calibrate_converts_projection_matrix_same_as_one_shot_path(fake_pnlcalib_dir):
    with PnLCalibWorker(pnlcalib_dir=fake_pnlcalib_dir, request_timeout=5.0) as worker:
        got = worker.calibrate("frame1.jpg", flip_x=True)

    expected = homography_from_projection_matrix(_FAKE_PROJECTION_MATRIX, flip_x=True)
    assert got.matrix == pytest.approx(expected.matrix)


def test_calibrate_raises_when_no_calibration_found(fake_pnlcalib_dir):
    with PnLCalibWorker(pnlcalib_dir=fake_pnlcalib_dir, request_timeout=5.0) as worker:
        with pytest.raises(PnLCalibWorkerError, match="no calibration"):
            worker.calibrate("some/no_calibration_frame.jpg")


def test_raw_detections_round_trips_dicts(fake_pnlcalib_dir):
    with PnLCalibWorker(pnlcalib_dir=fake_pnlcalib_dir, request_timeout=5.0) as worker:
        raw = worker.raw_detections("frame1.jpg")

    assert raw["frame_width"] == 1920
    assert raw["frame_height"] == 1080
    assert set(raw["keypoints_dict"].keys()) == set(_KP_DICT.keys())
    assert set(raw["lines_dict"].keys()) == set(_LINES_DICT.keys())


def test_calibrate_fast_matches_homography_from_raw_detections(fake_pnlcalib_dir):
    with PnLCalibWorker(pnlcalib_dir=fake_pnlcalib_dir, request_timeout=5.0) as worker:
        got = worker.calibrate_fast("frame1.jpg", ransac_filter=False, loss="linear")

    expected = homography_from_raw_detections(
        _KP_DICT, _LINES_DICT, ransac_filter=False, loss="linear"
    )
    assert got.matrix == pytest.approx(expected.matrix)


# --------------------------------------------------------------------------- #
# Real end-to-end (skipped unless the local isolated clone/venv exists)
# --------------------------------------------------------------------------- #

_PNLCALIB_VENV = os.path.join("third_party", "PnLCalib", ".venv")


@pytest.mark.skipif(
    not os.path.exists(_PNLCALIB_VENV),
    reason="third_party/PnLCalib is a local, gitignored clone not present in CI",
)
def test_pnlcalib_worker_end_to_end_on_sngs078():
    """Starts the REAL third_party/PnLCalib/worker.py, sends several real
    requests through it, and checks: (1) the process stays alive and is
    reused across calls, (2) both the full-solve and raw-detections paths
    return sane results, and (3) the results agree numerically with the
    existing one-shot subprocess paths (calibrate_with_pnlcalib /
    calibrate_with_pnlcalib_fast) for the identical frame."""
    image_path = "data/soccernet/samples/SNGS-078/img1/000001.jpg"
    if not os.path.exists(image_path):
        pytest.skip("SNGS-078 sample frame not present locally")

    with PnLCalibWorker(device="cpu", startup_timeout=60.0, request_timeout=30.0) as worker:
        homog1 = worker.calibrate(image_path, flip_x=True)
        pid_after_first = worker._proc.pid

        # A few more calls -- must reuse the same warm process throughout.
        for _ in range(4):
            worker.calibrate(image_path, flip_x=True)
            assert worker._proc.pid == pid_after_first

        raw = worker.raw_detections(image_path)
        assert raw["keypoints_dict"], "expected at least some keypoint detections"

        homog_fast = worker.calibrate_fast(image_path, flip_x=True)

    # Sane-result check: same goalkeeper pixel used by both
    # test_cv_pnlcalib_lines.py's and test_cv_pnlcalib.py's own end-to-end
    # tests.
    goalkeeper = homog1.pixel_to_pitch(np.array([[905.0, 315.0]]))[0]
    assert goalkeeper == pytest.approx([50.5, -2.46], abs=1.0)

    # Numeric cross-check against the existing one-shot subprocess paths for
    # the SAME frame: same process family, same weights, same math -- these
    # should agree tightly, not just "return something".
    homog_one_shot_full = calibrate_with_pnlcalib(image_path, flip_x=True)
    homog_one_shot_fast = calibrate_with_pnlcalib_fast(image_path, flip_x=True)

    assert homog1.matrix == pytest.approx(homog_one_shot_full.matrix, rel=1e-3, abs=1e-6)
    assert homog_fast.matrix == pytest.approx(homog_one_shot_fast.matrix, rel=1e-3, abs=1e-6)
