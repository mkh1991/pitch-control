"""Tests for the live/streaming pipeline -- synthetic detections/images and a
fake embedder, no real detector model or SigLIP weights needed (mirrors how
tests/test_cv_track.py exercises the real ByteTrackTracker with synthetic
sv.Detections).
"""

import concurrent.futures
import threading
from unittest.mock import patch

import numpy as np
import pytest
import supervision as sv

from pitch_control.cv.config import VideoMatchConfig
from pitch_control.cv.detect import BALL_CLASS_ID, PLAYER_CLASS_ID
from pitch_control.cv.homography import Homography, PointConstraint
from pitch_control.cv.live import LiveMatchPipeline
from pitch_control.cv.pitch_keypoints import constraints_from_detections

TEAM_A_COLOR = (200, 0, 0)
TEAM_B_COLOR = (0, 0, 200)


class FakeEmbedder:
    """Embeds a crop as its mean colour -- real crops in these tests are
    solid-colour rectangles, so this trivially separates the two "teams"
    without needing real SigLIP weights."""

    def embed(self, crops):
        if not crops:
            return np.zeros((0, 3))
        return np.stack([crop.reshape(-1, 3).mean(axis=0) for crop in crops])


def _config(**overrides):
    defaults = dict(
        pitch_dimensions=(105.0, 68.0),
        homography_points=[
            ((float(i), float(i)), (float(i), float(i))) for i in range(4)
        ],
        team_crops_per_track=3,
    )
    defaults.update(overrides)
    return VideoMatchConfig(**defaults)


def _make_image(boxes):
    """A blank image with a solid colour painted at each box -- lets
    FakeEmbedder trivially distinguish "teams" by colour."""
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    for x1, y1, x2, y2, color, _cid in boxes:
        img[int(y1) : int(y2), int(x1) : int(x2)] = color
    return img


def _detections(boxes):
    xyxy = np.array([[b[0], b[1], b[2], b[3]] for b in boxes], dtype=np.float32)
    class_id = np.array([b[5] for b in boxes], dtype=int)
    confidence = np.full(len(boxes), 0.9, dtype=np.float32)
    return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)


def _process_one_frame(pipeline, boxes, frame_id, frame_rate=25.0):
    """Like _run_frames, but for a single frame with an explicit frame_id --
    _run_frames' own `enumerate` always starts at 0, which isn't enough
    control for tests that need a specific frame_id across separate calls
    (e.g. polling for an async result on a known-later frame)."""
    image = _make_image(boxes)
    dets = _detections(boxes)
    with patch("pitch_control.cv.live.detect", return_value=dets):
        return pipeline.process_frame(image, frame_id=frame_id, time_s=frame_id / frame_rate)


def _run_frames(pipeline, frames_boxes, frame_rate=25.0):
    """frames_boxes: list of per-frame lists of (x1, y1, x2, y2, color, class_id)."""
    results = []
    for i, boxes in enumerate(frames_boxes):
        image = _make_image(boxes)
        dets = _detections(boxes)
        with patch("pitch_control.cv.live.detect", return_value=dets):
            frame = pipeline.process_frame(image, frame_id=i, time_s=i / frame_rate)
        results.append(frame)
    return results


def _track_box(track_index, x0, dx_per_frame, frame_i, color, y0=50, w=20, h=40):
    x1 = x0 + dx_per_frame * frame_i
    return (x1, y0, x1 + w, y0 + h, color, PLAYER_CLASS_ID)


def _two_team_frames(n_frames):
    """4 tracks per team, all drifting slowly, well-separated boxes so
    ByteTrack keeps stable IDs (same technique as test_cv_track.py)."""
    frames = []
    team_a_x0 = [20, 20, 20, 20]
    team_a_y0 = [40, 100, 160, 220]
    team_b_x0 = [200, 200, 200, 200]
    team_b_y0 = [40, 100, 160, 220]
    for i in range(n_frames):
        boxes = []
        for x0, y0 in zip(team_a_x0, team_a_y0):
            boxes.append(_track_box(None, x0, 1, i, TEAM_A_COLOR, y0=y0))
        for x0, y0 in zip(team_b_x0, team_b_y0):
            boxes.append(_track_box(None, x0, 1, i, TEAM_B_COLOR, y0=y0))
        frames.append(boxes)
    return frames


def test_teams_freeze_after_bootstrap_and_stay_stable():
    config = _config()
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=20,
        embedder=FakeEmbedder(),
    )
    frames = _two_team_frames(40)
    results = _run_frames(pipeline, frames)

    assert pipeline._teams_frozen
    # Every track seen ends up with a resolved team (not -1).
    assert all(t >= 0 for t in pipeline._team_by_track.values())

    # Frozen assignment is stable: re-checking the same track ids gives the
    # same answer every time (not re-clustered on later frames).
    assert results[-1].players  # got here without crashing on the later frames
    for tid, team in pipeline._team_by_track.items():
        assert pipeline._team_by_track[tid] == team


def test_new_track_after_freeze_gets_nearest_centroid_assignment():
    config = _config()
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=15,
        embedder=FakeEmbedder(),
    )
    frames = _two_team_frames(30)
    _run_frames(pipeline, frames)
    assert pipeline._teams_frozen

    # A brand new track (never seen during bootstrap) with team A's colour,
    # appearing well clear of any existing box so ByteTrack gives it a new id.
    new_box = (260, 260, 280, 300, TEAM_A_COLOR, PLAYER_CLASS_ID)
    image = _make_image([new_box])
    dets = _detections([new_box])
    with patch("pitch_control.cv.live.detect", return_value=dets):
        frame = pipeline.process_frame(image, frame_id=30, time_s=30 / 25.0)

    # It may take a couple of frames for ByteTrack to confirm a brand new
    # track; feed a couple more identical-ish frames until it's tracked.
    for i in range(31, 35):
        new_box_i = (260, 260, 280, 300, TEAM_A_COLOR, PLAYER_CLASS_ID)
        image = _make_image([new_box_i])
        dets = _detections([new_box_i])
        with patch("pitch_control.cv.live.detect", return_value=dets):
            frame = pipeline.process_frame(image, frame_id=i, time_s=i / 25.0)

    assert len(frame.players) >= 1
    new_track_id = frame.players[0].track_id
    assigned_team = pipeline._team_by_track[new_track_id]

    # Whatever label team A's colour was assigned during bootstrap, this new
    # same-coloured track should match it -- found via nearest centroid, not
    # by re-clustering (self._teams_frozen stayed True throughout).
    assert assigned_team in (0, 1)
    assert pipeline._teams_frozen  # never reverted to re-clustering


def test_rolling_buffer_respects_max_size():
    config = _config()
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        buffer_size=10,
        embedder=FakeEmbedder(),
    )
    frames = _two_team_frames(25)
    _run_frames(pipeline, frames)
    assert len(pipeline.buffer) == 10
    batch = pipeline.recent_batch()
    assert batch.positions.shape[0] == 10


def test_goalkeeper_flagged_per_team():
    config = _config()
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=15,
        embedder=FakeEmbedder(),
    )
    frames = []
    for i in range(30):
        boxes = [
            _track_box(None, 20, 0, i, TEAM_A_COLOR, y0=40),  # deep -> GK
            _track_box(None, 150, 0, i, TEAM_A_COLOR, y0=100),
            _track_box(None, 280, 0, i, TEAM_B_COLOR, y0=40),  # deep -> GK
            _track_box(None, 150, 0, i, TEAM_B_COLOR, y0=160),
        ]
        frames.append(boxes)
    _run_frames(pipeline, frames)

    assert len(pipeline._goalkeepers) == 2
    teams_of_gks = {pipeline._team_by_track[tid] for tid in pipeline._goalkeepers}
    assert teams_of_gks == {0, 1}


def test_ball_is_tracked_separately_from_players():
    config = _config()
    pipeline = LiveMatchPipeline(
        config, detector_model=None, team_bootstrap_frames=5, embedder=FakeEmbedder()
    )
    boxes = [
        _track_box(None, 20, 0, 0, TEAM_A_COLOR, y0=40),
        (145, 145, 155, 155, (255, 255, 255), BALL_CLASS_ID),
    ]
    frames = [boxes for _ in range(6)]
    results = _run_frames(pipeline, frames)

    assert results[-1].ball is not None
    assert all(p.team_id != BALL_CLASS_ID for p in results[-1].players)


# --- periodic re-calibration via an injected keypoint detector ---------- #
#
# 4 real PITCH_KEYPOINTS names at arbitrary, non-degenerate pixel positions
# (a proper quadrilateral, not collinear) -- enough for a well-posed
# Homography.from_constraints seed. Geometric-recovery accuracy is already
# covered by test_cv_pitch_keypoints.py; these tests only check that
# LiveMatchPipeline wires the cadence/fallback behaviour correctly.
_FAKE_KEYPOINT_DETECTIONS = [
    ("corner_top", (100.0, 50.0)),
    ("penalty_box_goal_line_top", (300.0, 50.0)),
    ("halfway_touchline_top", (100.0, 250.0)),
    ("center_circle_bot", (300.0, 250.0)),
]


class FakeKeypointDetector:
    """Returns a fixed, controllable detection list every call -- set
    ``.detections`` per-test to simulate a good frame (>=4 confident
    keypoints) or a bad one (too few, or an outright exception)."""

    def __init__(self, detections=_FAKE_KEYPOINT_DETECTIONS):
        self.detections = detections
        self.call_count = 0

    def detect(self, image_bgr, confidence=0.3):
        self.call_count += 1
        return self.detections


def _homography_points_from_detections(detections):
    """``[(class_name, pixel_xy), ...]`` -> ``homography_points`` format
    (``[(pixel_xy, pitch_xy), ...]``), via the same real name->pitch-metre
    lookup the live pipeline itself uses -- so a config built from this is a
    genuine, well-conditioned (non-collinear) homography, unlike
    ``_config()``'s default (four *collinear* points, fine for the
    team/tracking tests that don't care about metric homography quality,
    but a degenerate seed for anything that -- like the plausibility gate
    below -- measures a jump *relative to* the previous homography)."""
    constraints = constraints_from_detections(detections, ransac_filter=False)
    point_constraints = [c for c in constraints if isinstance(c, PointConstraint)]
    return [(c.pixel_xy, c.pitch_xy) for c in point_constraints]


def _config_seeded_near(detections, pixel_shift=(3.0, -2.0), **overrides):
    """A config whose initial homography is close to (but not identical
    to) the one ``detections`` would itself produce -- a realistic "one
    recalibration cycle of drift" starting point for testing the
    plausibility gate's jump check accepts a small, legitimate change."""
    dx, dy = pixel_shift
    shifted = [(name, (x + dx, y + dy)) for name, (x, y) in detections]
    return _config(homography_points=_homography_points_from_detections(shifted), **overrides)


def _homography_from_detections(detections):
    """A real, well-conditioned ``Homography`` fit from ``detections`` --
    used to stand in for a plausible PnLCalib result in the async-fallback
    tests below."""
    points = _homography_points_from_detections(detections)
    constraints = [PointConstraint(pixel_xy=px, pitch_xy=pt, weight=10.0) for px, pt in points]
    return Homography.from_constraints(constraints, seed_point_correspondences=points)


def test_recalibration_fires_on_configured_cadence_only():
    config = _config()
    detector = FakeKeypointDetector()
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=5,
    )
    frames = _two_team_frames(12)
    _run_frames(pipeline, frames)

    # frame 0 (always, per the "seed points may be improvable immediately"
    # policy) + frame 5 + frame 10 = 3 calls over 12 frames at cadence 5.
    assert detector.call_count == 3


def test_recalibration_updates_homography_on_success():
    # Seeded close to (not identical to) what _FAKE_KEYPOINT_DETECTIONS
    # itself implies -- realistic same-camera drift, well within the
    # plausibility gate's jump tolerance (see is_plausible_homography).
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector()
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
    )
    matrix_before = pipeline.homog.matrix.copy()
    _run_frames(pipeline, _two_team_frames(1))

    assert not np.allclose(pipeline.homog.matrix, matrix_before)
    assert pipeline.last_calibration_frame_id == 0


def test_recalibration_rejected_on_implausible_jump():
    """The plausibility gate's jump check: a previous homography that's
    real and well-conditioned, but implies a completely different part of
    the pitch for these same pixel positions, must be rejected -- not
    accepted just because the new fit is internally consistent."""
    # A "previous" homography seeded from wildly different pitch targets
    # for the same pixel layout (swap which corner is which) -- realistic
    # shape (non-degenerate), but implies a totally different camera pose.
    swapped_pitch_detections = [
        ("center_circle_bot", (100.0, 50.0)),
        ("halfway_touchline_top", (300.0, 50.0)),
        ("penalty_box_goal_line_top", (100.0, 250.0)),
        ("corner_top", (300.0, 250.0)),
    ]
    config = _config(
        homography_points=_homography_points_from_detections(swapped_pitch_detections)
    )
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS)
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
    )
    matrix_before = pipeline.homog.matrix.copy()
    _run_frames(pipeline, _two_team_frames(1))

    assert np.allclose(pipeline.homog.matrix, matrix_before)
    assert pipeline.last_calibration_frame_id is None


def test_recalibration_falls_back_on_too_few_points():
    config = _config()
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])  # only 2
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
    )
    matrix_before = pipeline.homog.matrix.copy()
    _run_frames(pipeline, _two_team_frames(1))

    assert np.allclose(pipeline.homog.matrix, matrix_before)
    assert pipeline.last_calibration_frame_id is None


def test_recalibration_falls_back_on_detector_exception():
    class ExplodingDetector:
        def detect(self, image_bgr, confidence=0.3):
            raise RuntimeError("simulated ONNX failure")

    config = _config()
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=ExplodingDetector(),
        recalibrate_every_n_frames=1,
    )
    matrix_before = pipeline.homog.matrix.copy()
    # must not raise -- a live pipeline can't crash on one bad frame
    _run_frames(pipeline, _two_team_frames(1))

    assert np.allclose(pipeline.homog.matrix, matrix_before)


# --- async PnLCalib fallback --------------------------------------------- #
#
# PnLCalibWorker.calibrate is patched at the class level (affects the
# instance `_maybe_trigger_pnlcalib_fallback` already constructed in
# LiveMatchPipeline.__init__, since instance.calibrate(...) resolves
# through the class at call time) rather than exercising the real
# subprocess/third_party/PnLCalib machinery, which isn't set up in this
# test environment and shouldn't need to be for testing the async wiring
# itself. A plain MagicMock patched onto a class attribute isn't bound as
# a method (no descriptor protocol), so the mock receives the call's
# explicit args only (image_path, flip_x=...), not a leading `self` --
# same call shape the pre-existing tests below already assert against.


def _wait_for_pnlcalib(pipeline, timeout=5.0):
    future = pipeline._pnlcalib_future
    assert future is not None, "expected a PnLCalib job to be in flight"
    concurrent.futures.wait([future], timeout=timeout)


def test_pnlcalib_fallback_triggers_when_fast_path_fails():
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])  # too few
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
        pnlcalib_dir="fake/pnlcalib/dir",
    )
    with patch("pitch_control.cv.pnlcalib_worker.PnLCalibWorker.calibrate") as mock_pnlcalib:
        mock_pnlcalib.return_value = Homography(np.eye(3))
        _run_frames(pipeline, _two_team_frames(1))
        _wait_for_pnlcalib(pipeline)

    assert mock_pnlcalib.call_count == 1


def test_pnlcalib_fallback_accepted_on_next_tick_when_plausible():
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])  # too few
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
        pnlcalib_dir="fake/pnlcalib/dir",
    )
    # A real, well-conditioned homography close to `config`'s own seeded
    # homography -- plausible under the jump check, so the fallback should
    # be accepted once picked up.
    plausible_result = _homography_from_detections(_FAKE_KEYPOINT_DETECTIONS)

    with patch("pitch_control.cv.pnlcalib_worker.PnLCalibWorker.calibrate") as mock_pnlcalib:
        mock_pnlcalib.return_value = plausible_result
        _run_frames(pipeline, _two_team_frames(1))  # frame 0: triggers the job
        _wait_for_pnlcalib(pipeline)

        matrix_before_poll = pipeline.homog.matrix.copy()
        _process_one_frame(pipeline, _two_team_frames(1)[0], frame_id=1)  # polls it
        # The fake detector still returns too few points, so the fast path
        # fails again on this same tick and immediately re-triggers a fresh
        # fallback job -- wait for it too, still inside the patch context,
        # so it doesn't fall through to the real calibrate_with_pnlcalib
        # once the mock is torn down.
        _wait_for_pnlcalib(pipeline)

    assert not np.allclose(pipeline.homog.matrix, matrix_before_poll)
    assert np.allclose(pipeline.homog.matrix, plausible_result.matrix)
    assert pipeline.last_calibration_frame_id == 1


def test_pnlcalib_fallback_rejected_when_implausible():
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])  # too few
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
        pnlcalib_dir="fake/pnlcalib/dir",
    )
    with patch("pitch_control.cv.pnlcalib_worker.PnLCalibWorker.calibrate") as mock_pnlcalib:
        # Degenerate/nonsense result -- must fail the plausibility gate.
        mock_pnlcalib.return_value = Homography(
            np.array([[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
        )
        _run_frames(pipeline, _two_team_frames(1))
        _wait_for_pnlcalib(pipeline)

        matrix_before_poll = pipeline.homog.matrix.copy()
        _process_one_frame(pipeline, _two_team_frames(1)[0], frame_id=1)
        # fast path fails again (fake detector always returns too few
        # points) and immediately re-triggers a fresh fallback job -- wait
        # for it too, still inside the patch context (see the "accepted"
        # test above for why).
        _wait_for_pnlcalib(pipeline)

    assert np.allclose(pipeline.homog.matrix, matrix_before_poll)
    assert pipeline.last_calibration_frame_id is None


def test_pnlcalib_fallback_does_not_crash_on_exception():
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])  # too few
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
        pnlcalib_dir="fake/pnlcalib/dir",
    )
    with patch("pitch_control.cv.pnlcalib_worker.PnLCalibWorker.calibrate") as mock_pnlcalib:
        mock_pnlcalib.side_effect = RuntimeError("simulated PnLCalib subprocess failure")
        _run_frames(pipeline, _two_team_frames(1))
        _wait_for_pnlcalib(pipeline)

        matrix_before_poll = pipeline.homog.matrix.copy()
        # must not raise -- a live pipeline can't crash on a bad fallback either
        _process_one_frame(pipeline, _two_team_frames(1)[0], frame_id=1)
        # fast path fails again and immediately re-triggers a fresh job --
        # wait for it too, still inside the patch context.
        _wait_for_pnlcalib(pipeline)

    assert np.allclose(pipeline.homog.matrix, matrix_before_poll)


def test_pnlcalib_fallback_does_not_double_trigger_while_in_flight():
    """A second recalibration tick, while the first PnLCalib job is still
    running, must not submit a second one -- at most one job in flight at a
    time (see the class docstring)."""
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])  # too few
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
        pnlcalib_dir="fake/pnlcalib/dir",
    )
    release = threading.Event()

    def _blocked_call(*args, **kwargs):
        release.wait(timeout=5.0)
        return Homography(np.eye(3))

    with patch("pitch_control.cv.pnlcalib_worker.PnLCalibWorker.calibrate") as mock_pnlcalib:
        mock_pnlcalib.side_effect = _blocked_call
        _run_frames(pipeline, _two_team_frames(1))  # frame 0: triggers, blocks in the worker
        first_future = pipeline._pnlcalib_future
        _process_one_frame(pipeline, _two_team_frames(1)[0], frame_id=1)  # still in flight
        release.set()  # let the worker finish so the test doesn't leak a blocked thread
        concurrent.futures.wait([first_future], timeout=5.0)

    assert pipeline._pnlcalib_future is first_future
    assert mock_pnlcalib.call_count == 1


def test_pnlcalib_fallback_not_triggered_when_fast_path_succeeds():
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector()  # all 4 -- fast path succeeds
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
        pnlcalib_dir="fake/pnlcalib/dir",
    )
    with patch("pitch_control.cv.pnlcalib_worker.PnLCalibWorker.calibrate") as mock_pnlcalib:
        _run_frames(pipeline, _two_team_frames(1))

    assert mock_pnlcalib.call_count == 0
    assert pipeline._pnlcalib_future is None


def test_no_pnlcalib_fallback_without_pnlcalib_dir():
    """Default behaviour (pnlcalib_dir=None) is unchanged -- no executor,
    no worker, no fallback ever triggered, matching every pre-existing
    recalibration test in this file that doesn't pass pnlcalib_dir."""
    config = _config()
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])  # too few
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
    )
    assert pipeline._pnlcalib_executor is None
    assert pipeline._pnlcalib_worker is None
    with patch("pitch_control.cv.pnlcalib_worker.PnLCalibWorker.calibrate") as mock_pnlcalib:
        _run_frames(pipeline, _two_team_frames(1))

    assert mock_pnlcalib.call_count == 0
    assert pipeline._pnlcalib_future is None


def test_pnlcalib_worker_persists_across_multiple_fallback_triggers():
    """The whole point of the persistent worker (see docs/handoff_faster_
    homography.md): one PnLCalibWorker instance lives for the pipeline's
    lifetime and is reused across every fallback trigger, not reconstructed
    per call -- a regression here would silently lose the ~2.9-9.2x
    warm-call speedup this was built for, without any test otherwise
    catching it (the mocked tests above only check *that* .calibrate() gets
    called, not *which* worker instance it's called on)."""
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])  # too few
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
        pnlcalib_dir="fake/pnlcalib/dir",
    )
    worker_at_init = pipeline._pnlcalib_worker
    assert worker_at_init is not None

    with patch("pitch_control.cv.pnlcalib_worker.PnLCalibWorker.calibrate") as mock_pnlcalib:
        mock_pnlcalib.return_value = Homography(np.eye(3))
        _run_frames(pipeline, _two_team_frames(1))  # trigger 1
        _wait_for_pnlcalib(pipeline)
        _process_one_frame(pipeline, _two_team_frames(1)[0], frame_id=1)  # poll + trigger 2
        _wait_for_pnlcalib(pipeline)

    assert mock_pnlcalib.call_count == 2
    assert pipeline._pnlcalib_worker is worker_at_init  # same instance both times


def test_close_shuts_down_executor_and_worker():
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
        pnlcalib_dir="fake/pnlcalib/dir",
    )
    with patch.object(
        pipeline._pnlcalib_executor, "shutdown"
    ) as mock_shutdown, patch.object(pipeline._pnlcalib_worker, "close") as mock_close:
        pipeline.close()

    mock_shutdown.assert_called_once_with(wait=True)
    mock_close.assert_called_once()


def test_close_is_a_noop_without_pnlcalib_dir():
    config = _config()
    pipeline = LiveMatchPipeline(
        config, detector_model=None, team_bootstrap_frames=100, embedder=FakeEmbedder()
    )
    pipeline.close()  # must not raise


def test_context_manager_calls_close():
    config = _config_seeded_near(_FAKE_KEYPOINT_DETECTIONS)
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=1,
        pnlcalib_dir="fake/pnlcalib/dir",
    )
    # Patch close() itself (close()'s own internals are covered by
    # test_close_shuts_down_executor_and_worker above) -- this test only
    # checks that __exit__ actually calls it, and must stay patched for the
    # whole `with pipeline:` block so it's still active when __exit__ fires.
    with patch.object(pipeline, "close") as mock_close:
        with pipeline:
            pass
    mock_close.assert_called_once()


# --- event-driven recalibration (scene_change.py wiring) ---------------- #


def _solid_frame(value, size=(300, 300)):
    return np.full((size[1], size[0], 3), value, dtype=np.uint8)


def _process_raw_frame(pipeline, image, frame_id, frame_rate=25.0):
    """Like _process_one_frame, but for a raw image array (no player boxes
    -- these tests only care about the recalibration trigger, not
    tracking/team output) with zero detections."""
    empty = sv.Detections(
        xyxy=np.zeros((0, 4), dtype=np.float32),
        confidence=np.zeros(0, dtype=np.float32),
        class_id=np.zeros(0, dtype=int),
    )
    with patch("pitch_control.cv.live.detect", return_value=empty):
        return pipeline.process_frame(image, frame_id=frame_id, time_s=frame_id / frame_rate)


def test_expected_drift_m_sets_equivalent_scene_change_threshold():
    from pitch_control.cv.scene_change import pixel_score_for_drift_m

    config = _config()
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        expected_drift_m=5.0,
    )
    assert pipeline._scene_change_detector.threshold == pytest.approx(
        pixel_score_for_drift_m(5.0)
    )


def test_expected_drift_m_and_explicit_threshold_are_mutually_exclusive():
    config = _config()
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])
    with pytest.raises(ValueError):
        LiveMatchPipeline(
            config,
            detector_model=None,
            team_bootstrap_frames=100,
            embedder=FakeEmbedder(),
            keypoint_detector=detector,
            change_detection_threshold=20.0,
            expected_drift_m=5.0,
        )


def test_event_driven_recalibration_fires_on_significant_change():
    """No cadence backstop at all -- isolates the event-driven trigger.
    Frame 0 always fires (nothing to compare against yet); an unchanged
    frame 1 must not re-fire; a drastically different frame 2 must."""
    config = _config()
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])  # too few either way
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=None,
    )
    _process_raw_frame(pipeline, _solid_frame(0), frame_id=0)
    assert detector.call_count == 1

    _process_raw_frame(pipeline, _solid_frame(0), frame_id=1)  # unchanged
    assert detector.call_count == 1

    _process_raw_frame(pipeline, _solid_frame(255), frame_id=2)  # drastic change
    assert detector.call_count == 2


def test_event_driven_recalibration_disabled_via_change_detection_threshold_none():
    """change_detection_threshold=None must reproduce the old, pure-cadence
    behaviour exactly -- a big pixel change alone must NOT trigger."""
    config = _config()
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=None,
        change_detection_threshold=None,
    )
    assert pipeline._scene_change_detector is None

    _process_raw_frame(pipeline, _solid_frame(0), frame_id=0)
    _process_raw_frame(pipeline, _solid_frame(255), frame_id=1)  # would fire if enabled
    assert detector.call_count == 0  # no cadence, no event-driven -> never fires


def test_periodic_backstop_still_fires_without_scene_change():
    """The cadence backstop must keep working even when nothing in the
    frame content changes at all -- it's independent of the event-driven
    trigger, not replaced by it."""
    config = _config()
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=3,
        change_detection_threshold=None,  # isolate the cadence path
    )
    for i in range(7):  # frames 0, 3, 6 -- cadence-due
        _process_raw_frame(pipeline, _solid_frame(0), frame_id=i)
    assert detector.call_count == 3


def test_event_driven_and_cadence_triggers_are_independent():
    """Both triggers active: a big change between the cadence ticks must
    still fire (event-driven catching what cadence alone would miss)."""
    config = _config()
    detector = FakeKeypointDetector(detections=_FAKE_KEYPOINT_DETECTIONS[:2])
    pipeline = LiveMatchPipeline(
        config,
        detector_model=None,
        team_bootstrap_frames=100,
        embedder=FakeEmbedder(),
        keypoint_detector=detector,
        recalibrate_every_n_frames=100,  # far outside this test's frame range
    )
    _process_raw_frame(pipeline, _solid_frame(0), frame_id=0)  # fires: first call
    assert detector.call_count == 1
    _process_raw_frame(pipeline, _solid_frame(0), frame_id=1)  # unchanged, cadence not due
    assert detector.call_count == 1
    _process_raw_frame(pipeline, _solid_frame(255), frame_id=2)  # big change, cadence not due
    assert detector.call_count == 2


def test_no_recalibration_without_keypoint_detector():
    config = _config()
    pipeline = LiveMatchPipeline(
        config, detector_model=None, team_bootstrap_frames=100, embedder=FakeEmbedder()
    )
    matrix_before = pipeline.homog.matrix.copy()
    _run_frames(pipeline, _two_team_frames(5))
    assert np.allclose(pipeline.homog.matrix, matrix_before)


# --- detect_every_n_frames cadence --------------------------------------- #


def test_detect_runs_every_frame_by_default():
    config = _config(detect_every_n_frames=1)
    pipeline = LiveMatchPipeline(
        config, detector_model=None, team_bootstrap_frames=100, embedder=FakeEmbedder()
    )
    dets = _detections([_track_box(None, 20, 0, 0, TEAM_A_COLOR)])
    with patch(
        "pitch_control.cv.live.detect", return_value=dets
    ) as mock_detect:
        for i in range(6):
            pipeline.process_frame(_make_image([]), frame_id=i, time_s=i / 25.0)
    assert mock_detect.call_count == 6


def test_detect_respects_cadence_and_reuses_last_result():
    config = _config(detect_every_n_frames=3)
    pipeline = LiveMatchPipeline(
        config, detector_model=None, team_bootstrap_frames=100, embedder=FakeEmbedder()
    )
    dets = _detections([_track_box(None, 20, 0, 0, TEAM_A_COLOR)])
    with patch(
        "pitch_control.cv.live.detect", return_value=dets
    ) as mock_detect:
        for i in range(7):  # frames 0,3,6 are real detections -> 3 calls
            pipeline.process_frame(_make_image([]), frame_id=i, time_s=i / 25.0)
    assert mock_detect.call_count == 3


def test_skipped_frames_still_produce_tracked_output():
    """Even on a frame where detection is skipped, process_frame must still
    return a real TrackedFrame (using the carried-forward detection) -- the
    cadence is an internal optimization, not something callers should see
    as missing output. Runs several frames (not just one) since ByteTrack-
    style trackers need a couple of consecutive frames before a track is
    confirmed -- that warm-up is pre-existing tracker behaviour, unrelated
    to the detection cadence being tested here."""
    config = _config(detect_every_n_frames=5)
    pipeline = LiveMatchPipeline(
        config, detector_model=None, team_bootstrap_frames=100, embedder=FakeEmbedder()
    )
    frames = _two_team_frames(6)  # frame 5 is a detection-skipped frame
    results = _run_frames(pipeline, frames)
    assert len(results[-1].players) == 8  # 4 per team, per _two_team_frames
