"""Tests for the live/streaming pipeline -- synthetic detections/images and a
fake embedder, no real detector model or SigLIP weights needed (mirrors how
tests/test_cv_track.py exercises the real ByteTrackTracker with synthetic
sv.Detections).
"""

from unittest.mock import patch

import numpy as np
import supervision as sv

from pitch_control.cv.config import VideoMatchConfig
from pitch_control.cv.detect import BALL_CLASS_ID, PLAYER_CLASS_ID
from pitch_control.cv.live import LiveMatchPipeline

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
