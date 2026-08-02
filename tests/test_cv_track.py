"""Tests for the tracking wrapper. Synthetic detections only -- no footage or
detector model needed to prove ByteTrackTracker holds a stable ID across frames.
"""

import numpy as np
import supervision as sv

from pitch_control.cv.config import SOCCERNET_TEMPLATE_PITCH_DIMEN, VideoMatchConfig
from pitch_control.cv.track import track_sequence


def _det(x, y, w=20, h=40, confidence=0.9, class_id=0):
    xyxy = np.array([[x, y, x + w, y + h]], dtype=np.float32)
    return sv.Detections(
        xyxy=xyxy,
        confidence=np.array([confidence], dtype=np.float32),
        class_id=np.array([class_id], dtype=int),
    )


def _config(**overrides):
    defaults = dict(
        pitch_dimensions=SOCCERNET_TEMPLATE_PITCH_DIMEN,
        homography_points=[
            ((float(i), float(i)), (float(i), float(i))) for i in range(4)
        ],
    )
    defaults.update(overrides)
    return VideoMatchConfig(**defaults)


def test_single_smoothly_moving_box_keeps_one_track_id():
    # A box drifting a few pixels per frame -- ByteTrack should never spawn a
    # second id for what is clearly the same object.
    frames = [_det(100 + i * 3, 200) for i in range(20)]
    tracked = track_sequence(frames, _config(), frame_rate=25.0)

    # tracker_id == -1 marks a not-yet-confirmed track (first couple of frames
    # before minimum_consecutive_frames is met) -- exclude those, not a real id.
    ids = [
        d.tracker_id[0]
        for d in tracked
        if len(d) and d.tracker_id is not None and d.tracker_id[0] != -1
    ]
    assert len(ids) >= 15  # a couple of startup frames may not confirm yet
    assert len(set(ids)) == 1


def test_two_well_separated_boxes_get_distinct_ids():
    frames = [
        sv.Detections.merge([_det(0 + i * 2, 0), _det(400 - i * 2, 300)])
        for i in range(15)
    ]
    tracked = track_sequence(frames, _config(), frame_rate=25.0)
    last = tracked[-1]
    assert len(last) == 2
    assert last.tracker_id[0] != last.tracker_id[1]
