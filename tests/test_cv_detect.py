"""Tests for the per-class confidence filter -- synthetic detections only, no
RF-DETR model load needed."""

import numpy as np
import supervision as sv

from pitch_control.cv.config import VideoMatchConfig
from pitch_control.cv.detect import (
    BALL_CLASS_ID,
    PLAYER_CLASS_ID,
    filter_by_class_confidence,
)


def _config(**overrides):
    defaults = dict(
        pitch_dimensions=(105.0, 68.0),
        homography_points=[
            ((float(i), float(i)), (float(i), float(i))) for i in range(4)
        ],
        ball_confidence_threshold=0.15,
        player_confidence_threshold=0.3,
    )
    defaults.update(overrides)
    return VideoMatchConfig(**defaults)


def _dets(confidences, class_ids):
    n = len(confidences)
    xyxy = np.zeros((n, 4), dtype=np.float32)
    return sv.Detections(
        xyxy=xyxy,
        confidence=np.array(confidences, dtype=np.float32),
        class_id=np.array(class_ids, dtype=int),
    )


def test_low_confidence_ball_survives_low_confidence_player_does_not():
    dets = _dets(
        confidences=[0.2, 0.2],
        class_ids=[BALL_CLASS_ID, PLAYER_CLASS_ID],
    )
    kept = filter_by_class_confidence(dets, _config())
    assert len(kept) == 1
    assert kept.class_id[0] == BALL_CLASS_ID


def test_empty_detections_pass_through():
    dets = _dets(confidences=[], class_ids=[])
    kept = filter_by_class_confidence(dets, _config())
    assert len(kept) == 0
