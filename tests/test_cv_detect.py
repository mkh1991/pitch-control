"""Tests for the per-class confidence filter and batched detection -- synthetic
detections and a fake model only, no real RF-DETR load needed."""

import numpy as np
import supervision as sv

from pitch_control.cv.config import VideoMatchConfig
from pitch_control.cv.detect import (
    BALL_CLASS_ID,
    PLAYER_CLASS_ID,
    detect_batch,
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


class FakeBatchModel:
    """Mimics rfdetr's real predict() contract: a list input returns a list
    of Detections (one per image), a bare single-image input returns a bare
    Detections. Confidences here are keyed off each image's mean pixel value
    so the test can assert per-image results line up correctly, not just
    that *some* list of the right length came back."""

    def predict(self, images, threshold=0.0):
        single = not isinstance(images, list)
        image_list = [images] if single else images
        results = []
        for img in image_list:
            conf = float(img.mean()) / 255.0
            results.append(
                _dets(confidences=[conf], class_ids=[PLAYER_CLASS_ID])
            )
        return results[0] if single else results


def test_detect_batch_matches_per_image_confidence():
    model = FakeBatchModel()
    images = [
        np.full((4, 4, 3), 100, dtype=np.uint8),  # conf ~0.39 -- kept (>0.3)
        np.full((4, 4, 3), 10, dtype=np.uint8),  # conf ~0.04 -- dropped (<0.3)
    ]
    results = detect_batch(model, images, _config())
    assert len(results) == 2
    assert len(results[0]) == 1
    assert len(results[1]) == 0


def test_detect_batch_empty_input():
    assert detect_batch(FakeBatchModel(), [], _config()) == []


def test_detect_batch_handles_unwrapped_single_result():
    """Some model.predict() implementations might return a bare Detections
    even for a length-1 list input (not every model differentiates) --
    detect_batch must not crash on that, matching the single/list contract
    rfdetr itself documents."""

    class UnwrappingModel:
        def predict(self, images, threshold=0.0):
            return _dets(confidences=[0.9], class_ids=[PLAYER_CLASS_ID])

    results = detect_batch(UnwrappingModel(), [np.zeros((4, 4, 3), dtype=np.uint8)], _config())
    assert len(results) == 1
    assert len(results[0]) == 1
