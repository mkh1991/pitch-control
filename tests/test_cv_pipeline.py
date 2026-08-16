"""Tests for the offline pipeline's batched, cadenced detection -- a fake
model + tiny synthetic frames on disk, no real RF-DETR load needed."""

import os
import tempfile

import cv2
import numpy as np
import pytest
import supervision as sv

from pitch_control.cv.config import VideoMatchConfig
from pitch_control.cv.detect import PLAYER_CLASS_ID
from pitch_control.cv.pipeline import run_pipeline


def _config(**overrides):
    defaults = dict(
        pitch_dimensions=(105.0, 68.0),
        homography_points=[
            ((float(i), float(i)), (float(i), float(i))) for i in range(4)
        ],
        team_crops_per_track=2,
    )
    defaults.update(overrides)
    return VideoMatchConfig(**defaults)


def _write_frames(n, tmpdir):
    paths = []
    for i in range(n):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:] = (i % 256, 0, 0)  # distinct per-frame content, not that it matters
        path = os.path.join(tmpdir, f"{i:04d}.jpg")
        cv2.imwrite(path, img)
        paths.append(path)
    return paths


class FakeModel:
    """Counts calls and records batch sizes; returns one player detection
    per image, same position every time (tracking correctness isn't what's
    under test here -- call cadence/batching is)."""

    def __init__(self):
        self.call_count = 0
        self.batch_sizes = []

    def predict(self, images, threshold=0.0):
        single = not isinstance(images, list)
        image_list = [images] if single else images
        self.call_count += 1
        self.batch_sizes.append(len(image_list))
        results = [
            sv.Detections(
                xyxy=np.array([[10.0, 10.0, 30.0, 40.0]], dtype=np.float32),
                confidence=np.array([0.9], dtype=np.float32),
                class_id=np.array([PLAYER_CLASS_ID]),
            )
            for _ in image_list
        ]
        return results[0] if single else results


def test_detection_calls_respect_batch_size():
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = _write_frames(10, tmpdir)
        config = _config(detect_batch_size=4)
        model = FakeModel()
        run_pipeline(
            paths, list(range(10)), [i / 25.0 for i in range(10)], model, config
        )
    # 10 frames at batch_size=4 -> batches of 4, 4, 2
    assert model.batch_sizes == [4, 4, 2]


def test_detection_calls_respect_cadence():
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = _write_frames(10, tmpdir)
        config = _config(detect_batch_size=100, detect_every_n_frames=3)
        model = FakeModel()
        run_pipeline(
            paths, list(range(10)), [i / 25.0 for i in range(10)], model, config
        )
    # frames 0,3,6,9 are real detections -> one batch call of size 4
    assert model.call_count == 1
    assert model.batch_sizes == [4]


def test_every_frame_still_produces_full_output_with_cadence_skipping():
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = _write_frames(7, tmpdir)
        config = _config(detect_every_n_frames=3)
        model = FakeModel()
        match = run_pipeline(
            paths, list(range(7)), [i / 25.0 for i in range(7)], model, config
        )
    # every input frame produces a tracked frame, even the cadence-skipped ones
    assert len(match.frames_list) == 7


def test_cadence_default_of_one_matches_pre_batching_behavior():
    """detect_every_n_frames defaults to 1 -- the batching/cadence rewrite
    must not silently change behaviour for existing callers who never set
    it (every frame gets its own real detection call, batched only by
    detect_batch_size)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = _write_frames(5, tmpdir)
        config = _config(detect_batch_size=100)  # detect_every_n_frames left at default
        assert config.detect_every_n_frames == 1
        model = FakeModel()
        run_pipeline(
            paths, list(range(5)), [i / 25.0 for i in range(5)], model, config
        )
    assert model.batch_sizes == [5]  # all 5 frames detected, one batch call
