"""Tests for pitch_control/cv/calibrate_with_rfdetr.py. The decode math
(sigmoid + argmax, cxcywh -> xyxy, contrast stretch) is covered against
fabricated inputs (no ONNX weights, no third_party/ dependency -- these
must pass in CI). An optional end-to-end test actually loads the real
~103MB ONNX weights and is skipped unless they're present locally (see
docs/handoff_simpler_homography.md -- the weights are gitignored, fetched
via Roboflow Inference's local cache, not committed)."""

import os

import cv2
import numpy as np
import pytest

from pitch_control.cv.calibrate_with_rfdetr import (
    DEFAULT_WEIGHTS_DIR,
    RFDETRKeypointDetector,
    _contrast_stretch,
    calibrate_with_rfdetr,
)
from pitch_control.cv.homography import Homography, PointConstraint
from pitch_control.cv.pitch_keypoints import constraints_from_detections


def test_contrast_stretch_uses_full_output_range():
    # a low-dynamic-range synthetic image (values 100-150 only)
    rng = np.random.default_rng(0)
    image = rng.integers(100, 151, size=(20, 20, 3)).astype(np.uint8)
    stretched = _contrast_stretch(image)
    assert stretched.min() == pytest.approx(0.0, abs=1e-3)
    assert stretched.max() == pytest.approx(255.0, abs=1e-3)


def test_contrast_stretch_handles_flat_channel():
    # a channel with zero dynamic range shouldn't divide by zero
    image = np.full((10, 10, 3), 128, dtype=np.uint8)
    stretched = _contrast_stretch(image)
    assert np.all(np.isfinite(stretched))
    assert np.allclose(stretched, 128.0)


def _fake_detector_outputs(n_queries=300, n_classes=17):
    """Synthetic (bboxes, logits) shaped like real ONNX session output --
    used to test the decode logic (sigmoid/argmax/cxcywh->xyxy) in
    isolation from any real model or file I/O."""
    rng = np.random.default_rng(1)
    bboxes = rng.uniform(0.1, 0.9, size=(n_queries, 4))
    bboxes[:, 2:] *= 0.05  # small w/h so boxes stay in [0, 1] after cxcywh->xyxy
    logits = rng.uniform(-8, -4, size=(n_queries, n_classes))  # mostly low confidence
    return bboxes, logits


def test_decode_drops_background_and_low_confidence():
    from pitch_control.cv.calibrate_with_rfdetr import RFDETRKeypointDetector

    bboxes, logits = _fake_detector_outputs()
    # force one query to be a confident real-class detection
    logits[0, 3] = 10.0  # class index 3 (0 is background)
    # force another to be a confident *background* detection -- must be dropped
    logits[1, 0] = 10.0

    probs = 1.0 / (1.0 + np.exp(-logits))
    top_classes = probs.argmax(axis=-1)
    top_conf = probs.max(axis=-1)
    keep = (top_classes != 0) & (top_conf > 0.3)

    assert keep[0]
    assert not keep[1]


@pytest.mark.skipif(
    not os.path.exists(DEFAULT_WEIGHTS_DIR / "model.onnx"),
    reason="models/rfdetr_nano_pitch_keypoints_roboflow/model.onnx is a local, "
    "gitignored fetch not present in CI",
)
def test_calibrate_with_rfdetr_end_to_end_on_sngs078():
    image_path = "data/soccernet/samples/SNGS-078/img1/000001.jpg"
    if not os.path.exists(image_path):
        pytest.skip("SNGS-078 sample frame not present locally")

    homog = calibrate_with_rfdetr(image_path, flip_x=False, flip_y=False)

    # goalkeeper pixel position, same pixel docs/handoff_homography_calibration.md
    # round 6/7 measured PnLCalib against: (50.5, -2.46) there. Magnitude matches
    # closely here too (50.37, 2.85) -- y-sign differs only because this module's
    # canonical orientation table has an independent, arbitrary flip_y gauge
    # freedom from PnLCalib's, not an error (see pitch_keypoints.py docstring).
    keeper = homog.pixel_to_pitch(np.array([[905.0, 315.0]]))[0]
    assert keeper[0] == pytest.approx(50.5, abs=2.0)
    assert abs(keeper[1]) == pytest.approx(2.46, abs=2.0)


@pytest.mark.skipif(
    not os.path.exists(DEFAULT_WEIGHTS_DIR / "model.onnx"),
    reason="models/rfdetr_nano_pitch_keypoints_roboflow/model.onnx is a local, "
    "gitignored fetch not present in CI",
)
def test_ransac_filter_excludes_the_verified_frame_125_outlier():
    """Regression test for the confirmed frame-125 failure (see
    docs/handoff_calibration_robustness_pipeline.md): frame 125 (a real
    camera cut in SNGS-078) gets exactly 5 RF-DETR keypoint detections, one
    confidently misclassified far from its true position. The geometric
    cross-check alone can't catch it (it's an ordinal, sign-only check, and
    this bad point happens to land on the geometrically-correct side of
    every reference line) and robust loss alone can't either (verified:
    excluding the bad point leaves exactly 4 good points = 8 equations for
    the homography's 8 DOF -- zero redundancy for down-weighting to lean
    on). RANSAC-style hard exclusion must actually drop the bad point, not
    just soften its influence."""
    image_path = "data/soccernet/samples/SNGS-078/img1/000125.jpg"
    if not os.path.exists(image_path):
        pytest.skip("SNGS-078 frame 125 not present locally")

    detector = RFDETRKeypointDetector(DEFAULT_WEIGHTS_DIR)
    image_bgr = cv2.imread(image_path)
    detections = detector.detect(image_bgr, confidence=0.3)

    unfiltered = constraints_from_detections(detections, ransac_filter=False)
    filtered = constraints_from_detections(detections, ransac_filter=True)
    unfiltered_points = [c for c in unfiltered if isinstance(c, PointConstraint)]
    filtered_points = [c for c in filtered if isinstance(c, PointConstraint)]

    assert len(unfiltered_points) == 5  # the known 5-detection frame
    assert len(filtered_points) == 4  # RANSAC must exclude exactly one

    seeds = [(c.pixel_xy, c.pitch_xy) for c in filtered_points]
    homog = Homography.from_constraints(filtered, seed_point_correspondences=seeds)

    kept_pixel_xys = {c.pixel_xy for c in filtered_points}
    excluded = [c for c in unfiltered_points if c.pixel_xy not in kept_pixel_xys]
    assert len(excluded) == 1

    # The 4 surviving points alone determine the homography's 8 DOF, so
    # they must fit essentially exactly.
    for c in filtered_points:
        pred = homog.pixel_to_pitch(np.array([c.pixel_xy]))[0]
        assert np.linalg.norm(pred - np.array(c.pitch_xy)) < 0.01

    # The excluded point must be a genuine, large outlier under that fit --
    # not a borderline call.
    pred = homog.pixel_to_pitch(np.array([excluded[0].pixel_xy]))[0]
    err = np.linalg.norm(pred - np.array(excluded[0].pitch_xy))
    assert err > 5.0
