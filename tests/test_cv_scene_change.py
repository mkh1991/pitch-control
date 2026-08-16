"""Tests for pitch_control/cv/scene_change.py.

Synthetic tests (solid-colour frames, no footage needed) cover the core
mechanics and must pass in CI. The real-footage regression test is gated
on SNGS-078's 200 sample frames being present locally (same skipif pattern
as tests/test_cv_calibrate_with_rfdetr.py) -- it's the one that actually
validates the "verified against real footage, not just synthetic data"
claims in the module's own docstring (see that module for the full story
on why frame-vs-*reference* drift was chosen over frame-vs-*previous*-
frame spike detection).
"""

import glob
import os

import cv2
import numpy as np
import pytest

from pitch_control.cv.scene_change import (
    DEFAULT_CHANGE_THRESHOLD,
    SceneChangeDetector,
    change_score,
    detect_change_events,
    frame_signature,
    pixel_score_for_drift_m,
)

SNGS078_DIR = "data/soccernet/samples/SNGS-078/img1"


def _solid_frame(color, size=(200, 120)):
    frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    frame[:] = color
    return frame


def test_frame_signature_shape_and_dtype():
    frame = _solid_frame((0, 128, 255))
    sig = frame_signature(frame, size=(64, 36))
    assert sig.shape == (36, 64)
    assert sig.dtype == np.float32


def test_change_score_zero_for_identical_signatures():
    frame = _solid_frame((10, 20, 30))
    sig = frame_signature(frame)
    assert change_score(sig, sig) == pytest.approx(0.0)


def test_change_score_symmetric():
    sig_a = frame_signature(_solid_frame((0, 0, 0)))
    sig_b = frame_signature(_solid_frame((255, 255, 255)))
    assert change_score(sig_a, sig_b) == pytest.approx(change_score(sig_b, sig_a))


def test_change_score_positive_for_different_frames():
    sig_a = frame_signature(_solid_frame((0, 0, 0)))
    sig_b = frame_signature(_solid_frame((255, 255, 255)))
    assert change_score(sig_a, sig_b) > 100.0


def test_detector_always_fires_on_first_frame():
    detector = SceneChangeDetector(threshold=1000.0)  # threshold irrelevant here
    assert detector.update(_solid_frame((10, 10, 10))) is True


def test_detector_does_not_fire_on_small_change():
    detector = SceneChangeDetector(threshold=15.0)
    detector.update(_solid_frame((100, 100, 100)))  # frame 0 -- always fires
    # a small brightness wobble, well under threshold
    assert detector.update(_solid_frame((105, 105, 105))) is False


def test_detector_fires_on_large_change():
    detector = SceneChangeDetector(threshold=15.0)
    detector.update(_solid_frame((0, 0, 0)))  # frame 0 -- always fires
    assert detector.update(_solid_frame((255, 255, 255))) is True


def test_detector_resets_reference_after_firing():
    """After a trigger, drift is measured from the *new* reference frame,
    not accumulated from the original -- so an identical follow-up frame
    must not immediately re-trigger."""
    detector = SceneChangeDetector(threshold=15.0)
    detector.update(_solid_frame((0, 0, 0)))  # frame 0
    assert detector.update(_solid_frame((255, 255, 255))) is True  # frame 1: big jump
    assert detector.update(_solid_frame((255, 255, 255))) is False  # frame 2: no change since frame 1


def test_detect_change_events_matches_incremental_detector():
    """detect_change_events (offline/batch) and SceneChangeDetector.update
    (incremental) must agree -- same reference-reset semantics, just
    exposed as a batch scan vs. a per-frame call, per the module's own
    docstring."""
    frames = [
        _solid_frame((0, 0, 0)),
        _solid_frame((5, 5, 5)),  # small drift
        _solid_frame((255, 255, 255)),  # big jump -- event
        _solid_frame((255, 255, 255)),  # no change since last event
        _solid_frame((0, 0, 0)),  # big jump back -- event
    ]
    events = detect_change_events(frames, threshold=15.0)

    detector = SceneChangeDetector(threshold=15.0)
    incremental_events = [i for i, f in enumerate(frames) if detector.update(f) and i > 0]

    assert events == incremental_events == [2, 4]


def test_detect_change_events_excludes_frame_zero():
    """Frame 0 always "fires" internally (nothing to compare against yet),
    but that's a bookkeeping detail, not a real change event -- shouldn't
    show up in the returned indices."""
    frames = [_solid_frame((0, 0, 0)), _solid_frame((1, 1, 1))]
    assert detect_change_events(frames, threshold=15.0) == []


def test_detect_change_events_empty_for_static_clip():
    frames = [_solid_frame((50, 60, 70)) for _ in range(10)]
    assert detect_change_events(frames, threshold=15.0) == []


# --- real-footage regression: SNGS-078's actual camera motion ----------- #


@pytest.mark.skipif(
    not os.path.isdir(SNGS078_DIR),
    reason="data/soccernet/samples/SNGS-078/img1 is a local, gitignored "
    "fetch not present in CI",
)
def test_change_events_are_dense_during_pans_and_silent_during_stable_stretch():
    """Regression test for the real finding this module's docstring
    documents: SNGS-078 frames ~1-96 and ~141-191 are a continuous camera
    pan (verified by rendering intermediate frames, not just sparse
    samples -- see the module docstring), and frames ~97-141 are a
    confirmed-stable stretch (zero drift-triggered events at the default
    threshold, checked directly). A regression here means the detector
    stopped being event-driven -- either firing during real stability, or
    going quiet during a real pan."""
    files = sorted(glob.glob(f"{SNGS078_DIR}/*.jpg"))
    assert len(files) >= 191, "expected the full 200-frame SNGS-078 sample set"
    frames = [cv2.imread(f) for f in files[:200]]

    events = detect_change_events(frames)

    # 0-indexed: file 000097.jpg is index 96, 000141.jpg is index 140.
    stable_events = [e for e in events if 96 <= e <= 140]
    assert stable_events == []

    early_pan_events = [e for e in events if e < 96]
    late_pan_events = [e for e in events if e > 140]
    assert len(early_pan_events) >= 3
    assert len(late_pan_events) >= 3


# --- pixel_score_for_drift_m / expected_drift_m ------------------------- #


def test_pixel_score_for_drift_m_is_monotonically_increasing():
    scores = [pixel_score_for_drift_m(m) for m in [1.5, 3.0, 5.0, 8.0, 12.0, 15.0]]
    assert scores == sorted(scores)


def test_pixel_score_for_drift_m_matches_a_known_calibration_point():
    # from the real SNGS-078 calibration this table is built from
    assert pixel_score_for_drift_m(4.16) == pytest.approx(14.82, abs=0.01)


def test_pixel_score_for_drift_m_clamps_outside_calibrated_range():
    # below the calibrated minimum (1.33m) and above the max (15.59m)
    assert pixel_score_for_drift_m(0.0) == pytest.approx(8.30)
    assert pixel_score_for_drift_m(100.0) == pytest.approx(25.50)


def test_scene_change_detector_expected_drift_m_sets_equivalent_threshold():
    detector = SceneChangeDetector(expected_drift_m=5.0)
    assert detector.threshold == pytest.approx(pixel_score_for_drift_m(5.0))


def test_scene_change_detector_rejects_both_threshold_and_drift_m():
    with pytest.raises(ValueError):
        SceneChangeDetector(threshold=20.0, expected_drift_m=5.0)


def test_scene_change_detector_default_threshold_when_neither_given():
    assert SceneChangeDetector().threshold == DEFAULT_CHANGE_THRESHOLD


def test_detect_change_events_accepts_expected_drift_m():
    frames = [_solid_frame((0, 0, 0)), _solid_frame((255, 255, 255))]
    # a tight drift tolerance should behave like a low pixel threshold --
    # this big a change should still register as an event either way.
    events = detect_change_events(frames, expected_drift_m=0.5)
    assert events == [1]
