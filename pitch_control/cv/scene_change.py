"""Cheap, model-free scene-change detection: downsampled-grayscale
frame-to-*reference*-frame drift, thresholded. This is the ``B``/``C`` node
in ``docs/handoff_calibration_robustness_pipeline.md``'s DAG -- the signal
that's meant to turn recalibration from blind-periodic into event-driven.

**Compares against the last-calibrated reference frame, not the previous
frame.** A classical shot-boundary detector (frame[i] vs frame[i-1],
looking for a one-step spike) was the first thing tried here, against real
SNGS-078 footage (200 real frames, ``data/soccernet/samples/SNGS-078/
img1/``) -- and it doesn't work on this data. Rendering intermediate frames
(not just the sparse before/after samples an earlier session's handoff doc
had checked) showed the claimed "camera cut" around frame ~0-75 is actually
a smooth, continuous camera pan/zoom: the goal frame grows and shifts
gradually across every intermediate frame checked (1, 10, 20, 30, 40, 50,
60, 73), with no discrete jump anywhere. Consecutive-frame difference
scores confirm it: they drift smoothly, never spike. A spike detector has
nothing to spike on.

Comparing each new frame against the frame at last calibration instead
handles both cases with one mechanism: a genuine hard cut still shows up
as an instant jump (crosses threshold in one step, same as a spike
detector would catch); a gradual pan shows up as steadily accumulating
drift that eventually crosses the same threshold. Verified directly on
SNGS-078: with this design and the defaults below, trigger events fire
densely during the two real panning stretches (frames ~1-96 and ~141-191)
and *zero* events fire during the confirmed-stable middle stretch (frames
~96-141) -- exactly the event-driven-not-blind-periodic behaviour this is
for, not assumed to work, checked against real footage.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np

DEFAULT_SIGNATURE_SIZE = (64, 36)
DEFAULT_CHANGE_THRESHOLD = 15.0

# Empirical pixel-score -> real homography-drift (metres) calibration.
# Measured directly, not modeled: for each offset from a real SNGS-078
# reference frame (frame 1), fit a real RF-DETR+RANSAC homography and
# compared it against the reference homography over a fixed probe-pixel
# grid (same technique as is_plausible_homography's own jump check), then
# separately computed this module's pixel change_score for the identical
# frame pair. One clip, one pan direction, one reference frame -- a real
# anchor, not a guess, but not a universal law either; see
# docs/handoff_calibration_robustness_pipeline.md for the full table and
# how it was produced. Notably non-linear (drift grows faster than
# pixel-score at larger offsets), which is why this is a calibration curve
# and not a fixed metres-per-score-unit ratio.
_DRIFT_CALIBRATION_SCORES = [8.30, 10.98, 12.81, 14.82, 18.90, 22.48, 24.24, 25.50]
_DRIFT_CALIBRATION_METRES = [1.33, 1.96, 3.13, 4.16, 7.29, 10.95, 13.87, 15.59]


def pixel_score_for_drift_m(drift_m: float) -> float:
    """Convert a desired drift tolerance (metres) into the corresponding
    :func:`change_score` threshold, via the empirical calibration above --
    lets a caller reason about "how much homography drift can I tolerate
    before recalibrating" instead of an arbitrary pixel-intensity unit.

    Uses linear interpolation between the calibrated points
    (``np.interp``); a request outside the calibrated range (below 1.33m
    or above 15.59m) clamps to the nearest endpoint's score rather than
    extrapolating -- deliberately conservative, since the relationship is
    known to be non-linear and hasn't been measured outside this range."""
    return float(np.interp(drift_m, _DRIFT_CALIBRATION_METRES, _DRIFT_CALIBRATION_SCORES))


def frame_signature(
    image_bgr: np.ndarray, size: Tuple[int, int] = DEFAULT_SIGNATURE_SIZE
) -> np.ndarray:
    """Cheap per-frame fingerprint: downsampled grayscale. ~1.5ms on a
    1920x1080 frame (measured; dominated by ``cv2.resize`` -- the actual
    comparison in :func:`change_score` is negligible), vs. RF-DETR's
    52-102ms -- "cheap enough to run every frame, in parallel with
    rendering, or precomputed for a whole clip at once" was the brief this
    module was built to satisfy, not just an assumption.

    Deliberately whole-frame, not restricted to a scene-specific region
    (e.g. the crowd/stands band, which also works and is less sensitive to
    player motion -- tried directly on SNGS-078 and it's cleaner, but
    assumes a wide shot with a visible crowd band, which a tight replay or
    graphic-overlay frame won't have). Whole-frame downsampling dilutes
    player motion into the average rather than eliminating it, but the
    real signal (a genuine camera framing change) still dominates at the
    thresholds this module defaults to -- confirmed on real footage, not
    just argued.
    """
    small = cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def change_score(signature_a: np.ndarray, signature_b: np.ndarray) -> float:
    """Mean absolute pixel difference between two :func:`frame_signature`
    outputs. Plain MAD, not a histogram/SSIM distance: tried a colour
    (HSV hue+saturation) histogram distance first, on the theory that it'd
    be robust to the exact camera framing -- on real SNGS-078 footage it
    produced barely any signal at all (top-15 scores across the whole
    200-frame clip were all within a factor of ~1.3 of the noise floor),
    because the two camera framings here share a very similar overall
    colour palette (grass/crowd/sky) despite being visually distinct in
    structure. Plain pixel-position MAD is sensitive to exactly the thing
    that actually changes (camera framing/structure), not just colour
    mixture, and is cheaper besides.
    """
    return float(np.abs(signature_a.astype(np.float32) - signature_b.astype(np.float32)).mean())


def detect_change_events(
    frames_bgr: List[np.ndarray],
    threshold: Optional[float] = None,
    expected_drift_m: Optional[float] = None,
    size: Tuple[int, int] = DEFAULT_SIGNATURE_SIZE,
) -> List[int]:
    """Offline/batch: scan a whole clip at once (cheap enough to precompute
    up front, e.g. in parallel with rendering, rather than only computed
    incrementally inside a live per-frame loop -- see this module's
    docstring) and return the indices into ``frames_bgr`` where drift since
    the last event crossed the threshold.

    ``threshold`` (raw pixel-score) and ``expected_drift_m`` (real metres,
    converted via :func:`pixel_score_for_drift_m`) are mutually exclusive
    ways to specify the same underlying value -- pass at most one; with
    neither, defaults to ``DEFAULT_CHANGE_THRESHOLD``.

    Semantics match :class:`SceneChangeDetector` exactly (this is the
    batch form of the same reference-frame-reset logic; use that class
    instead for a live/streaming loop) -- each returned index is where a
    recalibration would be triggered, and the reference resets to that
    frame afterward, so what's measured is drift since the *last trigger*,
    not since frame 0.
    """
    detector = SceneChangeDetector(
        threshold=threshold, expected_drift_m=expected_drift_m, size=size
    )
    events = []
    for i, frame in enumerate(frames_bgr):
        if detector.update(frame) and i > 0:
            events.append(i)
    return events


class SceneChangeDetector:
    """Incremental form of :func:`detect_change_events`, for a live/
    streaming loop: call :meth:`update` once per frame. Wired into
    ``LiveMatchPipeline`` as its recalibration trigger (see
    ``docs/handoff_calibration_robustness_pipeline.md``) -- verifying this
    detector's correctness against real footage came first, deliberately,
    before that integration.
    """

    def __init__(
        self,
        threshold: Optional[float] = None,
        expected_drift_m: Optional[float] = None,
        size: Tuple[int, int] = DEFAULT_SIGNATURE_SIZE,
    ):
        if threshold is not None and expected_drift_m is not None:
            raise ValueError("pass at most one of threshold, expected_drift_m -- not both")
        if expected_drift_m is not None:
            threshold = pixel_score_for_drift_m(expected_drift_m)
        elif threshold is None:
            threshold = DEFAULT_CHANGE_THRESHOLD
        self.threshold = threshold
        self.size = size
        self._reference: np.ndarray = None

    def update(self, image_bgr: np.ndarray) -> bool:
        """Returns ``True`` if this frame has drifted past ``threshold``
        from the reference frame (the frame at construction, or at the
        last frame this returned ``True`` for) -- i.e. "recalibrate now."
        Always ``True`` on the very first call (nothing to compare against
        yet; matches the live pipeline's own existing "always recalibrate
        on frame 0" policy)."""
        sig = frame_signature(image_bgr, size=self.size)
        if self._reference is None:
            self._reference = sig
            return True
        if change_score(sig, self._reference) > self.threshold:
            self._reference = sig
            return True
        return False
