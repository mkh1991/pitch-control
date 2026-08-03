"""Tests for the causal Kalman filter primitives directly (velocity.py and
live.py both build on these) -- synthetic tracks only.
"""

import numpy as np

from pitch_control.cv.kalman import ConstantVelocityKalmanFilter, TrackVelocityEstimator

DT = 1.0 / 25.0


def test_kalman_filter_converges_toward_constant_velocity():
    kf = ConstantVelocityKalmanFilter((0.0, 0.0))
    speed = 3.0
    for i in range(1, 60):
        kf.predict(DT)
        kf.update((speed * i * DT, 0.0))
    vx, vy = kf.velocity
    assert abs(vx - speed) < 0.05
    assert abs(vy) < 0.05


def test_estimator_first_observation_is_nan():
    est = TrackVelocityEstimator(occlusion_gap_frames=5, max_speed=12.0)
    vx, vy = est.update(track_id=1, frame_id=0, dt=0.0, position=(0.0, 0.0))
    assert np.isnan(vx) and np.isnan(vy)


def test_estimator_long_gap_resets_track():
    est = TrackVelocityEstimator(occlusion_gap_frames=3, max_speed=12.0)
    est.update(track_id=1, frame_id=0, dt=0.0, position=(0.0, 0.0))
    est.update(track_id=1, frame_id=1, dt=DT, position=(3.0 * DT, 0.0))
    # Gap of 10 missing frames > occlusion_gap_frames=3 -> filter resets.
    vx, vy = est.update(track_id=1, frame_id=12, dt=DT * 11, position=(500.0, 0.0))
    assert np.isnan(vx) and np.isnan(vy)


def test_estimator_skip_coasts_within_gap_budget():
    est = TrackVelocityEstimator(occlusion_gap_frames=5, max_speed=12.0)
    est.update(track_id=1, frame_id=0, dt=0.0, position=(0.0, 0.0))
    for i in range(1, 10):
        est.update(track_id=1, frame_id=i, dt=DT, position=(3.0 * i * DT, 0.0))
    # Track goes missing for 2 frames (within the gap budget) -- coast.
    result = est.skip(track_id=1, frame_id=11, dt=DT)
    assert result is not None
    vx, _ = result
    assert vx > 0


def test_estimator_skip_drops_after_long_gap():
    est = TrackVelocityEstimator(occlusion_gap_frames=2, max_speed=12.0)
    est.update(track_id=1, frame_id=0, dt=0.0, position=(0.0, 0.0))
    est.update(track_id=1, frame_id=1, dt=DT, position=(3.0 * DT, 0.0))
    # Missing for well beyond the gap budget -- filter should be dropped.
    result = est.skip(track_id=1, frame_id=20, dt=DT * 19)
    assert result is None
    # And the track no longer exists internally -- a fresh observation now
    # starts a brand new filter (NaN velocity), not a stale coasted one.
    vx, vy = est.update(track_id=1, frame_id=21, dt=DT, position=(1000.0, 1000.0))
    assert np.isnan(vx) and np.isnan(vy)
