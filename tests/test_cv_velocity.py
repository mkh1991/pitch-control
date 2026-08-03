"""Tests for velocity smoothing on tracked-video data. Synthetic tracks only --
no footage/detector/model needed, following the pattern in
``tests/test_cv_homography.py``/``tests/test_cv_track.py``.
"""

import numpy as np
import pytest

from pitch_control.cv.config import SOCCERNET_TEMPLATE_PITCH_DIMEN, VideoMatchConfig
from pitch_control.cv.velocity import compute_track_velocities, compute_velocities
from pitch_control.data.video_match import TrackedFrame, TrackedPlayer

FPS = 25.0
DT = 1.0 / FPS


def _config(**overrides):
    defaults = dict(
        pitch_dimensions=SOCCERNET_TEMPLATE_PITCH_DIMEN,
        homography_points=[
            ((float(i), float(i)), (float(i), float(i))) for i in range(4)
        ],
    )
    defaults.update(overrides)
    return VideoMatchConfig(**defaults)


def _constant_velocity_track(n, speed_x=3.0, start_frame=0):
    """n samples, one per frame, moving at a constant speed_x m/s in x."""
    frame_ids = np.arange(start_frame, start_frame + n)
    times_s = frame_ids * DT
    x = speed_x * (frame_ids - start_frame) * DT
    y = np.zeros(n)
    positions = np.stack([x, y], axis=1)
    return frame_ids, times_s, positions


def test_constant_velocity_track_is_recovered():
    frame_ids, times_s, positions = _constant_velocity_track(30, speed_x=3.0)
    config = _config()
    vel = compute_track_velocities(frame_ids, times_s, positions, config)

    # Only the very first sample is undetermined (no prior state yet). Unlike
    # a fixed-width smoothing window, a Kalman filter with real (nonzero)
    # process noise never fully "locks on" to a constant value in finite
    # time -- it keeps a little responsiveness in reserve to track genuine
    # acceleration -- so convergence is asymptotic, not exact. It should be
    # closely converged by the last few samples of a 30-sample run, though.
    assert np.isnan(vel[0, 0])
    assert not np.any(np.isnan(vel[1:]))
    tail = vel[-5:]
    assert np.allclose(tail[:, 0], 3.0, atol=0.1)
    assert np.allclose(tail[:, 1], 0.0, atol=0.1)


def test_speed_spike_is_rejected_not_smoothed_over():
    frame_ids, times_s, positions = _constant_velocity_track(30, speed_x=3.0)
    config = _config(max_player_speed=12.0)

    # Inject one implausible spike: a huge jump for a single frame that implies
    # >100 m/s, then position resumes the original constant-velocity path.
    spiked = positions.copy()
    spiked[15] += np.array([50.0, 0.0])

    vel_clean = compute_track_velocities(frame_ids, times_s, positions, config)
    vel_spiked = compute_track_velocities(frame_ids, times_s, spiked, config)

    # The measurement gate rejects the spike outright (implied speed far
    # exceeds max_player_speed), so it never enters the filter -- unlike a
    # symmetric smoothing window, a single bad frame shouldn't leak into
    # neighbouring estimates at all, let alone all the way to the ends.
    assert np.allclose(vel_spiked[0], vel_clean[0], atol=0.1, equal_nan=True)
    assert np.allclose(vel_spiked[-5:], vel_clean[-5:], atol=0.1)

    raw_speed_at_spike = np.linalg.norm(spiked[15] - positions[14]) / DT
    assert raw_speed_at_spike > config.max_player_speed


def test_short_gap_is_bridged_via_coasting():
    config = _config(occlusion_gap_frames=5)
    frame_ids = np.array([0, 1, 2, 3, 4, 10, 11, 12, 13, 14])  # gap of 5 missing frames
    times_s = frame_ids * DT
    x = frame_ids * DT * 3.0  # constant 3 m/s throughout, including across the gap
    y = np.zeros(len(frame_ids))
    positions = np.stack([x, y], axis=1)

    vel = compute_track_velocities(frame_ids, times_s, positions, config)

    # A short-enough gap predicts straight through it (the Kalman filter's
    # own dt-scaled predict step, not a separate interpolation pass) rather
    # than resetting -- only the very first sample overall is NaN.
    assert np.isnan(vel[0, 0])
    assert not np.any(np.isnan(vel[1:, 0]))
    assert np.allclose(vel[-3:, 0], 3.0, atol=0.5)


def test_long_gap_is_not_bridged_and_resets_the_filter():
    config = _config(occlusion_gap_frames=3)
    frame_ids = np.array([0, 1, 2, 3, 20, 21, 22, 23])  # gap of 16 missing frames
    times_s = frame_ids * DT
    x = np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0])
    y = np.zeros(len(frame_ids))
    positions = np.stack([x, y], axis=1)

    vel = compute_track_velocities(frame_ids, times_s, positions, config)

    # A gap longer than occlusion_gap_frames resets the filter -- both the
    # very first sample and the first sample after the reset (index 4) have
    # no prior state to estimate a velocity from, so both are NaN.
    assert np.isnan(vel[0, 0])
    assert np.isnan(vel[4, 0])


def test_two_sample_track_does_not_crash():
    # Kalman filters have no minimum-length requirement (unlike a fixed-width
    # smoothing window) -- even the shortest possible track should just work.
    frame_ids = np.array([0, 1])
    times_s = frame_ids * DT
    positions = np.array([[0.0, 0.0], [3.0 * DT, 0.0]])

    vel = compute_track_velocities(frame_ids, times_s, positions, _config())

    assert vel.shape == (2, 2)
    assert np.isnan(vel[0, 0])
    assert not np.isnan(vel[1, 0])
    assert vel[1, 0] > 0  # right direction, at least -- 2 samples isn't enough to converge exactly


def test_compute_velocities_mutates_tracked_players_in_place():
    config = _config()
    n = 10
    frames = []
    for i in range(n):
        frames.append(
            TrackedFrame(
                frame_id=i,
                time_s=i * DT,
                players=[
                    TrackedPlayer(track_id=1, x=2.0 * i * DT, y=0.0, team_id=0),
                ],
            )
        )
    compute_velocities(frames, config)

    for fr in frames:
        assert len(fr.players) == 1
        p = fr.players[0]
        assert isinstance(p.vx, float)
        assert not np.isnan(p.vx)  # NaN must have been resolved to 0.0

    # Convergence is asymptotic (see test_constant_velocity_track_is_recovered)
    # -- with only 10 samples total this hasn't fully converged yet, but it
    # should be monotonically approaching the true 2.0 m/s.
    vx_values = [fr.players[0].vx for fr in frames]
    assert vx_values[-1] > vx_values[-2] > vx_values[-3]
    assert vx_values[-1] == pytest.approx(2.0, abs=0.3)
