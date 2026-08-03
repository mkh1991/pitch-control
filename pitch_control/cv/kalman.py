"""Causal constant-velocity Kalman filter for per-track position/velocity.

Replaces the previous Savitzky-Golay approach in ``velocity.py``. Savitzky-
Golay is a *symmetric* filter -- smoothing frame t needs samples from both
before AND after t, which only exists once a whole clip has already been
decoded. A causal Kalman filter estimates using only past+current
observations, so the exact same estimator serves both the offline pipeline
(loop it over a known frame list) and a live pipeline (feed it one frame at
a time) -- one implementation instead of two.

It also handles the occlusion-gap/outlier problems ``_calc_velocities``
needed separate logic for: a short gap is bridged for free by predicting
forward with no measurement update ("coasting" on the motion model) instead
of interpolating positions, and an implausible measurement (see
``VideoMatchConfig.max_player_speed``) is rejected outright rather than
smoothed over, so one bad detection can't corrupt the velocity estimate.
"""

from typing import Optional, Tuple

import numpy as np


class ConstantVelocityKalmanFilter:
    """Tracks one point's ``[x, y, vx, vy]`` state in pitch metres."""

    def __init__(
        self,
        position: Tuple[float, float],
        process_noise: float = 1.0,
        measurement_noise: float = 0.3,
        initial_velocity_variance: float = 25.0,
    ):
        self.state = np.array([position[0], position[1], 0.0, 0.0])
        self.P = np.diag(
            [
                measurement_noise,
                measurement_noise,
                initial_velocity_variance,
                initial_velocity_variance,
            ]
        )
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

    def predict(self, dt: float) -> np.ndarray:
        """Advance the state by ``dt`` seconds with no new observation."""
        f = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        q = self.process_noise
        # Standard discrete white-noise-acceleration process covariance.
        qmat = q * np.array(
            [
                [dt**4 / 4, 0, dt**3 / 2, 0],
                [0, dt**4 / 4, 0, dt**3 / 2],
                [dt**3 / 2, 0, dt**2, 0],
                [0, dt**3 / 2, 0, dt**2],
            ]
        )
        self.state = f @ self.state
        self.P = f @ self.P @ f.T + qmat
        return self.state.copy()

    def update(self, measurement: Tuple[float, float]) -> None:
        """Correct the (already-predicted) state with an observed position."""
        h = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        r = np.eye(2) * self.measurement_noise
        innovation = np.array(measurement) - h @ self.state
        s = h @ self.P @ h.T + r
        k = self.P @ h.T @ np.linalg.inv(s)
        self.state = self.state + k @ innovation
        self.P = (np.eye(4) - k @ h) @ self.P

    @property
    def position(self) -> np.ndarray:
        return self.state[:2]

    @property
    def velocity(self) -> np.ndarray:
        return self.state[2:]


class TrackVelocityEstimator:
    """One Kalman filter per track, with gap-coasting and speed-gating.

    Shared by both the offline (``velocity.py``) and live pipelines: call
    :meth:`update` once per frame per track, in increasing ``frame_id``
    order, whenever that track has an observed position; call
    :meth:`skip` for tracks with no observation this frame (occlusion) so
    every track's filter stays advanced to the current frame.
    """

    def __init__(
        self,
        occlusion_gap_frames: int,
        max_speed: float,
        process_noise: float = 1.0,
        measurement_noise: float = 0.3,
    ):
        self.occlusion_gap_frames = occlusion_gap_frames
        self.max_speed = max_speed
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self._filters: dict = {}
        self._last_frame_id: dict = {}

    def _gap_too_long(self, track_id: int, frame_id: int) -> bool:
        last = self._last_frame_id.get(track_id)
        return last is not None and (frame_id - last - 1) > self.occlusion_gap_frames

    def update(
        self, track_id: int, frame_id: int, dt: float, position: Tuple[float, float]
    ) -> Tuple[float, float]:
        """Observed ``position`` this frame for ``track_id`` -> smoothed
        ``(vx, vy)``. ``dt`` is the elapsed time since that track's last
        observation (real elapsed time for the offline path, ``1/frame_rate``
        for live). Returns ``(nan, nan)`` when starting a fresh filter (first
        observation ever, or after a gap too long to bridge) -- there's no
        prior state to estimate a velocity from yet, matching the same
        NaN-then-caller-decides-0.0 convention used throughout this codebase.
        """
        if track_id not in self._filters or self._gap_too_long(track_id, frame_id):
            self._filters[track_id] = ConstantVelocityKalmanFilter(
                position,
                process_noise=self.process_noise,
                measurement_noise=self.measurement_noise,
            )
            self._last_frame_id[track_id] = frame_id
            return (float("nan"), float("nan"))

        kf = self._filters[track_id]
        predicted = kf.predict(dt)

        implied_speed = (
            float(np.linalg.norm(np.array(position) - predicted[:2]) / dt)
            if dt > 0
            else 0.0
        )
        if implied_speed <= self.max_speed:
            kf.update(position)
        # else: reject the measurement outright (implausible jump) -- keep the
        # predicted state as this frame's estimate rather than corrupting the
        # filter with a bad detection. Unlike the old savgol approach this
        # still yields a (coasted) velocity for the frame instead of a hole.

        self._last_frame_id[track_id] = frame_id
        vx, vy = kf.velocity
        return (float(vx), float(vy))

    def skip(
        self, track_id: int, frame_id: int, dt: float
    ) -> Optional[Tuple[float, float]]:
        """No observation for ``track_id`` this frame -- coast the prediction
        forward if within the occlusion-gap budget; drop the filter (return
        ``None``) once a gap has run too long, so the next real observation
        starts a fresh filter rather than trusting a stale coast."""
        if track_id not in self._filters:
            return None
        if self._gap_too_long(track_id, frame_id):
            del self._filters[track_id]
            del self._last_frame_id[track_id]
            return None
        kf = self._filters[track_id]
        kf.predict(dt)
        self._last_frame_id[track_id] = frame_id
        vx, vy = kf.velocity
        return (float(vx), float(vy))
