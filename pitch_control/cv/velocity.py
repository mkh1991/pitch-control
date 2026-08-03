"""Per-track velocity smoothing for the CV pipeline.

Uses a causal constant-velocity Kalman filter (``kalman.py``) rather than the
Savitzky-Golay approach ``_calc_velocities`` in ``metrica_match.py`` uses for
Metrica data. SavGol is a *symmetric* filter -- it needs samples from both
before and after the point being smoothed, which only exists once a whole
clip has already been decoded. A causal filter estimates using only
past+current observations, so this same implementation serves both the
offline pipeline (loop it over a known frame list, as ``compute_velocities``
below does) and a live pipeline (feed it one frame at a time, as
``pitch_control/cv/live.py`` does) -- one estimator instead of two.

It also folds in what used to be separate segment-splitting/interpolation
logic: a short occlusion gap is bridged for free by predicting forward with
no measurement update ("coasting"), and an implausible measurement (see
``VideoMatchConfig.max_player_speed``) is rejected outright rather than
smoothed over.
"""

from collections import defaultdict
from typing import DefaultDict, List, Tuple

import numpy as np

from ..data.video_match import TrackedFrame, TrackedPlayer
from .config import VideoMatchConfig
from .kalman import TrackVelocityEstimator


def compute_track_velocities(
    frame_ids: np.ndarray,
    times_s: np.ndarray,
    positions: np.ndarray,
    config: VideoMatchConfig,
) -> np.ndarray:
    """Smoothed ``(vx, vy)`` for one track's samples, aligned to ``frame_ids``.

    ``frame_ids``, ``times_s`` are ``(N,)``, ``positions`` is ``(N, 2)`` pitch
    metres -- one row per frame the track was actually observed in, already
    sorted ascending by ``frame_id`` (frame_ids may have gaps: a missing
    frame_id means the track was absent/occluded that frame). Returns
    ``(N, 2)``; the first sample of the track (or of a new segment after a gap
    too long to bridge) is NaN -- callers decide the NaN -> 0.0 fallback,
    matching how ``MetricaMatch`` leaves that to its own consumers.
    """
    frame_ids = np.asarray(frame_ids)
    times_s = np.asarray(times_s, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    n = len(frame_ids)
    velocities = np.full((n, 2), np.nan)
    if n == 0:
        return velocities

    estimator = TrackVelocityEstimator(
        config.occlusion_gap_frames,
        config.max_player_speed,
        process_noise=config.kalman_process_noise,
        measurement_noise=config.kalman_measurement_noise,
    )
    track_id = 0  # single track per call; id is arbitrary/local to this estimator
    prev_time = times_s[0]
    for i in range(n):
        dt = float(times_s[i] - prev_time) if i > 0 else 0.0
        vx, vy = estimator.update(track_id, int(frame_ids[i]), dt, tuple(positions[i]))
        velocities[i] = (vx, vy)
        prev_time = times_s[i]
    return velocities


def compute_velocities(frames: List[TrackedFrame], config: VideoMatchConfig) -> None:
    """Smooth velocities for every track across a frame list, in place.

    Operates on the whole ``VideoMatch`` frame list rather than one caller-
    supplied track at a time: ``TrackedPlayer.vx``/``vy`` default to 0.0 and
    are otherwise unset, so mutating them in place here is the natural fit
    for ``video_match.py`` to call once, right after tracking and homography,
    before ``to_batch_arrays``.
    """
    samples_by_track: DefaultDict[int, List[Tuple[int, float]]] = defaultdict(list)
    players_by_track: DefaultDict[int, List[TrackedPlayer]] = defaultdict(list)
    for fr in frames:
        for p in fr.players:
            samples_by_track[p.track_id].append((fr.frame_id, fr.time_s))
            players_by_track[p.track_id].append(p)

    for track_id, samples in samples_by_track.items():
        frame_ids = np.array([s[0] for s in samples])
        times_s = np.array([s[1] for s in samples], dtype=np.float64)
        players = players_by_track[track_id]
        positions = np.array([[pl.x, pl.y] for pl in players], dtype=np.float64)
        velocities = compute_track_velocities(frame_ids, times_s, positions, config)
        for player, (vx, vy) in zip(players, velocities):
            player.vx = 0.0 if np.isnan(vx) else float(vx)
            player.vy = 0.0 if np.isnan(vy) else float(vy)
