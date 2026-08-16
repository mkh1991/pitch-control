"""Configuration for the video -> BatchArrays CV pipeline.

Mirrors the ``ModelConfig``/``SpearmanConfig`` pattern in ``pitch_control/models/``:
a plain dataclass of tunables, nothing hardcoded in the pipeline stages
themselves. See ``docs/handoff_cv_object_detection.md`` and the "Key
parametrization decisions" section of the milestone-1 plan for why each of
these exists and what it trades off.

The pitch-control model itself only resolves ~1m of spatial detail (default
grid ``(105, 68)``, ``SpearmanConfig.sigma`` ~0.45m of blur), so these defaults
are chosen for "metre-level accuracy at low compute," not maximal precision.
"""

from dataclasses import dataclass
from typing import List, Tuple

# SoccerNet's calibration challenge annotations are defined against this
# standard-size template pitch. This is only ever a documented, explicit
# fallback a caller opts into -- VideoMatchConfig.pitch_dimensions has no
# class-level default, so no pipeline stage can silently assume it.
SOCCERNET_TEMPLATE_PITCH_DIMEN: Tuple[float, float] = (105.0, 68.0)


@dataclass
class VideoMatchConfig:
    """Tunables for the detect -> track -> team -> homography -> velocity pipeline.

    ``pitch_dimensions`` and ``homography_points`` have no default: both are
    specific to the filmed venue/camera and must be supplied explicitly by the
    caller (see ``SOCCERNET_TEMPLATE_PITCH_DIMEN`` for the one documented
    fallback, when a dataset doesn't supply real per-venue dimensions).
    """

    # --- required, clip-specific (no sensible universal default) --- #
    pitch_dimensions: Tuple[float, float]  # (length, width) in metres
    homography_points: List[Tuple[Tuple[float, float], Tuple[float, float]]]
    # ^ [(pixel_xy, pitch_metres_xy), ...] correspondences, >=4, spanning both
    # visible pitch halves. One-time calibration for a fixed/near-static clip.

    # --- detection cadence & confidence --- #
    # Kinematically justified, not just a convenience knob: the binding
    # constraint is the BALL's discontinuous kick-moment velocity changes
    # (ball_speed_gate=40 m/s), not player top speed -- a sparser cadence
    # tuned only to player motion (constant-velocity extrapolation error
    # stays under the model's own ~0.45-1m sigma out to ~10-14 frames/25fps,
    # see docs/handoff_simpler_homography.md's live-pipeline discussion)
    # would let ball tracking lag badly right after a kick. Default of 1
    # (every frame) is the safe, unchanged baseline; 2 is a defensible,
    # verified-conservative choice for both classes together, since one
    # detector call returns all classes from the same forward pass.
    detect_every_n_frames: int = 1
    detect_batch_size: int = 8  # offline pipeline only -- see pipeline.py::run_pipeline
    player_confidence_threshold: float = 0.3
    ball_confidence_threshold: float = 0.15  # lower: the ball is tiny/blurry

    # --- physics-based gating --- #
    ball_speed_gate: float = 40.0  # m/s; reject frame-to-frame ball jumps above this
    max_player_speed: float = 12.0  # m/s; mirrors _calc_velocities' maxspeed clip

    # --- tracking / occlusion --- #
    occlusion_gap_frames: int = 10  # <=N missed frames: interpolate; >N: mark absent

    # --- velocity smoothing (causal constant-velocity Kalman filter, see
    # kalman.py -- causal so the same estimator works for both the offline
    # and live pipelines, unlike a symmetric Savitzky-Golay window) --- #
    kalman_process_noise: float = (
        1.0  # higher: trusts new measurements more over the motion model
    )
    kalman_measurement_noise: float = (
        0.3  # expected position-measurement noise, in metres
    )

    # --- team assignment --- #
    team_crops_per_track: int = (
        5  # well-spaced crops per track, mean-pooled before KMeans
    )

    def __post_init__(self) -> None:
        if len(self.homography_points) < 4:
            raise ValueError(
                "homography_points needs >=4 correspondences, got "
                f"{len(self.homography_points)}"
            )
