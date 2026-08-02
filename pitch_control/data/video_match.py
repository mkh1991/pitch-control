"""In-library loader for a match reconstructed from video via the CV pipeline.

This is the second producer of the same contract ``MetricaMatch`` produces
(:class:`~pitch_control.data.metrica_match.BatchArrays`): once a ``VideoMatch``
emits it, the verified pitch-control model, batched kernels, video renderer, and
live player all work unchanged on real footage instead of just Metrica sample
data. See ``docs/handoff_cv_object_detection.md`` for the full pipeline this
feeds into.

This module currently defines only the data contract and assembly logic
(``VideoMatch.to_batch_arrays``), proven with :meth:`VideoMatch.demo`'s
hand-placed frames. ``pitch_control/cv/`` (detection, tracking, team
assignment, homography) is what will eventually populate a real
``VideoMatch``'s frame list from footage.

Unlike Metrica's fixed jersey-numbered roster (known upfront, present in every
frame), video tracks appear and disappear -- occlusion, entering/leaving frame,
ID switches -- so player "slots" in the resulting ``BatchArrays`` are assigned
per distinct ``track_id`` seen across the requested frame range, not a fixed
roster known ahead of time.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from ..core import PlayerPhysics
from .metrica_match import BatchArrays


@dataclass
class TrackedPlayer:
    """One player's resolved state in one frame, in pitch metres.

    ``team_id`` follows the ``BatchArrays`` convention: 0=home, 1=away,
    -1=unassigned. A track with -1 here is not treated as absent by
    :meth:`VideoMatch.to_batch_arrays` (it still occupies its slot) --
    team assignment should resolve every present track to 0/1 before
    assembly; -1 is for a track that genuinely hasn't been resolved yet.
    """

    track_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    team_id: int = -1
    is_gk: bool = False


@dataclass
class TrackedFrame:
    """One video frame's worth of resolved tracks, already in pitch metres."""

    frame_id: int
    time_s: float
    players: List[TrackedPlayer] = field(default_factory=list)
    ball: Optional[Tuple[float, float]] = None  # None -> ball not visible this frame
    period: int = 1


class VideoMatch:
    """A match reconstructed from video, exposing the same contract as MetricaMatch."""

    def __init__(
        self,
        frames: List[TrackedFrame],
        pitch_dimen: Tuple[float, float],
        physics: Optional[PlayerPhysics] = None,
    ):
        if not frames:
            raise ValueError("VideoMatch needs at least one frame")
        self.frames_list = frames
        # No silent default: the filmed pitch's real dimensions (90-120m x
        # 45-90m by law) must be supplied explicitly by the caller, not assumed.
        self.pitch_dimen = pitch_dimen
        # Canonical Spearman physics (uniform), matching MetricaMatch's default.
        self.physics = physics or PlayerPhysics(max_speed=5.0, reaction_time=0.7)

    @property
    def frame_ids(self) -> np.ndarray:
        return np.array([f.frame_id for f in self.frames_list])

    def to_batch_arrays(
        self, start: Optional[int] = None, end: Optional[int] = None, step: int = 1
    ) -> BatchArrays:
        """Vectorised, kernel-ready arrays for a frame range.

        Builds the player-slot assignment (distinct ``track_id``s seen in the
        selected range, in first-seen order) then fills per-frame arrays,
        marking any slot not present in a given frame ``team_ids=-1`` (absent)
        exactly like :meth:`MetricaMatch.to_batch_arrays` does for NaN rows.
        """
        frames = self.frames_list
        ids_all = np.array([f.frame_id for f in frames])
        sel = np.ones(len(ids_all), dtype=bool)
        if start is not None:
            sel &= ids_all >= start
        if end is not None:
            sel &= ids_all <= end
        rows = np.flatnonzero(sel)[::step]
        sub = [frames[i] for i in rows]

        track_ids: List[int] = []
        seen = set()
        for fr in sub:
            for p in fr.players:
                if p.track_id not in seen:
                    seen.add(p.track_id)
                    track_ids.append(p.track_id)
        n_players = len(track_ids)
        slot = {tid: i for i, tid in enumerate(track_ids)}

        n_frames = len(sub)
        positions = np.zeros((n_frames, n_players, 2))
        velocities = np.zeros((n_frames, n_players, 2))
        team_ids = np.full((n_frames, n_players), -1, dtype=np.int32)
        is_gk = np.zeros((n_frames, n_players), dtype=np.int32)
        ball = np.full((n_frames, 2), np.nan)
        times = np.zeros(n_frames)
        periods = np.ones(n_frames, dtype=np.int32)

        for r, fr in enumerate(sub):
            times[r] = fr.time_s
            periods[r] = fr.period
            if fr.ball is not None:
                ball[r] = fr.ball
            for p in fr.players:
                c = slot[p.track_id]
                positions[r, c] = (p.x, p.y)
                velocities[r, c] = (p.vx, p.vy)
                team_ids[r, c] = p.team_id
                is_gk[r, c] = int(p.is_gk)

        ph = self.physics
        max_speeds = np.full((n_frames, n_players), ph.max_speed)
        accelerations = np.full((n_frames, n_players), ph.acceleration)
        reaction_times = np.full((n_frames, n_players), ph.reaction_time)

        # No event stream from CV -- possession stays unknown here. A
        # nearest-player-to-ball proxy is layered on once the ball path lands
        # (see docs/handoff_cv_object_detection.md); att_def_ids() already
        # falls back to default_home_attacking when possession is -1.
        possession = np.full(n_frames, -1, dtype=np.int8)
        home_score = np.zeros(n_frames, dtype=np.int32)
        away_score = np.zeros(n_frames, dtype=np.int32)

        return BatchArrays(
            frame_ids=ids_all[rows],
            positions=positions,
            velocities=velocities,
            max_speeds=max_speeds,
            accelerations=accelerations,
            reaction_times=reaction_times,
            team_ids=team_ids,
            is_gk=is_gk,
            ball=ball,
            possession=possession,
            jersey_numbers=np.array(track_ids, dtype=np.int32),
            times=times,
            periods=periods,
            home_score=home_score,
            away_score=away_score,
        )

    @classmethod
    def demo(cls) -> "VideoMatch":
        """Three hand-placed frames proving the ``BatchArrays`` contract.

        No detection/tracking/homography involved -- this exists purely to
        confirm a ``VideoMatch`` plays in ``MatchPlayer``/``render_match_video``
        before any CV model enters the pipeline (milestone-1 step 1 in
        ``docs/handoff_cv_object_detection.md``).
        """
        frames = []
        for i in range(3):
            frames.append(
                TrackedFrame(
                    frame_id=i,
                    time_s=i * 0.1,
                    period=1,
                    ball=(i * 0.5, 0.0),
                    players=[
                        TrackedPlayer(
                            track_id=1, x=-45.0, y=0.0, team_id=0, is_gk=True
                        ),
                        TrackedPlayer(
                            track_id=2, x=-8.0 + i, y=4.0, vx=10.0, team_id=0
                        ),
                        TrackedPlayer(track_id=3, x=45.0, y=0.0, team_id=1, is_gk=True),
                        TrackedPlayer(
                            track_id=4, x=8.0 - i, y=-4.0, vx=-10.0, team_id=1
                        ),
                    ],
                )
            )
        return cls(frames, pitch_dimen=(105.0, 68.0))
