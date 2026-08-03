"""Live/streaming variant of the CV pipeline: process one frame at a time.

The offline pipeline (``pipeline.py``) assumes the whole clip is already
decoded -- in particular, team clustering runs once across every track in
the entire clip. A live feed doesn't have "the whole clip" yet, so three
things change shape here (everything else -- detection, tracking, homography
-- is already per-frame and reused as-is):

1. **Team assignment: bootstrap, then freeze.** Accumulate torso-crop
   embeddings for the first ``team_bootstrap_frames`` frames, run
   ``KMeans(k=2)`` once (same as the offline path), then freeze the two
   cluster centroids. Every track after that point (including one that
   wasn't visible during bootstrap -- entering the frame late, a
   substitution) is assigned by nearest centroid instead of re-clustering.
2. **Velocity smoothing is inherently causal.** This is exactly what
   ``kalman.py``'s ``TrackVelocityEstimator`` already is -- ``velocity.py``
   loops it over a known frame list; this module calls the identical
   ``.update()`` once per frame instead. Same estimator either way.
3. **No fixed frame range for ``BatchArrays``.** Instead of building one
   ``VideoMatch`` over N known frames, ``LiveMatchPipeline`` keeps a rolling
   buffer of recent ``TrackedFrame``s and can emit a ``BatchArrays`` window
   from it on demand via :meth:`recent_batch`.

Goalkeeper flagging runs continuously off a running per-track mean (cheap:
O(tracks) per frame) rather than the offline path's one-shot mean over the
whole clip, so it converges as more frames accumulate rather than being
computed once at the end.
"""

from collections import defaultdict, deque
from typing import Any, DefaultDict, Deque, Dict, List, Optional, Tuple

import numpy as np

from ..data.metrica_match import BatchArrays
from ..data.video_match import TrackedFrame, TrackedPlayer, VideoMatch
from .config import VideoMatchConfig
from .detect import BALL_CLASS_ID, REFEREE_CLASS_ID, detect
from .homography import Homography, foot_point
from .kalman import TrackVelocityEstimator
from .team import TeamEmbedder, torso_crop
from .track import build_tracker


class LiveMatchPipeline:
    """Streaming detect -> track -> team -> homography -> velocity pipeline.

    Call :meth:`process_frame` once per incoming frame, in order. Each call
    returns that frame's :class:`TrackedFrame` and also appends it to an
    internal rolling buffer (see :meth:`recent_batch`).
    """

    def __init__(
        self,
        config: VideoMatchConfig,
        detector_model: Any,
        frame_rate: float = 25.0,
        team_bootstrap_frames: int = 125,
        buffer_size: int = 2500,
        embedder: Optional[TeamEmbedder] = None,
    ):
        self.config = config
        self.model = detector_model
        self.frame_rate = frame_rate
        self.homog = Homography.from_config(config)
        self.tracker = build_tracker(config, frame_rate=frame_rate)
        self.embedder = embedder or TeamEmbedder()
        self.velocity_estimator = TrackVelocityEstimator(
            config.occlusion_gap_frames,
            config.max_player_speed,
            process_noise=config.kalman_process_noise,
            measurement_noise=config.kalman_measurement_noise,
        )

        self.team_bootstrap_frames = team_bootstrap_frames
        self._frames_seen = 0
        self._teams_frozen = False
        self._bootstrap_crops: DefaultDict[int, List[np.ndarray]] = defaultdict(list)
        self._team_centroids: Optional[np.ndarray] = None  # (2, D) once frozen
        self._team_by_track: Dict[int, int] = {}

        self._pitch_x_sum: DefaultDict[int, float] = defaultdict(float)
        self._pitch_x_count: DefaultDict[int, int] = defaultdict(int)
        self._goalkeepers: set = set()
        self._last_seen_frame: Dict[int, int] = {}

        self.buffer: Deque[TrackedFrame] = deque(maxlen=buffer_size)
        self.last_tracked: Optional[Any] = (
            None  # pixel-space sv.Detections from the most recent process_frame call
        )

    def _freeze_teams(self) -> None:
        from sklearn.cluster import KMeans  # type: ignore[import-untyped]

        track_embeddings = {}
        for tid, crops in self._bootstrap_crops.items():
            embeddings = self.embedder.embed(crops)
            if len(embeddings):
                track_embeddings[tid] = embeddings.mean(axis=0)

        if len(track_embeddings) < 2:
            return  # not enough tracks seen yet -- keep bootstrapping

        ids = list(track_embeddings)
        x = np.stack([track_embeddings[tid] for tid in ids])
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(x)
        self._team_centroids = km.cluster_centers_
        self._team_by_track.update(dict(zip(ids, (int(label) for label in km.labels_))))
        self._teams_frozen = True
        self._bootstrap_crops.clear()  # no longer needed once frozen

    def _assign_team(self, track_id: int, crop: np.ndarray) -> int:
        if track_id in self._team_by_track:
            return self._team_by_track[track_id]
        if not self._teams_frozen or self._team_centroids is None:
            return -1  # unresolved -- still bootstrapping
        embedding = self.embedder.embed([crop])
        if not len(embedding):
            return -1
        distances = np.linalg.norm(self._team_centroids - embedding[0], axis=1)
        team_id = int(np.argmin(distances))
        self._team_by_track[track_id] = team_id
        return team_id

    def process_frame(
        self, image_rgb: np.ndarray, frame_id: int, time_s: float
    ) -> TrackedFrame:
        detections = detect(self.model, image_rgb, self.config)
        tracked = self.tracker.update(detections)
        self.last_tracked = (
            tracked  # pixel-space detections, for introspection/visualization
        )

        class_ids: np.ndarray = (
            tracked.class_id if tracked.class_id is not None else np.array([])
        )
        tracker_ids: np.ndarray = (
            tracked.tracker_id if tracked.tracker_id is not None else np.array([])
        )

        if not self._teams_frozen:
            for xyxy, cid, tid in zip(tracked.xyxy, class_ids, tracker_ids):
                if (
                    tid is None
                    or int(tid) < 0
                    or int(cid) in (BALL_CLASS_ID, REFEREE_CLASS_ID)
                ):
                    continue
                if (
                    len(self._bootstrap_crops[int(tid)])
                    < self.config.team_crops_per_track
                ):
                    crop = torso_crop(image_rgb, xyxy)
                    if crop.size:
                        self._bootstrap_crops[int(tid)].append(crop)
            self._frames_seen += 1
            if self._frames_seen >= self.team_bootstrap_frames:
                self._freeze_teams()

        players = []
        ball: Optional[Tuple[float, float]] = None
        for xyxy, cid, tid in zip(tracked.xyxy, class_ids, tracker_ids):
            cid = int(cid)
            if cid == BALL_CLASS_ID:
                px = foot_point(xyxy.reshape(1, 4))
                pt = self.homog.pixel_to_pitch(px)[0]
                ball = (float(pt[0]), float(pt[1]))
                continue
            if cid == REFEREE_CLASS_ID or tid is None or int(tid) < 0:
                continue
            tid = int(tid)

            px = foot_point(xyxy.reshape(1, 4))
            pt = self.homog.pixel_to_pitch(px)[0]
            x, y = float(pt[0]), float(pt[1])

            team_id = self._team_by_track.get(tid, -1)
            if team_id < 0:
                crop = torso_crop(image_rgb, xyxy)
                if crop.size:
                    team_id = self._assign_team(tid, crop)

            prev_frame_id = self._last_seen_frame.get(tid)
            dt = (
                0.0
                if prev_frame_id is None
                else (frame_id - prev_frame_id) / self.frame_rate
            )
            self._last_seen_frame[tid] = frame_id
            vx, vy = self.velocity_estimator.update(tid, frame_id, dt, (x, y))
            vx = 0.0 if np.isnan(vx) else vx
            vy = 0.0 if np.isnan(vy) else vy

            self._pitch_x_sum[tid] += x
            self._pitch_x_count[tid] += 1

            players.append(
                TrackedPlayer(track_id=tid, x=x, y=y, vx=vx, vy=vy, team_id=team_id)
            )

        self._update_goalkeepers()
        for p in players:
            p.is_gk = p.track_id in self._goalkeepers

        frame = TrackedFrame(
            frame_id=frame_id, time_s=time_s, players=players, ball=ball
        )
        self.buffer.append(frame)
        return frame

    def _update_goalkeepers(self) -> None:
        mean_x = {
            tid: self._pitch_x_sum[tid] / self._pitch_x_count[tid]
            for tid in self._pitch_x_sum
            if tid in self._team_by_track
        }
        goalkeepers = set()
        for team in set(self._team_by_track.values()):
            members = [
                tid
                for tid, t in self._team_by_track.items()
                if t == team and tid in mean_x
            ]
            if members:
                goalkeepers.add(max(members, key=lambda tid: abs(mean_x[tid])))
        self._goalkeepers = goalkeepers

    def recent_batch(self, last_n_frames: Optional[int] = None) -> BatchArrays:
        """``BatchArrays`` over the rolling buffer (or its last N frames)."""
        frames = list(self.buffer)
        if last_n_frames is not None:
            frames = frames[-last_n_frames:]
        return VideoMatch(
            frames, pitch_dimen=self.config.pitch_dimensions
        ).to_batch_arrays()
