"""Orchestrates detect -> track -> team assignment -> homography -> velocities
into a :class:`~pitch_control.data.video_match.VideoMatch`.

Stage order matches the milestone-1 plan: detection and tracking happen in
pixel space; team clustering happens once across the whole clip's tracks
(crops, not positions); homography converts to pitch metres; goalkeeper
flagging needs those metre positions, so it comes after; velocity smoothing
is the last step, right before the caller builds ``BatchArrays``.

Referees are excluded from the player roster entirely (not tracked as
players, not part of team clustering) -- they don't participate in pitch
control, and mixing them into the team-clustering step would just add noise.
"""

from collections import defaultdict
from typing import Any, DefaultDict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..data.video_match import TrackedFrame, TrackedPlayer, VideoMatch
from .config import VideoMatchConfig
from .detect import BALL_CLASS_ID, REFEREE_CLASS_ID, detect
from .homography import Homography, foot_point
from .team import TeamEmbedder, assign_teams, flag_goalkeepers, torso_crop
from .track import build_tracker
from .velocity import compute_velocities


def run_pipeline(
    frame_paths: Sequence[str],
    frame_ids: Sequence[int],
    times_s: Sequence[float],
    detector_model: Any,
    config: VideoMatchConfig,
    frame_rate: float = 25.0,
    embedder: Optional[TeamEmbedder] = None,
) -> VideoMatch:
    """Run the full CV pipeline over an ordered sequence of frames from one clip."""
    homog = Homography.from_config(config)
    tracker = build_tracker(config, frame_rate=frame_rate)
    embedder = embedder or TeamEmbedder()

    images: List[np.ndarray] = []
    tracked_per_frame = []
    for path in frame_paths:
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            raise FileNotFoundError(f"could not read frame: {path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        images.append(img_rgb)
        detections = detect(detector_model, img_rgb, config)
        tracked_per_frame.append(tracker.update(detections))

    # Team clustering: a handful of well-spaced torso crops per track, mean-
    # pooled, clustered once across the whole clip -- never per-frame.
    crops_by_track: DefaultDict[int, List[np.ndarray]] = defaultdict(list)
    for img, dets in zip(images, tracked_per_frame):
        class_ids: np.ndarray = (
            dets.class_id if dets.class_id is not None else np.array([])
        )
        tracker_ids: np.ndarray = (
            dets.tracker_id if dets.tracker_id is not None else np.array([])
        )
        for xyxy, cid, tid in zip(dets.xyxy, class_ids, tracker_ids):
            if (
                tid is None
                or int(tid) < 0
                or int(cid) in (BALL_CLASS_ID, REFEREE_CLASS_ID)
            ):
                continue
            if len(crops_by_track[int(tid)]) >= config.team_crops_per_track:
                continue
            crop = torso_crop(img, xyxy)
            if crop.size:
                crops_by_track[int(tid)].append(crop)

    track_embeddings = {}
    for tid, crops in crops_by_track.items():
        embeddings = embedder.embed(crops)
        if len(embeddings):
            track_embeddings[tid] = embeddings.mean(axis=0)
    team_by_track = assign_teams(track_embeddings)

    # Homography + assemble TrackedFrame list; referees excluded from the
    # player roster entirely (they aren't part of pitch control).
    frames_out = []
    pitch_x_samples: DefaultDict[int, List[float]] = defaultdict(list)
    for frame_id, time_s, dets in zip(frame_ids, times_s, tracked_per_frame):
        players = []
        ball: Optional[Tuple[float, float]] = None
        frame_class_ids: np.ndarray = (
            dets.class_id if dets.class_id is not None else np.array([])
        )
        frame_tracker_ids: np.ndarray = (
            dets.tracker_id if dets.tracker_id is not None else np.array([])
        )
        for xyxy, cid, tid in zip(dets.xyxy, frame_class_ids, frame_tracker_ids):
            cid = int(cid)
            if cid == BALL_CLASS_ID:
                px = foot_point(xyxy.reshape(1, 4))
                pt = homog.pixel_to_pitch(px)[0]
                ball = (float(pt[0]), float(pt[1]))
                continue
            if cid == REFEREE_CLASS_ID or tid is None or int(tid) < 0:
                continue
            tid = int(tid)
            px = foot_point(xyxy.reshape(1, 4))
            pt = homog.pixel_to_pitch(px)[0]
            team_id = team_by_track.get(tid, -1)
            players.append(
                TrackedPlayer(
                    track_id=tid, x=float(pt[0]), y=float(pt[1]), team_id=team_id
                )
            )
            pitch_x_samples[tid].append(float(pt[0]))
        frames_out.append(
            TrackedFrame(frame_id=frame_id, time_s=time_s, players=players, ball=ball)
        )

    mean_pitch_x = {tid: float(np.mean(xs)) for tid, xs in pitch_x_samples.items()}
    goalkeepers = flag_goalkeepers(mean_pitch_x, team_by_track)
    for fr in frames_out:
        for p in fr.players:
            p.is_gk = p.track_id in goalkeepers

    compute_velocities(frames_out, config)

    return VideoMatch(frames_out, pitch_dimen=config.pitch_dimensions)
