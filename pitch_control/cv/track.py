"""Multi-object tracking: per-frame detections -> stable track IDs.

Wraps ``trackers.ByteTrackTracker`` (Roboflow, Apache-2.0) rather than
``supervision.ByteTrack``, which is deprecated as of supervision 0.28.0 and
removed in 0.30.0 -- tracker implementations moved to the dedicated
``trackers`` package. See
https://github.com/roboflow/supervision/releases/tag/0.28.0.

Detector-agnostic: takes whatever :class:`supervision.Detections` a detector
stage produces (RF-DETR or otherwise) and returns the same detections with
``tracker_id`` filled in.
"""

from typing import List

import supervision as sv
from trackers import ByteTrackTracker

from .config import VideoMatchConfig


def build_tracker(config: VideoMatchConfig, frame_rate: float) -> ByteTrackTracker:
    """A tracker configured from :class:`VideoMatchConfig`.

    ``lost_track_buffer`` is set from ``config.occlusion_gap_frames``: a track
    survives up to that many consecutive missed frames before being dropped,
    matching the interpolate-vs-mark-absent threshold
    ``VideoMatch.to_batch_arrays`` expects downstream.
    """
    return ByteTrackTracker(
        lost_track_buffer=config.occlusion_gap_frames,
        frame_rate=frame_rate,
    )


def track_sequence(
    detections_per_frame: List[sv.Detections],
    config: VideoMatchConfig,
    frame_rate: float,
) -> List[sv.Detections]:
    """Run the tracker over a sequence of per-frame detections in order.

    Returns a new list of :class:`supervision.Detections`, one per input
    frame, each with ``tracker_id`` populated. A fresh tracker is created per
    call so results don't leak state across unrelated sequences.
    """
    tracker = build_tracker(config, frame_rate)
    return [tracker.update(d) for d in detections_per_frame]
