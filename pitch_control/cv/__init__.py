"""
CV pipeline: video -> BatchArrays
==================================

Detection, tracking, team assignment, and homography stages that populate a
:class:`~pitch_control.data.video_match.VideoMatch`. See
``docs/handoff_cv_object_detection.md`` for the pipeline this implements.
"""

from .config import SOCCERNET_TEMPLATE_PITCH_DIMEN, VideoMatchConfig

__all__ = ["VideoMatchConfig", "SOCCERNET_TEMPLATE_PITCH_DIMEN"]
