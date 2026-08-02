"""Pixel -> pitch-metres homography from a one-time point calibration.

Fixed/near-static camera only, per the milestone-1 scoping in
``docs/handoff_cv_object_detection.md``: a single homography matrix is fit
once from >=4 manually identified pixel<->pitch-metre correspondences and
reused for every frame in the clip. Per-frame/broadcast-camera calibration
(TVCalib-style) is explicitly out of scope here.
"""

import cv2
import numpy as np

from .config import VideoMatchConfig


class Homography:
    """A fitted pixel -> pitch-metres transform."""

    def __init__(self, matrix: np.ndarray):
        self.matrix = matrix

    @classmethod
    def from_config(cls, config: VideoMatchConfig) -> "Homography":
        """Fit from ``config.homography_points`` (already validated >=4 by
        ``VideoMatchConfig.__post_init__``).

        Uses RANSAC: with exactly 4 points it behaves like an exact DLT solve;
        with more (recommended -- span both visible pitch halves, see the
        milestone-1 plan) it's robust to one mis-clicked correspondence.
        """
        pixel_pts = np.array([p for p, _ in config.homography_points], dtype=np.float64)
        pitch_pts = np.array([m for _, m in config.homography_points], dtype=np.float64)
        matrix, _ = cv2.findHomography(pixel_pts, pitch_pts, method=cv2.RANSAC)
        if matrix is None:
            raise ValueError(
                "cv2.findHomography failed to solve for the given "
                f"{len(config.homography_points)} correspondences"
            )
        return cls(matrix)

    def pixel_to_pitch(self, points_px: np.ndarray) -> np.ndarray:
        """``(N, 2)`` pixel points -> ``(N, 2)`` pitch-metre points."""
        pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, self.matrix)
        return out.reshape(-1, 2)

    def reprojection_errors(self, config: VideoMatchConfig) -> np.ndarray:
        """Metre error of each calibration point when passed back through the
        fitted matrix -- a quick self-consistency check on calibration quality
        (0 for all points when there are exactly 4, since that's an exact fit;
        meaningful once more points are supplied)."""
        pixel_pts = np.array([p for p, _ in config.homography_points])
        pitch_pts = np.array([m for _, m in config.homography_points])
        predicted = self.pixel_to_pitch(pixel_pts)
        errors: np.ndarray = np.linalg.norm(predicted - pitch_pts, axis=1)
        return errors


def foot_point(xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of each ``(N, 4)`` xyxy box -> ``(N, 2)`` pixel point.

    This is the single biggest source of metre-scale position error (a
    truncated box bottom from occlusion shifts it by a player-height's worth
    of pixels) -- see the "Key parametrization decisions" section of the
    milestone-1 plan. Smoothing/outlier-rejection at the track level is left
    to the tracking/assembly stage, not this pure geometric helper.
    """
    xyxy = np.asarray(xyxy, dtype=np.float64)
    cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
    return np.stack([cx, xyxy[:, 3]], axis=1)
