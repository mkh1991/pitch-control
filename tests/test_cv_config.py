"""Tests for VideoMatchConfig: no ML, just the tunables contract."""

import pytest

from pitch_control.cv import SOCCERNET_TEMPLATE_PITCH_DIMEN, VideoMatchConfig


def _points(n):
    return [((float(i), float(i)), (float(i), float(i))) for i in range(n)]


def test_defaults_are_sensible():
    cfg = VideoMatchConfig(
        pitch_dimensions=SOCCERNET_TEMPLATE_PITCH_DIMEN, homography_points=_points(4)
    )
    assert cfg.detect_every_n_frames == 1
    assert cfg.occlusion_gap_frames == 10
    assert cfg.ball_confidence_threshold < cfg.player_confidence_threshold


def test_requires_at_least_four_homography_points():
    with pytest.raises(ValueError):
        VideoMatchConfig(
            pitch_dimensions=SOCCERNET_TEMPLATE_PITCH_DIMEN,
            homography_points=_points(3),
        )
