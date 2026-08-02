"""Tests for VideoMatch: the CV pipeline's producer of the BatchArrays contract.

No footage, detector, or ffmpeg required -- ``VideoMatch.demo()`` hand-places a
few frames (mirrors ``test_render.py``'s synthetic-batch approach) to prove the
contract shape/dtypes/sentinels and that it plays in the existing renderer
before any CV model is involved.
"""

import numpy as np

from pitch_control.data.metrica_match import BatchArrays
from pitch_control.data.video_match import TrackedFrame, TrackedPlayer, VideoMatch
from pitch_control.render.live import MatchPlayer


def test_demo_to_batch_arrays_contract():
    batch = VideoMatch.demo().to_batch_arrays()
    assert isinstance(batch, BatchArrays)

    n_frames, n_players = 3, 4
    assert batch.positions.shape == (n_frames, n_players, 2)
    assert batch.velocities.shape == (n_frames, n_players, 2)
    assert batch.team_ids.shape == (n_frames, n_players)
    assert batch.is_gk.shape == (n_frames, n_players)
    assert batch.ball.shape == (n_frames, 2)
    assert batch.jersey_numbers.shape == (n_players,)

    # Every array must be a plain, writable ndarray -- MatchPlayer edits
    # positions/velocities/ball in place for drag-to-edit.
    for arr in (batch.positions, batch.velocities, batch.ball):
        assert isinstance(arr, np.ndarray)
        assert arr.flags.writeable

    # All four demo players are present every frame -> no -1 sentinels here.
    assert np.all(batch.team_ids >= 0)
    assert list(batch.team_ids[0]) == [0, 0, 1, 1]
    assert list(batch.is_gk[0]) == [1, 0, 1, 0]
    assert list(batch.jersey_numbers) == [
        1,
        2,
        3,
        4,
    ]  # track ids, per the doc's fallback

    # Ball is present every demo frame -> never NaN here.
    assert not np.any(np.isnan(batch.ball))


def test_absent_track_gets_sentinel_and_zeroed_position():
    # Track 2 only appears in frame 0; frame 1 must mark it absent (-1), not
    # silently reuse a stale position.
    frames = [
        TrackedFrame(
            frame_id=0,
            time_s=0.0,
            players=[
                TrackedPlayer(track_id=1, x=0.0, y=0.0, team_id=0),
                TrackedPlayer(track_id=2, x=5.0, y=5.0, team_id=1),
            ],
        ),
        TrackedFrame(
            frame_id=1,
            time_s=0.04,
            players=[TrackedPlayer(track_id=1, x=1.0, y=0.0, team_id=0)],
        ),
    ]
    batch = VideoMatch(frames, pitch_dimen=(105.0, 68.0)).to_batch_arrays()
    assert batch.team_ids[1, 1] == -1
    assert tuple(batch.positions[1, 1]) == (0.0, 0.0)
    assert np.isnan(batch.ball[0, 0]) and np.isnan(batch.ball[1, 0])


def test_demo_plays_in_match_player():
    player = MatchPlayer(VideoMatch.demo().to_batch_arrays(), model="fast", n_grid_x=32)
    img = player.render_frame(0)
    assert img.shape == (player.transform.h, player.transform.w, 3)
    assert img.dtype == np.uint8
    assert img.max() > 0
