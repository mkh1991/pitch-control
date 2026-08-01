"""Tests for the render layer (scene, transform, player) on synthetic data.

No Metrica data or ffmpeg required: builds a tiny BatchArrays by hand and checks
the pixel transform, scene assembly, and the interactive player's pick / drag /
recompute / reset behaviour.
"""

import os

import numpy as np

from pitch_control.data.metrica_match import BatchArrays
from pitch_control.render.live import MatchPlayer
from pitch_control.render.scene import PitchTransform, RenderStyle


def _synthetic_batch(n_frames=3):
    # 4 players: Home GK + outfield, Away GK + outfield.
    p = 4
    pos = np.zeros((n_frames, p, 2))
    pos[:, 0] = [-45, 0]  # Home GK
    pos[:, 1] = [-8, 4]  # Home outfield
    pos[:, 2] = [45, 0]  # Away GK
    pos[:, 3] = [8, -4]  # Away outfield
    vel = np.zeros((n_frames, p, 2))
    return BatchArrays(
        frame_ids=np.arange(n_frames) + 1,
        positions=pos,
        velocities=vel,
        max_speeds=np.full((n_frames, p), 5.0),
        accelerations=np.full((n_frames, p), 7.0),
        reaction_times=np.full((n_frames, p), 0.7),
        team_ids=np.tile(np.array([0, 0, 1, 1], np.int32), (n_frames, 1)),
        is_gk=np.tile(np.array([1, 0, 1, 0], np.int32), (n_frames, 1)),
        ball=np.zeros((n_frames, 2)),
        possession=np.zeros(n_frames, np.int8),
        jersey_numbers=np.array([1, 7, 1, 9], np.int32),
        times=np.arange(n_frames) * 0.04,
        periods=np.ones(n_frames, np.int32),
        home_score=np.zeros(n_frames, np.int32),
        away_score=np.zeros(n_frames, np.int32),
    )


def test_pitch_transform_roundtrip():
    t = PitchTransform((106.0, 68.0), width_px=1060)
    for x, y in [(0.0, 0.0), (30.0, -20.0), (-50.0, 33.0)]:
        px, py = t.to_px(x, y)
        rx, ry = t.to_metres(float(px), float(py))
        assert abs(rx - x) < 1e-6 and abs(ry - y) < 1e-6


def test_player_render_frame_shape():
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=40)
    img = player.render_frame(0)
    assert img.shape == (player.transform.h, player.transform.w, 3)
    assert img.dtype == np.uint8
    assert img.max() > 0  # something was drawn


def test_player_drag_recompute_and_reset():
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=48)
    player.idx = 1

    # Pick the Home outfielder at its own pixel.
    px, py = player.transform.to_px(-8.0, 4.0)
    picked = player.pick_player(float(px), float(py))
    assert picked == 1

    before = player.home[1].copy()
    # Drag it deep into the Away half; control should shift measurably.
    mx, my = player.transform.to_px(40.0, 0.0)
    player.move_player(picked, float(mx), float(my))
    assert np.max(np.abs(player.home[1] - before)) > 0.05
    assert np.allclose(player.batch.positions[1, 1], [40.0, 0.0])

    # Other frames are untouched by a single-frame edit.
    assert np.allclose(player.batch.positions[0, 1], [-8.0, 4.0])

    player.reset_edits()
    assert np.allclose(player.home[1], before)
    assert np.allclose(player.batch.positions[1, 1], [-8.0, 4.0])


def test_drag_velocity_vector_changes_surface():
    batch = _synthetic_batch()
    batch.velocities[:, 1] = [3.0, 0.0]  # give Home outfielder a velocity to grab
    player = MatchPlayer(batch, model="fast", n_grid_x=48)
    player.idx = 1

    # The arrow tip is at pos + vel*scale; grabbing it should be a velocity handle.
    pos = player.batch.positions[1, 1]
    tipx, tipy = player.transform.to_px(
        pos[0] + 3.0 * player.style.velocity_scale, pos[1]
    )
    handle = player.pick_handle(float(tipx), float(tipy))
    assert handle == ("velocity", 1)

    before = player.home[1].copy()
    # Reverse the velocity direction; the reaction-point shifts, surface changes.
    mx, my = player.transform.to_px(pos[0] - 6.0, pos[1])
    player.apply_handle(handle, float(mx), float(my))
    assert player.batch.velocities[1, 1, 0] < 0  # now pointing the other way
    assert np.max(np.abs(player.home[1] - before)) > 1e-6


def test_drag_ball_handle():
    batch = _synthetic_batch()
    player = MatchPlayer(batch, model="exact", n_grid_x=40)  # exact uses the ball
    player.idx = 0
    bx, by = player.transform.to_px(0.0, 0.0)  # ball starts at centre
    handle = player.pick_handle(float(bx), float(by))
    assert handle == ("ball", None)

    mx, my = player.transform.to_px(35.0, 10.0)
    player.apply_handle(handle, float(mx), float(my))
    assert np.allclose(player.batch.ball[0], [35.0, 10.0], atol=0.3)

    player.reset_edits()
    assert np.allclose(player.batch.ball[0], [0.0, 0.0])


def test_pick_returns_none_when_far():
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=32)
    # A pixel in an empty corner should match no player.
    assert player.pick_player(5.0, 5.0) is None


def test_transport_seek_and_jump():
    player = MatchPlayer(_synthetic_batch(n_frames=50), model="fast", n_grid_x=24)
    player.fps = 25
    player.seek_index(10)
    assert player.idx == 10
    player.seek_index(999)  # clamped
    assert player.idx == 49
    player.seek_index(-5)  # clamped
    assert player.idx == 0
    player.seek_fraction(0.5)
    assert player.idx == round(0.5 * 49)
    player.seek_index(20)
    player.jump_seconds(1)  # +25 frames, clamped to end
    assert player.idx == 45
    player.jump_seconds(-2)  # -50 frames, clamped to start
    assert player.idx == 0


def test_transport_loop_and_stop_at_end():
    player = MatchPlayer(_synthetic_batch(n_frames=5), model="fast", n_grid_x=24)
    player.idx = 4  # last frame
    player.loop = True
    player.speed = 1.0
    player._advance(0.0)
    assert player.idx == 0  # wrapped

    player.idx = 4
    player.loop = False
    player.playing = True
    player._advance(0.0)
    assert player.idx == 4 and player.playing is False  # stopped at end


def test_toggle_color_mode():
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=24)
    assert player.style.color_mode == "home_away"
    player._toggle_color_mode()
    assert player.style.color_mode == "possession"
    player._toggle_color_mode()
    assert player.style.color_mode == "home_away"


def test_screenshot(tmp_path):
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=24)
    out = str(tmp_path / "shot.png")
    assert player._screenshot(out) == out
    assert os.path.exists(out)


def test_event_markers_jump():
    # frame ids are 1..50; events at frames 10, 25, 40 -> indices 9, 24, 39.
    events = [
        {"frame": 25, "team": "away", "is_goal": False, "label": "SHOT"},
        {"frame": 10, "team": "home", "is_goal": False, "label": "SET PIECE"},
        {"frame": 40, "team": "home", "is_goal": True, "label": "GOAL - SHOT"},
    ]
    player = MatchPlayer(
        _synthetic_batch(n_frames=50), model="fast", n_grid_x=24, events=events
    )
    # mapped and sorted by index
    assert list(player.event_indices) == [9, 24, 39]

    player.seek_index(0)
    player.next_event()
    assert player.idx == 9
    player.next_event()
    assert player.idx == 24
    player.prev_event()
    assert player.idx == 9

    # at/near an event, the label surfaces
    player.seek_index(39)
    assert "GOAL" in player.current_event_label()
    player.seek_index(2)
    assert player.current_event_label() == ""

    # no events past the last one
    player.seek_index(45)
    player.next_event()
    assert player.idx == 45  # unchanged


def test_event_markers_out_of_range_ignored():
    events = [{"frame": 999, "team": None, "is_goal": False, "label": "X"}]
    player = MatchPlayer(
        _synthetic_batch(n_frames=10), model="fast", n_grid_x=24, events=events
    )
    assert len(player.event_indices) == 0


def test_possession_color_mode_flips_surface():
    style = RenderStyle(color_mode="possession")
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=32, style=style)
    img = player.render_frame(0)
    assert img.shape[2] == 3
