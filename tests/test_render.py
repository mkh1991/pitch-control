"""Tests for the render layer (scene, transform, player) on synthetic data.

No Metrica data or ffmpeg required: builds a tiny BatchArrays by hand and checks
the pixel transform, scene assembly, and the interactive player's pick / drag /
recompute / reset behaviour.
"""

import os

import numpy as np

from pitch_control.data.metrica_match import BatchArrays
from pitch_control.render.live import MatchPlayer
from pitch_control.render.scene import (
    PitchTransform,
    RenderStyle,
    cap_velocity,
    control_percentages,
)
from pitch_control.sequence import make_grid, stride_for, strided_surface_frames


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

    before = player._surface_rows(1)[0].copy()
    # Drag it deep into the Away half; control should shift measurably.
    mx, my = player.transform.to_px(40.0, 0.0)
    player.move_player(picked, float(mx), float(my))
    assert np.max(np.abs(player._surface_rows(1)[0] - before)) > 0.05
    assert np.allclose(player.batch.positions[1, 1], [40.0, 0.0])

    # Other frames are untouched by a single-frame edit.
    assert np.allclose(player.batch.positions[0, 1], [-8.0, 4.0])

    player.reset_edits()
    assert np.allclose(player._surface_rows(1)[0], before)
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

    before = player._surface_rows(1)[0].copy()
    # Reverse the velocity direction; the reaction-point shifts, surface changes.
    mx, my = player.transform.to_px(pos[0] - 6.0, pos[1])
    player.apply_handle(handle, float(mx), float(my))
    assert player.batch.velocities[1, 1, 0] < 0  # now pointing the other way
    assert np.max(np.abs(player._surface_rows(1)[0] - before)) > 1e-6


def test_cap_velocity_helper():
    v = np.array([[20.0, 0.0], [3.0, 4.0]])  # speeds 20 and 5 m/s
    out = cap_velocity(v, 10.0)
    assert abs(np.hypot(*out[0]) - 10.0) < 1e-9  # clamped to cap, direction kept
    assert np.allclose(out[1], [3.0, 4.0])  # under cap -> unchanged
    assert cap_velocity(np.empty((0, 2)), 10.0).shape == (0, 2)


def test_velocity_edit_is_capped():
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=24)
    player.idx = 1
    pos = player.batch.positions[1, 1]
    # Drag the arrow tip far beyond any realistic speed.
    mx, my = player.transform.to_px(pos[0] + 60.0, pos[1])
    player.apply_handle(("velocity", 1), float(mx), float(my))
    v = player.batch.velocities[1, 1]
    speed = float(np.hypot(v[0], v[1]))
    assert abs(speed - player.style.max_speed_ms) < 1e-6  # clamped to cap
    assert v[0] > 0  # direction preserved
    assert abs(player.style.max_speed_ms - 10.0) < 1e-6  # 36 km/h default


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


def test_nav_tap_steps_one_frame():
    player = MatchPlayer(_synthetic_batch(n_frames=50), model="fast", n_grid_x=24)
    player.seek_index(10)
    # quick press+release (< tap threshold, no scrub) = single step
    player.nav_press(1, now_ms=1000)
    player.nav_tick(now_ms=1050)  # 50ms held: below tap threshold, no scrub
    player.nav_release(1, now_ms=1100)
    assert player.idx == 11

    player.nav_press(-1, now_ms=2000)
    player.nav_release(-1, now_ms=2080)
    assert player.idx == 10


def test_nav_hold_fast_forwards():
    player = MatchPlayer(_synthetic_batch(n_frames=500), model="fast", n_grid_x=24)
    player.seek_index(0)
    player.nav_press(1, now_ms=0)
    assert not player._nav[1]["fast"]
    # hold past the tap threshold: continuous scrub at HOLD_RATE per tick
    for t in (250, 290, 330):
        player.nav_tick(now_ms=t)
    assert player.idx == 3 * player._HOLD_RATE
    # a release after scrubbing does NOT add an extra step
    player.nav_release(1, now_ms=360)
    assert player.idx == 3 * player._HOLD_RATE


def test_nav_double_tap_hold_is_faster():
    player = MatchPlayer(_synthetic_batch(n_frames=1000), model="fast", n_grid_x=24)
    player.seek_index(0)
    # first tap steps one frame (0 -> 1)
    player.nav_press(1, now_ms=0)
    player.nav_release(1, now_ms=80)  # released at 80ms
    assert player.idx == 1
    # second press soon after (< double-tap window) then hold -> fast scrub
    player.nav_press(1, now_ms=200)
    assert player._nav[1]["fast"] is True
    player.nav_tick(now_ms=500)  # held past tap threshold
    assert player.idx == 1 + player._FAST_RATE  # fast rate applied on top of tap
    assert player._FAST_RATE > player._HOLD_RATE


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


def test_stride_for():
    assert stride_for(25, 10) == 2
    assert stride_for(25, 25) == 1
    assert stride_for(25, None) == 1
    assert stride_for(25, 5) == 5
    assert stride_for(25, 100) == 1  # surface_fps >= fps -> no striding


def test_strided_surface_frames_cover_and_reuse():
    batch = _synthetic_batch(n_frames=10)
    batch.positions[:, 1, 0] += np.arange(10) * 3.0  # vary a player across frames
    grid, _nx, _ny = make_grid((106.0, 68.0), 24)
    out = list(strided_surface_frames(batch, grid, model="fast", stride=3))

    assert [r for r, _, _ in out] == list(range(10))  # every display frame produced
    surf = [h for _, h, _ in out]
    # frames 0,1,2 share keyframe-0's surface; 3,4,5 share keyframe-3's; etc.
    assert np.allclose(surf[0], surf[1]) and np.allclose(surf[1], surf[2])
    assert not np.allclose(surf[2], surf[3])  # crossed a keyframe boundary


def test_player_lazy_streaming_cache():
    batch = _synthetic_batch(n_frames=20)
    batch.positions[:, 1, 0] += np.arange(20) * 2.0
    player = MatchPlayer(
        batch, model="fast", n_grid_x=24, fps=25, surface_fps=10, cache_size=3
    )
    assert player.lazy and player.home is None  # nothing precomputed
    assert len(player._kf_cache) == 0

    a = player._surface_rows(0)  # computes keyframe 0 on demand
    assert len(player._kf_cache) == 1
    b = player._surface_rows(1)  # same keyframe (stride 2) -> cache hit, no growth
    assert len(player._kf_cache) == 1
    assert np.allclose(a[0], b[0])

    for idx in (2, 4, 6, 8):  # distinct keyframes -> cache bounded + evicts
        player._surface_rows(idx)
    assert len(player._kf_cache) == 3  # cache_size cap honoured


def test_player_surface_stride_and_edit_override():
    batch = _synthetic_batch(n_frames=9)
    batch.positions[:, 1, 0] += np.arange(9) * 3.0
    player = MatchPlayer(
        batch, model="fast", n_grid_x=24, fps=25, surface_fps=10, lazy=False
    )
    assert player.stride == 2
    assert player.home.shape[0] == len(range(0, 9, 2))  # keyframes only

    h0, _ = player._surface_rows(0)
    h1, _ = player._surface_rows(1)
    assert np.allclose(h0, h1)  # 0 and 1 reuse keyframe 0

    # Editing a non-keyframe recomputes it exactly (override differs from keyframe).
    before, _ = player._surface_rows(1)
    player.idx = 1
    player.recompute_frame(1)
    assert 1 in player._override
    after, _ = player._surface_rows(1)
    assert not np.allclose(before, after)

    player.reset_edits()
    assert 1 not in player._override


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


def test_control_percentages():
    row = np.zeros(10)
    row[:6] = 0.9  # 60% clearly home-controlled
    row[6:] = 0.1
    home_pct, away_pct = control_percentages(row)
    assert abs(home_pct - 0.6) < 1e-9
    assert abs(away_pct - 0.4) < 1e-9
    assert abs(home_pct + away_pct - 1.0) < 1e-9


def test_control_delta_zero_when_unedited_then_nonzero_after_move():
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=32)
    player.idx = 1
    assert abs(player.control_delta(1)) < 1e-9  # no edits yet -> baseline matches
    baseline_before = player.baseline_home_pct(1)

    # Drag the Home outfielder deep into the Away half.
    mx, my = player.transform.to_px(40.0, 0.0)
    player.move_player(1, float(mx), float(my))
    assert abs(player.control_delta(1)) > 1e-6
    # baseline is unaffected by the edit (still computed from originals)
    assert abs(player.baseline_home_pct(1) - baseline_before) < 1e-12


def test_value_at_pixel_matches_known_grid_cell():
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=20)
    player.idx = 0
    home_row, _away_row = player._surface_rows(0)
    # Pick an arbitrary interior cell, get its pixel centre, and confirm lookup.
    row, col = player.ny // 3, player.nx // 4
    gx = player.grid[row * player.nx + col, 0]
    gy = player.grid[row * player.nx + col, 1]
    px, py = player.transform.to_px(gx, gy)
    val = player.value_at_pixel(float(px), float(py))
    assert val is not None
    assert abs(val - float(home_row[row * player.nx + col])) < 1e-9


def test_value_at_pixel_outside_pitch_is_none():
    player = MatchPlayer(_synthetic_batch(), model="fast", n_grid_x=20)
    assert player.value_at_pixel(-1000.0, -1000.0) is None
