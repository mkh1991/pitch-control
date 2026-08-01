"""Validate the batched exact kernel against the single-frame exact path.

The batched kernel (``prange`` over frame x cell, fused TTI/ball/integration,
padded rosters) must reproduce the per-frame ``SpearmanExactModel`` -- which is
itself verified against the vendored reference -- to ~machine precision, across
variable rosters and both possession directions.
"""

import numpy as np

from harness import (
    our_exact_at_targets,
    our_fast_softmax_at_targets,
    pitch_targets,
    uniform_physics,
)

from pitch_control.core import PlayerState, Point, Position
from pitch_control.models import SpearmanConfig, SpearmanModel
from pitch_control.speedup.batched import (
    n_integration_steps,
    pitch_control_batch_exact,
    pitch_control_batch_fast,
)

BATCH_ATOL = 1e-9


def _make_frame(rng):
    """A frame with a GK each and a randomly reduced outfield (variable roster)."""
    players = []
    for tag, sx in (("Home", -1), ("Away", 1)):
        players.append(
            PlayerState(
                f"{tag}GK",
                Point(sx * 48, 0),
                Point(0, 0),
                tag,
                1,
                Position.GK,
                uniform_physics(),
            )
        )
        drop = set(
            rng.choice(
                range(2, 12), size=int(rng.integers(0, 4)), replace=False
            ).tolist()
        )
        for j in range(2, 12):
            if j in drop:
                continue
            players.append(
                PlayerState(
                    f"{tag}{j}",
                    Point(float(rng.uniform(-50, 50)), float(rng.uniform(-32, 32))),
                    Point(float(rng.uniform(-4, 4)), float(rng.uniform(-4, 4))),
                    tag,
                    j,
                    Position.CM,
                    uniform_physics(),
                )
            )
    ball = (float(rng.uniform(-40, 40)), float(rng.uniform(-25, 25)))
    attacking = "home" if rng.random() < 0.5 else "away"
    return players, ball, attacking


def _pack_batch(frames):
    """Pad frames to a rectangular batch; absent player slots get att_def_ids=-1."""
    n_frames = len(frames)
    p_max = max(len(players) for players, _, _ in frames)
    pos = np.zeros((n_frames, p_max, 2))
    vel = np.zeros((n_frames, p_max, 2))
    max_speeds = np.zeros((n_frames, p_max))
    reaction = np.zeros((n_frames, p_max))
    att_def = np.full((n_frames, p_max), -1, dtype=np.int32)
    is_gk = np.zeros((n_frames, p_max), dtype=np.int32)
    ball = np.zeros((n_frames, 2))
    for i, (players, ball_pos, attacking) in enumerate(frames):
        ball[i] = ball_pos
        for k, pl in enumerate(players):
            pos[i, k] = [pl.position.x, pl.position.y]
            vel[i, k] = [pl.velocity.x, pl.velocity.y]
            max_speeds[i, k] = pl.physics.max_speed
            reaction[i, k] = pl.physics.reaction_time
            att_def[i, k] = 0 if pl.team.lower() == attacking else 1
            is_gk[i, k] = 1 if pl.position_type == Position.GK else 0
    return pos, vel, max_speeds, reaction, att_def, is_gk, ball


def test_batched_exact_matches_single_frame(exact_model):
    rng = np.random.default_rng(0)
    frames = [_make_frame(rng) for _ in range(16)]
    targets = pitch_targets(31, 21)

    # Reference: the verified single-frame path, stacked over frames.
    ref_att = np.stack(
        [
            our_exact_at_targets(exact_model, pl, ball, targets, att)[0]
            for pl, ball, att in frames
        ]
    )
    ref_def = np.stack(
        [
            our_exact_at_targets(exact_model, pl, ball, targets, att)[1]
            for pl, ball, att in frames
        ]
    )

    cfg = SpearmanConfig()
    pos, vel, ms, rt, att_def, is_gk, ball = _pack_batch(frames)
    lam_gk = cfg.lambda_def * cfg.lambda_gk_mult

    def ttc(lam):
        return (
            cfg.time_to_control_veto
            * np.log(10.0)
            * (np.sqrt(3.0) * cfg.tti_sigma / np.pi + 1.0 / lam)
        )

    batch_att, batch_def = pitch_control_batch_exact(
        pos,
        vel,
        ms,
        rt,
        att_def,
        is_gk,
        ball,
        targets,
        cfg.average_ball_speed,
        cfg.tti_sigma,
        cfg.lambda_att,
        cfg.lambda_def,
        lam_gk,
        cfg.int_dt,
        n_integration_steps(cfg.max_int_time, cfg.int_dt),
        cfg.model_converge_tol,
        ttc(cfg.lambda_att),
        ttc(cfg.lambda_def),
    )

    assert batch_att.shape == ref_att.shape
    np.testing.assert_allclose(batch_att, ref_att, rtol=0, atol=BATCH_ATOL)
    np.testing.assert_allclose(batch_def, ref_def, rtol=0, atol=BATCH_ATOL)


def test_batched_exact_padding_is_ignored(exact_model):
    """Padded slots (att_def_ids=-1) must not affect the result."""
    rng = np.random.default_rng(3)
    frames = [_make_frame(rng) for _ in range(4)]
    targets = pitch_targets(21, 14)
    cfg = SpearmanConfig()
    lam_gk = cfg.lambda_def * cfg.lambda_gk_mult

    def ttc(lam):
        return (
            cfg.time_to_control_veto
            * np.log(10.0)
            * (np.sqrt(3.0) * cfg.tti_sigma / np.pi + 1.0 / lam)
        )

    args_common = (
        cfg.average_ball_speed,
        cfg.tti_sigma,
        cfg.lambda_att,
        cfg.lambda_def,
        lam_gk,
        cfg.int_dt,
        n_integration_steps(cfg.max_int_time, cfg.int_dt),
        cfg.model_converge_tol,
        ttc(cfg.lambda_att),
        ttc(cfg.lambda_def),
    )
    pos, vel, ms, rt, att_def, is_gk, ball = _pack_batch(frames)
    base = pitch_control_batch_exact(
        pos, vel, ms, rt, att_def, is_gk, ball, targets, *args_common
    )

    # Append extra padded columns full of garbage positions but marked absent.
    n, p, _ = pos.shape
    pad = 5
    pos2 = np.concatenate([pos, rng.uniform(-60, 60, (n, pad, 2))], axis=1)
    vel2 = np.concatenate([vel, rng.uniform(-9, 9, (n, pad, 2))], axis=1)
    ms2 = np.concatenate([ms, np.full((n, pad), 5.0)], axis=1)
    rt2 = np.concatenate([rt, np.full((n, pad), 0.7)], axis=1)
    ad2 = np.concatenate([att_def, np.full((n, pad), -1, np.int32)], axis=1)
    gk2 = np.concatenate([is_gk, np.zeros((n, pad), np.int32)], axis=1)
    padded = pitch_control_batch_exact(
        pos2, vel2, ms2, rt2, ad2, gk2, ball, targets, *args_common
    )

    np.testing.assert_allclose(padded[0], base[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(padded[1], base[1], rtol=0, atol=1e-12)


def test_batched_fast_matches_single_frame():
    """Batched fast softmax must match the single-frame fast path (accel TTI)."""
    rng = np.random.default_rng(1)
    frames = [_make_frame(rng) for _ in range(12)]
    targets = pitch_targets(31, 21)
    cfg = SpearmanConfig(use_numba=True)
    fast_model = SpearmanModel(config=cfg)  # default: softmax + accelerated TTI

    ref_home = np.stack(
        [
            our_fast_softmax_at_targets(
                fast_model, pl, ball, targets, constant_tti=False
            )[0]
            for pl, ball, _ in frames
        ]
    )
    ref_away = np.stack(
        [
            our_fast_softmax_at_targets(
                fast_model, pl, ball, targets, constant_tti=False
            )[1]
            for pl, ball, _ in frames
        ]
    )

    n_frames = len(frames)
    p_max = max(len(players) for players, _, _ in frames)
    pos = np.zeros((n_frames, p_max, 2))
    vel = np.zeros((n_frames, p_max, 2))
    ms = np.zeros((n_frames, p_max))
    acc = np.zeros((n_frames, p_max))
    rt = np.zeros((n_frames, p_max))
    team = np.full((n_frames, p_max), -1, dtype=np.int32)
    for i, (players, _ball, _att) in enumerate(frames):
        for k, pl in enumerate(players):
            pos[i, k] = [pl.position.x, pl.position.y]
            vel[i, k] = [pl.velocity.x, pl.velocity.y]
            ms[i, k] = pl.physics.max_speed
            acc[i, k] = pl.physics.acceleration
            rt[i, k] = pl.physics.reaction_time
            team[i, k] = 0 if pl.team.lower() == "home" else 1

    batch_home, batch_away = pitch_control_batch_fast(
        pos, vel, ms, acc, rt, team, targets, cfg.sigma
    )
    np.testing.assert_allclose(batch_home, ref_home, rtol=0, atol=BATCH_ATOL)
    np.testing.assert_allclose(batch_away, ref_away, rtol=0, atol=BATCH_ATOL)
