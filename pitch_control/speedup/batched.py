"""Batched Numba kernels for computing pitch control over many frames at once.

A single frame parallelises over grid cells (~a few thousand), which underfills
modern core counts. A *sequence* of frames is a much larger, still
embarrassingly-parallel problem: every ``(frame, cell)`` pair is independent.

These kernels flatten to ``prange(n_frames * n_grid)`` so all cores stay busy
regardless of grid size, and they *fuse* time-to-intercept + ball time +
probability so the large ``(F, P, G)`` arrival-time tensor is never
materialised -- only the ``(F, G)`` output surfaces are stored.

Variable rosters (subs, players off-frame) are handled by padding every frame to
``P_max`` players and marking absent slots with ``att_def_ids == -1``.

Only the Numba path is implemented here for now; a NumPy mirror can follow once
the numerics are validated (they match the single-frame kernels to ~1e-9).
"""

import numpy as np
from numba import jit, prange

__all__ = [
    "pitch_control_batch_exact",
    "pitch_control_batch_fast",
    "n_integration_steps",
]


def n_integration_steps(max_int_time: float, int_dt: float) -> int:
    """Number of integration steps, matching the single-frame exact kernel."""
    return int(round(max_int_time / int_dt)) + 1


@jit(nopython=True, parallel=True, cache=True)
def pitch_control_batch_exact(
    positions,  # (F, P, 2) player positions per frame
    velocities,  # (F, P, 2) player velocities per frame
    max_speeds,  # (F, P) player max speed
    reaction_times,  # (F, P) player reaction time
    att_def_ids,  # (F, P) 0 = attacking, 1 = defending, -1 = padded/absent
    is_gk,  # (F, P) 1 if goalkeeper
    ball_positions,  # (F, 2) ball position per frame
    grid_points,  # (G, 2) shared grid, identical for every frame
    average_ball_speed,
    tti_sigma,
    lambda_att,
    lambda_def,
    lambda_gk,
    int_dt,
    n_steps,
    converge_tol,
    ttc_att,
    ttc_def,
):
    """Integrated Spearman pitch control for a batch of frames.

    Fuses constant-speed TTI, ball travel time, and the eq. 3 integration.
    Returns ``(att_control, def_control)``, each shape ``(F, G)``. Numerically
    matches the single-frame exact path (constant-TTI mode) to ~1e-9.
    """
    n_frames = positions.shape[0]
    n_players = positions.shape[1]
    n_grid = grid_points.shape[0]
    att_control = np.zeros((n_frames, n_grid))
    def_control = np.zeros((n_frames, n_grid))
    pi_factor = np.pi / np.sqrt(3.0)

    total = n_frames * n_grid
    for idx in prange(total):
        f = idx // n_grid
        g = idx - f * n_grid

        target_x = grid_points[g, 0]
        target_y = grid_points[g, 1]

        # Ball travel time to this cell (fused, not stored)
        bdx = target_x - ball_positions[f, 0]
        bdy = target_y - ball_positions[f, 1]
        bt = np.sqrt(bdx * bdx + bdy * bdy) / average_ball_speed

        # Pass 1: constant-speed TTI per player (computed once, cached locally),
        # plus nearest arrival per team.
        tti_local = np.empty(n_players)
        tau_min_att = np.inf
        tau_min_def = np.inf
        for p in range(n_players):
            side = att_def_ids[f, p]
            if side < 0:
                tti_local[p] = np.inf
                continue
            rx = positions[f, p, 0] + velocities[f, p, 0] * reaction_times[f, p]
            ry = positions[f, p, 1] + velocities[f, p, 1] * reaction_times[f, p]
            dx = target_x - rx
            dy = target_y - ry
            dist = np.sqrt(dx * dx + dy * dy)
            if dist < 1e-6:
                tti = reaction_times[f, p]
            else:
                vmax = max_speeds[f, p]
                if vmax < 0.1:
                    vmax = 0.1
                tti = reaction_times[f, p] + dist / vmax
            tti_local[p] = tti
            if side == 0:
                if tti < tau_min_att:
                    tau_min_att = tti
            else:
                if tti < tau_min_def:
                    tau_min_def = tti

        # Veto short-circuits
        if tau_min_att - max(bt, tau_min_def) >= ttc_def:
            att_control[f, g] = 0.0
            def_control[f, g] = 1.0
            continue
        if tau_min_def - max(bt, tau_min_att) >= ttc_att:
            att_control[f, g] = 1.0
            def_control[f, g] = 0.0
            continue

        # Pass 2: integrate eq. 3 until convergence (per-cell early exit)
        ppcf_p = np.zeros(n_players)
        ppcf_att = 0.0
        ppcf_def = 0.0
        ptot = 0.0
        i = 1
        while (1.0 - ptot > converge_tol) and (i < n_steps):
            T = bt - int_dt + i * int_dt
            prev_rem = 1.0 - ppcf_att - ppcf_def
            new_att = 0.0
            new_def = 0.0
            for p in range(n_players):
                side = att_def_ids[f, p]
                if side < 0:
                    continue
                tti = tti_local[p]
                if side == 0:
                    if tti - tau_min_att >= ttc_att:
                        continue
                    f_prob = 1.0 / (1.0 + np.exp(-pi_factor / tti_sigma * (T - tti)))
                    ppcf_p[p] += prev_rem * f_prob * lambda_att * int_dt
                    new_att += ppcf_p[p]
                else:
                    if tti - tau_min_def >= ttc_def:
                        continue
                    rate = lambda_gk if is_gk[f, p] == 1 else lambda_def
                    f_prob = 1.0 / (1.0 + np.exp(-pi_factor / tti_sigma * (T - tti)))
                    ppcf_p[p] += prev_rem * f_prob * rate * int_dt
                    new_def += ppcf_p[p]
            ppcf_att = new_att
            ppcf_def = new_def
            ptot = ppcf_att + ppcf_def
            i += 1

        att_control[f, g] = ppcf_att
        def_control[f, g] = ppcf_def

    return att_control, def_control


@jit(nopython=True, parallel=True, cache=True, fastmath=True)
def pitch_control_batch_fast(
    positions,  # (F, P, 2)
    velocities,  # (F, P, 2)
    max_speeds,  # (F, P)
    accelerations,  # (F, P); <= 0 selects constant-speed TTI for that player
    reaction_times,  # (F, P)
    team_ids,  # (F, P) 0 = home, 1 = away, -1 = padded/absent
    grid_points,  # (G, 2) shared grid
    sigma,
):
    """Fast softmax pitch control for a batch of frames.

    Symmetric home/away approximation (no possession, no integration). Returns
    ``(home_control, away_control)``, each ``(F, G)``. Supports the accelerated
    TTI model (the shipped fast default) inline; pass ``accelerations <= 0`` per
    player for constant speed.

    Ball travel time is intentionally omitted: it enters as a per-cell additive
    constant and cancels in the per-cell softmax normalisation, so it has no
    effect on this model's output (see docs/verification.md).
    """
    n_frames = positions.shape[0]
    n_players = positions.shape[1]
    n_grid = grid_points.shape[0]
    home_control = np.zeros((n_frames, n_grid))
    away_control = np.zeros((n_frames, n_grid))

    total = n_frames * n_grid
    for idx in prange(total):
        f = idx // n_grid
        g = idx - f * n_grid
        target_x = grid_points[g, 0]
        target_y = grid_points[g, 1]

        # First pass: TTI per player and the minimum arrival time at this cell.
        tti_local = np.empty(n_players)
        min_time = np.inf
        for p in range(n_players):
            if team_ids[f, p] < 0:
                tti_local[p] = np.inf
                continue
            reaction = reaction_times[f, p]
            rx = positions[f, p, 0] + velocities[f, p, 0] * reaction
            ry = positions[f, p, 1] + velocities[f, p, 1] * reaction
            dx = target_x - rx
            dy = target_y - ry
            dist = np.sqrt(dx * dx + dy * dy)
            if dist < 1e-6:
                tti = reaction
            else:
                vmax = max_speeds[f, p]
                accel = accelerations[f, p]
                if accel <= 0:
                    if vmax < 0.1:
                        vmax = 0.1
                    tti = reaction + dist / vmax
                else:
                    t_to_max = vmax / accel
                    d_accel = 0.5 * accel * t_to_max * t_to_max
                    if d_accel >= dist:
                        tti = reaction + np.sqrt(2.0 * dist / accel)
                    else:
                        tti = reaction + t_to_max + (dist - d_accel) / vmax
            tti_local[p] = tti
            if tti < min_time:
                min_time = tti

        # Second pass: softmax control strengths, summed by team.
        home_strength = 0.0
        away_strength = 0.0
        for p in range(n_players):
            side = team_ids[f, p]
            if side < 0:
                continue
            strength = np.exp(-(tti_local[p] - min_time) / sigma)
            if side == 0:
                home_strength += strength
            else:
                away_strength += strength

        total_strength = home_strength + away_strength
        if total_strength > 0.0:
            home_control[f, g] = home_strength / total_strength
            away_control[f, g] = away_strength / total_strength
        else:
            home_control[f, g] = 0.5
            away_control[f, g] = 0.5

    return home_control, away_control
