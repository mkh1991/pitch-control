"""Streaming pitch-control computation over a sequence of frames.

Wraps the batched Numba kernels in a chunked generator so a full match can be
processed with bounded memory: the (F, G) surface tensor for a whole match is
several GB, but we only ever hold one chunk at a time. Consumers (e.g. the
animation renderer) pull chunks and process them frame by frame.

All heavy work stays in the batched kernels; this module only slices the
already-vectorised :class:`~pitch_control.data.metrica_match.BatchArrays`.
"""

import numpy as np

from .models import SpearmanConfig
from .speedup.batched import (
    n_integration_steps,
    pitch_control_batch_exact,
    pitch_control_batch_fast,
)


def _time_to_control(cfg, lam):
    return (
        cfg.time_to_control_veto
        * np.log(10.0)
        * (np.sqrt(3.0) * cfg.tti_sigma / np.pi + 1.0 / lam)
    )


def make_grid(field_dimen=(106.0, 68.0), n_grid_x=50):
    """A regular target grid over the pitch; returns (grid_points, nx, ny)."""
    length, width = field_dimen
    n_grid_y = int(round(n_grid_x * width / length))
    xs = np.linspace(-length / 2, length / 2, n_grid_x)
    ys = np.linspace(-width / 2, width / 2, n_grid_y)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    return grid, n_grid_x, n_grid_y


def home_away_surface_chunks(batch, grid, model="fast", config=None, chunk_size=1024):
    """Yield ``(row_slice, home_chunk, away_chunk)`` in memory-bounded chunks.

    ``home_chunk`` / ``away_chunk`` are ``(F_chunk, G)`` home/away control. For
    the exact model the attacking/defending surfaces are mapped back to
    home/away per frame using each frame's possession.
    """
    cfg = config or SpearmanConfig()
    n_frames = batch.positions.shape[0]

    if model == "exact":
        att_def_full = batch.att_def_ids()
        lam_gk = cfg.lambda_def * cfg.lambda_gk_mult
        n_steps = n_integration_steps(cfg.max_int_time, cfg.int_dt)
        ttc_att = _time_to_control(cfg, cfg.lambda_att)
        ttc_def = _time_to_control(cfg, cfg.lambda_def)

    for start in range(0, n_frames, chunk_size):
        sl = slice(start, min(start + chunk_size, n_frames))
        if model == "fast":
            home, away = pitch_control_batch_fast(
                batch.positions[sl],
                batch.velocities[sl],
                batch.max_speeds[sl],
                batch.accelerations[sl],
                batch.reaction_times[sl],
                batch.team_ids[sl],
                grid,
                cfg.sigma,
            )
        elif model == "exact":
            att, dfd = pitch_control_batch_exact(
                batch.positions[sl],
                batch.velocities[sl],
                batch.max_speeds[sl],
                batch.reaction_times[sl],
                att_def_full[sl],
                batch.is_gk[sl],
                batch.ball[sl],
                grid,
                cfg.average_ball_speed,
                cfg.tti_sigma,
                cfg.lambda_att,
                cfg.lambda_def,
                lam_gk,
                cfg.int_dt,
                n_steps,
                cfg.model_converge_tol,
                ttc_att,
                ttc_def,
            )
            # Home is the attacking team unless this frame's possession is away
            # (att_def_ids uses default_home_attacking, so unknown -> home att).
            home_attacking = (batch.possession[sl] != 1)[:, None]
            home = np.where(home_attacking, att, dfd)
            away = np.where(home_attacking, dfd, att)
        else:
            raise ValueError(f"unknown model {model!r} (use 'fast' or 'exact')")
        yield sl, home, away
