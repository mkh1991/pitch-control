"""Configurable match animation renderer for pitch-control surfaces.

Streams frames to a video writer (mp4 via ffmpeg, or gif via Pillow) one chunk
at a time, so a full match renders with bounded memory. Every overlay is an
option -- colouring mode, palette, smoothing, velocity arrows, jersey numbers,
ball, and the clock/possession caption -- so the same call renders anything
from a bare heatmap to a fully annotated broadcast-style clip.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless; the renderer writes files, never shows a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from ..sequence import home_away_surface_chunks, make_grid  # noqa: E402
from ..utils.visualization import plot_pitch  # noqa: E402


@dataclass
class RenderOptions:
    """Toggleable overlays and styling for :func:`animate_match`."""

    # colouring
    color_mode: str = "home_away"  # "home_away" | "possession"
    cmap: Optional[str] = None  # default depends on color_mode
    alpha: float = 0.7
    smooth: bool = True  # bilinear interpolation of the surface
    # team styling
    home_color: str = "#b30000"
    away_color: str = "#00248f"
    ball_color: str = "black"
    marker_size: float = 90.0
    # overlays
    show_velocity: bool = True
    velocity_scale: float = 0.7
    show_jersey: bool = True
    show_ball: bool = True
    show_clock: bool = True
    # output
    fps: int = 25
    dpi: int = 110
    figsize: Tuple[float, float] = (10.6, 6.8)
    field_dimen: Tuple[float, float] = (106.0, 68.0)


def _resolve_writer(out_path, fps):
    """Pick an mp4 (ffmpeg) or gif (Pillow) writer from the file extension."""
    from matplotlib import animation

    if out_path.lower().endswith(".gif"):
        return animation.PillowWriter(fps=fps)
    if animation.FFMpegWriter.isAvailable():
        return animation.FFMpegWriter(
            fps=fps, bitrate=-1, extra_args=["-pix_fmt", "yuv420p"]
        )
    raise RuntimeError(
        "ffmpeg not found for mp4 output. Install ffmpeg (e.g. `brew install "
        "ffmpeg`), or write a .gif path instead."
    )


def _surface_for_mode(home, away, possession_row, mode):
    """Select the per-frame surface + colour scaling for the chosen mode."""
    if mode == "home_away":
        return home  # 0..1, high = Home
    if mode == "possession":
        # Show the in-possession team's control (home unless possession is away).
        home_attacking = possession_row != 1
        return home if home_attacking else away
    raise ValueError(f"unknown color_mode {mode!r}")


def animate_match(
    batch,
    out_path: str,
    model: str = "fast",
    config=None,
    n_grid_x: int = 50,
    start_index: int = 0,
    end_index: Optional[int] = None,
    options: Optional[RenderOptions] = None,
    chunk_size: int = 512,
    title: str = "",
):
    """Render a pitch-control animation for a range of frames to ``out_path``.

    ``batch`` is a :class:`~pitch_control.data.metrica_match.BatchArrays`. The
    frame range is ``[start_index:end_index]`` into that batch. Output format is
    chosen by the extension (``.mp4`` or ``.gif``).
    """
    opt = options or RenderOptions()
    n_total = batch.positions.shape[0]
    end_index = n_total if end_index is None else min(end_index, n_total)

    grid, nx, ny = make_grid(opt.field_dimen, n_grid_x)
    length, width = opt.field_dimen
    extent = [-length / 2, length / 2, -width / 2, width / 2]

    cmap = opt.cmap or ("bwr" if opt.color_mode == "home_away" else "magma")

    fig, ax = plot_pitch(figsize=opt.figsize, pitch_dims_m=opt.field_dimen)

    # Persistent artists, updated in place each frame.
    im = ax.imshow(
        np.zeros((ny, nx)),
        extent=extent,
        origin="lower",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        alpha=opt.alpha,
        aspect="equal",
        zorder=0,
        interpolation="bilinear" if opt.smooth else "nearest",
    )
    home_sc = ax.scatter(
        [], [], s=opt.marker_size, color=opt.home_color, edgecolor="white", zorder=4
    )
    away_sc = ax.scatter(
        [], [], s=opt.marker_size, color=opt.away_color, edgecolor="white", zorder=4
    )
    ball_sc = ax.scatter(
        [],
        [],
        s=opt.marker_size * 0.5,
        color=opt.ball_color,
        edgecolor="white",
        zorder=6,
    )
    vel_lc = LineCollection([], colors="white", linewidths=1.4, zorder=3)
    ax.add_collection(vel_lc)
    jersey_pool = [
        ax.text(
            0,
            0,
            "",
            fontsize=7,
            ha="center",
            va="center",
            color="white",
            zorder=5,
            visible=False,
        )
        for _ in range(batch.positions.shape[1])
    ]
    caption = ax.set_title(title, fontsize=11)

    # Slice the batch to the requested range so kernels only touch these frames.
    view = _slice_batch(batch, start_index, end_index)

    writer = _resolve_writer(out_path, opt.fps)
    n_written = 0
    with writer.saving(fig, out_path, dpi=opt.dpi):
        for sl, home, away in home_away_surface_chunks(
            view, grid, model=model, config=config, chunk_size=chunk_size
        ):
            rows = range(sl.start, sl.stop)
            for r in rows:
                _draw_frame(
                    ax,
                    im,
                    home_sc,
                    away_sc,
                    ball_sc,
                    vel_lc,
                    jersey_pool,
                    caption,
                    view,
                    r,
                    home[r - sl.start],
                    away[r - sl.start],
                    ny,
                    nx,
                    opt,
                    title,
                )
                writer.grab_frame()
                n_written += 1
    plt.close(fig)
    return {"frames": n_written, "path": out_path, "grid": (nx, ny)}


def _slice_batch(batch, start, end):
    """Return a shallow BatchArrays view over [start:end] (no copy of kernels)."""
    from ..data.metrica_match import BatchArrays

    sl = slice(start, end)
    return BatchArrays(
        frame_ids=batch.frame_ids[sl],
        positions=batch.positions[sl],
        velocities=batch.velocities[sl],
        max_speeds=batch.max_speeds[sl],
        accelerations=batch.accelerations[sl],
        reaction_times=batch.reaction_times[sl],
        team_ids=batch.team_ids[sl],
        is_gk=batch.is_gk[sl],
        ball=batch.ball[sl],
        possession=batch.possession[sl],
        jersey_numbers=batch.jersey_numbers,
        times=batch.times[sl],
        periods=batch.periods[sl],
        home_score=batch.home_score[sl],
        away_score=batch.away_score[sl],
    )


def _draw_frame(
    ax,
    im,
    home_sc,
    away_sc,
    ball_sc,
    vel_lc,
    jersey_pool,
    caption,
    batch,
    r,
    home_row,
    away_row,
    ny,
    nx,
    opt,
    base_title,
):
    surface = _surface_for_mode(home_row, away_row, batch.possession[r], opt.color_mode)
    im.set_data(surface.reshape(ny, nx))

    team = batch.team_ids[r]
    pos = batch.positions[r]
    vel = batch.velocities[r]
    present = team >= 0
    home_mask = present & (team == 0)
    away_mask = present & (team == 1)

    home_sc.set_offsets(pos[home_mask] if home_mask.any() else np.empty((0, 2)))
    away_sc.set_offsets(pos[away_mask] if away_mask.any() else np.empty((0, 2)))

    if opt.show_ball and not np.isnan(batch.ball[r, 0]):
        ball_sc.set_offsets(batch.ball[r][None, :])
    else:
        ball_sc.set_offsets(np.empty((0, 2)))

    if opt.show_velocity:
        p = pos[present]
        v = vel[present]
        segs = np.stack([p, p + v * opt.velocity_scale], axis=1)
        vel_lc.set_segments(segs)
    else:
        vel_lc.set_segments([])

    if opt.show_jersey:
        idxs = np.flatnonzero(present)
        for slot, txt in enumerate(jersey_pool):
            if slot < len(idxs):
                pi = idxs[slot]
                txt.set_position((pos[pi, 0], pos[pi, 1]))
                txt.set_text(str(int(batch.jersey_numbers[pi])))
                txt.set_visible(True)
            else:
                txt.set_visible(False)
    else:
        for txt in jersey_pool:
            txt.set_visible(False)

    if opt.show_clock:
        poss = {0: "Home", 1: "Away"}.get(int(batch.possession[r]), "-")
        caption.set_text(
            f"{base_title}  |  frame {int(batch.frame_ids[r])}  |  poss: {poss}"
        )
