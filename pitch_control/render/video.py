"""OpenCV + ffmpeg video renderer for pitch-control sequences.

Draws each frame onto a NumPy image with cv2 (C-fast raster) and pipes raw
frames straight to ffmpeg -- no plotting library, no per-frame figure. Consumes
the backend-agnostic primitives in :mod:`pitch_control.render.scene`, so a live
player can be added later without touching this or the compute path.
"""

import shutil
import subprocess
from typing import Optional

from ..sequence import home_away_surface_chunks, make_grid
from .draw import compose_frame, make_background
from .scene import PitchTransform, RenderStyle, build_scene, colormap_lut


def _open_ffmpeg(out_path, w, h, fps):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg not found on PATH (install it, e.g. brew install ffmpeg)"
        )
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render_match_video(
    batch,
    out_path: str,
    model: str = "fast",
    config=None,
    n_grid_x: int = 64,
    fps: int = 25,
    start_index: int = 0,
    end_index: Optional[int] = None,
    style: Optional[RenderStyle] = None,
    chunk_size: int = 512,
):
    """Render a pitch-control mp4 with cv2 + ffmpeg. Returns render metadata."""
    from ..data.metrica_match import BatchArrays

    style = style or RenderStyle()
    n_total = batch.positions.shape[0]
    end_index = n_total if end_index is None else min(end_index, n_total)

    transform = PitchTransform(style.field_dimen, style.width_px)
    grid, nx, ny = make_grid(style.field_dimen, n_grid_x)
    lut = colormap_lut(style.default_cmap())
    bg = make_background(transform, style)

    sl_view = slice(start_index, end_index)
    view = BatchArrays(
        frame_ids=batch.frame_ids[sl_view],
        positions=batch.positions[sl_view],
        velocities=batch.velocities[sl_view],
        max_speeds=batch.max_speeds[sl_view],
        accelerations=batch.accelerations[sl_view],
        reaction_times=batch.reaction_times[sl_view],
        team_ids=batch.team_ids[sl_view],
        is_gk=batch.is_gk[sl_view],
        ball=batch.ball[sl_view],
        possession=batch.possession[sl_view],
        jersey_numbers=batch.jersey_numbers,
        times=batch.times[sl_view],
        periods=batch.periods[sl_view],
        home_score=batch.home_score[sl_view],
        away_score=batch.away_score[sl_view],
    )

    proc = _open_ffmpeg(out_path, transform.w, transform.h, fps)
    n_written = 0
    try:
        for sl, home, away in home_away_surface_chunks(
            view, grid, model=model, config=config, chunk_size=chunk_size
        ):
            for r in range(sl.start, sl.stop):
                scene = build_scene(
                    view,
                    r,
                    home[r - sl.start],
                    away[r - sl.start],
                    ny,
                    nx,
                    lut,
                    transform,
                    style,
                )
                frame = compose_frame(bg, scene, style, transform)
                proc.stdin.write(frame.tobytes())
                n_written += 1
    finally:
        proc.stdin.close()
        proc.wait()
    return {
        "frames": n_written,
        "path": out_path,
        "resolution": (transform.w, transform.h),
        "grid": (nx, ny),
    }
