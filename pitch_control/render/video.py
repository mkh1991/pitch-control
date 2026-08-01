"""OpenCV + ffmpeg video renderer for pitch-control sequences.

Draws each frame onto a NumPy image with cv2 (C-fast raster) and pipes raw
frames straight to ffmpeg -- no plotting library, no per-frame figure. Consumes
the backend-agnostic primitives in :mod:`pitch_control.render.scene`, so a live
player can be added later without touching this or the compute path.
"""

import shutil
import subprocess
from typing import Optional

from ..sequence import make_grid, stride_for, strided_surface_frames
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
    surface_fps: float = 10.0,
    start_index: int = 0,
    end_index: Optional[int] = None,
    style: Optional[RenderStyle] = None,
    chunk_size: int = 512,
    progress=None,
):
    """Render a pitch-control mp4 with cv2 + ffmpeg. Returns render metadata.

    ``fps`` is the playback/display rate; ``surface_fps`` is how often the
    control field is recomputed (it is held between recomputes). At coarse
    spatial resolution the field changes slowly, so a low ``surface_fps`` (~10)
    is visually identical to full-rate while being much cheaper.

    ``progress`` is an optional callable ``progress(frames_done, total)`` invoked
    per frame for a CLI progress bar or similar.
    """
    style = style or RenderStyle()
    n_total = batch.positions.shape[0]
    end_index = n_total if end_index is None else min(end_index, n_total)

    transform = PitchTransform(style.field_dimen, style.width_px)
    grid, nx, ny = make_grid(style.field_dimen, n_grid_x)
    lut = colormap_lut(style.default_cmap())
    bg = make_background(transform, style)

    view = batch.slice(start_index, end_index)
    total = view.positions.shape[0]
    stride = stride_for(fps, surface_fps)

    # Warm up the Numba kernel on one frame so its (cached) JIT compile happens
    # before the progress bar starts, not mid-stream.
    if total:
        for _ in strided_surface_frames(
            view.slice(0, 1), grid, model=model, config=config, stride=1
        ):
            pass

    proc = _open_ffmpeg(out_path, transform.w, transform.h, fps)
    n_written = 0
    try:
        for r, home_row, away_row in strided_surface_frames(
            view, grid, model=model, config=config, stride=stride, chunk_size=chunk_size
        ):
            scene = build_scene(
                view, r, home_row, away_row, ny, nx, lut, transform, style
            )
            frame = compose_frame(bg, scene, style, transform)
            proc.stdin.write(frame.tobytes())
            n_written += 1
            if progress is not None:
                progress(n_written, total)
    finally:
        proc.stdin.close()
        proc.wait()
    return {
        "frames": n_written,
        "path": out_path,
        "resolution": (transform.w, transform.h),
        "grid": (nx, ny),
        "surface_stride": stride,
    }
