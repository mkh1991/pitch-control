"""OpenCV + ffmpeg video renderer for pitch-control sequences.

Draws each frame onto a NumPy image with cv2 (C-fast raster) and pipes raw
frames straight to ffmpeg -- no plotting library, no per-frame figure. Consumes
the backend-agnostic primitives in :mod:`pitch_control.render.scene`, so a live
player can be added later without touching this or the compute path.
"""

import shutil
import subprocess
from typing import Optional

import cv2
import numpy as np

from ..sequence import home_away_surface_chunks, make_grid
from .scene import PitchTransform, RenderStyle, build_scene, colormap_lut


def _pitch_line_segments(length, width):
    """Pitch markings as metre-space segment endpoints ((x1,y1),(x2,y2))."""
    hl, hw = length / 2, width / 2
    box_d, box_w = 16.5, 40.32  # penalty area
    six_d, six_w = 5.5, 18.32  # six-yard box
    segs = [
        ((-hl, -hw), (hl, -hw)),
        ((hl, -hw), (hl, hw)),
        ((hl, hw), (-hl, hw)),
        ((-hl, hw), (-hl, -hw)),  # outline
        ((0, -hw), (0, hw)),  # halfway
    ]
    for sx in (-1, 1):  # both ends
        gx = sx * hl
        for d, w in ((box_d, box_w), (six_d, six_w)):
            ix = gx - sx * d
            segs += [
                ((gx, -w / 2), (ix, -w / 2)),
                ((ix, -w / 2), (ix, w / 2)),
                ((ix, w / 2), (gx, w / 2)),
            ]
    return segs


def _draw_pitch(img, transform, style):
    """Draw halfway/box lines and the centre circle onto ``img`` in place."""
    for (x1, y1), (x2, y2) in _pitch_line_segments(transform.length, transform.width):
        p1 = tuple(int(round(v)) for v in np.ravel(transform.to_px(x1, y1)))
        p2 = tuple(int(round(v)) for v in np.ravel(transform.to_px(x2, y2)))
        cv2.line(img, p1, p2, style.line_color, 2, cv2.LINE_AA)
    cx, cy = (int(round(float(v))) for v in np.ravel(transform.to_px(0.0, 0.0)))
    r_px = int(round(9.15 / transform.length * transform.w))
    cv2.circle(img, (cx, cy), r_px, style.line_color, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 3, style.line_color, -1, cv2.LINE_AA)


def _draw_players(img, pts, jerseys, vel_pts, color, style):
    for i in range(len(pts)):
        x, y = int(round(pts[i, 0])), int(round(pts[i, 1]))
        if style.show_velocity:
            vx, vy = int(round(vel_pts[i, 0])), int(round(vel_pts[i, 1]))
            cv2.arrowedLine(
                img, (x, y), (vx, vy), (245, 245, 245), 2, cv2.LINE_AA, tipLength=0.3
            )
        cv2.circle(img, (x, y), style.marker_radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), style.marker_radius, (255, 255, 255), 1, cv2.LINE_AA)
        if style.show_jersey:
            label = str(int(jerseys[i]))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.putText(
                img,
                label,
                (x - tw // 2, y + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


def _compose(bg, scene, style, transform):
    """Blend the heatmap over the pitch and draw all overlays; return the image."""
    img = cv2.addWeighted(scene.heatmap_bgr, style.alpha, bg, 1.0 - style.alpha, 0.0)
    _draw_pitch(img, transform, style)
    _draw_players(
        img,
        scene.away_px,
        scene.away_jersey,
        scene.away_vel_px,
        style.away_color,
        style,
    )
    _draw_players(
        img,
        scene.home_px,
        scene.home_jersey,
        scene.home_vel_px,
        style.home_color,
        style,
    )
    if scene.ball_px is not None:
        bx, by = int(round(scene.ball_px[0])), int(round(scene.ball_px[1]))
        cv2.circle(
            img,
            (bx, by),
            max(4, style.marker_radius // 2),
            style.ball_color,
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            img, (bx, by), max(4, style.marker_radius // 2), (0, 0, 0), 1, cv2.LINE_AA
        )
    if style.show_clock and scene.caption:
        cv2.putText(
            img,
            scene.caption,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return img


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
    bg = np.zeros((transform.h, transform.w, 3), dtype=np.uint8)
    bg[:] = style.pitch_color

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
                frame = _compose(bg, scene, style, transform)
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
