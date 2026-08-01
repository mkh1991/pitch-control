"""Shared frame compositor: turn a FrameScene into a BGR image with cv2.

Both the offline video renderer and the live pygame player draw the *same*
pixels through this module -- they differ only in what they do with the finished
image (ffmpeg-encode vs blit to a window). Keeping the drawing here is what makes
the file and interactive backends visually identical and cheap to keep in sync.
"""

import cv2
import numpy as np

from .scene import PitchTransform, RenderStyle


def make_background(transform: PitchTransform, style: RenderStyle) -> np.ndarray:
    bg = np.zeros((transform.h, transform.w, 3), dtype=np.uint8)
    bg[:] = style.pitch_color
    return bg


def _pitch_line_segments(length, width):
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
    for sx in (-1, 1):
        gx = sx * hl
        for d, w in ((box_d, box_w), (six_d, six_w)):
            ix = gx - sx * d
            segs += [
                ((gx, -w / 2), (ix, -w / 2)),
                ((ix, -w / 2), (ix, w / 2)),
                ((ix, w / 2), (gx, w / 2)),
            ]
    return segs


def draw_pitch(img, transform, style):
    for (x1, y1), (x2, y2) in _pitch_line_segments(transform.length, transform.width):
        p1 = tuple(int(round(v)) for v in np.ravel(transform.to_px(x1, y1)))
        p2 = tuple(int(round(v)) for v in np.ravel(transform.to_px(x2, y2)))
        cv2.line(img, p1, p2, style.line_color, 2, cv2.LINE_AA)
    cx, cy = (int(round(float(v))) for v in np.ravel(transform.to_px(0.0, 0.0)))
    r_px = int(round(9.15 / transform.length * transform.w))
    cv2.circle(img, (cx, cy), r_px, style.line_color, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 3, style.line_color, -1, cv2.LINE_AA)


def draw_players(img, pts, jerseys, vel_pts, color, style):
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


def draw_scoreboard(img, text, style):
    w = img.shape[1]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
    pad = 10
    bw, bh = tw + 2 * pad, th + 2 * pad
    x0 = (w - bw) // 2
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, 8), (x0 + bw, 8 + bh), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)
    cv2.putText(
        img,
        text,
        (x0 + pad, 8 + pad + th),
        cv2.FONT_HERSHEY_DUPLEX,
        0.7,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def compose_frame(bg, scene, style, transform):
    """Blend heatmap over the pitch and draw all overlays; return a BGR image."""
    img = cv2.addWeighted(scene.heatmap_bgr, style.alpha, bg, 1.0 - style.alpha, 0.0)
    draw_pitch(img, transform, style)
    draw_players(
        img,
        scene.away_px,
        scene.away_jersey,
        scene.away_vel_px,
        style.away_color,
        style,
    )
    draw_players(
        img,
        scene.home_px,
        scene.home_jersey,
        scene.home_vel_px,
        style.home_color,
        style,
    )
    if scene.ball_px is not None:
        bx, by = int(round(scene.ball_px[0])), int(round(scene.ball_px[1]))
        rad = max(4, style.marker_radius // 2)
        cv2.circle(img, (bx, by), rad, style.ball_color, -1, cv2.LINE_AA)
        cv2.circle(img, (bx, by), rad, (0, 0, 0), 1, cv2.LINE_AA)
    if style.show_scoreboard and scene.scoreboard:
        draw_scoreboard(img, scene.scoreboard, style)
    return img
