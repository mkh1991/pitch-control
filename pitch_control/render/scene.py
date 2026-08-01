"""Backend-agnostic rendering primitives shared by every renderer.

Nothing here depends on a drawing backend: it turns a frame's data + a control
surface into pixel-space geometry and an RGB heatmap image. The cv2 video
renderer and any future live player (pygame / pyqtgraph) consume these same
primitives, so switching or adding a backend never touches the compute path.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def colormap_lut(name: str) -> np.ndarray:
    """256x3 uint8 BGR lookup table for a matplotlib colormap (LUT only, no draw)."""
    import matplotlib.cm as cm

    rgba = cm.get_cmap(name)(np.linspace(0.0, 1.0, 256))  # (256, 4) RGBA float
    rgb = (rgba[:, :3] * 255).astype(np.uint8)
    return rgb[:, ::-1].copy()  # -> BGR for cv2


@dataclass
class RenderStyle:
    """Backend-agnostic styling / overlay toggles."""

    color_mode: str = "possession"  # "home_away" | "possession"
    cmap: Optional[str] = None  # default depends on color_mode
    alpha: float = 0.62
    smooth: bool = True
    # BGR colours (cv2 convention)
    home_color: Tuple[int, int, int] = (40, 40, 200)
    away_color: Tuple[int, int, int] = (170, 60, 20)
    ball_color: Tuple[int, int, int] = (255, 255, 255)
    pitch_color: Tuple[int, int, int] = (60, 130, 60)
    line_color: Tuple[int, int, int] = (235, 235, 235)
    marker_radius: int = 11
    show_velocity: bool = True
    velocity_scale: float = 0.55
    show_jersey: bool = True
    show_ball: bool = True
    show_clock: bool = True
    width_px: int = 1280
    field_dimen: Tuple[float, float] = (106.0, 68.0)

    def default_cmap(self) -> str:
        if self.cmap:
            return self.cmap
        return "bwr" if self.color_mode == "home_away" else "turbo"


class PitchTransform:
    """Maps pitch metres (centre origin) <-> image pixels (top-left origin)."""

    def __init__(self, field_dimen=(106.0, 68.0), width_px=1280):
        self.length, self.width = field_dimen
        # keep even dimensions for yuv420p encoders
        self.w = width_px - (width_px % 2)
        h = int(round(self.w * self.width / self.length))
        self.h = h - (h % 2)

    def to_px(self, x, y):
        """Vectorised metres -> (px, py). Accepts scalars or arrays."""
        px = (np.asarray(x) + self.length / 2) / self.length * self.w
        py = (self.width / 2 - np.asarray(y)) / self.width * self.h
        return px, py

    @property
    def extent_px(self):
        return self.w, self.h


@dataclass
class FrameScene:
    """Everything a backend needs to draw one frame -- pure pixel-space data."""

    heatmap_bgr: np.ndarray  # (h, w, 3) uint8, already colour-mapped + upscaled
    home_px: np.ndarray  # (nh, 2)
    away_px: np.ndarray  # (na, 2)
    home_jersey: np.ndarray  # (nh,)
    away_jersey: np.ndarray  # (na,)
    home_vel_px: np.ndarray  # (nh, 2) arrow end points
    away_vel_px: np.ndarray  # (na, 2)
    ball_px: Optional[Tuple[float, float]]
    caption: str = ""


def surface_to_show(home_row, away_row, possession_row, color_mode):
    """Pick the surface to display for the chosen colour mode."""
    if color_mode == "home_away":
        return home_row
    if color_mode == "possession":
        return home_row if possession_row != 1 else away_row
    raise ValueError(f"unknown color_mode {color_mode!r}")


def build_heatmap_bgr(surface_row, ny, nx, lut, transform, smooth):
    """Colour-map a flat surface and upscale it to the pitch pixel size."""
    import cv2

    grid = np.clip(surface_row.reshape(ny, nx), 0.0, 1.0)
    idx = (grid * 255).astype(np.uint8)
    small = lut[idx]  # (ny, nx, 3) BGR via fancy-index
    interp = cv2.INTER_LINEAR if smooth else cv2.INTER_NEAREST
    return cv2.resize(small, transform.extent_px, interpolation=interp)


def build_scene(batch, r, home_row, away_row, ny, nx, lut, transform, style):
    """Assemble a :class:`FrameScene` from one frame's batch row + surfaces."""
    surface = surface_to_show(home_row, away_row, batch.possession[r], style.color_mode)
    heatmap = build_heatmap_bgr(surface, ny, nx, lut, transform, style.smooth)

    team = batch.team_ids[r]
    pos = batch.positions[r]
    vel = batch.velocities[r]
    present = team >= 0
    home_mask = present & (team == 0)
    away_mask = present & (team == 1)

    hx, hy = transform.to_px(pos[home_mask, 0], pos[home_mask, 1])
    ax, ay = transform.to_px(pos[away_mask, 0], pos[away_mask, 1])
    hvx, hvy = transform.to_px(
        pos[home_mask, 0] + vel[home_mask, 0] * style.velocity_scale,
        pos[home_mask, 1] + vel[home_mask, 1] * style.velocity_scale,
    )
    avx, avy = transform.to_px(
        pos[away_mask, 0] + vel[away_mask, 0] * style.velocity_scale,
        pos[away_mask, 1] + vel[away_mask, 1] * style.velocity_scale,
    )

    ball_px = None
    if style.show_ball and not np.isnan(batch.ball[r, 0]):
        bx, by = transform.to_px(batch.ball[r, 0], batch.ball[r, 1])
        ball_px = (float(bx), float(by))

    poss = {0: "Home", 1: "Away"}.get(int(batch.possession[r]), "-")
    caption = f"frame {int(batch.frame_ids[r])}  |  possession: {poss}"

    return FrameScene(
        heatmap_bgr=heatmap,
        home_px=np.column_stack([hx, hy]),
        away_px=np.column_stack([ax, ay]),
        home_jersey=batch.jersey_numbers[home_mask],
        away_jersey=batch.jersey_numbers[away_mask],
        home_vel_px=np.column_stack([hvx, hvy]),
        away_vel_px=np.column_stack([avx, avy]),
        ball_px=ball_px,
        caption=caption,
    )
