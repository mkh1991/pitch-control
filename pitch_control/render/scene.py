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
    import matplotlib

    cmap = matplotlib.colormaps[name]
    rgba = cmap(np.linspace(0.0, 1.0, 256))  # (256, 4) RGBA float
    rgb = (rgba[:, :3] * 255).astype(np.uint8)
    return rgb[:, ::-1].copy()  # -> BGR for cv2


@dataclass
class RenderStyle:
    """Backend-agnostic styling / overlay toggles."""

    # "home_away": static colours all game (red=Home controls, blue=Away).
    # "possession": highlights the in-possession team (colour meaning flips).
    color_mode: str = "home_away"
    cmap: Optional[str] = None  # default depends on color_mode
    alpha: float = 0.62
    smooth: bool = True
    # scoreboard
    home_name: str = "Home"
    away_name: str = "Away"
    show_scoreboard: bool = True
    # BGR colours (cv2 convention)
    home_color: Tuple[int, int, int] = (40, 40, 200)
    away_color: Tuple[int, int, int] = (170, 60, 20)
    ball_color: Tuple[int, int, int] = (255, 255, 255)
    pitch_color: Tuple[int, int, int] = (60, 130, 60)
    line_color: Tuple[int, int, int] = (235, 235, 235)
    marker_radius: int = 11
    show_velocity: bool = True
    velocity_scale: float = 0.55
    max_speed_kph: float = 36.0  # caps velocity-arrow length and velocity edits
    show_jersey: bool = True
    show_ball: bool = True
    show_clock: bool = True
    width_px: int = 1280
    field_dimen: Tuple[float, float] = (106.0, 68.0)
    show_control_pct: bool = False  # off by default; toggle with T in the player

    def default_cmap(self) -> str:
        if self.cmap:
            return self.cmap
        return "bwr" if self.color_mode == "home_away" else "turbo"

    @property
    def max_speed_ms(self) -> float:
        return self.max_speed_kph / 3.6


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

    def to_metres(self, px, py):
        """Inverse of :meth:`to_px`: pixels -> (x, y) in metres."""
        x = px / self.w * self.length - self.length / 2
        y = self.width / 2 - py / self.h * self.width
        return x, y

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
    scoreboard: str = ""
    control_home_pct: float = 0.5


def format_clock(time_s, period) -> str:
    """Match clock as ``MM:SS`` plus the half label."""
    total = int(round(float(time_s)))
    mm, ss = divmod(max(total, 0), 60)
    half = {1: "1H", 2: "2H"}.get(int(period), "")
    return f"{mm:02d}:{ss:02d} {half}".strip()


def build_scoreboard(batch, r, style) -> str:
    """``Home 1 - 0 Away    45:12 2H`` style banner text."""
    hs = (
        int(batch.home_score[r])
        if getattr(batch, "home_score", None) is not None
        else 0
    )
    as_ = (
        int(batch.away_score[r])
        if getattr(batch, "away_score", None) is not None
        else 0
    )
    clock = ""
    if getattr(batch, "times", None) is not None:
        clock = "   " + format_clock(batch.times[r], batch.periods[r])
    return f"{style.home_name} {hs} - {as_} {style.away_name}{clock}"


def cap_velocity(vel, cap_ms):
    """Clamp each velocity vector's magnitude to ``cap_ms`` (m/s), keeping direction."""
    vel = np.asarray(vel, dtype=float)
    if vel.size == 0:
        return vel
    speed = np.hypot(vel[:, 0], vel[:, 1])
    scale = np.where(speed > cap_ms, cap_ms / np.maximum(speed, 1e-9), 1.0)
    return vel * scale[:, None]


def control_percentages(home_row):
    """Fraction of grid cells each team more likely controls (home, away).

    A cell counts for home when its home-control probability exceeds 0.5;
    away gets the rest. ``home_row`` is the flat ``(G,)`` home-control array.
    """
    home_pct = float(np.mean(np.asarray(home_row) > 0.5))
    return home_pct, 1.0 - home_pct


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
    # Cap arrow length at a realistic top speed so fast/outlier velocities don't
    # draw absurdly long arrows (visual only; the model uses the true velocity).
    hv = cap_velocity(vel[home_mask], style.max_speed_ms)
    av = cap_velocity(vel[away_mask], style.max_speed_ms)
    hvx, hvy = transform.to_px(
        pos[home_mask, 0] + hv[:, 0] * style.velocity_scale,
        pos[home_mask, 1] + hv[:, 1] * style.velocity_scale,
    )
    avx, avy = transform.to_px(
        pos[away_mask, 0] + av[:, 0] * style.velocity_scale,
        pos[away_mask, 1] + av[:, 1] * style.velocity_scale,
    )

    ball_px = None
    if style.show_ball and not np.isnan(batch.ball[r, 0]):
        bx, by = transform.to_px(batch.ball[r, 0], batch.ball[r, 1])
        ball_px = (float(bx), float(by))

    poss = {0: "Home", 1: "Away"}.get(int(batch.possession[r]), "-")
    caption = f"frame {int(batch.frame_ids[r])}  |  possession: {poss}"
    scoreboard = build_scoreboard(batch, r, style) if style.show_scoreboard else ""
    control_home_pct, _ = control_percentages(home_row)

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
        scoreboard=scoreboard,
        control_home_pct=control_home_pct,
    )
