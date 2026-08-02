"""Interactive pygame player for pitch-control sequences.

Plays a loaded match segment in a window with playback controls, and -- the
payoff of the fast compute -- lets you drag a player to a new position and watch
the control surface recompute live (one frame recomputes in well under a
millisecond).

The player draws through the same shared compositor as the video renderer
(:mod:`pitch_control.render.draw`); pygame only owns the window, the event loop,
and blitting. Rendering a frame is display-independent, so the logic is testable
headlessly (``SDL_VIDEODRIVER=dummy``) even though the live window needs a real
display.

Controls: SPACE play/pause; LEFT/RIGHT tap = step one frame, hold = fast-forward
/ rewind, double-tap-and-hold = faster; HOME/END start/end; PGUP/PGDN +/-5s;
N/P jump to next/prev event; UP/DOWN speed; L loop; C colour mode; J jerseys;
V velocity arrows; T control-% bar; I hover-inspect; S screenshot; R reset
edits; H help; click/drag the scrub bar to seek; drag a player / its velocity
arrow / the ball to edit; ESC/Q quit.
"""

import collections

import numpy as np

from ..sequence import home_away_surface_chunks, make_grid, stride_for
from .draw import compose_frame, make_background
from .scene import (
    PitchTransform,
    RenderStyle,
    build_scene,
    colormap_lut,
    control_percentages,
)


def _frame_view(batch, idx, positions=None, velocities=None, ball=None):
    """A single-frame BatchArrays view.

    By default shares ``batch``'s own arrays (incl. any live edits). Pass
    ``positions``/``velocities``/``ball`` to build a view sourced from other
    arrays of the same shape (e.g. the pre-edit originals) while still reusing
    ``batch`` for everything that isn't editable (team ids, jerseys, ...).
    """
    from ..data.metrica_match import BatchArrays

    sl = slice(idx, idx + 1)
    positions = batch.positions if positions is None else positions
    velocities = batch.velocities if velocities is None else velocities
    ball = batch.ball if ball is None else ball
    return BatchArrays(
        frame_ids=batch.frame_ids[sl],
        positions=positions[sl],
        velocities=velocities[sl],
        max_speeds=batch.max_speeds[sl],
        accelerations=batch.accelerations[sl],
        reaction_times=batch.reaction_times[sl],
        team_ids=batch.team_ids[sl],
        is_gk=batch.is_gk[sl],
        ball=ball[sl],
        possession=batch.possession[sl],
        jersey_numbers=batch.jersey_numbers,
        times=batch.times[sl],
        periods=batch.periods[sl],
        home_score=batch.home_score[sl],
        away_score=batch.away_score[sl],
    )


class MatchPlayer:
    """Streams a match: computes each frame's control surface on demand.

    Lazy by default -- startup is instant and memory is tiny even for a full
    match, because surfaces are computed as frames are shown and kept in a small
    LRU cache (a full 90-min match plays with ~0.1s startup). Pass ``lazy=False``
    to precompute every keyframe up front instead.
    """

    def __init__(
        self,
        batch,
        model="fast",
        n_grid_x=64,
        style=None,
        config=None,
        events=None,
        fps=25,
        surface_fps=10.0,
        lazy=True,
        cache_size=4096,
    ):
        self.style = style or RenderStyle()
        self.model = model
        self.config = config
        self.fps = fps
        self.surface_fps = surface_fps
        self.stride = stride_for(fps, surface_fps)
        # lazy: compute surfaces on demand as frames are shown (video-player style,
        # instant start, tiny memory). Non-lazy precomputes every keyframe up front.
        self.lazy = lazy
        self._cache_size = cache_size
        self._kf_cache = collections.OrderedDict()  # keyframe -> (home_row, away_row)
        self._override = {}  # display idx -> (home_row, away_row) for edited frames
        self._baseline_cache = {}  # display idx -> unedited home_pct
        # Make positions/velocities/ball editable in place; keep originals for reset.
        batch.positions = batch.positions.copy()
        batch.velocities = batch.velocities.copy()
        batch.ball = batch.ball.copy()
        self._original_positions = batch.positions.copy()
        self._original_velocities = batch.velocities.copy()
        self._original_ball = batch.ball.copy()
        self.batch = batch
        self.n = batch.positions.shape[0]

        self.transform = PitchTransform(self.style.field_dimen, self.style.width_px)
        self.grid, self.nx, self.ny = make_grid(self.style.field_dimen, n_grid_x)
        self.lut = colormap_lut(self.style.default_cmap())
        self.bg = make_background(self.transform, self.style)

        self.home = self.away = None
        if not self.lazy:
            self.home, self.away = self._compute_all()

        self.idx = 0
        self.playing = True
        self.speed = 1.0
        self.loop = True
        self.show_help = False
        self.show_hover_inspect = False  # off by default; toggle with T
        self.dragging = None  # active drag handle, or ("seek", None), or None
        self._hover_px = None  # last mouse position while not dragging, or None
        self._nav = {
            d: {
                "down": False,
                "down_t": 0,
                "release_t": -100000,
                "fast": False,
                "scrubbed": False,
            }
            for d in (-1, 1)
        }
        self._build_events(events)

    def _build_events(self, events):
        """Map event markers (by frame id) to batch indices, sorted by index."""
        self.events = []
        if events:
            fids = self.batch.frame_ids
            for m in events:
                f = m["frame"]
                if f < fids[0] or f > fids[-1]:
                    continue
                idx = int(min(np.searchsorted(fids, f), self.n - 1))
                self.events.append((idx, m))
            self.events.sort(key=lambda t: t[0])
        self.event_indices = np.array([i for i, _ in self.events], dtype=int)

    def next_event(self):
        """Seek to the first event after the current frame."""
        if len(self.event_indices) == 0:
            return
        pos = int(np.searchsorted(self.event_indices, self.idx, side="right"))
        if pos < len(self.event_indices):
            self.seek_index(int(self.event_indices[pos]))

    def prev_event(self):
        """Seek to the last event before the current frame."""
        if len(self.event_indices) == 0:
            return
        pos = int(np.searchsorted(self.event_indices, self.idx, side="left")) - 1
        if pos >= 0:
            self.seek_index(int(self.event_indices[pos]))

    def current_event_label(self, window=6):
        """Label of an event at (or within ``window`` frames of) the current idx."""
        for idx, m in self.events:
            if abs(idx - self.idx) <= window:
                return m["label"]
        return ""

    # -- compute ------------------------------------------------------------- #
    def _surface_index(self, idx):
        """Keyframe surface row that display frame ``idx`` uses."""
        return idx // self.stride

    def _compute_all(self):
        """Precompute surfaces at keyframes only (every ``stride`` frames)."""
        kf_batch = (
            self.batch
            if self.stride <= 1
            else self.batch.index(np.arange(0, self.n, self.stride))
        )
        homes, aways = [], []
        for _sl, h, a in home_away_surface_chunks(
            kf_batch, self.grid, self.model, self.config, chunk_size=1024
        ):
            homes.append(h)
            aways.append(a)
        return np.vstack(homes), np.vstack(aways)

    def recompute_frame(self, idx):
        """Recompute the exact (possibly edited) frame ``idx`` and cache it.

        Edited frames are stored as overrides so the displayed surface exactly
        matches the edit, regardless of the keyframe stride used for playback.
        """
        for _sl, h, a in home_away_surface_chunks(
            _frame_view(self.batch, idx),
            self.grid,
            self.model,
            self.config,
            chunk_size=1,
        ):
            self._override[idx] = (h[0], a[0])
            return

    def _compute_keyframe(self, k):
        """Compute one keyframe's surfaces on demand (single-frame kernel call)."""
        row = min(k * self.stride, self.n - 1)
        for _sl, h, a in home_away_surface_chunks(
            _frame_view(self.batch, row),
            self.grid,
            self.model,
            self.config,
            chunk_size=1,
        ):
            return h[0], a[0]

    def _surface_rows(self, idx):
        if idx in self._override:
            return self._override[idx]
        k = self._surface_index(idx)
        if not self.lazy:
            return self.home[k], self.away[k]
        cache = self._kf_cache
        if k in cache:
            cache.move_to_end(k)  # LRU touch
            return cache[k]
        val = self._compute_keyframe(k)
        cache[k] = val
        if len(cache) > self._cache_size:
            cache.popitem(last=False)  # evict least-recently-used
        return val

    def baseline_home_pct(self, idx):
        """Home control %% for frame ``idx`` computed from the ORIGINAL (unedited)
        positions/velocities/ball, regardless of any live edits. Cached per idx
        since the originals never change.
        """
        if idx in self._baseline_cache:
            return self._baseline_cache[idx]
        view = _frame_view(
            self.batch,
            idx,
            positions=self._original_positions,
            velocities=self._original_velocities,
            ball=self._original_ball,
        )
        pct = 0.5
        for _sl, h, _a in home_away_surface_chunks(
            view, self.grid, self.model, self.config, chunk_size=1
        ):
            pct = control_percentages(h[0])[0]
            break
        self._baseline_cache[idx] = pct
        return pct

    def control_delta(self, idx):
        """Current home control %% minus the unedited baseline, for frame ``idx``."""
        home_row, _away_row = self._surface_rows(idx)
        current = control_percentages(home_row)[0]
        return current - self.baseline_home_pct(idx)

    def value_at_pixel(self, mx, my):
        """Home-control probability of the current frame's nearest grid cell to a
        pixel, or ``None`` if the pixel falls outside the pitch.
        """
        length, width = self.style.field_dimen
        x, y = self.transform.to_metres(mx, my)
        if not (-length / 2 <= x <= length / 2 and -width / 2 <= y <= width / 2):
            return None
        col = 0 if self.nx <= 1 else round((x + length / 2) / length * (self.nx - 1))
        row = 0 if self.ny <= 1 else round((y + width / 2) / width * (self.ny - 1))
        col = int(min(max(col, 0), self.nx - 1))
        row = int(min(max(row, 0), self.ny - 1))
        home_row, _away_row = self._surface_rows(self.idx)
        return float(home_row[row * self.nx + col])

    # -- editing ------------------------------------------------------------- #
    def pick_player(self, mx, my, radius_px=None):
        """Nearest present player to a pixel location, or None."""
        radius = radius_px or self.style.marker_radius * 1.8
        team = self.batch.team_ids[self.idx]
        px, py = self.transform.to_px(
            self.batch.positions[self.idx, :, 0], self.batch.positions[self.idx, :, 1]
        )
        best, best_d = None, radius
        for p in range(len(team)):
            if team[p] < 0:
                continue
            d = float(np.hypot(px[p] - mx, py[p] - my))
            if d < best_d:
                best, best_d = p, d
        return best

    def move_player(self, p, mx, my):
        """Set player ``p`` to a pixel location (this frame) and recompute."""
        x, y = self.transform.to_metres(mx, my)
        self.batch.positions[self.idx, p] = (x, y)
        self.recompute_frame(self.idx)

    def pick_handle(self, mx, my):
        """What's under the cursor: ('velocity', p), ('player', p), ('ball', None).

        Velocity-arrow tips are checked first (only for arrows long enough to grab
        apart from the body), then player bodies, then the ball.
        """
        r = self.idx
        team = self.batch.team_ids[r]
        pos = self.batch.positions[r]
        vel = self.batch.velocities[r]
        px, py = self.transform.to_px(pos[:, 0], pos[:, 1])
        tipx, tipy = self.transform.to_px(
            pos[:, 0] + vel[:, 0] * self.style.velocity_scale,
            pos[:, 1] + vel[:, 1] * self.style.velocity_scale,
        )
        tip_r = self.style.marker_radius * 1.2
        body_r = self.style.marker_radius * 1.8

        best, best_d = None, tip_r
        for p in range(len(team)):
            if team[p] < 0:
                continue
            if np.hypot(tipx[p] - px[p], tipy[p] - py[p]) < body_r:
                continue  # arrow too short to grab separately from the body
            d = float(np.hypot(tipx[p] - mx, tipy[p] - my))
            if d < best_d:
                best, best_d = p, d
        if best is not None:
            return ("velocity", best)

        body = self.pick_player(mx, my, radius_px=body_r)
        if body is not None:
            return ("player", body)

        if self.style.show_ball and not np.isnan(self.batch.ball[r, 0]):
            bx, by = self.transform.to_px(self.batch.ball[r, 0], self.batch.ball[r, 1])
            if np.hypot(float(bx) - mx, float(by) - my) < body_r:
                return ("ball", None)
        return None

    def apply_handle(self, handle, mx, my):
        """Apply a drag for a handle from :meth:`pick_handle`, then recompute."""
        kind, p = handle
        x, y = self.transform.to_metres(mx, my)
        r = self.idx
        if kind == "player":
            self.batch.positions[r, p] = (x, y)
        elif kind == "velocity":
            pos = self.batch.positions[r, p]
            vx = (x - pos[0]) / self.style.velocity_scale
            vy = (y - pos[1]) / self.style.velocity_scale
            cap = self.style.max_speed_ms  # clamp to a realistic top speed
            speed = np.hypot(vx, vy)
            if speed > cap:
                vx, vy = vx * cap / speed, vy * cap / speed
            self.batch.velocities[r, p] = (vx, vy)
        elif kind == "ball":
            self.batch.ball[r] = (x, y)
        self.recompute_frame(r)

    def reset_edits(self):
        self.batch.positions[:] = self._original_positions
        self.batch.velocities[:] = self._original_velocities
        self.batch.ball[:] = self._original_ball
        self._override.clear()
        self._kf_cache.clear()
        if not self.lazy:
            self.home, self.away = self._compute_all()

    # -- rendering ----------------------------------------------------------- #
    def render_frame(self, idx=None):
        """Compose the current frame and return it as an RGB uint8 image."""
        idx = self.idx if idx is None else idx
        home_row, away_row = self._surface_rows(idx)
        scene = build_scene(
            self.batch,
            idx,
            home_row,
            away_row,
            self.ny,
            self.nx,
            self.lut,
            self.transform,
            self.style,
        )
        bgr = compose_frame(self.bg, scene, self.style, self.transform)
        return np.ascontiguousarray(bgr[:, :, ::-1])  # -> RGB for pygame

    def save_frame(self, path, idx=None):
        """Write one composed frame to a PNG (works headless)."""
        import cv2

        idx = self.idx if idx is None else idx
        home_row, away_row = self._surface_rows(idx)
        scene = build_scene(
            self.batch,
            idx,
            home_row,
            away_row,
            self.ny,
            self.nx,
            self.lut,
            self.transform,
            self.style,
        )
        cv2.imwrite(path, compose_frame(self.bg, scene, self.style, self.transform))

    # -- transport (testable, no pygame) ------------------------------------- #
    def seek_index(self, idx):
        """Jump to an absolute frame index (clamped)."""
        self.idx = int(min(max(idx, 0), self.n - 1))

    def seek_fraction(self, frac):
        """Jump to a position given as a 0..1 fraction of the segment."""
        self.seek_index(round(float(frac) * (self.n - 1)))

    def jump_seconds(self, seconds):
        """Jump forward/back by a number of seconds (at the playback fps)."""
        self.seek_index(self.idx + int(round(seconds * self.fps)))

    def _advance(self, accumulator):
        """Advance playback by ``speed`` frames; handle end-of-segment."""
        accumulator += self.speed
        while accumulator >= 1.0:
            if self.idx >= self.n - 1:
                if self.loop:
                    self.idx = 0
                else:
                    self.playing = False
                    return 0.0
            else:
                self.idx += 1
            accumulator -= 1.0
        return accumulator

    # -- video-player arrow nav: tap=step, hold=FF/RW, 2x-tap+hold=faster ----- #
    _TAP_MS = 200  # press shorter than this (without scrubbing) counts as a tap
    _DOUBLE_TAP_MS = 300  # a press this soon after a release arms "fast" scrub
    _HOLD_RATE = 4  # frames advanced per tick while held
    _FAST_RATE = 16  # frames per tick when double-tapped-and-held

    def _nav_state(self, direction):
        return self._nav[direction]

    def nav_press(self, direction, now_ms):
        """Arrow pressed (direction -1 = rewind, +1 = fast-forward)."""
        s = self._nav[direction]
        s["fast"] = (now_ms - s["release_t"]) < self._DOUBLE_TAP_MS
        s["down"] = True
        s["down_t"] = now_ms
        s["scrubbed"] = False

    def nav_release(self, direction, now_ms):
        """Arrow released: a quick press with no scrub is a single-frame step."""
        s = self._nav[direction]
        if s["down"] and not s["scrubbed"] and (now_ms - s["down_t"]) < self._TAP_MS:
            self.seek_index(self.idx + direction)
        s["down"] = False
        s["release_t"] = now_ms
        s["fast"] = False

    def nav_scrubbing(self, now_ms):
        return any(
            s["down"] and (now_ms - s["down_t"]) >= self._TAP_MS
            for s in self._nav.values()
        )

    def nav_tick(self, now_ms):
        """While an arrow is held past the tap threshold, scrub continuously."""
        for direction, s in self._nav.items():
            if s["down"] and (now_ms - s["down_t"]) >= self._TAP_MS:
                rate = self._FAST_RATE if s["fast"] else self._HOLD_RATE
                self.seek_index(self.idx + direction * rate)
                s["scrubbed"] = True

    def _seek_rect(self):
        """(x, y, w, h) of the scrub bar in screen pixels."""
        w, h = self.transform.w, self.transform.h
        margin = 24
        return (margin, h - 26, w - 2 * margin, 12)

    # -- interactive loop ---------------------------------------------------- #
    def run(self, fps=None, caption="Pitch Control"):
        """Open a window and run the interactive loop (needs a real display)."""
        import pygame

        if fps is not None and fps != self.fps:
            self.fps = fps
            new_stride = stride_for(fps, self.surface_fps)
            if new_stride != self.stride:
                self.stride = new_stride
                self._override.clear()
                self._kf_cache.clear()
                if not self.lazy:
                    self.home, self.away = self._compute_all()
        fps = self.fps
        pygame.init()
        screen = pygame.display.set_mode((self.transform.w, self.transform.h))
        pygame.display.set_caption(caption)
        self._font = pygame.font.SysFont("menlo,consolas,monospace", 15)
        clock = pygame.time.Clock()
        accumulator = 0.0
        running = True
        while running:
            for event in pygame.event.get():
                running = self._handle_event(event, running)
            now_ms = pygame.time.get_ticks()
            self.nav_tick(now_ms)
            scrubbing = self.nav_scrubbing(now_ms)
            if self.playing and self.dragging is None and not scrubbing:
                accumulator = self._advance(accumulator)
            frame = self.render_frame()
            surf = pygame.image.frombuffer(
                frame.tobytes(), (self.transform.w, self.transform.h), "RGB"
            )
            screen.blit(surf, (0, 0))
            self._draw_hud(pygame, screen)
            pygame.display.flip()
            clock.tick(fps)
        pygame.quit()

    _HELP_LINES = [
        "SPACE play/pause    R reset edits",
        "LEFT/RIGHT tap=step, hold=FF/RW, 2x-tap+hold=faster",
        "HOME/END start/end  PGUP/PGDN +/-5s  N/P events",
        "L loop  C colour  J jersey  V vel  T control%  I inspect  S screenshot",
        "drag: player / velocity-arrow / ball    ESC quit",
    ]

    def _draw_hud(self, pygame, screen):
        h = self.transform.h
        # scrub bar
        x, y, bw, bh = self._seek_rect()
        pygame.draw.rect(screen, (0, 0, 0), (x - 2, y - 2, bw + 4, bh + 4))
        pygame.draw.rect(screen, (90, 90, 90), (x, y, bw, bh))
        frac = self.idx / max(self.n - 1, 1)
        pygame.draw.rect(screen, (230, 230, 230), (x, y, int(bw * frac), bh))
        # event markers (goals taller/gold, else team-coloured)
        for e_idx, m in self.events:
            ex = x + int(bw * (e_idx / max(self.n - 1, 1)))
            if m["is_goal"]:
                colour, top = (255, 200, 0), y - 9
            elif m["team"] == "home":
                colour, top = (220, 60, 60), y - 5
            elif m["team"] == "away":
                colour, top = (70, 100, 230), y - 5
            else:
                colour, top = (200, 200, 200), y - 5
            pygame.draw.rect(screen, colour, (ex - 1, top, 3, y + bh - top))
        px = x + int(bw * frac)
        pygame.draw.circle(screen, (255, 255, 255), (px, y + bh // 2), 7)
        # status line
        state = "PLAY" if self.playing else "PAUSE"
        status = (
            f"{state}  x{self.speed:g}   frame {self.idx + 1}/{self.n}"
            f"   loop {'on' if self.loop else 'off'}   [H] help  [N/P] events"
        )
        screen.blit(self._font.render(status, True, (255, 255, 255)), (24, h - 48))
        label = self.current_event_label()
        if label:
            surf = self._font.render(label, True, (255, 220, 90))
            screen.blit(surf, (24, h - 70))
        self._draw_velocity_readout(pygame, screen)
        self._draw_edit_delta(pygame, screen)
        self._draw_hover_inspect(pygame, screen)
        if self.show_help:
            self._draw_help_panel(pygame, screen)

    def _draw_velocity_readout(self, pygame, screen):
        """While dragging a velocity arrow, show that player's speed in kph."""
        if not (self.dragging and self.dragging[0] == "velocity"):
            return
        p = self.dragging[1]
        v = self.batch.velocities[self.idx, p]
        kph = float(np.hypot(v[0], v[1])) * 3.6
        capped = kph >= self.style.max_speed_kph - 1e-6
        text = f"#{int(self.batch.jersey_numbers[p])}  {kph:.1f} km/h"
        if capped:
            text += "  (max)"
        px, py = self.transform.to_px(
            self.batch.positions[self.idx, p, 0], self.batch.positions[self.idx, p, 1]
        )
        colour = (255, 170, 60) if capped else (255, 255, 255)
        surf = self._font.render(text, True, colour)
        screen.blit(surf, (int(px) + 14, int(py) - 10))

    def _draw_edit_delta(self, pygame, screen):
        """While an edit handle is active, ghost the original position and show
        the resulting shift in home control %% vs. the unedited baseline.
        """
        if not (self.dragging and self.dragging[0] in ("player", "velocity", "ball")):
            return
        kind, p = self.dragging
        if kind == "ball":
            cx, cy = self.transform.to_px(*self.batch.ball[self.idx])
        else:
            cx, cy = self.transform.to_px(*self.batch.positions[self.idx, p])
            # faint ring at the dragged player's original (pre-edit) position
            ox, oy = self.transform.to_px(*self._original_positions[self.idx, p])
            pygame.draw.circle(
                screen,
                (255, 255, 255),
                (int(ox), int(oy)),
                self.style.marker_radius,
                1,
            )
        delta = self.control_delta(self.idx)
        text = f"Δ home control {delta * 100:+.1f}%"
        surf = self._font.render(text, True, (255, 255, 90))
        screen.blit(surf, (int(cx) + 14, int(cy) + 14))

    def _draw_hover_inspect(self, pygame, screen):
        """Show the home-control probability under the cursor when idle (opt-in)."""
        if not self.show_hover_inspect:
            return
        if self.dragging is not None or self._hover_px is None:
            return
        mx, my = self._hover_px
        val = self.value_at_pixel(mx, my)
        if val is None:
            return
        text = f"P(home) = {val * 100:.0f}%"
        surf = self._font.render(text, True, (255, 255, 255))
        screen.blit(surf, (int(mx) + 14, int(my) - 10))

    def _draw_help_panel(self, pygame, screen):
        pad = 14
        surfaces = [
            self._font.render(t, True, (255, 255, 255)) for t in self._HELP_LINES
        ]
        pw = max(s.get_width() for s in surfaces) + 2 * pad
        ph = sum(s.get_height() + 4 for s in surfaces) + 2 * pad
        panel = pygame.Surface((pw, ph))
        panel.set_alpha(220)
        panel.fill((20, 20, 20))
        screen.blit(panel, (24, 40))
        yy = 40 + pad
        for s in surfaces:
            screen.blit(s, (24 + pad, yy))
            yy += s.get_height() + 4

    def _handle_event(self, event, running):
        import pygame

        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_LEFT:
                self.nav_press(-1, pygame.time.get_ticks())
            elif event.key == pygame.K_RIGHT:
                self.nav_press(1, pygame.time.get_ticks())
            else:
                return self._handle_key(pygame, event)
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_LEFT:
                self.nav_release(-1, pygame.time.get_ticks())
            elif event.key == pygame.K_RIGHT:
                self.nav_release(1, pygame.time.get_ticks())
        elif event.type == pygame.MOUSEBUTTONDOWN:
            x, y, bw, bh = self._seek_rect()
            if y - 6 <= event.pos[1] <= y + bh + 6:  # click on the scrub bar
                self.dragging = ("seek", None)
                self.seek_fraction((event.pos[0] - x) / bw)
            else:
                self.dragging = self.pick_handle(*event.pos)
        elif event.type == pygame.MOUSEMOTION:
            if self.dragging is not None:
                if self.dragging[0] == "seek":
                    x, _y, bw, _bh = self._seek_rect()
                    self.seek_fraction((event.pos[0] - x) / bw)
                else:
                    self.apply_handle(self.dragging, *event.pos)
            else:
                self._hover_px = event.pos
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = None
        return running

    def _handle_key(self, pygame, event):
        key = event.key
        if key in (pygame.K_ESCAPE, pygame.K_q):
            return False
        actions = {
            pygame.K_SPACE: lambda: setattr(self, "playing", not self.playing),
            pygame.K_HOME: lambda: self.seek_index(0),
            pygame.K_END: lambda: self.seek_index(self.n - 1),
            pygame.K_PAGEUP: lambda: self.jump_seconds(5),
            pygame.K_PAGEDOWN: lambda: self.jump_seconds(-5),
            pygame.K_UP: lambda: setattr(self, "speed", min(self.speed * 2, 8.0)),
            pygame.K_DOWN: lambda: setattr(self, "speed", max(self.speed / 2, 0.125)),
            pygame.K_r: self.reset_edits,
            pygame.K_l: lambda: setattr(self, "loop", not self.loop),
            pygame.K_h: lambda: setattr(self, "show_help", not self.show_help),
            pygame.K_j: lambda: setattr(
                self.style, "show_jersey", not self.style.show_jersey
            ),
            pygame.K_v: lambda: setattr(
                self.style, "show_velocity", not self.style.show_velocity
            ),
            pygame.K_c: self._toggle_color_mode,
            pygame.K_t: lambda: setattr(
                self.style, "show_control_pct", not self.style.show_control_pct
            ),
            pygame.K_i: lambda: setattr(
                self, "show_hover_inspect", not self.show_hover_inspect
            ),
            pygame.K_s: self._screenshot,
            pygame.K_n: self.next_event,
            pygame.K_p: self.prev_event,
        }
        action = actions.get(key)
        if action is not None:
            action()
        return True

    def _toggle_color_mode(self):
        self.style.color_mode = (
            "possession" if self.style.color_mode == "home_away" else "home_away"
        )

    def _screenshot(self, path=None):
        path = path or f"screenshot_frame_{int(self.batch.frame_ids[self.idx])}.png"
        self.save_frame(path)
        return path
