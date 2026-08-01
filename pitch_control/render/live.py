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

Controls: SPACE play/pause, LEFT/RIGHT step, UP/DOWN speed, R reset edits,
drag a player with the mouse, ESC/Q quit.
"""

import numpy as np

from ..sequence import home_away_surface_chunks, make_grid
from .draw import compose_frame, make_background
from .scene import PitchTransform, RenderStyle, build_scene, colormap_lut


def _frame_view(batch, idx):
    """A single-frame BatchArrays view (shares the batch's arrays, incl. edits)."""
    from ..data.metrica_match import BatchArrays

    sl = slice(idx, idx + 1)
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


class MatchPlayer:
    """Precomputes surfaces for a segment and renders/edits frames on demand."""

    def __init__(self, batch, model="fast", n_grid_x=64, style=None, config=None):
        self.style = style or RenderStyle()
        self.model = model
        self.config = config
        # Make positions editable in place; all reads/writes go through this array.
        batch.positions = batch.positions.copy()
        self._original_positions = batch.positions.copy()
        self.batch = batch
        self.n = batch.positions.shape[0]

        self.transform = PitchTransform(self.style.field_dimen, self.style.width_px)
        self.grid, self.nx, self.ny = make_grid(self.style.field_dimen, n_grid_x)
        self.lut = colormap_lut(self.style.default_cmap())
        self.bg = make_background(self.transform, self.style)

        self.home, self.away = self._compute_all()

        self.idx = 0
        self.playing = True
        self.speed = 1.0
        self.dragging = None  # global player index being dragged

    # -- compute ------------------------------------------------------------- #
    def _compute_all(self):
        homes, aways = [], []
        for _sl, h, a in home_away_surface_chunks(
            self.batch, self.grid, self.model, self.config, chunk_size=1024
        ):
            homes.append(h)
            aways.append(a)
        return np.vstack(homes), np.vstack(aways)

    def recompute_frame(self, idx):
        """Recompute a single (possibly edited) frame; update caches in place."""
        for _sl, h, a in home_away_surface_chunks(
            _frame_view(self.batch, idx),
            self.grid,
            self.model,
            self.config,
            chunk_size=1,
        ):
            self.home[idx] = h[0]
            self.away[idx] = a[0]
            return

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

    def reset_edits(self):
        self.batch.positions[:] = self._original_positions
        self.home, self.away = self._compute_all()

    # -- rendering ----------------------------------------------------------- #
    def render_frame(self, idx=None):
        """Compose the current frame and return it as an RGB uint8 image."""
        idx = self.idx if idx is None else idx
        scene = build_scene(
            self.batch,
            idx,
            self.home[idx],
            self.away[idx],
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
        scene = build_scene(
            self.batch,
            idx,
            self.home[idx],
            self.away[idx],
            self.ny,
            self.nx,
            self.lut,
            self.transform,
            self.style,
        )
        cv2.imwrite(path, compose_frame(self.bg, scene, self.style, self.transform))

    # -- interactive loop ---------------------------------------------------- #
    def run(self, fps=25, caption="Pitch Control"):
        """Open a window and run the interactive loop (needs a real display)."""
        import pygame

        pygame.init()
        screen = pygame.display.set_mode((self.transform.w, self.transform.h))
        pygame.display.set_caption(caption)
        clock = pygame.time.Clock()
        accumulator = 0.0
        running = True
        while running:
            for event in pygame.event.get():
                running = self._handle_event(event, running)
            if self.playing and self.dragging is None:
                accumulator += self.speed
                while accumulator >= 1.0:
                    self.idx = (self.idx + 1) % self.n
                    accumulator -= 1.0
            frame = self.render_frame()
            surf = pygame.image.frombuffer(
                frame.tobytes(), (self.transform.w, self.transform.h), "RGB"
            )
            screen.blit(surf, (0, 0))
            pygame.display.flip()
            clock.tick(fps)
        pygame.quit()

    def _handle_event(self, event, running):
        import pygame

        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_ESCAPE, pygame.K_q):
                return False
            if event.key == pygame.K_SPACE:
                self.playing = not self.playing
            elif event.key == pygame.K_LEFT:
                self.idx = (self.idx - 1) % self.n
            elif event.key == pygame.K_RIGHT:
                self.idx = (self.idx + 1) % self.n
            elif event.key == pygame.K_UP:
                self.speed = min(self.speed * 2, 8.0)
            elif event.key == pygame.K_DOWN:
                self.speed = max(self.speed / 2, 0.125)
            elif event.key == pygame.K_r:
                self.reset_edits()
        elif event.type == pygame.MOUSEBUTTONDOWN:
            self.dragging = self.pick_player(*event.pos)
        elif event.type == pygame.MOUSEMOTION and self.dragging is not None:
            self.move_player(self.dragging, *event.pos)
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = None
        return running
