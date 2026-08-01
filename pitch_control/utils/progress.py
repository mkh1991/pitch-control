"""A tiny dependency-free CLI progress bar with rate + ETA.

Used as the ``progress`` callback for :func:`render_match_video`, but works for
any ``callback(done, total)`` loop.
"""

import sys
import time


class ProgressBar:
    """Callable ``bar(done, total)`` that renders an in-place terminal bar."""

    def __init__(self, width=30, stream=None, min_interval=0.1, prefix="  "):
        self.width = width
        self.stream = stream if stream is not None else sys.stderr
        self.min_interval = min_interval
        self.prefix = prefix
        self._t0 = None
        self._last = 0.0

    def __call__(self, done, total):
        now = time.perf_counter()
        if self._t0 is None:
            self._t0 = now
        # Throttle redraws, but always draw the final frame.
        if done < total and now - self._last < self.min_interval:
            return
        self._last = now
        frac = done / total if total else 1.0
        elapsed = now - self._t0
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else 0.0
        filled = int(self.width * frac)
        bar = "█" * filled + "·" * (self.width - filled)
        self.stream.write(
            f"\r{self.prefix}[{bar}] {done}/{total} {frac * 100:5.1f}%  "
            f"{rate:5.0f} fps  ETA {self._fmt(eta)}   "
        )
        self.stream.flush()
        if done >= total:
            self.stream.write("\n")
            self.stream.flush()

    @staticmethod
    def _fmt(seconds):
        s = int(seconds)
        if s >= 3600:
            return f"{s // 3600}h{(s % 3600) // 60:02d}m"
        if s >= 60:
            return f"{s // 60}m{s % 60:02d}s"
        return f"{s}s"
