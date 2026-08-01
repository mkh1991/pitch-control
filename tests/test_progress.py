"""Tests for the CLI progress bar."""

import io

from pitch_control.utils.progress import ProgressBar


def test_progress_bar_draws_and_finishes():
    buf = io.StringIO()
    bar = ProgressBar(width=10, stream=buf, min_interval=0.0)
    total = 5
    for i in range(1, total + 1):
        bar(i, total)
    out = buf.getvalue()
    assert "5/5" in out and "100.0%" in out
    assert out.endswith("\n")  # final draw terminates the line
    assert "\r" in out  # in-place updates


def test_progress_bar_throttles():
    buf = io.StringIO()
    bar = ProgressBar(width=10, stream=buf, min_interval=1e9)  # never redraw early
    for i in range(1, 10):
        bar(i, 10)
    # Only the final (done == total) frame bypasses the throttle.
    bar(10, 10)
    assert buf.getvalue().count("\r") == 1


def test_progress_bar_time_format():
    assert ProgressBar._fmt(5) == "5s"
    assert ProgressBar._fmt(75) == "1m15s"
    assert ProgressBar._fmt(3725) == "1h02m"
