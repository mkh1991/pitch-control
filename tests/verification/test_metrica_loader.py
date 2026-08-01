"""Verify the in-library Metrica loader reproduces the vendored reference path.

Our loader ([pitch_control.data.metrica_match]) reimplements Metrica's parsing,
coordinate conversion, single-playing-direction flip, and Savitzky-Golay
velocities in clean library code. This asserts it produces byte-identical
positions/velocities and the same goalkeeper as Laurie's Metrica_IO /
Metrica_Velocities on the same match.

Needs the raw Metrica CSVs (Sample Game 2) in ``METRICA_DATA_DIR``; skips when
absent (they are unlicensed and not committed).
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

from pitch_control.data.metrica_match import MetricaMatch

_DATA_DIR = os.environ.get("METRICA_DATA_DIR")
_HAS_DATA = bool(_DATA_DIR and os.path.isdir(os.path.join(_DATA_DIR, "Sample_Game_2")))

pytestmark = pytest.mark.skipif(
    not _HAS_DATA,
    reason="Set METRICA_DATA_DIR (with Sample_Game_2/) to run the loader check.",
)


def _reference_tracking():
    """Load via the vendored path, applying the pandas idxmax compat shim."""
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference"))
    )
    orig = pd.Series.idxmax
    pd.Series.idxmax = lambda self, *a, **k: orig(self)
    try:
        import Metrica_IO as mio
        import Metrica_Velocities as mvel

        th, ta, ev = mio.read_match_data(_DATA_DIR, 2)
        th = mio.to_metric_coordinates(th)
        ta = mio.to_metric_coordinates(ta)
        th, ta, ev = mio.to_single_playing_direction(th, ta, ev)
        th = mvel.calc_player_velocities(th)
        ta = mvel.calc_player_velocities(ta)
        return th, ta, mio.find_goalkeeper(th), mio.find_goalkeeper(ta)
    finally:
        pd.Series.idxmax = orig


def test_loader_matches_reference():
    ref_home, ref_away, gk_home, gk_away = _reference_tracking()
    match = MetricaMatch.load(_DATA_DIR, 2)

    assert match.gk_home == gk_home
    assert match.gk_away == gk_away

    # A spread of frames across both halves (incl. the fixture event frames).
    test_frames = [51, 5000, 52871, 80319, 106746, int(ref_home.index.max())]
    max_pos = 0.0
    max_vel = 0.0
    for fid in test_frames:
        fr = match.frame(fid)
        for pl in fr.players:
            src = ref_home if pl.team == "Home" else ref_away
            row = src.loc[fid]
            key = f"{pl.team}_{pl.jersey_number}"
            rx, ry = row[f"{key}_x"], row[f"{key}_y"]
            rvx = row.get(f"{key}_vx", np.nan)
            rvy = row.get(f"{key}_vy", np.nan)
            rvx = 0.0 if np.isnan(rvx) else rvx
            rvy = 0.0 if np.isnan(rvy) else rvy
            max_pos = max(max_pos, abs(pl.position.x - rx), abs(pl.position.y - ry))
            max_vel = max(max_vel, abs(pl.velocity.x - rvx), abs(pl.velocity.y - rvy))

    assert max_pos == 0.0, f"position mismatch {max_pos}"
    assert max_vel == 0.0, f"velocity mismatch {max_vel}"


def test_frames_iterator_and_possession():
    match = MetricaMatch.load(_DATA_DIR, 2)
    frames = list(match.frames(start=51, end=2000, step=25))
    assert len(frames) > 0
    for fr in frames:
        assert 11 <= len(fr.players) <= 24
        assert fr.possession in ("home", "away", None)
        assert fr.ball is None or hasattr(fr.ball, "x")


def test_batch_arrays_match_per_frame():
    """The vectorised compute path must agree with the per-frame convenience API."""
    match = MetricaMatch.load(_DATA_DIR, 2)
    start, end, step = 40000, 40500, 50
    ba = match.to_batch_arrays(start=start, end=end, step=step)
    frames = list(match.frames(start=start, end=end, step=step))
    assert len(ba.frame_ids) == len(frames)

    for i, fr in enumerate(frames):
        assert ba.frame_ids[i] == fr.frame_id
        # Every present player in the batch matches a frame() player exactly.
        present = np.flatnonzero(ba.team_ids[i] >= 0)
        by_pos = {
            (round(pl.position.x, 6), round(pl.position.y, 6)): pl for pl in fr.players
        }
        assert len(present) == len(fr.players)
        for p in present:
            key = (
                round(float(ba.positions[i, p, 0]), 6),
                round(float(ba.positions[i, p, 1]), 6),
            )
            assert key in by_pos
            pl = by_pos[key]
            assert abs(ba.velocities[i, p, 0] - pl.velocity.x) < 1e-9
            assert abs(ba.velocities[i, p, 1] - pl.velocity.y) < 1e-9
            assert bool(ba.is_gk[i, p]) == (pl.position_type.name == "GK")
