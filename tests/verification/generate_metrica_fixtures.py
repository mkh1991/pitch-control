#!/usr/bin/env python3
"""Generate cached Metrica end-to-end fixtures for the verification suite.

Reads Metrica *Sample Game 2* tracking + event data using Laurie Shaw's own
loaders (so player positions and Savitzky-Golay velocities are identical to what
the reference model consumes), extracts a handful of event frames, and writes
each as a small ``.npz`` into ``tests/verification/fixtures/``.

The fixtures dir is gitignored: the Metrica sample data carries no explicit
licence, so we do not commit it (raw or derived). Run this locally to populate
the cache; the end-to-end test skips when the cache is absent.

Usage::

    METRICA_DATA_DIR=/path/to/data uv run python \
        tests/verification/generate_metrica_fixtures.py

``METRICA_DATA_DIR`` must contain ``Sample_Game_2/Sample_Game_2_*.csv`` in the
standard Metrica layout. If unset, falls back to ``$METRICA_DATA_DIR`` default
below. Data source: https://github.com/metrica-sports/sample-data
"""

import os
import sys

import numpy as np
import pandas as pd

# --- pandas-version compat shim (generator only) ---------------------------- #
# Laurie's IO/velocity helpers call ``Series.idxmax(2)``; the positional ``2``
# was tolerated by the pandas version they were written against but modern
# pandas rejects it as a bad axis. The intent is just "first index of the max"
# (the second-half kickoff frame). We ignore the spurious argument here so the
# vendored helpers run unmodified. This touches only preprocessing, never the
# reference model (``calculate_pitch_control_at_target``), and only in this
# fixture-generation script -- the tests consume cached frames instead.
_orig_idxmax = pd.Series.idxmax


def _idxmax_compat(self, *args, **kwargs):
    return _orig_idxmax(self)


pd.Series.idxmax = _idxmax_compat

_HERE = os.path.dirname(os.path.abspath(__file__))
_REF_DIR = os.path.abspath(os.path.join(_HERE, "..", "reference"))
FIXTURES_DIR = os.path.join(_HERE, "fixtures")

sys.path.insert(0, _REF_DIR)

import Metrica_IO as mio  # noqa: E402
import Metrica_Velocities as mvel  # noqa: E402

GAME_ID = 2
# Events (by index) spread across the match; each is a pass/shot with both teams
# on the pitch. Chosen for coverage, not cherry-picked for agreement.
EVENT_IDS = [820, 1600, 500, 1200]


def _extract_team_frame(track_row, teamname, gk_jersey):
    """Return per-player arrays for the players on the pitch in this frame."""
    jerseys, xs, ys, vxs, vys, is_gk = [], [], [], [], [], []
    prefix = teamname + "_"
    xcols = [c for c in track_row.index if c.startswith(prefix) and c.endswith("_x")]
    for xcol in xcols:
        jersey = xcol[len(prefix) : -2]
        x = track_row[xcol]
        y = track_row[f"{prefix}{jersey}_y"]
        if np.isnan(x) or np.isnan(y):
            continue  # not on the pitch this frame
        vx = track_row.get(f"{prefix}{jersey}_vx", np.nan)
        vy = track_row.get(f"{prefix}{jersey}_vy", np.nan)
        vx = 0.0 if np.isnan(vx) else float(vx)
        vy = 0.0 if np.isnan(vy) else float(vy)
        jerseys.append(int(jersey))
        xs.append(float(x))
        ys.append(float(y))
        vxs.append(vx)
        vys.append(vy)
        is_gk.append(1 if jersey == gk_jersey else 0)
    return {
        "jersey": np.array(jerseys, dtype=np.int32),
        "pos": np.column_stack([xs, ys]).astype(float),
        "vel": np.column_stack([vxs, vys]).astype(float),
        "is_gk": np.array(is_gk, dtype=np.int32),
    }


def main(datadir):
    os.makedirs(FIXTURES_DIR, exist_ok=True)
    print(f"Reading Metrica Game {GAME_ID} from {datadir} ...")
    tracking_home, tracking_away, events = mio.read_match_data(datadir, GAME_ID)
    tracking_home = mio.to_metric_coordinates(tracking_home)
    tracking_away = mio.to_metric_coordinates(tracking_away)
    events = mio.to_metric_coordinates(events)
    tracking_home, tracking_away, events = mio.to_single_playing_direction(
        tracking_home, tracking_away, events
    )
    tracking_home = mvel.calc_player_velocities(tracking_home, filter_="Savitzky-Golay")
    tracking_away = mvel.calc_player_velocities(tracking_away, filter_="Savitzky-Golay")

    gk_home = mio.find_goalkeeper(tracking_home)
    gk_away = mio.find_goalkeeper(tracking_away)
    print(f"Goalkeepers: Home #{gk_home}, Away #{gk_away}")

    written = []
    for event_id in EVENT_IDS:
        ev = events.loc[event_id]
        pass_team = ev["Team"]
        if pass_team not in ("Home", "Away"):
            print(f"  event {event_id}: no possession team, skipping")
            continue
        pass_frame = int(ev["Start Frame"])
        ball = np.array([ev["Start X"], ev["Start Y"]], dtype=float)
        if np.any(np.isnan(ball)):
            print(f"  event {event_id}: NaN ball position, skipping")
            continue

        home = _extract_team_frame(
            tracking_home.loc[pass_frame], "Home", gk_home
        )
        away = _extract_team_frame(
            tracking_away.loc[pass_frame], "Away", gk_away
        )
        out = os.path.join(FIXTURES_DIR, f"metrica_g{GAME_ID}_event{event_id}.npz")
        np.savez(
            out,
            event_id=event_id,
            attacking_team=pass_team.lower(),
            ball=ball,
            home_jersey=home["jersey"],
            home_pos=home["pos"],
            home_vel=home["vel"],
            home_is_gk=home["is_gk"],
            away_jersey=away["jersey"],
            away_pos=away["pos"],
            away_vel=away["vel"],
            away_is_gk=away["is_gk"],
        )
        written.append(out)
        print(
            f"  event {event_id}: frame {pass_frame}, {pass_team} attacking, "
            f"{len(home['jersey'])}v{len(away['jersey'])} -> {os.path.basename(out)}"
        )

    print(f"Wrote {len(written)} fixtures to {FIXTURES_DIR}")
    return written


if __name__ == "__main__":
    default_dir = os.environ.get("METRICA_DATA_DIR")
    datadir = sys.argv[1] if len(sys.argv) > 1 else default_dir
    if not datadir:
        sys.exit("Provide a data dir (arg or METRICA_DATA_DIR)")
    main(datadir)
