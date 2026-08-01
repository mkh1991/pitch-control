"""End-to-end golden test on real Metrica tracking frames.

Runs the full pitch-control pipeline (our exact model vs the vendored reference)
on cached frames from Metrica Sample Game 2 and asserts agreement over the whole
grid. Both sides are driven from the *same* frame data (positions and
Savitzky-Golay velocities produced by Laurie's own loaders), so the only thing
under test is the model.

Fixtures live in ``fixtures/`` and are gitignored (the Metrica sample data has no
explicit licence, so we neither commit it nor its derivatives). Populate them
with ``generate_metrica_fixtures.py``; when they are absent -- e.g. CI without
network -- these tests skip rather than fail.
"""

import glob
import os

import numpy as np
import pytest

from harness import (
    LaurieAdapter,
    our_exact_at_targets,
    pitch_targets,
    uniform_physics,
)

from pitch_control.core import PlayerState, Point, Position

_FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
_FIXTURES = sorted(glob.glob(os.path.join(_FIXTURES_DIR, "metrica_*.npz")))

# Observed agreement is ~1e-15; 1e-6 leaves generous headroom while still being
# far tighter than any modelling difference would produce.
END_TO_END_ATOL = 1e-6


def _build_players(fixture_path):
    """Reconstruct our PlayerState list, ball, and attacking team from a frame."""
    d = np.load(fixture_path)
    players = []
    for team, tag in (("home", "Home"), ("away", "Away")):
        jersey = d[f"{team}_jersey"]
        pos = d[f"{team}_pos"]
        vel = d[f"{team}_vel"]
        is_gk = d[f"{team}_is_gk"]
        for k in range(len(jersey)):
            pos_type = Position.GK if is_gk[k] == 1 else Position.CM
            players.append(
                PlayerState(
                    f"{tag}{jersey[k]}",
                    Point(float(pos[k, 0]), float(pos[k, 1])),
                    Point(float(vel[k, 0]), float(vel[k, 1])),
                    tag,
                    int(jersey[k]),
                    pos_type,
                    uniform_physics(),
                )
            )
    return players, tuple(float(v) for v in d["ball"]), str(d["attacking_team"])


pytestmark = pytest.mark.skipif(
    not _FIXTURES,
    reason=(
        "No Metrica fixtures cached in tests/verification/fixtures/. "
        "Run generate_metrica_fixtures.py to populate them."
    ),
)


@pytest.fixture(scope="module")
def targets():
    return pitch_targets(41, 27)


@pytest.mark.parametrize(
    "fixture_path", _FIXTURES, ids=[os.path.basename(p) for p in _FIXTURES]
)
def test_exact_matches_reference_on_metrica_frame(exact_model, targets, fixture_path):
    players, ball, attacking_team = _build_players(fixture_path)

    ours_att, ours_def = our_exact_at_targets(
        exact_model, players, ball, targets, attacking_team
    )
    ref_att, ref_def = LaurieAdapter(players, attacking_team).pitch_control_at_targets(
        targets, ball
    )

    max_err = float(np.max(np.abs(ours_att - ref_att)))
    assert max_err < END_TO_END_ATOL, (
        f"{os.path.basename(fixture_path)}: exact vs reference max abs error "
        f"{max_err:.2e}"
    )
    np.testing.assert_allclose(ours_att, ref_att, rtol=0, atol=END_TO_END_ATOL)
    np.testing.assert_allclose(ours_def, ref_def, rtol=0, atol=END_TO_END_ATOL)
