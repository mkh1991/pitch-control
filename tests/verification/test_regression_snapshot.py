"""Regression guard: the exact model must match a committed snapshot.

Recomputes the exact (att, def) surfaces for each synthetic scenario on
``pitch_targets(41, 27)`` and compares them against the committed
``snapshots/exact_surfaces.npz``. This catches silent model drift offline and
deterministically (no reference or Metrica data required). Regenerate the
snapshot intentionally with ``generate_snapshots.py`` if a change is expected.
"""

import os

import numpy as np
import pytest
from generate_snapshots import GRID_NX, GRID_NY, SNAPSHOT_PATH
from harness import ALL_SCENARIOS, our_exact_at_targets, pitch_targets

SNAPSHOT_ATOL = 1e-9


@pytest.fixture(scope="module")
def snapshot():
    if not os.path.exists(SNAPSHOT_PATH):
        pytest.skip(
            f"No regression snapshot at {SNAPSHOT_PATH}; "
            "run generate_snapshots.py to create it."
        )
    return np.load(SNAPSHOT_PATH)


@pytest.mark.parametrize("name", list(ALL_SCENARIOS), ids=list(ALL_SCENARIOS))
def test_exact_matches_snapshot(exact_model, snapshot, name):
    players, ball, attacking_team = ALL_SCENARIOS[name]()
    targets = pitch_targets(GRID_NX, GRID_NY)

    att, dfd = our_exact_at_targets(exact_model, players, ball, targets, attacking_team)

    np.testing.assert_allclose(att, snapshot[f"{name}_att"], rtol=0, atol=SNAPSHOT_ATOL)
    np.testing.assert_allclose(dfd, snapshot[f"{name}_def"], rtol=0, atol=SNAPSHOT_ATOL)
