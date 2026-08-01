"""Generate the committed regression snapshot for the exact Spearman model.

Writes a single ``.npz`` holding the exact model's (attacking, defending)
pitch-control surfaces for each synthetic scenario, evaluated on
``pitch_targets(41, 27)``. This is OUR synthetic data (no Metrica), so it is safe
to commit; ``test_regression_snapshot.py`` recomputes it and asserts it has not
drifted.

Run from anywhere::

    uv run python tests/verification/generate_snapshots.py
"""

import os
import sys

import numpy as np

# Put the verification dir on sys.path so ``import harness`` works standalone
# (mirrors what conftest.py does for the test modules).
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from harness import ALL_SCENARIOS, our_exact_at_targets, pitch_targets  # noqa: E402

from pitch_control.models import SpearmanConfig, SpearmanExactModel  # noqa: E402

SNAPSHOT_DIR = os.path.join(_HERE, "snapshots")
SNAPSHOT_PATH = os.path.join(SNAPSHOT_DIR, "exact_surfaces.npz")

# Grid the snapshot is computed on; the regression test must use the same one.
GRID_NX = 41
GRID_NY = 27


def compute_snapshot():
    """Return {"<scenario>_att": ..., "<scenario>_def": ...} for all scenarios."""
    model = SpearmanExactModel(config=SpearmanConfig(use_numba=True))
    targets = pitch_targets(GRID_NX, GRID_NY)
    data = {}
    for name, builder in ALL_SCENARIOS.items():
        players, ball, attacking_team = builder()
        att, dfd = our_exact_at_targets(model, players, ball, targets, attacking_team)
        data[f"{name}_att"] = att
        data[f"{name}_def"] = dfd
    return data


def main():
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    data = compute_snapshot()
    np.savez_compressed(SNAPSHOT_PATH, **data)
    print(f"Wrote snapshot for {len(ALL_SCENARIOS)} scenarios to {SNAPSHOT_PATH}")
    for key, arr in sorted(data.items()):
        print(f"  {key}: shape={arr.shape}")


if __name__ == "__main__":
    main()
