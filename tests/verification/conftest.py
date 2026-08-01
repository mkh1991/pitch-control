"""Pytest fixtures for the verification suite.

Shared helpers and the reference adapter live in ``harness.py``; this file only
wires them into fixtures. The directory is placed on ``sys.path`` so both this
module and the test modules can ``import harness`` by name.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

from harness import ALL_SCENARIOS  # noqa: E402

from pitch_control.models import SpearmanConfig, SpearmanExactModel  # noqa: E402


@pytest.fixture(scope="module")
def exact_model():
    """Numba-backed exact model (module-scoped so Numba compiles once)."""
    return SpearmanExactModel(config=SpearmanConfig(use_numba=True))


@pytest.fixture(scope="module")
def exact_model_numpy():
    return SpearmanExactModel(config=SpearmanConfig(use_numba=False))


@pytest.fixture(params=list(ALL_SCENARIOS), ids=list(ALL_SCENARIOS))
def scenario(request):
    """Parametrized synthetic scenario: (players, ball_pos, attacking_team)."""
    return ALL_SCENARIOS[request.param]()
