"""Component golden tests: the pitch-control probability layer.

Confirms the exact model reproduces the reference to tight tolerance, that the
Numba and NumPy exact backends agree, and characterises how far the fast softmax
approximation deviates from the reference (the deviation is the whole reason the
exact path exists).
"""

import numpy as np

from harness import (
    LaurieAdapter,
    our_exact_at_targets,
    our_fast_softmax_at_targets,
    pitch_targets,
)


def _attacking_control(home, away, attacking_team):
    """Pick the attacking team's surface from home/away outputs."""
    return home if attacking_team == "home" else away


def test_exact_matches_reference(exact_model, scenario):
    """Our exact att/def surface equals the reference to ~machine precision."""
    players, ball, attacking_team = scenario
    targets = pitch_targets()

    ours_att, ours_def = our_exact_at_targets(
        exact_model, players, ball, targets, attacking_team
    )
    ref_att, ref_def = LaurieAdapter(players, attacking_team).pitch_control_at_targets(
        targets, ball
    )

    max_err = float(np.max(np.abs(ours_att - ref_att)))
    assert max_err < 1e-9, f"exact vs reference max abs error {max_err:.2e}"
    np.testing.assert_allclose(ours_att, ref_att, rtol=0, atol=1e-9)
    np.testing.assert_allclose(ours_def, ref_def, rtol=0, atol=1e-9)


def test_exact_numba_matches_numpy(exact_model, exact_model_numpy, scenario):
    """Numba and NumPy exact backends must agree on converged cells."""
    players, ball, attacking_team = scenario
    targets = pitch_targets()

    nb_att, nb_def = our_exact_at_targets(
        exact_model, players, ball, targets, attacking_team
    )
    np_att, np_def = our_exact_at_targets(
        exact_model_numpy, players, ball, targets, attacking_team
    )
    np.testing.assert_allclose(nb_att, np_att, rtol=0, atol=1e-6)
    np.testing.assert_allclose(nb_def, np_def, rtol=0, atol=1e-6)


def test_exact_surface_converges(exact_model, scenario):
    """att + def should sum to within the convergence tolerance of 1.0."""
    players, ball, attacking_team = scenario
    targets = pitch_targets()
    att, dfd = our_exact_at_targets(exact_model, players, ball, targets, attacking_team)
    total = att + dfd
    tol = exact_model.spearman_config.model_converge_tol
    assert np.all(total <= 1.0 + 1e-9)
    assert np.all(total >= 1.0 - tol - 1e-9)


def test_fast_softmax_deviates_from_reference(exact_model, scenario):
    """The fast softmax is a different model: it must visibly diverge.

    Even on identical (constant) TTI geometry, the softmax normalisation does
    not reproduce Spearman's integration. This test locks in that fact so a
    future change can't silently make the fast path claim exactness.
    """
    players, ball, attacking_team = scenario
    targets = pitch_targets()

    fast_home, fast_away = our_fast_softmax_at_targets(
        exact_model, players, ball, targets, constant_tti=True
    )
    fast_att = _attacking_control(fast_home, fast_away, attacking_team)
    ref_att, _ref_def = LaurieAdapter(players, attacking_team).pitch_control_at_targets(
        targets, ball
    )

    abs_err = np.abs(fast_att - ref_att)
    # The softmax genuinely differs from the reference somewhere on the pitch.
    assert np.max(abs_err) > 0.05, (
        "fast softmax unexpectedly close to reference "
        f"(max abs err {np.max(abs_err):.3f}); the two should differ"
    )
