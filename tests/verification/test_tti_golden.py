"""Component golden tests: time-to-intercept and ball travel time.

These isolate the geometry layers so that if an end-to-end comparison drifts we
know whether the cause is TTI, ball time, or the probability integration.
"""

import numpy as np

from harness import (
    LaurieAdapter,
    our_ball_times_at_targets,
    our_tti_at_targets,
    pitch_targets,
)


def test_constant_tti_matches_reference(exact_model, scenario):
    """Our constant-speed TTI must equal the reference to ~machine precision."""
    players, _ball, attacking_team = scenario
    targets = pitch_targets()

    ours = our_tti_at_targets(exact_model, players, targets)
    ref = LaurieAdapter(players, attacking_team).tti_at_targets(targets)

    assert ours.shape == ref.shape
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-9)


def test_ball_travel_time_matches_reference(exact_model, scenario):
    """Ball travel time is straight-line distance / average_ball_speed."""
    players, ball, _attacking_team = scenario
    targets = pitch_targets()

    ours = our_ball_times_at_targets(exact_model, ball, targets)
    ball_arr = np.asarray(ball, dtype=float)
    expected = (
        np.linalg.norm(targets - ball_arr, axis=1)
        / exact_model.spearman_config.average_ball_speed
    )
    np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-12)


def test_tti_uses_reaction_then_max_speed(exact_model):
    """Spot-check the TTI formula: reaction_time + distance_from_reaction / vmax."""
    from harness import scenario_2v2_gk

    players, _ball, _att = scenario_2v2_gk()
    # A single stationary player 20 m away along x; reaction leaves them in place.
    target = np.array([[10.0, 0.0]])
    # Home CM at (-10, 0) with velocity (2, 0): after 0.7s reaction -> (-8.6, 0).
    ours = our_tti_at_targets(exact_model, players, target)[0, 0]
    reaction_time = players[0].physics.reaction_time
    vmax = players[0].physics.max_speed
    reaction_pos = -10.0 + 2.0 * reaction_time
    expected = reaction_time + abs(10.0 - reaction_pos) / vmax
    assert abs(ours - expected) < 1e-9
