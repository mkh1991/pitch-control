"""Tests for team-clustering and GK-flagging logic -- synthetic embeddings and
positions only, no SigLIP model load needed."""

import numpy as np

from pitch_control.cv.team import assign_teams, flag_goalkeepers, torso_crop


def test_two_well_separated_clusters_split_correctly():
    rng = np.random.default_rng(0)
    cluster_a = {i: rng.normal(loc=0.0, scale=0.05, size=8) for i in range(5)}
    cluster_b = {i: rng.normal(loc=10.0, scale=0.05, size=8) for i in range(5, 10)}
    embeddings = {**cluster_a, **cluster_b}

    teams = assign_teams(embeddings)
    labels_a = {teams[i] for i in cluster_a}
    labels_b = {teams[i] for i in cluster_b}
    assert len(labels_a) == 1 and len(labels_b) == 1
    assert labels_a != labels_b


def test_single_track_gets_a_team():
    teams = assign_teams({1: np.zeros(8)})
    assert teams == {1: 0}


def test_flag_goalkeepers_picks_deepest_per_team():
    # Team 0: outfield players near centre, one deep at x=-50 (their GK).
    # Team 1: outfield players near centre, one deep at x=48 (their GK).
    mean_x = {
        1: -50.0,
        2: -8.0,
        3: -3.0,
        4: 48.0,
        5: 5.0,
        6: 2.0,
    }
    team_id = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1}
    gks = flag_goalkeepers(mean_x, team_id)
    assert gks == {1, 4}


def test_torso_crop_is_upper_half():
    image = np.zeros((100, 50, 3), dtype=np.uint8)
    xyxy = np.array([10.0, 20.0, 30.0, 60.0])  # height 40 -> upper half [20:40]
    crop = torso_crop(image, xyxy)
    assert crop.shape == (20, 20, 3)
