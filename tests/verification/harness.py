"""Reference adapter, scenario builders, and evaluation helpers.

These tests diff our Spearman implementation against the vendored reference in
``tests/reference/`` (Laurie Shaw's LaurieOnTracking, MIT, pinned in
``tests/reference/PROVENANCE.md``). The reference is imported here by inserting
its directory on ``sys.path``; it is never imported by the library itself.

Pytest fixtures live in ``conftest.py``; everything importable lives here.
"""

import os
import sys

import numpy as np

# Make the vendored reference importable (top-level module, not a package).
_REF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference"))
if _REF_DIR not in sys.path:
    sys.path.insert(0, _REF_DIR)

import Metrica_PitchControl as mpc  # noqa: E402

from pitch_control.core import PlayerState, Point, PlayerPhysics, Position  # noqa: E402

# The reference's default parameters. Our exact model defaults match these, and
# the scenarios below give every player uniform physics equal to them so the two
# implementations are comparing the same thing.
LAURIE_PARAMS = mpc.default_model_params()

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0


def uniform_physics(params=LAURIE_PARAMS) -> PlayerPhysics:
    """Physics matching the reference: uniform max speed and reaction time."""
    return PlayerPhysics(
        max_speed=params["max_player_speed"],
        reaction_time=params["reaction_time"],
        acceleration=params["max_player_accel"],  # unused in constant-TTI mode
    )


def pitch_targets(nx: int = 13, ny: int = 9, margin: float = 1.0) -> np.ndarray:
    """A coarse grid of (x, y) target points spanning the pitch interior."""
    xs = np.linspace(-PITCH_LENGTH / 2 + margin, PITCH_LENGTH / 2 - margin, nx)
    ys = np.linspace(-PITCH_WIDTH / 2 + margin, PITCH_WIDTH / 2 - margin, ny)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


# --------------------------------------------------------------------------- #
# Reference adapter
# --------------------------------------------------------------------------- #
class LaurieAdapter:
    """Drives the reference model from our ``PlayerState`` list.

    Builds Laurie ``player`` objects (in the same order as the input players) and
    exposes the two quantities the golden tests diff against: per-player
    time-to-intercept and the attacking/defending pitch-control surface.
    """

    def __init__(self, players, attacking_team: str, params=LAURIE_PARAMS):
        self.params = params
        self.attacking_team = attacking_team.lower()
        self._players = list(players)
        self._laurie = self._build(self._players)

    @staticmethod
    def _teamname(player: PlayerState) -> str:
        return "Home" if player.team.lower() == "home" else "Away"

    def _build(self, players):
        # One combined tracking-row dict per team, plus each team's GK jersey.
        rows = {"Home": {}, "Away": {}}
        gkid = {"Home": None, "Away": None}
        for p in players:
            tn = self._teamname(p)
            pid = str(p.jersey_number)
            key = f"{tn}_{pid}_"
            rows[tn][key + "x"] = float(p.position.x)
            rows[tn][key + "y"] = float(p.position.y)
            rows[tn][key + "vx"] = float(p.velocity.x)
            rows[tn][key + "vy"] = float(p.velocity.y)
            if p.position_type == Position.GK:
                gkid[tn] = pid
        # Construct reference player objects in the original input order.
        laurie = []
        for p in players:
            tn = self._teamname(p)
            pid = str(p.jersey_number)
            laurie.append(mpc.player(pid, rows[tn], tn, self.params, gkid[tn]))
        return laurie

    def _split(self):
        att_name = "Home" if self.attacking_team == "home" else "Away"
        att = [lp for lp in self._laurie if lp.teamname == att_name]
        dfd = [lp for lp in self._laurie if lp.teamname != att_name]
        return att, dfd

    def tti_at_targets(self, targets) -> np.ndarray:
        """(n_players, n_targets) constant-speed time-to-intercept, input order."""
        targets = np.asarray(targets, dtype=float)
        out = np.zeros((len(self._laurie), len(targets)))
        for j, tgt in enumerate(targets):
            for i, lp in enumerate(self._laurie):
                out[i, j] = lp.simple_time_to_intercept(tgt)
        return out

    def pitch_control_at_targets(self, targets, ball_pos):
        """(att, def) reference pitch control over the given targets."""
        targets = np.asarray(targets, dtype=float)
        ball = np.asarray(ball_pos, dtype=float)
        att, dfd = self._split()
        out_att = np.zeros(len(targets))
        out_def = np.zeros(len(targets))
        for k, tgt in enumerate(targets):
            a, d = mpc.calculate_pitch_control_at_target(
                tgt, att, dfd, ball, self.params
            )
            out_att[k] = a
            out_def[k] = d
        return out_att, out_def


# --------------------------------------------------------------------------- #
# Helpers that evaluate OUR model at arbitrary target points (bypassing the
# fixed pitch grid so we can compare on identical coordinates).
# --------------------------------------------------------------------------- #
def our_tti_at_targets(model, players, targets) -> np.ndarray:
    """Our constant-speed TTI, (n_players, n_targets), input order."""
    pos, vel, ms, acc, rt, _tid, _gk = model._prepare_player_data(players)
    acc = np.zeros_like(acc)  # constant-TTI mode
    return model._calculate_player_times(
        pos, vel, np.asarray(targets, dtype=float), ms, acc, rt
    )


def our_exact_at_targets(model, players, ball_pos, targets, attacking_team):
    """Our exact (att, def) pitch control over the given targets.

    ``_calculate_control_probs_exact`` returns (home, away); we remap to
    (attacking, defending) here so the return matches the reference's semantics.
    """
    pos, vel, ms, acc, rt, tid, gk = model._prepare_player_data(players)
    acc = np.zeros_like(acc)
    tgt = np.asarray(targets, dtype=float)
    ptt = model._calculate_player_times(pos, vel, tgt, ms, acc, rt)
    bt = model._calculate_ball_travel_times(np.asarray(ball_pos, dtype=float), tgt)
    home, away = model._calculate_control_probs_exact(ptt, bt, tid, gk, attacking_team)
    if attacking_team == "home":
        return home, away
    return away, home


def our_ball_times_at_targets(model, ball_pos, targets) -> np.ndarray:
    return model._calculate_ball_travel_times(
        np.asarray(ball_pos, dtype=float), np.asarray(targets, dtype=float)
    )


def our_fast_softmax_at_targets(model, players, ball_pos, targets, constant_tti=True):
    """Our fast softmax (home, away) on the given targets.

    With ``constant_tti=True`` the TTI geometry is identical to the exact path,
    so the only difference from the reference is the probability model itself
    (softmax normalisation vs Spearman's integration).
    """
    pos, vel, ms, acc, rt, tid, _gk = model._prepare_player_data(players)
    if constant_tti:
        acc = np.zeros_like(acc)
    tgt = np.asarray(targets, dtype=float)
    ptt = model._calculate_player_times(pos, vel, tgt, ms, acc, rt)
    bt = model._calculate_ball_travel_times(np.asarray(ball_pos, dtype=float), tgt)
    adjusted = ptt + bt[np.newaxis, :]
    return model._calculate_control_probs(adjusted, tid, model.spearman_config.sigma)


# --------------------------------------------------------------------------- #
# Synthetic scenarios: (players, ball_pos, attacking_team)
# --------------------------------------------------------------------------- #
def _p(pid, x, y, vx, vy, team, jersey, pos_type):
    return PlayerState(
        pid, Point(x, y), Point(vx, vy), team, jersey, pos_type, uniform_physics()
    )


def scenario_2v2_gk():
    """Minimal contested scenario with a goalkeeper on each side."""
    players = [
        _p("H1", -10, 0, 2, 0, "Home", 2, Position.CM),
        _p("HGK", -40, 0, 0, 0, "Home", 1, Position.GK),
        _p("A1", 10, 0, -2, 0, "Away", 2, Position.CM),
        _p("AGK", 40, 0, 0, 0, "Away", 1, Position.GK),
    ]
    return players, (0.0, 0.0), "home"


def scenario_offset_ball():
    """Same players, ball off-centre, to exercise ball-travel-time sensitivity."""
    players, _ball, att = scenario_2v2_gk()
    return players, (-20.0, 8.0), "home"


def scenario_random_11v11(seed: int = 7):
    """Seeded pseudo-random 11v11 with a GK each and non-trivial velocities."""
    rng = np.random.default_rng(seed)
    players = []
    # Home GK + 10 outfield on the left-ish half; Away mirrored-ish on the right.
    players.append(_p("HGK", -48, 0, 0, 0, "Home", 1, Position.GK))
    players.append(_p("AGK", 48, 0, 0, 0, "Away", 1, Position.GK))
    for j in range(2, 12):
        hx = rng.uniform(-50, 20)
        hy = rng.uniform(-32, 32)
        ax = rng.uniform(-20, 50)
        ay = rng.uniform(-32, 32)
        hv = rng.uniform(-4, 4, size=2)
        av = rng.uniform(-4, 4, size=2)
        players.append(_p(f"H{j}", hx, hy, hv[0], hv[1], "Home", j, Position.CM))
        players.append(_p(f"A{j}", ax, ay, av[0], av[1], "Away", j, Position.CM))
    return players, (5.0, -3.0), "away"


ALL_SCENARIOS = {
    "2v2_gk": scenario_2v2_gk,
    "offset_ball": scenario_offset_ball,
    "random_11v11": scenario_random_11v11,
}
