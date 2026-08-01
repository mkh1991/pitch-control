from dataclasses import dataclass
from typing import List, Tuple
import time
import numpy as np
import numba
from numba import jit, prange

from ..speedup import NumpyVectorizedBackend
from ..core import (
    PlayerState,
    Point,
    ControlSurface,
    PitchControlResult,
    Pitch,
    Position,
)
from .base import OptimizedPitchControlModel, ModelConfig


@dataclass
class SpearmanConfig(ModelConfig):
    """Configuration for Spearman pitch control model.

    Two probability algorithms are supported:

    - ``"spearman"`` (default): a fast analytical softmax approximation. Ball
      travel time cancels in the per-cell normalisation, so this path is
      insensitive to ball position -- it is an approximation, not the source
      model.
    - ``"spearman_exact"``: a faithful re-implementation of Laurie Shaw's
      integrated Spearman (2018) model. Numerically integrates equation 3 with
      the logistic interception probability and per-team control rates. This is
      the path used for verification against the vendored reference.
    """

    # --- shared ---
    algorithm: str = "spearman"  # "spearman" | "spearman_exact" | "fastest_player"
    tti_model: str = (
        "accelerated"  # "accelerated" (our extension) | "constant" (Laurie)
    )
    average_ball_speed: float = 15.0  # m/s

    # --- fast softmax path ---
    sigma: float = 0.45  # softmax temperature (NOT Laurie's tti_sigma)
    integration_window: float = 10.0  # seconds (unused by softmax; kept for compat)

    # --- faithful spearman_exact path (Laurie's default_model_params) ---
    tti_sigma: float = 0.45  # std dev of the arrival-time sigmoid (Spearman Eq. 4)
    kappa_def: float = (
        1.0  # defender control advantage (1.72 in paper; 1.0 = symmetric)
    )
    lambda_att: float = 4.3  # attacking-team ball control rate
    lambda_def: float = 4.3  # defending-team ball control rate (= 4.3 * kappa_def)
    lambda_gk_mult: float = (
        3.0  # goalkeeper rate multiplier: lambda_gk = lambda_def * this
    )
    int_dt: float = 0.04  # integration timestep (s)
    max_int_time: float = 10.0  # integration upper limit (s)
    model_converge_tol: float = 0.01  # stop when total PPCF > 1 - tol
    time_to_control_veto: float = (
        3.0  # short-cut veto: ignore players 10^-veto unlikely
    )


@jit(nopython=True, parallel=True, cache=True, fastmath=True)
def calculate_times_vectorized(
    player_positions,
    player_velocities,
    grid_points,
    max_speeds,
    accelerations,
    reaction_times,
):
    """
    Corrected implementation that follows Laurie Shaw's approach, but also accounting
    for acceleration.

    Main ideas:

    """
    n_players, n_grid = player_positions.shape[0], grid_points.shape[0]
    times = np.zeros((n_players, n_grid))

    for p in prange(n_players):
        pos_x, pos_y = player_positions[p, 0], player_positions[p, 1]
        vel_x, vel_y = player_velocities[p, 0], player_velocities[p, 1]
        max_speed = max_speeds[p]
        acceleration = accelerations[p]
        reaction_time = reaction_times[p]

        for g in range(n_grid):
            target_x, target_y = grid_points[g, 0], grid_points[g, 1]

            # Step 1: Continue at current velocity during reaction time
            reaction_pos_x = pos_x + vel_x * reaction_time
            reaction_pos_y = pos_y + vel_y * reaction_time

            # Step 2: Calculate distance from reaction position to target
            dx = target_x - reaction_pos_x
            dy = target_y - reaction_pos_y
            distance = np.sqrt(dx * dx + dy * dy)

            if distance < 1e-6:
                times[p, g] = reaction_time
                continue

            # Step 3: Sprint from reaction position to target
            # Laurie's implementation: just use max speed (no acceleration)
            if acceleration <= 0:
                sprint_time = distance / max(max_speed, 0.1)
                times[p, g] = reaction_time + sprint_time
            else:
                time_to_max_speed = max_speed / acceleration
                distance_during_accel = (
                    0.5 * acceleration * time_to_max_speed * time_to_max_speed
                )

                if distance_during_accel >= distance:
                    # Reach target during acceleration
                    accel_time = np.sqrt(2.0 * distance / acceleration)
                    times[p, g] = reaction_time + accel_time
                else:
                    # Accelerate then constant speed
                    remaining_distance = distance - distance_during_accel
                    const_time = remaining_distance / max_speed
                    times[p, g] = reaction_time + time_to_max_speed + const_time

    return times


@jit(nopython=True, parallel=True, cache=True, fastmath=True)
def calculate_ball_travel_times_numba(ball_position, grid_points, ball_speed):
    """
    Calculate ball travel times to all grid points.

    Args:
        ball_position: (2,) array of ball position
        grid_points: (n_grid, 2) array of grid coordinates
        ball_speed: scalar ball speed

    Returns:
        (n_grid,) array of ball travel times
    """
    n_grid = grid_points.shape[0]
    times = np.zeros(n_grid)

    ball_x, ball_y = ball_position[0], ball_position[1]

    for g in prange(n_grid):
        target_x, target_y = grid_points[g, 0], grid_points[g, 1]
        distance = np.sqrt((target_x - ball_x) ** 2 + (target_y - ball_y) ** 2)
        times[g] = distance / ball_speed

    return times


def _calc_control_probs_numba(player_times, team_ids, sigma, algorithm="spearman"):
    if algorithm == "spearman":
        return _calc_control_prob_spearman(player_times, team_ids, sigma)
    if algorithm == "fastest_player":
        return _calc_control_prob_fastest_player_to_ball(player_times, team_ids, sigma)
    return _calc_control_prob_spearman(player_times, team_ids, sigma)


@jit(nopython=True, parallel=True, cache=True, fastmath=True)
def _calc_control_prob_fastest_player_to_ball(player_times, team_ids, sigma):
    """
    Calculate control probabilities using logistic function.

    Args:
        player_times: (n_players, n_grid) array of arrival times
        team_ids: (n_players,) array of team IDs (0 for home, 1 for away)
        sigma: logistic function parameter

    Returns:
        Tuple of (home_control, away_control) arrays of shape (n_grid,)
    """
    n_players, n_grid = player_times.shape
    home_control = np.zeros(n_grid)
    away_control = np.zeros(n_grid)

    for g in prange(n_grid):
        min_home_time = np.inf
        min_away_time = np.inf

        # Find fastest player from each team
        for p in range(n_players):
            time = player_times[p, g]
            if team_ids[p] == 0:  # Home team
                if time < min_home_time:
                    min_home_time = time
            else:  # Away team
                if time < min_away_time:
                    min_away_time = time

        # Calculate probabilities using logistic function
        if min_home_time == np.inf:
            home_prob = 0.0
        elif min_away_time == np.inf:
            home_prob = 1.0
        else:
            time_diff = min_away_time - min_home_time
            home_prob = 1.0 / (1.0 + np.exp(-time_diff / sigma))

        home_control[g] = home_prob
        away_control[g] = 1.0 - home_prob

    return home_control, away_control


@jit(nopython=True, parallel=True, cache=True)
def _calc_control_prob_spearman(player_times, team_ids, tti_sigma=0.45):
    """
    FAST VERSION: Analytical approximation without integration

    Key insight: Instead of integrating over time, we can approximate the
    result using the relative strengths of players at their expected arrival times.
    """
    n_players, n_grid = player_times.shape
    home_control = np.zeros(n_grid)
    away_control = np.zeros(n_grid)

    for g in prange(n_grid):
        # Find reference time (minimum time)
        min_time = np.inf
        for p in range(n_players):
            if player_times[p, g] < min_time:
                min_time = player_times[p, g]

        # Calculate control strength for each player using exponential decay
        total_home_strength = 0.0
        total_away_strength = 0.0

        for p in range(n_players):
            time_diff = player_times[p, g] - min_time

            # Exponential decay based on time difference from the fastest player
            # This approximates the integration result
            control_strength = np.exp(-time_diff / tti_sigma)

            if team_ids[p] == 0:  # Home team
                total_home_strength += control_strength
            else:  # Away team
                total_away_strength += control_strength

        # Normalize to get probabilities
        total_strength = total_home_strength + total_away_strength
        if total_strength > 0:
            home_control[g] = total_home_strength / total_strength
            away_control[g] = total_away_strength / total_strength
        else:
            home_control[g] = 0.5
            away_control[g] = 0.5

    return home_control, away_control


@jit(nopython=True, parallel=True, cache=True)
def _calc_control_prob_spearman_exact(
    player_tti,  # (n_players, n_grid) pure player arrival times (constant-speed TTI)
    ball_times,  # (n_grid,) ball travel time to each grid point
    att_def_ids,  # (n_players,) 0 = attacking team, 1 = defending team
    is_gk,  # (n_players,) 1 if goalkeeper else 0
    tti_sigma,
    lambda_att,
    lambda_def,
    lambda_gk,
    int_dt,
    n_steps,
    converge_tol,
    ttc_att,  # time-to-control shortcut for attacking team
    ttc_def,  # time-to-control shortcut for defending team
):
    """Faithful re-implementation of Laurie Shaw's ``calculate_pitch_control_at_target``.

    Integrates equation 3 of Spearman (2018) at every grid point in parallel.
    Each grid cell is an independent integration, so this parallelises cleanly
    over the grid axis. Replicates the reference exactly:

    - interception logistic ``f = 1/(1+exp(-pi/sqrt(3)/tti_sigma*(T - tti)))``
    - the integration clock starts at ``ball_travel_time - int_dt`` (ball time is
      NOT folded into the player TTI)
    - per-team rates, with the goalkeeper boost applied only to a *defending* GK
    - the two ``time_to_control`` veto short-circuits and the far-player filter
    """
    n_players, n_grid = player_tti.shape
    att_control = np.zeros(n_grid)
    def_control = np.zeros(n_grid)
    pi_factor = np.pi / np.sqrt(3.0)

    for g in prange(n_grid):
        bt = ball_times[g]

        # Nearest arrival time for each team (over all players, before filtering)
        tau_min_att = np.inf
        tau_min_def = np.inf
        for p in range(n_players):
            t = player_tti[p, g]
            if att_def_ids[p] == 0:
                if t < tau_min_att:
                    tau_min_att = t
            else:
                if t < tau_min_def:
                    tau_min_def = t

        # Veto short-circuits: if one team has a decisive head start, skip the ODE
        if tau_min_att - max(bt, tau_min_def) >= ttc_def:
            att_control[g] = 0.0
            def_control[g] = 1.0
            continue
        if tau_min_def - max(bt, tau_min_att) >= ttc_att:
            att_control[g] = 1.0
            def_control[g] = 0.0
            continue

        # Integrate equation 3 until convergence (total PPCF > 1 - tol) or timeout
        ppcf_p = np.zeros(n_players)
        ppcf_att = 0.0
        ppcf_def = 0.0
        ptot = 0.0
        i = 1
        while (1.0 - ptot > converge_tol) and (i < n_steps):
            T = bt - int_dt + i * int_dt
            prev_rem = 1.0 - ppcf_att - ppcf_def
            new_att = 0.0
            new_def = 0.0
            for p in range(n_players):
                tti = player_tti[p, g]
                if att_def_ids[p] == 0:
                    # far-player filter (attacking)
                    if tti - tau_min_att >= ttc_att:
                        continue
                    f = 1.0 / (1.0 + np.exp(-pi_factor / tti_sigma * (T - tti)))
                    ppcf_p[p] += prev_rem * f * lambda_att * int_dt
                    new_att += ppcf_p[p]
                else:
                    if tti - tau_min_def >= ttc_def:
                        continue
                    rate = lambda_gk if is_gk[p] == 1 else lambda_def
                    f = 1.0 / (1.0 + np.exp(-pi_factor / tti_sigma * (T - tti)))
                    ppcf_p[p] += prev_rem * f * rate * int_dt
                    new_def += ppcf_p[p]
            ppcf_att = new_att
            ppcf_def = new_def
            ptot = ppcf_att + ppcf_def
            i += 1

        att_control[g] = ppcf_att
        def_control[g] = ppcf_def

    return att_control, def_control


def _calc_control_prob_spearman_exact_numpy(
    player_tti,
    ball_times,
    att_def_ids,
    is_gk,
    tti_sigma,
    lambda_att,
    lambda_def,
    lambda_gk,
    int_dt,
    n_steps,
    converge_tol,
    ttc_att,
    ttc_def,
):
    """Pure-NumPy reference for the exact model (vectorised over the grid).

    Mirrors :func:`_calc_control_prob_spearman_exact` step for step, including
    the per-cell convergence freeze so the two backends agree to machine
    precision on converged cells. Slower than the Numba kernel (it never breaks
    the loop early), so it is intended as a fallback and cross-check.
    """
    n_players, n_grid = player_tti.shape
    pi_factor = np.pi / np.sqrt(3.0)

    att_mask = att_def_ids == 0
    def_mask = att_def_ids == 1

    # Nearest arrival per team, per grid point
    tau_min_att = np.min(np.where(att_mask[:, None], player_tti, np.inf), axis=0)
    tau_min_def = np.min(np.where(def_mask[:, None], player_tti, np.inf), axis=0)

    # Veto short-circuits (evaluated per grid point)
    def_wins = tau_min_att - np.maximum(ball_times, tau_min_def) >= ttc_def
    att_wins = tau_min_def - np.maximum(ball_times, tau_min_att) >= ttc_att

    # Per-player control rate on their own side
    gk_or_def = np.where(is_gk == 1, lambda_gk, lambda_def)
    rates = np.where(att_mask, lambda_att, gk_or_def)[:, None]  # (n_players, 1)

    # Far-player filter (time-independent): keep players close to their team min
    include = np.empty((n_players, n_grid), dtype=bool)
    include[att_mask] = (player_tti[att_mask] - tau_min_att[None, :]) < ttc_att
    include[def_mask] = (player_tti[def_mask] - tau_min_def[None, :]) < ttc_def

    ppcf_p = np.zeros((n_players, n_grid))
    ppcf_att = np.zeros(n_grid)
    ppcf_def = np.zeros(n_grid)

    for i in range(1, n_steps):
        T = ball_times - int_dt + i * int_dt  # (n_grid,)
        prev_rem = 1.0 - ppcf_att - ppcf_def
        active = prev_rem > converge_tol  # cells not yet converged
        f = 1.0 / (1.0 + np.exp(-pi_factor / tti_sigma * (T[None, :] - player_tti)))
        dppcf = prev_rem[None, :] * f * rates * int_dt
        dppcf = np.where(include & active[None, :], dppcf, 0.0)
        ppcf_p += dppcf
        ppcf_att = np.sum(np.where(att_mask[:, None], ppcf_p, 0.0), axis=0)
        ppcf_def = np.sum(np.where(def_mask[:, None], ppcf_p, 0.0), axis=0)

    # Apply veto outcomes last so they override any partial integration
    att_control = np.where(def_wins, 0.0, np.where(att_wins, 1.0, ppcf_att))
    def_control = np.where(def_wins, 1.0, np.where(att_wins, 0.0, ppcf_def))
    return att_control, def_control


class SpearmanModel(OptimizedPitchControlModel):
    """
    High-performance implementation of Spearman's pitch control model.

    Features:
    - Full vectorization with NumPy
    - Numba JIT compilation for critical loops
    - Parallel processing for grid calculations
    - Realistic physics with acceleration phases
    """

    def __init__(self, config: SpearmanConfig = None, **kwargs):
        config = config or SpearmanConfig()
        if "pitch" not in kwargs:
            kwargs["pitch"] = Pitch()
        super().__init__(config, **kwargs)
        self.spearman_config = config

        # Warm up Numba compilation
        if config.use_numba:
            self._warm_up_numba()

    def _prepare_player_data(
        self, players: List[PlayerState]
    ) -> Tuple[np.ndarray, ...]:
        """
        Convert player list to vectorized arrays for fast computation.

        Returns:
            Tuple of arrays: positions, velocities, max_speeds, accelerations,
                           reaction_times, team_ids, is_gk
        """
        n_players = len(players)

        positions = np.zeros((n_players, 2))
        velocities = np.zeros((n_players, 2))
        max_speeds = np.zeros(n_players)
        accelerations = np.zeros(n_players)
        reaction_times = np.zeros(n_players)
        team_ids = np.zeros(n_players, dtype=np.int32)
        is_gk = np.zeros(n_players, dtype=np.int32)

        for i, player in enumerate(players):
            positions[i] = [player.position.x, player.position.y]
            velocities[i] = [player.velocity.x, player.velocity.y]
            max_speeds[i] = player.physics.max_speed * player.physics.fatigue_factor
            accelerations[i] = (
                player.physics.acceleration * player.physics.fatigue_factor
            )
            reaction_times[i] = player.physics.reaction_time
            team_ids[i] = 0 if player.team.lower() == "home" else 1
            is_gk[i] = 1 if player.position_type == Position.GK else 0

        return (
            positions,
            velocities,
            max_speeds,
            accelerations,
            reaction_times,
            team_ids,
            is_gk,
        )

    @staticmethod
    def _calculate_times_numba(
        positions,
        velocities,
        grid_points,
        max_speeds,
        accelerations,
        reaction_times,
    ):
        return calculate_times_vectorized(
            positions,
            velocities,
            grid_points,
            max_speeds,
            accelerations,
            reaction_times,
        )

    def _calculate_ball_travel_times(self, ball_position, grid_points):
        if self.config.use_numba:
            ball_times = calculate_ball_travel_times_numba(
                ball_position, grid_points, self.spearman_config.average_ball_speed
            )
        else:
            # TODO: make this cleaner, internally _calculate_ball_travel_times also
            # uses self.spearman_config.average_ball_speed
            ball_times = self._calculate_ball_times_numpy(ball_position, grid_points)
        return ball_times

    def _calculate_player_times(
        self,
        positions,
        velocities,
        grid_points,
        max_speeds,
        accelerations,
        reaction_times,
    ):
        # Calculate player arrival times (vectorized)
        if self.config.use_numba:
            player_times = self._calculate_times_numba(
                positions,
                velocities,
                grid_points,
                max_speeds,
                accelerations,
                reaction_times,
            )
        else:
            player_times = self._calculate_times_numpy(
                positions,
                velocities,
                grid_points,
                max_speeds,
                accelerations,
                reaction_times,
            )
        return player_times

    def _calculate_control_probs(
        self, player_times, team_ids, sigma
    ) -> Tuple[np.ndarray, ...]:
        # Calculate control probabilities
        if self.config.use_numba:
            home_control_flat, away_control_flat = _calc_control_probs_numba(
                player_times, team_ids, sigma
            )
        else:
            home_control_flat, away_control_flat = self._calc_control_probs_numpy(
                player_times, team_ids, sigma
            )
        return home_control_flat, away_control_flat

    def _time_to_control(self, lambda_val: float) -> float:
        """Spearman's time-to-control shortcut for a given control rate."""
        cfg = self.spearman_config
        return (
            cfg.time_to_control_veto
            * np.log(10.0)
            * (np.sqrt(3.0) * cfg.tti_sigma / np.pi + 1.0 / lambda_val)
        )

    def _calculate_control_probs_exact(
        self, player_times, ball_times, team_ids, is_gk, attacking_team
    ) -> Tuple[np.ndarray, ...]:
        """Run the faithful integrated Spearman model and map back to home/away.

        ``player_times`` are pure (constant-speed) arrival times; ball travel
        time is passed separately, matching the reference which keeps the two
        distinct inside the integration.
        """
        cfg = self.spearman_config

        # Remap home/away team ids to attacking(0)/defending(1)
        att_def_ids = team_ids if attacking_team == "home" else (1 - team_ids)
        att_def_ids = att_def_ids.astype(np.int32)

        lambda_gk = cfg.lambda_def * cfg.lambda_gk_mult
        n_steps = int(round(cfg.max_int_time / cfg.int_dt)) + 1
        ttc_att = self._time_to_control(cfg.lambda_att)
        ttc_def = self._time_to_control(cfg.lambda_def)

        args = (
            player_times,
            ball_times,
            att_def_ids,
            is_gk,
            cfg.tti_sigma,
            cfg.lambda_att,
            cfg.lambda_def,
            lambda_gk,
            cfg.int_dt,
            n_steps,
            cfg.model_converge_tol,
            ttc_att,
            ttc_def,
        )
        if self.config.use_numba:
            att_flat, def_flat = _calc_control_prob_spearman_exact(*args)
        else:
            att_flat, def_flat = _calc_control_prob_spearman_exact_numpy(*args)

        # Map attacking/defending back to home/away for the ControlSurface
        if attacking_team == "home":
            return att_flat, def_flat
        return def_flat, att_flat

    def calculate(
        self,
        players: List[PlayerState],
        ball_position: Point,
        attacking_team: str = "home",
        **kwargs,
    ) -> PitchControlResult:
        """
        Calculate pitch control using vectorized Spearman model.

        Args:
            players: List of all players on pitch
            ball_position: Current ball position
            attacking_team: Which team is in possession ("home" or "away"). Only
                used by the ``spearman_exact`` algorithm, which is asymmetric in
                the attacking/defending control rates. Ignored by the symmetric
                softmax path.
            **kwargs: Additional parameters

        Returns:
            PitchControlResult with control surface and metadata
        """
        start_time = time.time()

        # Validate inputs
        self.validate_inputs(players, ball_position)
        attacking_team = attacking_team.lower()
        if attacking_team not in ("home", "away"):
            raise ValueError(
                f"attacking_team must be 'home' or 'away', got {attacking_team!r}"
            )

        # Create grid
        grid_x, grid_y = self.pitch.create_grid(self.config.grid_resolution)
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

        # Prepare player data for vectorized operations
        (
            positions,
            velocities,
            max_speeds,
            accelerations,
            reaction_times,
            team_ids,
            is_gk,
        ) = self._prepare_player_data(players)

        # Constant-speed TTI (Laurie-exact) zeroes acceleration so the shared
        # TTI kernel takes its no-acceleration branch.
        if self.spearman_config.tti_model == "constant":
            accelerations = np.zeros_like(accelerations)

        # Calculate player arrival times (vectorized)
        player_times = self._calculate_player_times(
            positions,
            velocities,
            grid_points,
            max_speeds,
            accelerations,
            reaction_times,
        )

        # Calculate ball travel times
        ball_pos_array = np.array([ball_position.x, ball_position.y])
        ball_times = self._calculate_ball_travel_times(ball_pos_array, grid_points)

        if self.spearman_config.algorithm == "spearman_exact":
            home_control_flat, away_control_flat = self._calculate_control_probs_exact(
                player_times, ball_times, team_ids, is_gk, attacking_team
            )
        else:
            # Fast softmax path: ball time is a per-cell additive constant.
            adjusted_times = player_times + ball_times[np.newaxis, :]
            home_control_flat, away_control_flat = self._calculate_control_probs(
                adjusted_times, team_ids, self.spearman_config.sigma
            )

        # Reshape to grid
        grid_shape = grid_x.shape
        home_control = home_control_flat.reshape(grid_shape)
        away_control = away_control_flat.reshape(grid_shape)

        # Create result
        control_surface = ControlSurface(
            home_control=home_control,
            away_control=away_control,
            grid_x=grid_x,
            grid_y=grid_y,
            timestamp=kwargs.get("timestamp", 0.0),
        )

        calculation_time = time.time() - start_time

        metadata = {
            "model": "Spearman",
            "algorithm": self.spearman_config.algorithm,
            "tti_model": self.spearman_config.tti_model,
            "attacking_team": attacking_team,
            "grid_resolution": self.config.grid_resolution,
            "n_players": len(players),
            "use_numba": self.config.use_numba,
            "ball_position": (ball_position.x, ball_position.y),
            "config": self.spearman_config,
        }

        return PitchControlResult(
            control_surface=control_surface,
            calculation_time=calculation_time,
            metadata=metadata,
        )

    @staticmethod
    def _calculate_times_numpy(
        positions,
        velocities,
        grid_points,
        max_speeds,
        accelerations,
        reaction_times,
    ):
        return NumpyVectorizedBackend.calculate_times_vectorized(
            positions,
            velocities,
            grid_points,
            max_speeds,
            accelerations,
            reaction_times,
        )

    def _calculate_ball_times_numpy(self, ball_position, grid_points):
        """NumPy fallback for ball travel times"""
        distances = np.sqrt(np.sum((grid_points - ball_position) ** 2, axis=1))
        return distances / self.spearman_config.average_ball_speed

    def _calc_control_probs_numpy(
        self, player_times, team_ids, tti_sigma: float = 0.45
    ):
        """NumPy fallback for probability calculations"""
        """
        NumPy implementation of Spearman's analytical approximation.

        Uses exponential decay from minimum time to approximate the integration
        result from the full Spearman model.

        Args:
            player_times: (n_players, n_grid) array of time-to-intercept values
            team_ids: (n_players,) array of team IDs (0 for home, 1 for away)
            tti_sigma: uncertainty parameter from Spearman's model

        Returns:
            (home_control, away_control): tuple of (n_grid,) arrays
        """
        n_players, n_grid = player_times.shape

        # Find minimum time at each grid point
        # Shape: (n_grid,)
        min_times = np.min(player_times, axis=0)

        # Calculate time differences from minimum
        # Shape: (n_players, n_grid)
        time_diffs = player_times - min_times[np.newaxis, :]

        # Calculate control strengths using exponential decay
        # Shape: (n_players, n_grid)
        control_strengths = np.exp(-time_diffs / tti_sigma)

        # Create team masks for vectorized team assignment
        # Shape: (n_players,)
        home_mask = team_ids == 0
        away_mask = team_ids == 1

        # Sum control strengths by team
        # Shape: (n_grid,)
        home_strengths = np.sum(control_strengths[home_mask, :], axis=0)
        away_strengths = np.sum(control_strengths[away_mask, :], axis=0)

        # Calculate total strength and normalize
        total_strengths = home_strengths + away_strengths

        # Avoid division by zero
        safe_total = np.where(total_strengths > 0, total_strengths, 1.0)

        home_control = np.where(total_strengths > 0, home_strengths / safe_total, 0.5)
        away_control = np.where(total_strengths > 0, away_strengths / safe_total, 0.5)

        return home_control, away_control


class SpearmanExactModel(SpearmanModel):
    """Faithful integrated Spearman (2018) model, matching Laurie Shaw's reference.

    Convenience subclass that presets the exact algorithm and constant-speed
    time-to-intercept. This is the model used for verification against the
    vendored reference in ``tests/reference/``. Note that faithful reproduction
    also requires uniform player physics (``max_speed=5.0``, ``reaction_time=0.7``);
    those live on the players, not the model, so verification harnesses set them
    on the ``PlayerState`` objects.
    """

    def __init__(self, config: SpearmanConfig = None, **kwargs):
        config = config or SpearmanConfig()
        config.algorithm = "spearman_exact"
        config.tti_model = "constant"
        super().__init__(config=config, **kwargs)
