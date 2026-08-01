"""In-library loader for a full Metrica match as a stream of frames.

This is the bridge between raw Metrica tracking data and the model: it reads the
tracking + event CSVs, converts to centred metric coordinates, flips the second
half to a single playing direction, computes Savitzky-Golay velocities, assigns
possession per frame from the events, and yields ``Frame`` objects
(``List[PlayerState]`` + ball + possession) ready for pitch-control computation.

The parsing and velocity logic mirror Laurie Shaw's ``Metrica_IO`` /
``Metrica_Velocities`` (which the verification suite validates against), written
here as our own code so the library has no test-only dependency and so the
``Series.idxmax`` pandas-compat issue is avoided. ``tests/verification`` asserts
this loader reproduces the reference frames.

Data format: https://github.com/metrica-sports/sample-data
"""

import csv
from dataclasses import dataclass
from typing import Iterator, List, Optional

import numpy as np
import pandas as pd
import scipy.signal as signal

from ..core import PlayerPhysics, PlayerState, Point, Position

FIELD_DIMEN = (106.0, 68.0)  # Metrica convention, in metres


@dataclass
class Frame:
    """A single instant of a match, ready for pitch-control computation.

    This object-per-frame form is for convenience and inspection. It is NOT the
    compute path -- iterating it builds Python objects per frame. For computing
    pitch control over many frames use :meth:`MetricaMatch.to_batch_arrays`,
    which extracts everything as vectorised NumPy in one shot and feeds the
    batched Numba kernels directly.
    """

    frame_id: int
    time_s: float
    period: int
    players: List[PlayerState]
    ball: Optional[Point]
    possession: Optional[str]  # "home", "away", or None if unknown


@dataclass
class BatchArrays:
    """Kernel-ready, padded NumPy arrays for a range of frames.

    All heavy extraction is vectorised (``DataFrame.to_numpy`` on whole columns,
    then NumPy slicing) -- no per-frame pandas indexing. Absent players (NaN
    position in a frame) are marked ``team_ids == -1`` so the kernels skip them.
    """

    frame_ids: np.ndarray  # (F,)
    positions: np.ndarray  # (F, P, 2)
    velocities: np.ndarray  # (F, P, 2)
    max_speeds: np.ndarray  # (F, P)
    accelerations: np.ndarray  # (F, P)
    reaction_times: np.ndarray  # (F, P)
    team_ids: np.ndarray  # (F, P) 0=home, 1=away, -1=absent
    is_gk: np.ndarray  # (F, P) 1 if goalkeeper
    ball: np.ndarray  # (F, 2)
    possession: np.ndarray  # (F,) int8: 0=home, 1=away, -1=unknown
    jersey_numbers: np.ndarray  # (P,) jersey number per player slot
    times: np.ndarray  # (F,) match time in seconds
    periods: np.ndarray  # (F,) half (1 or 2)
    home_score: np.ndarray  # (F,) running home goals
    away_score: np.ndarray  # (F,) running away goals

    def _rows(self, sel) -> "BatchArrays":
        """A BatchArrays over a row selection (slice or index array); shares arrays."""
        return BatchArrays(
            frame_ids=self.frame_ids[sel],
            positions=self.positions[sel],
            velocities=self.velocities[sel],
            max_speeds=self.max_speeds[sel],
            accelerations=self.accelerations[sel],
            reaction_times=self.reaction_times[sel],
            team_ids=self.team_ids[sel],
            is_gk=self.is_gk[sel],
            ball=self.ball[sel],
            possession=self.possession[sel],
            jersey_numbers=self.jersey_numbers,  # per-player, not per-frame
            times=self.times[sel],
            periods=self.periods[sel],
            home_score=self.home_score[sel],
            away_score=self.away_score[sel],
        )

    def slice(self, start=None, end=None) -> "BatchArrays":
        return self._rows(slice(start, end))

    def index(self, rows) -> "BatchArrays":
        return self._rows(np.asarray(rows))

    def att_def_ids(self, default_home_attacking: bool = True) -> np.ndarray:
        """Remap home/away team ids to attacking(0)/defending(1) per frame.

        Uses per-frame possession; absent players stay ``-1``. Frames with
        unknown possession fall back to ``default_home_attacking``.
        """
        poss = self.possession.copy()
        if default_home_attacking:
            poss = np.where(poss < 0, 0, poss)
        else:
            poss = np.where(poss < 0, 1, poss)
        att = np.where(
            self.team_ids < 0,
            -1,
            np.where(self.team_ids == poss[:, None], 0, 1),
        )
        return att.astype(np.int32)


def _read_tracking_csv(path: str, teamname: str):
    """Parse one Metrica team tracking CSV.

    Returns ``(dataframe, team_display_name)`` -- the display name is the club
    name from the file header (row 1, col 4) when present, so real datasets show
    real names; the sample data just says "Home"/"Away".
    """
    with open(path, "r") as f:
        reader = csv.reader(f)
        row1 = next(reader)  # row 1: repeated team name
        jerseys = [x for x in next(reader) if x != ""]  # row 2: jersey numbers
        header = list(next(reader))  # row 3: real column headers
    display_name = row1[3].strip() if len(row1) > 3 and row1[3].strip() else teamname
    for i, jersey in enumerate(jerseys):
        header[i * 2 + 3] = f"{teamname}_{jersey}_x"
        header[i * 2 + 4] = f"{teamname}_{jersey}_y"
    header[-2] = "ball_x"
    header[-1] = "ball_y"
    df = pd.read_csv(path, names=header, index_col="Frame", skiprows=3)
    return df, display_name


def _coord_columns(df: pd.DataFrame):
    x_cols = [c for c in df.columns if c[-1].lower() == "x"]
    y_cols = [c for c in df.columns if c[-1].lower() == "y"]
    return x_cols, y_cols


def _to_metric(df: pd.DataFrame, field_dimen) -> pd.DataFrame:
    """Metrica normalised units -> metres, origin at centre (y flipped)."""
    x_cols, y_cols = _coord_columns(df)
    df[x_cols] = (df[x_cols] - 0.5) * field_dimen[0]
    df[y_cols] = -1 * (df[y_cols] - 0.5) * field_dimen[1]
    return df


def _second_half_start(df: pd.DataFrame):
    second = df.index[df["Period"] == 2]
    return second.min() if len(second) else None


def _flip_second_half(df: pd.DataFrame) -> pd.DataFrame:
    sh = _second_half_start(df)
    if sh is None:
        return df
    cols = [c for c in df.columns if c[-1].lower() in ("x", "y")]
    df.loc[sh:, cols] *= -1
    return df


def _find_goalkeeper(df: pd.DataFrame, teamname: str) -> str:
    """GK = player furthest from centre (closest to goal) at the first frame."""
    x_cols = [
        c for c in df.columns if c[-2:].lower() == "_x" and c.startswith(teamname)
    ]
    gk_col = df.iloc[0][x_cols].abs().idxmax()
    return gk_col.split("_")[1]


def _calc_velocities(
    df: pd.DataFrame,
    teamname: str,
    window: int = 7,
    polyorder: int = 1,
    maxspeed: float = 12.0,
) -> pd.DataFrame:
    """Savitzky-Golay smoothed velocities, computed per half (mirrors reference)."""
    player_prefixes = np.unique(
        [
            c[:-2]
            for c in df.columns
            if c.startswith(teamname) and c[-2:] in ("_x", "_y")
        ]
    )
    dt = df["Time [s]"].diff()
    sh = _second_half_start(df)
    for player in player_prefixes:
        vx = df[player + "_x"].diff() / dt
        vy = df[player + "_y"].diff() / dt
        if maxspeed > 0:
            raw_speed = np.sqrt(vx**2 + vy**2)
            vx[raw_speed > maxspeed] = np.nan
            vy[raw_speed > maxspeed] = np.nan
        if sh is None:
            vx[:] = signal.savgol_filter(vx, window_length=window, polyorder=polyorder)
            vy[:] = signal.savgol_filter(vy, window_length=window, polyorder=polyorder)
        else:
            for seg in (slice(None, sh), slice(sh, None)):
                vx.loc[seg] = signal.savgol_filter(
                    vx.loc[seg], window_length=window, polyorder=polyorder
                )
                vy.loc[seg] = signal.savgol_filter(
                    vy.loc[seg], window_length=window, polyorder=polyorder
                )
        df[player + "_vx"] = vx
        df[player + "_vy"] = vy
    return df


class MetricaMatch:
    """A loaded Metrica match, iterable as a stream of :class:`Frame`."""

    def __init__(
        self,
        tracking_home: pd.DataFrame,
        tracking_away: pd.DataFrame,
        events: Optional[pd.DataFrame],
        gk_home: str,
        gk_away: str,
        physics: Optional[PlayerPhysics] = None,
        team_name_home: str = "Home",
        team_name_away: str = "Away",
    ):
        self.tracking_home = tracking_home
        self.tracking_away = tracking_away
        self.events = events
        self.gk_home = gk_home
        self.gk_away = gk_away
        self.team_name_home = team_name_home
        self.team_name_away = team_name_away
        # Canonical Spearman physics (uniform); override for different assumptions.
        self.physics = physics or PlayerPhysics(max_speed=5.0, reaction_time=0.7)
        self._possession = self._build_possession() if events is not None else None

    # -- construction -------------------------------------------------------- #
    @classmethod
    def load(
        cls,
        datadir: str,
        game_id: int,
        field_dimen=FIELD_DIMEN,
        with_events: bool = True,
        physics: Optional[PlayerPhysics] = None,
    ) -> "MetricaMatch":
        base = f"{datadir}/Sample_Game_{game_id}/Sample_Game_{game_id}"
        home, name_home = _read_tracking_csv(
            f"{base}_RawTrackingData_Home_Team.csv", "Home"
        )
        away, name_away = _read_tracking_csv(
            f"{base}_RawTrackingData_Away_Team.csv", "Away"
        )
        events = None
        if with_events:
            events = pd.read_csv(f"{base}_RawEventsData.csv")

        home = _flip_second_half(_to_metric(home, field_dimen))
        away = _flip_second_half(_to_metric(away, field_dimen))
        if events is not None:
            events = _flip_second_half(_to_metric(events, field_dimen))

        home = _calc_velocities(home, "Home")
        away = _calc_velocities(away, "Away")
        gk_home = _find_goalkeeper(home, "Home")
        gk_away = _find_goalkeeper(away, "Away")
        return cls(
            home,
            away,
            events,
            gk_home,
            gk_away,
            physics,
            team_name_home=name_home,
            team_name_away=name_away,
        )

    # -- possession ---------------------------------------------------------- #
    def _build_possession(self) -> pd.Series:
        """Per-frame possession by carrying forward the last event's team."""
        ev = self.events.dropna(subset=["Start Frame"])
        ev = ev[ev["Team"].isin(["Home", "Away"])].sort_values("Start Frame")
        frames = self.tracking_home.index
        poss = pd.Series(index=frames, dtype=object)
        start_frames = ev["Start Frame"].astype(int).values
        teams = ev["Team"].str.lower().values
        # For each event, mark from its start frame onward (later events overwrite).
        for sf, team in zip(start_frames, teams):
            poss.loc[sf:] = team
        return poss

    def _build_score(self):
        """Per-frame running score from goal events (SHOT with a 'GOAL' subtype)."""
        frames = self.tracking_home.index.to_numpy()
        home = np.zeros(len(frames), dtype=np.int32)
        away = np.zeros(len(frames), dtype=np.int32)
        if self.events is None:
            return home, away
        ev = self.events
        is_goal = (ev["Type"] == "SHOT") & ev["Subtype"].astype(str).str.contains(
            "GOAL", case=False, na=False
        )
        for _, g in ev[is_goal].iterrows():
            if g["Team"] not in ("Home", "Away"):
                continue
            pos = int(np.searchsorted(frames, int(g["Start Frame"])))
            if g["Team"] == "Home":
                home[pos:] += 1
            else:
                away[pos:] += 1
        return home, away

    def event_markers(self, start=None, end=None, types=("SHOT", "SET PIECE")):
        """Notable events in a frame range, for timeline markers / jump-to-event.

        Returns a list of dicts sorted by frame:
        ``{frame, type, subtype, team ('home'/'away'/None), is_goal, label}``.
        Pass ``types=None`` to include every event type.
        """
        if self.events is None:
            return []
        ev = self.events[self.events["Start Frame"].notna()]
        if types is not None:
            ev = ev[ev["Type"].isin(types)]
        markers = []
        for _, e in ev.iterrows():
            fid = int(e["Start Frame"])
            if start is not None and fid < start:
                continue
            if end is not None and fid > end:
                continue
            subtype = str(e.get("Subtype", "") or "")
            is_goal = (
                e["Type"] == "SHOT"
                and "GOAL" in subtype.upper()
                and "GOAL KICK" not in subtype.upper()
            )
            team = e["Team"] if e["Team"] in ("Home", "Away") else None
            label = e["Type"] + (
                f" ({subtype})" if subtype and subtype != "nan" else ""
            )
            if is_goal:
                label = "GOAL - " + label
            markers.append(
                {
                    "frame": fid,
                    "type": e["Type"],
                    "subtype": subtype,
                    "team": team.lower() if team else None,
                    "is_goal": is_goal,
                    "label": label,
                }
            )
        markers.sort(key=lambda m: m["frame"])
        return markers

    # -- vectorised extraction (the compute path) ---------------------------- #
    def _team_player_keys(self, df: pd.DataFrame, teamname: str):
        prefix = teamname + "_"
        return [
            c[len(prefix) : -2]
            for c in df.columns
            if c.startswith(prefix) and c.endswith("_x")
        ]

    def _ensure_numpy(self):
        """Extract the whole match to NumPy once; cache for chunked reuse."""
        if getattr(self, "_np_cache", None) is not None:
            return self._np_cache

        home_keys = self._team_player_keys(self.tracking_home, "Home")
        away_keys = self._team_player_keys(self.tracking_away, "Away")

        def stack_xy(df, teamname, keys, comp):
            cols = [f"{teamname}_{j}_{comp}" for j in keys]
            return df[cols].to_numpy()  # (Ntot, n_keys), vectorised

        hx = stack_xy(self.tracking_home, "Home", home_keys, "x")
        hy = stack_xy(self.tracking_home, "Home", home_keys, "y")
        ax = stack_xy(self.tracking_away, "Away", away_keys, "x")
        ay = stack_xy(self.tracking_away, "Away", away_keys, "y")
        hvx = stack_xy(self.tracking_home, "Home", home_keys, "vx")
        hvy = stack_xy(self.tracking_home, "Home", home_keys, "vy")
        avx = stack_xy(self.tracking_away, "Away", away_keys, "vx")
        avy = stack_xy(self.tracking_away, "Away", away_keys, "vy")

        pos = np.stack(
            [np.concatenate([hx, ax], axis=1), np.concatenate([hy, ay], axis=1)],
            axis=2,
        )  # (Ntot, P, 2)
        vel = np.stack(
            [np.concatenate([hvx, avx], axis=1), np.concatenate([hvy, avy], axis=1)],
            axis=2,
        )
        vel = np.nan_to_num(vel, nan=0.0)  # missing velocity -> 0 (as frame() does)

        n_players = pos.shape[1]
        team_base = np.array([0] * len(home_keys) + [1] * len(away_keys), dtype=np.int8)
        gk_base = np.array(
            [1 if j == self.gk_home else 0 for j in home_keys]
            + [1 if j == self.gk_away else 0 for j in away_keys],
            dtype=np.int32,
        )
        jersey_base = np.array(
            [int(j) for j in home_keys] + [int(j) for j in away_keys], dtype=np.int32
        )
        ball = self.tracking_home[["ball_x", "ball_y"]].to_numpy()
        periods = self.tracking_home["Period"].to_numpy()
        times = self.tracking_home["Time [s]"].to_numpy()
        home_score, away_score = self._build_score()

        if self._possession is not None:
            poss_map = {"home": 0, "away": 1}
            poss = np.array(
                [poss_map.get(v, -1) for v in self._possession.to_numpy()],
                dtype=np.int8,
            )
        else:
            poss = np.full(pos.shape[0], -1, dtype=np.int8)

        self._np_cache = dict(
            frame_ids=self.tracking_home.index.to_numpy(),
            pos=pos,
            vel=vel,
            team_base=team_base,
            gk_base=gk_base,
            jersey_base=jersey_base,
            ball=ball,
            periods=periods,
            times=times,
            home_score=home_score,
            away_score=away_score,
            poss=poss,
            n_players=n_players,
        )
        return self._np_cache

    def to_batch_arrays(
        self, start: Optional[int] = None, end: Optional[int] = None, step: int = 1
    ) -> BatchArrays:
        """Vectorised, kernel-ready arrays for a frame range (no per-frame loop)."""
        c = self._ensure_numpy()
        ids = c["frame_ids"]
        sel = np.ones(len(ids), dtype=bool)
        if start is not None:
            sel &= ids >= start
        if end is not None:
            sel &= ids <= end
        rows = np.flatnonzero(sel)[::step]

        pos = c["pos"][rows]  # (F, P, 2)
        vel = c["vel"][rows]
        n_frames, n_players = pos.shape[0], pos.shape[1]

        # Absent players (NaN position) -> team_id -1; zero their positions so the
        # kernels never see NaN even though they skip on the id.
        absent = np.isnan(pos[:, :, 0]) | np.isnan(pos[:, :, 1])
        team_ids = (
            np.broadcast_to(c["team_base"], (n_frames, n_players))
            .astype(np.int32)
            .copy()
        )
        team_ids[absent] = -1
        pos = np.where(absent[:, :, None], 0.0, pos)

        is_gk = np.broadcast_to(c["gk_base"], (n_frames, n_players)).copy()
        ph = self.physics
        max_speeds = np.full((n_frames, n_players), ph.max_speed)
        accelerations = np.full((n_frames, n_players), ph.acceleration)
        reaction_times = np.full((n_frames, n_players), ph.reaction_time)

        return BatchArrays(
            frame_ids=ids[rows],
            positions=pos,
            velocities=vel,
            max_speeds=max_speeds,
            accelerations=accelerations,
            reaction_times=reaction_times,
            team_ids=team_ids,
            is_gk=is_gk,
            ball=c["ball"][rows],
            possession=c["poss"][rows],
            jersey_numbers=c["jersey_base"],
            times=c["times"][rows],
            periods=c["periods"][rows],
            home_score=c["home_score"][rows],
            away_score=c["away_score"][rows],
        )

    # -- iteration ----------------------------------------------------------- #
    @property
    def frame_ids(self) -> np.ndarray:
        return self.tracking_home.index.values

    def _team_players(self, row, teamname: str, gk: str, ball_valid: bool):
        players = []
        prefix = teamname + "_"
        x_cols = [c for c in row.index if c.startswith(prefix) and c.endswith("_x")]
        for x_col in x_cols:
            jersey = x_col[len(prefix) : -2]
            x = row[x_col]
            y = row[f"{prefix}{jersey}_y"]
            if np.isnan(x) or np.isnan(y):
                continue
            vx = row.get(f"{prefix}{jersey}_vx", np.nan)
            vy = row.get(f"{prefix}{jersey}_vy", np.nan)
            vx = 0.0 if np.isnan(vx) else float(vx)
            vy = 0.0 if np.isnan(vy) else float(vy)
            pos_type = Position.GK if jersey == gk else Position.CM
            players.append(
                PlayerState(
                    player_id=f"{teamname}_{jersey}",
                    position=Point(float(x), float(y)),
                    velocity=Point(vx, vy),
                    team=teamname,
                    jersey_number=int(jersey),
                    position_type=pos_type,
                    physics=self.physics,
                )
            )
        return players

    def frame(self, frame_id: int) -> Frame:
        hrow = self.tracking_home.loc[frame_id]
        arow = self.tracking_away.loc[frame_id]
        players = self._team_players(hrow, "Home", self.gk_home, True)
        players += self._team_players(arow, "Away", self.gk_away, True)
        bx, by = hrow.get("ball_x", np.nan), hrow.get("ball_y", np.nan)
        ball = None if (np.isnan(bx) or np.isnan(by)) else Point(float(bx), float(by))
        poss = None
        if self._possession is not None:
            val = self._possession.get(frame_id, None)
            poss = (
                None
                if (val is None or (isinstance(val, float) and np.isnan(val)))
                else val
            )
        return Frame(
            frame_id=int(frame_id),
            time_s=float(hrow["Time [s]"]),
            period=int(hrow["Period"]),
            players=players,
            ball=ball,
            possession=poss,
        )

    def frames(
        self, start: Optional[int] = None, end: Optional[int] = None, step: int = 1
    ) -> Iterator[Frame]:
        ids = self.frame_ids
        if start is not None:
            ids = ids[ids >= start]
        if end is not None:
            ids = ids[ids <= end]
        for fid in ids[::step]:
            yield self.frame(int(fid))
