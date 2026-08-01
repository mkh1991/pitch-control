"""Interactive pitch-control player for a Metrica match segment (pygame).

Opens a window that plays the segment and lets you drag players to see the
control surface recompute live.

Controls: SPACE play/pause, LEFT/RIGHT step, UP/DOWN speed, R reset edits,
drag a player with the mouse, ESC/Q quit.

Usage::

    METRICA_DATA_DIR=/path/to/data uv run python examples/play_match.py \
        --game 2 --start 52000 --end 53000

Needs a real display. The data dir must contain the standard Metrica layout.
"""

import argparse
import os

from pitch_control.data.metrica_match import MetricaMatch
from pitch_control.render.live import MatchPlayer
from pitch_control.render.scene import RenderStyle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", default=os.environ.get("METRICA_DATA_DIR"))
    parser.add_argument("--game", type=int, default=2)
    parser.add_argument(
        "--start", type=int, default=None, help="start frame id (default: match start)"
    )
    parser.add_argument(
        "--end", type=int, default=None, help="end frame id (default: match end)"
    )
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--model", choices=["fast", "exact"], default="fast")
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--fps", type=int, default=25, help="playback frame rate")
    parser.add_argument(
        "--surface-fps",
        type=float,
        default=10.0,
        help="control-field recompute rate (held between recomputes)",
    )
    parser.add_argument("--home-name", default=None, help="override home team name")
    parser.add_argument("--away-name", default=None, help="override away team name")
    args = parser.parse_args()

    if not args.datadir:
        raise SystemExit("Provide --datadir or set METRICA_DATA_DIR")

    print(f"Loading Metrica Game {args.game} ...")
    match = MetricaMatch.load(args.datadir, args.game)
    batch = match.to_batch_arrays(start=args.start, end=args.end, step=args.step)
    markers = match.event_markers(start=args.start, end=args.end)
    style = RenderStyle(
        home_name=args.home_name or match.team_name_home,
        away_name=args.away_name or match.team_name_away,
    )
    player = MatchPlayer(
        batch,
        model=args.model,
        n_grid_x=args.grid,
        style=style,
        events=markers,
        fps=args.fps,
        surface_fps=args.surface_fps,
    )
    print(
        f"Playing {player.n} frames with {len(player.events)} event markers. "
        "Drag a player to explore, N/P to jump between events. ESC to quit."
    )
    player.run(fps=args.fps, caption=f"Pitch Control - Game {args.game}")


if __name__ == "__main__":
    main()
