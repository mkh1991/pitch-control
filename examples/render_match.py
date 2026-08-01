"""Render a pitch-control mp4 for a Metrica match segment (cv2 + ffmpeg).

Loads a full Metrica match, computes pitch control over a frame range with the
batched Numba kernels (streamed in chunks), and writes an annotated mp4 with the
OpenCV renderer. Requires ffmpeg on PATH.

Usage::

    METRICA_DATA_DIR=/path/to/data uv run python examples/render_match.py \
        --game 2 --start 52000 --end 53500 --out sample.mp4

The data dir must contain ``Sample_Game_<game>/Sample_Game_<game>_*.csv`` in the
standard Metrica layout (https://github.com/metrica-sports/sample-data).
"""

import argparse
import os
import time

from pitch_control.data.metrica_match import MetricaMatch
from pitch_control.render.scene import RenderStyle
from pitch_control.render.video import render_match_video
from pitch_control.utils.progress import ProgressBar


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
    parser.add_argument("--step", type=int, default=1, help="frame stride")
    parser.add_argument("--out", default="match_sample.mp4")
    parser.add_argument("--model", choices=["fast", "exact"], default="fast")
    parser.add_argument("--grid", type=int, default=64, help="grid cells in x")
    parser.add_argument("--fps", type=int, default=25, help="playback frame rate")
    parser.add_argument(
        "--surface-fps",
        type=float,
        default=10.0,
        help="how often the control field is recomputed (held between); "
        "low is fine at coarse resolution",
    )
    parser.add_argument("--width", type=int, default=1280, help="output width in px")
    parser.add_argument(
        "--color-mode", choices=["home_away", "possession"], default="home_away"
    )
    parser.add_argument("--cmap", default=None, help="matplotlib colormap name")
    parser.add_argument("--home-name", default=None, help="override home team name")
    parser.add_argument("--away-name", default=None, help="override away team name")
    parser.add_argument("--no-jersey", action="store_true")
    parser.add_argument("--no-velocity", action="store_true")
    args = parser.parse_args()

    if not args.datadir:
        raise SystemExit("Provide --datadir or set METRICA_DATA_DIR")

    t0 = time.perf_counter()
    print(f"Loading Metrica Game {args.game} ...")
    match = MetricaMatch.load(args.datadir, args.game)
    batch = match.to_batch_arrays(start=args.start, end=args.end, step=args.step)
    print(
        f"Loaded {len(batch.frame_ids)} frames in {time.perf_counter() - t0:.1f}s. "
        f"Rendering with the {args.model} model (first frame includes a one-time "
        "kernel compile) ..."
    )

    style = RenderStyle(
        color_mode=args.color_mode,
        cmap=args.cmap,
        show_jersey=not args.no_jersey,
        show_velocity=not args.no_velocity,
        width_px=args.width,
        home_name=args.home_name or match.team_name_home,
        away_name=args.away_name or match.team_name_away,
    )
    t = time.perf_counter()
    result = render_match_video(
        batch,
        args.out,
        model=args.model,
        n_grid_x=args.grid,
        fps=args.fps,
        surface_fps=args.surface_fps,
        style=style,
        progress=ProgressBar(),
    )
    dt = time.perf_counter() - t
    print(
        f"Wrote {result['frames']} frames "
        f"({result['resolution'][0]}x{result['resolution'][1]}) to "
        f"{result['path']} in {dt:.1f}s ({dt / result['frames'] * 1e3:.1f} ms/frame)"
    )


if __name__ == "__main__":
    main()
