"""Render a pitch-control animation for a Metrica match segment.

Loads a full Metrica match, computes pitch control over a frame range with the
batched Numba kernels (streamed in chunks), and writes an annotated mp4 (or gif).

Usage::

    METRICA_DATA_DIR=/path/to/data uv run python examples/render_match.py \
        --game 2 --start 52000 --end 52375 --out match_clip.mp4

The data dir must contain ``Sample_Game_<game>/Sample_Game_<game>_*.csv`` in the
standard Metrica layout (https://github.com/metrica-sports/sample-data). Output
format is chosen by the file extension; mp4 needs ffmpeg installed.
"""

import argparse
import os
import time

from pitch_control.data.metrica_match import MetricaMatch
from pitch_control.utils.animation import RenderOptions, animate_match


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", default=os.environ.get("METRICA_DATA_DIR"))
    parser.add_argument("--game", type=int, default=2)
    parser.add_argument("--start", type=int, default=52000, help="start frame id")
    parser.add_argument("--end", type=int, default=52375, help="end frame id")
    parser.add_argument("--step", type=int, default=1, help="frame stride")
    parser.add_argument("--out", default="match_clip.mp4")
    parser.add_argument("--model", choices=["fast", "exact"], default="fast")
    parser.add_argument("--grid", type=int, default=50, help="grid cells in x")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument(
        "--color-mode", choices=["home_away", "possession"], default="possession"
    )
    parser.add_argument("--no-jersey", action="store_true")
    parser.add_argument("--no-velocity", action="store_true")
    args = parser.parse_args()

    if not args.datadir:
        raise SystemExit("Provide --datadir or set METRICA_DATA_DIR")

    print(f"Loading Metrica Game {args.game} ...")
    match = MetricaMatch.load(args.datadir, args.game)
    batch = match.to_batch_arrays(start=args.start, end=args.end, step=args.step)
    print(f"Rendering {len(batch.frame_ids)} frames with the {args.model} model ...")

    options = RenderOptions(
        color_mode=args.color_mode,
        show_jersey=not args.no_jersey,
        show_velocity=not args.no_velocity,
        fps=args.fps,
    )
    t = time.perf_counter()
    result = animate_match(
        batch,
        args.out,
        model=args.model,
        n_grid_x=args.grid,
        options=options,
        title=f"Metrica Game {args.game} ({args.model} model)",
    )
    dt = time.perf_counter() - t
    print(f"Wrote {result['frames']} frames to {result['path']} in {dt:.1f}s")


if __name__ == "__main__":
    main()
