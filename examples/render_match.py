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
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=1280, help="output width in px")
    parser.add_argument(
        "--color-mode", choices=["home_away", "possession"], default="possession"
    )
    parser.add_argument("--cmap", default=None, help="matplotlib colormap name")
    parser.add_argument("--no-jersey", action="store_true")
    parser.add_argument("--no-velocity", action="store_true")
    args = parser.parse_args()

    if not args.datadir:
        raise SystemExit("Provide --datadir or set METRICA_DATA_DIR")

    print(f"Loading Metrica Game {args.game} ...")
    match = MetricaMatch.load(args.datadir, args.game)
    batch = match.to_batch_arrays(start=args.start, end=args.end, step=args.step)
    print(f"Rendering {len(batch.frame_ids)} frames with the {args.model} model ...")

    style = RenderStyle(
        color_mode=args.color_mode,
        cmap=args.cmap,
        show_jersey=not args.no_jersey,
        show_velocity=not args.no_velocity,
        width_px=args.width,
    )
    t = time.perf_counter()
    result = render_match_video(
        batch, args.out, model=args.model, n_grid_x=args.grid, fps=args.fps, style=style
    )
    dt = time.perf_counter() - t
    print(
        f"Wrote {result['frames']} frames "
        f"({result['resolution'][0]}x{result['resolution'][1]}) to "
        f"{result['path']} in {dt:.1f}s ({dt / result['frames'] * 1e3:.1f} ms/frame)"
    )


if __name__ == "__main__":
    main()
