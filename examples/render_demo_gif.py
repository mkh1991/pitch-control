"""Render a pygame-composed animated GIF demo of the real CV pipeline.

Runs the same milestone-1 pipeline as ``examples/run_cv_pipeline.py`` (detect
-> track -> team assignment -> homography -> velocities -> ``BatchArrays``)
against real SoccerNet SNGS-001 frames, but instead of the cv2/ffmpeg MP4
path (``pitch_control.render.video.render_match_video``), captures frames
through the *pygame* compositor used by the interactive player
(``pitch_control.render.live.MatchPlayer``): ``render_frame()`` composes the
scene (players, pitch-control shading, pitch lines) into an RGB array exactly
as the video renderer does, and ``_draw_hud()`` draws the same on-screen
status bar the interactive window shows. pygame runs headless via the
``SDL_VIDEODRIVER=dummy`` driver -- no real display needed -- and the
resulting frames are stitched into a GIF with imageio.

Usage::

    uv run python examples/render_demo_gif.py \
        --checkpoint runs/rfdetr-nano-smoke/checkpoint_best_ema.pth \
        --frames 150 --out assets/cv_pipeline_demo.gif
"""

import argparse
import glob
import os

# Must be set before pygame.init() (and ideally before importing pygame) --
# this is the standard way to run pygame with no real display attached.
# pygame.display.set_mode(...) still returns a real, drawable off-screen
# surface under the "dummy" driver; only an actual window never appears.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import imageio.v2 as imageio
import numpy as np
import pygame

from examples.sngs001_calibration import calibration_config
from pitch_control.cv.detect import build_model
from pitch_control.cv.pipeline import run_pipeline
from pitch_control.render.live import MatchPlayer
from pitch_control.render.scene import RenderStyle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="runs/rfdetr-nano-smoke/checkpoint_best_ema.pth",
        help="fine-tuned RF-DETR checkpoint",
    )
    parser.add_argument("--frame-dir", default="data/soccernet/challenge/SNGS-001/img1")
    parser.add_argument(
        "--frames",
        type=int,
        default=200,
        help="how many real video frames to run the CV pipeline over (at 25fps)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="seconds of real playback to capture into the GIF, once the "
        "tracker roster has stabilized (see roster warm-up skip below)",
    )
    parser.add_argument(
        "--variant", default="nano", choices=["nano", "small", "medium", "large"]
    )
    parser.add_argument("--out", default="assets/cv_pipeline_demo.gif")
    parser.add_argument("--model", choices=["fast", "exact"], default="fast")
    parser.add_argument("--width-px", type=int, default=640, help="GIF render width")
    parser.add_argument(
        "--gif-fps", type=float, default=12.5, help="playback fps of the output GIF"
    )
    parser.add_argument(
        "--sample-frames-dir",
        default=None,
        help="if set, also dump a few captured frames here as PNGs for visual review",
    )
    args = parser.parse_args()

    config = calibration_config()
    model = build_model(args.variant, checkpoint=args.checkpoint)

    paths = sorted(glob.glob(f"{args.frame_dir}/*.jpg"))[: args.frames]
    frame_ids = list(range(len(paths)))
    times_s = [i / 25.0 for i in frame_ids]

    print(f"Running CV pipeline over {len(paths)} real frames ...")
    match = run_pipeline(paths, frame_ids, times_s, model, config, frame_rate=25.0)
    batch = match.to_batch_arrays()
    print(f"Pipeline produced {batch.positions.shape[0]} frames of BatchArrays.")

    style = RenderStyle(
        field_dimen=match.pitch_dimen,
        home_name="Home",
        away_name="Away",
        width_px=args.width_px,
    )
    player = MatchPlayer(batch, model=args.model, style=style, fps=25, surface_fps=10)

    # The tracker roster is empty/sparse for the first handful of frames while
    # tracks are being confirmed -- skip that warm-up so the GIF opens on a
    # frame with (close to) the full set of players already tracked, rather
    # than a few blank/near-blank frames of pitch.
    valid_counts = (batch.team_ids >= 0).sum(axis=1)
    roster_target = 0.7 * valid_counts.max()
    start_idx = int(np.argmax(valid_counts >= roster_target))
    # The very first pipeline frame (idx 0, before any track is confirmed)
    # typically has 0 tracked players, which makes its control surface
    # degenerate (uniform 0.5 -- the model can't tell home from away with no
    # players). MatchPlayer only recomputes a keyframe every `stride`
    # display frames, so that degenerate surface can get reused for a few
    # early display indices too. Force the start past keyframe 0 entirely so
    # the GIF never opens on that reused blank-looking frame.
    start_idx = max(start_idx, player.stride)
    print(
        f"Roster warm-up: starting at frame {start_idx} "
        f"({valid_counts[start_idx]}/{valid_counts.max()} players tracked)."
    )

    # Subsample the 25fps pipeline output down to ~gif-fps for the GIF itself.
    src_fps = 25.0
    stride = max(1, round(src_fps / args.gif_fps))
    window_end = min(start_idx + round(args.duration * src_fps), player.n)
    display_indices = list(range(start_idx, window_end, stride))
    print(
        f"Capturing {len(display_indices)} frames (stride {stride}, "
        f"~{args.gif_fps:.1f}fps) via headless pygame ..."
    )

    pygame.init()
    screen = pygame.display.set_mode((player.transform.w, player.transform.h))
    player._font = pygame.font.SysFont("menlo,consolas,monospace", 15)

    captured = []
    for i, idx in enumerate(display_indices):
        player.seek_index(idx)
        frame = player.render_frame()
        surf = pygame.image.frombuffer(
            frame.tobytes(), (player.transform.w, player.transform.h), "RGB"
        )
        screen.blit(surf, (0, 0))
        player._draw_hud(pygame, screen)
        pygame.display.flip()
        # pygame.surfarray.array3d returns (width, height, 3); transpose to
        # the (height, width, 3) row-major layout image libraries expect.
        arr = pygame.surfarray.array3d(screen).transpose(1, 0, 2)
        captured.append(np.ascontiguousarray(arr))
        if args.sample_frames_dir and i % max(1, len(display_indices) // 4) == 0:
            os.makedirs(args.sample_frames_dir, exist_ok=True)
            imageio.imwrite(
                os.path.join(args.sample_frames_dir, f"sample_{i:03d}.png"), arr
            )
    pygame.quit()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    print(f"Writing GIF to {args.out} ...")
    imageio.mimsave(args.out, captured, fps=args.gif_fps, loop=0)

    size_bytes = os.path.getsize(args.out)
    duration_s = len(captured) / args.gif_fps
    print(
        f"Done: {args.out}  ({size_bytes / 1024:.0f} KB, {len(captured)} frames, "
        f"{args.gif_fps:.1f}fps, {duration_s:.1f}s)"
    )


if __name__ == "__main__":
    main()
