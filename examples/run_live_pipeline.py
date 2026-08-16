"""Live-mode CV pipeline CLI: process a video (or frame directory) frame by
frame through LiveMatchPipeline and write out two things you can actually
watch:

1. An **overlay video** -- the real footage with live detection/tracking
   boxes drawn on it (team colour once resolved, track id, ball/referee
   called out separately) -- this is the direct evidence the pipeline is
   seeing the right things frame by frame, not just a claim.
2. The **pitch-control render** -- the schematic pitch view (same renderer
   already used for the offline pipeline) built from the live pipeline's
   rolling buffer once the requested frame range is done.

Usage::

    uv run python examples/run_live_pipeline.py \
        --input data/soccernet/challenge/SNGS-001/img1 \
        --start-frame 0 --end-frame 150 \
        --checkpoint runs/rfdetr-nano-smoke/checkpoint_best_ema.pth \
        --overlay-out live_overlay.mp4 --pitch-control-out live_pitch_control.mp4

``--input`` accepts either a directory of numbered frame images (as our
SoccerNet clips are stored) or an actual video file (decoded with
``cv2.VideoCapture``) -- either way this is genuinely processing frames one
at a time through :class:`LiveMatchPipeline`, not batch-loading the whole
clip first.

``--start-frame``/``--end-frame`` accept either an absolute frame number
("300") or, if the value contains a decimal point, a fraction of the whole
input's length ("0.0" to "1.0" = the entire thing, "0.5" = the midpoint
onward as a start, etc).
"""

import argparse
import glob
import os
from typing import Any, Iterator, Optional, Tuple

import cv2
import numpy as np

from examples.sngs001_calibration import calibration_config
from pitch_control.cv.detect import BALL_CLASS_ID, REFEREE_CLASS_ID, build_model
from pitch_control.cv.live import LiveMatchPipeline
from pitch_control.render.scene import RenderStyle
from pitch_control.render.video import _open_ffmpeg, render_match_video

TEAM_COLORS = {0: (60, 60, 220), 1: (220, 140, 60), -1: (180, 180, 180)}


def frame_spec(value: str) -> Tuple[str, float]:
    """An absolute frame number ("150"), or -- if it contains a decimal
    point -- a fraction of the whole input's frame count ("0.5" = halfway,
    "1.0" = the end). Distinguishing by the presence of "." is deliberate:
    a bare int is never ambiguous as a frame number, so "1" and "1.0" can
    mean different things (frame 1 vs. 100% through)."""
    if "." in value:
        frac = float(value)
        if not 0.0 <= frac <= 1.0:
            raise argparse.ArgumentTypeError(
                f"fractional frame spec must be in [0.0, 1.0], got {value!r}"
            )
        return ("relative", frac)
    return ("absolute", float(int(value)))


def count_frames(input_path: str) -> int:
    if os.path.isdir(input_path):
        return len(glob.glob(os.path.join(input_path, "*.jpg")))
    cap = cv2.VideoCapture(input_path)
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def resolve_frame(spec: Tuple[str, float], total_frames: int) -> int:
    kind, value = spec
    if kind == "absolute":
        return int(value)
    return int(round(value * total_frames))


def iter_frames(
    input_path: str, start: int, end: Optional[int]
) -> Iterator[Tuple[int, np.ndarray]]:
    """Yields ``(frame_id, bgr_image)`` for frame_id in ``[start, end)``."""
    if os.path.isdir(input_path):
        paths = sorted(glob.glob(os.path.join(input_path, "*.jpg")))
        for i, path in enumerate(paths):
            if i < start:
                continue
            if end is not None and i >= end:
                break
            img_bgr = cv2.imread(path)
            if img_bgr is not None:
                yield i, img_bgr
    else:
        cap = cv2.VideoCapture(input_path)
        try:
            i = 0
            while True:
                ok, img_bgr = cap.read()
                if not ok:
                    break
                if i >= start and (end is None or i < end):
                    yield i, img_bgr
                i += 1
                if end is not None and i >= end:
                    break
        finally:
            cap.release()


def draw_overlay(
    image_bgr: np.ndarray, tracked: Any, team_by_track: dict
) -> np.ndarray:
    vis = image_bgr.copy()
    if tracked is None or len(tracked) == 0:
        return vis
    class_ids = tracked.class_id if tracked.class_id is not None else []
    tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else []
    for xyxy, cid, tid in zip(tracked.xyxy, class_ids, tracker_ids):
        x1, y1, x2, y2 = map(int, xyxy)
        cid = int(cid)
        if cid == BALL_CLASS_ID:
            color, label = (0, 255, 255), "ball"
        elif cid == REFEREE_CLASS_ID:
            color, label = (40, 40, 40), "ref"
        else:
            tid_int = int(tid) if tid is not None and tid >= 0 else -1
            team = team_by_track.get(tid_int, -1)
            color = TEAM_COLORS[team]
            label = f"#{tid_int}" if tid_int >= 0 else "?"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis, label, (x1, max(y1 - 6, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )
    return vis


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        default="data/soccernet/challenge/SNGS-001/img1",
        help="video file or directory of numbered frame images",
    )
    parser.add_argument(
        "--start-frame",
        type=frame_spec,
        default=("absolute", 0.0),
        help='absolute frame number ("300"), or a fraction of the whole '
        'input\'s length if it contains a decimal point ("0.5" = halfway)',
    )
    parser.add_argument(
        "--end-frame",
        type=frame_spec,
        default=("absolute", 150.0),
        help='same format as --start-frame; e.g. "1.0" means the end of the input',
    )
    parser.add_argument(
        "--checkpoint", default="runs/rfdetr-nano-smoke/checkpoint_best_ema.pth"
    )
    parser.add_argument(
        "--variant", default="nano", choices=["nano", "small", "medium", "large"]
    )
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--bootstrap-frames", type=int, default=40)
    parser.add_argument("--overlay-out", default="live_overlay.mp4")
    parser.add_argument("--pitch-control-out", default="live_pitch_control.mp4")
    parser.add_argument(
        "--keypoint-weights-dir",
        default=None,
        help="Enables periodic field-marking recalibration via "
        "pitch_control.cv.calibrate_with_rfdetr.RFDETRKeypointDetector. "
        "Omit to keep the static, config-seeded homography only (default).",
    )
    parser.add_argument(
        "--recalibrate-every",
        type=int,
        default=None,
        help="Frames between recalibration attempts (only used with "
        "--keypoint-weights-dir). Defaults to --fps (~once/second) if the "
        "detector is enabled but this isn't set.",
    )
    parser.add_argument("--calibration-confidence", type=float, default=0.3)
    parser.add_argument("--calibration-flip-x", action="store_true")
    parser.add_argument("--calibration-flip-y", action="store_true")
    args = parser.parse_args()

    total_frames = count_frames(args.input)
    start = resolve_frame(args.start_frame, total_frames)
    end = resolve_frame(args.end_frame, total_frames)
    print(f"Input has {total_frames} frames; processing [{start}, {end})")

    config = calibration_config()
    model = build_model(args.variant, checkpoint=args.checkpoint)
    buffer_size = max(end - start + 10, args.bootstrap_frames + 10)

    keypoint_detector = None
    recalibrate_every = None
    if args.keypoint_weights_dir:
        from pitch_control.cv.calibrate_with_rfdetr import RFDETRKeypointDetector

        keypoint_detector = RFDETRKeypointDetector(args.keypoint_weights_dir)
        recalibrate_every = args.recalibrate_every or args.fps
        print(
            f"Field-marking recalibration enabled: every {recalibrate_every} frames "
            f"(~{recalibrate_every / args.fps:.1f}s), confidence>{args.calibration_confidence}"
        )

    live = LiveMatchPipeline(
        config,
        model,
        frame_rate=float(args.fps),
        team_bootstrap_frames=args.bootstrap_frames,
        buffer_size=buffer_size,
        keypoint_detector=keypoint_detector,
        recalibrate_every_n_frames=recalibrate_every,
        calibration_confidence=args.calibration_confidence,
        calibration_flip_x=args.calibration_flip_x,
        calibration_flip_y=args.calibration_flip_y,
    )

    writer = None
    n_written = 0
    for i, img_bgr in iter_frames(args.input, start, end):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        live.process_frame(img_rgb, frame_id=i, time_s=i / args.fps)

        vis = draw_overlay(img_bgr, live.last_tracked, live._team_by_track)
        status = "BOOTSTRAP" if not live._teams_frozen else "LIVE"
        cv2.putText(
            vis,
            f"frame {i}  [{status}]",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        if writer is None:
            h, w = vis.shape[:2]
            # ffmpeg + libx264, not cv2.VideoWriter's "mp4v" (MPEG-4 Part 2) --
            # that codec isn't decodable by most browsers/QuickTime/inline
            # preview tools, only by permissive players like VLC. Same
            # subprocess pattern render/video.py already uses for the
            # pitch-control render, reused directly rather than duplicated.
            writer = _open_ffmpeg(args.overlay_out, w, h, args.fps)
        writer.stdin.write(vis.tobytes())
        n_written += 1

    if writer is not None:
        writer.stdin.close()
        writer.wait()
    print(f"Wrote {n_written} frames of overlay video to {args.overlay_out}")

    batch = live.recent_batch()
    style = RenderStyle(
        field_dimen=live.config.pitch_dimensions, home_name="Home", away_name="Away"
    )
    meta = render_match_video(
        batch,
        args.pitch_control_out,
        model="fast",
        fps=args.fps,
        surface_fps=10,
        style=style,
    )
    print(f"Wrote pitch-control render ({meta['frames']} frames) to {meta['path']}")


if __name__ == "__main__":
    main()
