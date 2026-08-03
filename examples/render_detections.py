"""Object-detection/tracking video using supervision's native annotators.

Unlike ``run_live_pipeline.py``'s hand-drawn overlay (plain cv2 rectangles),
this uses ``supervision``'s own ``BoxAnnotator``/``LabelAnnotator`` +
``VideoSink`` -- the standard public API for "draw detections on a video"
that the whole `supervision` ecosystem is built around, with automatic
per-track colour cycling (``ColorLookup.TRACK``) and clean label rendering.

Usage::

    uv run python examples/render_detections.py \
        --input data/soccernet/challenge/SNGS-001/img1 \
        --start-frame 0 --end-frame 150 \
        --checkpoint runs/rfdetr-nano-smoke/checkpoint_best_ema.pth \
        --out detections.mp4

``--start-frame``/``--end-frame`` accept the same absolute-or-fractional
format as ``run_live_pipeline.py`` (e.g. ``--end-frame 1.0`` = the whole input).
"""

import argparse

import cv2
import supervision as sv

from pitch_control.cv.detect import CLASS_NAMES, build_model, detect
from pitch_control.cv.track import build_tracker
from examples.run_live_pipeline import (
    count_frames,
    frame_spec,
    iter_frames,
    resolve_frame,
)
from examples.sngs001_calibration import calibration_config


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", default="data/soccernet/challenge/SNGS-001/img1")
    parser.add_argument("--start-frame", type=frame_spec, default=("absolute", 0.0))
    parser.add_argument("--end-frame", type=frame_spec, default=("absolute", 150.0))
    parser.add_argument(
        "--checkpoint", default="runs/rfdetr-nano-smoke/checkpoint_best_ema.pth"
    )
    parser.add_argument(
        "--variant", default="nano", choices=["nano", "small", "medium", "large"]
    )
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--track", action="store_true", default=True)
    parser.add_argument("--no-track", dest="track", action="store_false")
    parser.add_argument("--out", default="detections.mp4")
    args = parser.parse_args()

    total_frames = count_frames(args.input)
    start = resolve_frame(args.start_frame, total_frames)
    end = resolve_frame(args.end_frame, total_frames)
    print(f"Input has {total_frames} frames; processing [{start}, {end})")

    config = calibration_config()
    model = build_model(args.variant, checkpoint=args.checkpoint)
    tracker = build_tracker(config, frame_rate=float(args.fps)) if args.track else None

    box_annotator = sv.BoxAnnotator(
        color_lookup=sv.ColorLookup.TRACK if args.track else sv.ColorLookup.CLASS
    )
    label_annotator = sv.LabelAnnotator(
        color_lookup=sv.ColorLookup.TRACK if args.track else sv.ColorLookup.CLASS,
        text_position=sv.Position.TOP_LEFT,
    )

    sink = None
    n_written = 0
    for i, img_bgr in iter_frames(args.input, start, end):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        detections = detect(model, img_rgb, config)
        if tracker is not None:
            detections = tracker.update(detections)

        labels = []
        for cid, conf, tid in zip(
            detections.class_id,
            detections.confidence,
            (
                detections.tracker_id
                if detections.tracker_id is not None
                else [None] * len(detections)
            ),
        ):
            name = CLASS_NAMES[int(cid)]
            label = f"{name} {conf:.2f}"
            if tid is not None and tid >= 0:
                label = f"#{int(tid)} {label}"
            labels.append(label)

        annotated = box_annotator.annotate(img_bgr.copy(), detections)
        annotated = label_annotator.annotate(annotated, detections, labels=labels)

        if sink is None:
            h, w = annotated.shape[:2]
            video_info = sv.VideoInfo(width=w, height=h, fps=args.fps)
            sink = sv.VideoSink(args.out, video_info)
            sink.__enter__()
        sink.write_frame(annotated)
        n_written += 1

    if sink is not None:
        sink.__exit__(None, None, None)
    print(f"Wrote {n_written} frames to {args.out}")


if __name__ == "__main__":
    main()
