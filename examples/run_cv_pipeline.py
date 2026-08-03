"""End-to-end CV pipeline: video frames -> BatchArrays -> render.

Runs the full milestone-1 pipeline (detect -> track -> team assignment ->
homography -> velocities -> BatchArrays) on a SoccerNet SNGS-001 frame range
and renders the result with the existing pitch-control video renderer, per
docs/handoff_cv_object_detection.md and the milestone-1 plan.

Needs a fine-tuned RF-DETR checkpoint (see examples/finetune_detector.py or
notebooks/finetune_rfdetr_cloud.ipynb) and the frames at
data/soccernet/challenge/SNGS-001/img1/ (see examples/download_soccernet_clips.py).

Usage::

    uv run python examples/run_cv_pipeline.py \
        --checkpoint runs/rfdetr-nano-smoke/checkpoint_best_ema.pth \
        --frames 150 --out /tmp/cv_pipeline_test.mp4
"""

import argparse
import glob

from examples.sngs001_calibration import calibration_config
from pitch_control.cv.detect import build_model
from pitch_control.cv.pipeline import run_pipeline
from pitch_control.render.scene import RenderStyle
from pitch_control.render.video import render_match_video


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
        default=150,
        help="how many frames to process (from the start)",
    )
    parser.add_argument(
        "--variant", default="nano", choices=["nano", "small", "medium", "large"]
    )
    parser.add_argument("--out", default="cv_pipeline_test.mp4")
    parser.add_argument("--model", choices=["fast", "exact"], default="fast")
    args = parser.parse_args()

    config = calibration_config()
    model = build_model(args.variant, checkpoint=args.checkpoint)

    paths = sorted(glob.glob(f"{args.frame_dir}/*.jpg"))[: args.frames]
    frame_ids = list(range(len(paths)))
    times_s = [i / 25.0 for i in frame_ids]

    print(f"Running pipeline over {len(paths)} frames ...")
    match = run_pipeline(paths, frame_ids, times_s, model, config, frame_rate=25.0)
    batch = match.to_batch_arrays()

    style = RenderStyle(
        field_dimen=match.pitch_dimen, home_name="Home", away_name="Away"
    )
    meta = render_match_video(
        batch, args.out, model=args.model, fps=25, surface_fps=10, style=style
    )
    print(f"Rendered {meta['frames']} frames to {meta['path']}")


if __name__ == "__main__":
    main()
