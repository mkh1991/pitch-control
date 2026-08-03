"""Quick smoke-test fine-tune of RF-DETR on the football-player-detection dataset.

Not production accuracy -- a short run (few epochs, MPS) just to prove the
fine-tune pipeline works end-to-end and gives usable boxes, per milestone-1's
scoping. See ``pitch_control/cv/detect.py`` for the licensing rationale (RF-DETR
+ this CC-BY-4.0 dataset instead of any AGPL-licensed pretrained checkpoint).

Usage::

    uv run python examples/finetune_detector.py \
        --dataset-dir data/football-player-detection/data \
        --output-dir runs/rfdetr-nano-smoke \
        --epochs 5
"""

import argparse

from pitch_control.cv.detect import build_model, fine_tune


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="data/football-player-detection/data")
    parser.add_argument("--output-dir", default="runs/rfdetr-nano-smoke")
    parser.add_argument("--variant", default="nano", choices=["nano", "small", "medium", "large"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    print(f"Building RF-DETR {args.variant} ...")
    model = build_model(args.variant)

    print(f"Fine-tuning on {args.dataset_dir} for {args.epochs} epochs on {args.device} ...")
    fine_tune(
        model,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        device=args.device,
    )
    print(f"Done. Checkpoints under {args.output_dir}")


if __name__ == "__main__":
    main()
