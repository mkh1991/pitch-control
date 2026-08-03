"""Player/goalkeeper/referee/ball detection via a fine-tuned RF-DETR.

RF-DETR (Roboflow, Apache-2.0) replaces the handoff doc's original Ultralytics
YOLO recommendation -- see the milestone-1 plan's license-pivot note: every
public football-specific YOLO checkpoint we could find was trained via
Ultralytics' pipeline and is AGPL-3.0 tagged. Fine-tuning uses the public,
CC-BY-4.0 "football-player-detection" dataset (Roboflow export, mirrored at
huggingface.co/datasets/martinjolif/football-player-detection) instead of any
AGPL-licensed pretrained checkpoint.

Class ids match that dataset's data.yaml: 0=ball, 1=goalkeeper, 2=player, 3=referee.
"""

from typing import Any, Optional, cast

import numpy as np
import supervision as sv

from .config import VideoMatchConfig

CLASS_NAMES = ("ball", "goalkeeper", "player", "referee")
BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3

_VARIANTS = ("nano", "small", "medium", "large")


def build_model(variant: str = "nano", checkpoint: Optional[str] = None) -> Any:
    """A fresh (COCO-pretrained-backbone) RF-DETR of the given size, or one
    loaded from a fine-tuned ``checkpoint`` .pth if given.

    ``variant`` defaults to "nano": the metre-level accuracy budget (see the
    milestone-1 plan's "Key parametrization decisions") doesn't call for a
    bigger model unless detections prove too noisy in practice -- swap to
    "small"/"medium"/"large" for a fuller accuracy pass later.
    """
    from rfdetr import RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall

    variants = {
        "nano": RFDETRNano,
        "small": RFDETRSmall,
        "medium": RFDETRMedium,
        "large": RFDETRLarge,
    }
    if variant not in variants:
        raise ValueError(
            f"unknown RF-DETR variant {variant!r}, choose from {_VARIANTS}"
        )
    kwargs: dict[str, Any] = {"pretrain_weights": checkpoint} if checkpoint else {}
    return variants[variant](**kwargs)


def fine_tune(
    model: Any,
    dataset_dir: str,
    output_dir: str,
    epochs: int = 10,
    device: str = "mps",
    **train_kwargs: Any,
) -> None:
    """Fine-tune ``model`` in place on a Roboflow-format dataset directory
    (COCO or YOLO export, auto-detected by RF-DETR's own
    ``rfdetr.datasets.detect_roboflow_format``).

    Mixed-precision autocast is forced off on MPS: PyTorch Lightning's
    ``GradScaler`` calls ``.double()`` internally, which MPS doesn't support
    (``TypeError: Cannot convert a MPS Tensor to float64 dtype``) -- a PyTorch
    MPS-backend gap, not a modelling choice. Full fp32 training is slower but
    correct; revisit once upstream fixes AMP-on-MPS.
    """
    if device == "mps":
        model.model_config.amp = False
    model.train(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        epochs=epochs,
        device=device,
        **train_kwargs,
    )


def filter_by_class_confidence(
    detections: sv.Detections, config: VideoMatchConfig
) -> sv.Detections:
    """Keep only detections meeting their class's confidence threshold.

    The ball needs a lower bar than players/goalkeepers/referees -- it's
    tiny/blurry, so a uniform threshold either misses it constantly or lets
    through too much player-detection noise. See the milestone-1 plan's "Key
    parametrization decisions".
    """
    thresholds = {
        BALL_CLASS_ID: config.ball_confidence_threshold,
        GOALKEEPER_CLASS_ID: config.player_confidence_threshold,
        PLAYER_CLASS_ID: config.player_confidence_threshold,
        REFEREE_CLASS_ID: config.player_confidence_threshold,
    }
    if len(detections) == 0:
        return detections
    confidences = np.asarray(detections.confidence)
    class_ids = np.asarray(detections.class_id)
    keep = np.array(
        [
            conf >= thresholds.get(int(cls), config.player_confidence_threshold)
            for conf, cls in zip(confidences, class_ids)
        ],
        dtype=bool,
    )
    return cast(sv.Detections, detections[keep])


def detect(model: Any, image: np.ndarray, config: VideoMatchConfig) -> sv.Detections:
    """Run inference on one frame, applying per-class confidence thresholds.

    Runs the model at the lower of the two thresholds (so ball candidates
    aren't dropped before ``filter_by_class_confidence`` gets to apply the
    real per-class bar), then filters.
    """
    low_bar = min(config.ball_confidence_threshold, config.player_confidence_threshold)
    detections = model.predict(image, threshold=low_bar)
    return filter_by_class_confidence(detections, config)
