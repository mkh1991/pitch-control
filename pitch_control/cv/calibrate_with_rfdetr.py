"""Pixel -> pitch-metres calibration via a small, fine-tuned RF-DETR-nano
pitch-marking keypoint detector -- a lighter-weight alternative to
PnLCalib's dual HRNet-w48 backbones (Apache-2.0, ~103MB ONNX vs PnLCalib's
GPL-2.0-isolated subprocess; see ``docs/handoff_simpler_homography.md`` for
the full investigation this session that led here).

Runs via plain ``onnxruntime``, not Roboflow's own ``inference``/
``inference_models`` packages: those have a real bug on non-CUDA devices
(confirmed this session) -- their RF-DETR ONNX preprocessing unconditionally
wraps itself in ``torch.cuda.stream(...)``, which on an MPS-only Mac chases
into ``torch.mps.current_device()`` and crashes (that function doesn't
exist in this PyTorch version). Verified this isn't a missing config on our
end by passing ``device="cpu"`` explicitly and hitting the identical crash
at the identical line. This module reimplements the actual pre/post-
processing directly (simple, standard DETR-style decode: sigmoid + argmax
per query, cxcywh -> xyxy) against the same cached ONNX weights and
published preprocessing config, sidestepping that dependency entirely.

The model's 16 output classes are named pitch-marking keypoints (box
corners, six-yard box corners, D-arc tangent points, centre-circle points,
corner arc, halfway-touchline intersections, plus one non-fixed-point
class, ``circle_side``, sampled anywhere along the centre circle's visible
arc) -- see ``pitch_control/cv/pitch_keypoints.py`` for the name -> pitch-
coordinate lookup table and the ``PointConstraint``/``CircleConstraint``
conversion this module feeds into.
"""

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .homography import Homography, PointConstraint
from .pitch_keypoints import constraints_from_detections

DEFAULT_WEIGHTS_DIR = (
    Path(__file__).resolve().parents[2] / "models" / "rfdetr_nano_pitch_keypoints_roboflow"
)


class RFDETRKeypointDetector:
    """Loads once, reused across frames -- the ONNX session and small config/
    class-name files are cheap to keep around, unlike PnLCalib's per-call
    subprocess spin-up."""

    def __init__(self, weights_dir: Path = DEFAULT_WEIGHTS_DIR):
        weights_dir = Path(weights_dir)
        self.session = ort.InferenceSession(
            str(weights_dir / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self._input_name = self.session.get_inputs()[0].name

        import json

        with open(weights_dir / "preprocessing_config.json") as f:
            self.config = json.load(f)
        with open(weights_dir / "class_names.txt") as f:
            self.class_names = [line.strip() for line in f if line.strip()]

        net_in = self.config["network_input"]
        self.input_size = (net_in["training_input_size"]["width"], net_in["training_input_size"]["height"])
        self.mean = np.array(net_in["normalization"][0], dtype=np.float32)
        self.std = np.array(net_in["normalization"][1], dtype=np.float32)
        self.scaling_factor = net_in["scaling_factor"]
        self.contrast_stretch_enabled = self.config["image_pre_processing"]["contrast"]["enabled"]

    def _preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image_rgb.shape[:2]

        if self.contrast_stretch_enabled:
            image_rgb = _contrast_stretch(image_rgb)

        resized = cv2.resize(image_rgb, self.input_size, interpolation=cv2.INTER_LINEAR)
        scaled = resized.astype(np.float32) / self.scaling_factor
        normalized = (scaled - self.mean) / self.std
        chw = normalized.transpose(2, 0, 1)[None].astype(np.float32)
        return chw, (orig_w, orig_h)

    def detect(
        self, image_bgr: np.ndarray, confidence: float = 0.3
    ) -> List[Tuple[str, Tuple[float, float]]]:
        """Returns ``[(class_name, (pixel_x, pixel_y)), ...]`` -- one entry
        per confident detection, box centre as the point. Feed directly into
        ``pitch_keypoints.constraints_from_detections``."""
        input_tensor, orig_size = self._preprocess(image_bgr)
        outputs = self.session.run(None, {self._input_name: input_tensor})

        bboxes_raw, logits_raw = None, None
        for output in outputs:
            if output.shape[-1] == 4:
                bboxes_raw = output[0]
            else:
                logits_raw = output[0]
        if bboxes_raw is None or logits_raw is None:
            raise RuntimeError(
                f"couldn't identify boxes/logits outputs from shapes "
                f"{[o.shape for o in outputs]}"
            )

        probs = 1.0 / (1.0 + np.exp(-logits_raw))  # sigmoid, not softmax -- DETR-style
        top_classes = probs.argmax(axis=-1)
        top_conf = probs.max(axis=-1)
        keep = (top_classes != 0) & (top_conf > confidence)  # class 0 = background

        boxes = bboxes_raw[keep]
        classes = top_classes[keep]

        cxcy = boxes[:, :2]
        wh = boxes[:, 2:]
        xyxy_pct = np.concatenate([cxcy - 0.5 * wh, cxcy + 0.5 * wh], axis=-1)
        orig_w, orig_h = orig_size
        xyxy_px = xyxy_pct * np.array([orig_w, orig_h, orig_w, orig_h])

        detections = []
        for box, cls in zip(xyxy_px, classes):
            x1, y1, x2, y2 = box
            detections.append((self.class_names[cls], ((x1 + x2) / 2.0, (y1 + y2) / 2.0)))
        return detections


def _contrast_stretch(image_rgb: np.ndarray) -> np.ndarray:
    """Best-effort standard per-channel min-max contrast stretch. Roboflow's
    exact "Contrast Stretching" formula isn't publicly documented beyond the
    name in the preprocessing config -- this is the classical textbook
    definition, not a guaranteed byte-exact match. The 2px-level agreement
    with ground truth this session's validation found suggests it's close
    enough in practice, but this is a real approximation, not verified
    exact -- flagged here rather than silently assumed correct."""
    out = np.empty_like(image_rgb, dtype=np.float32)
    for c in range(3):
        channel = image_rgb[:, :, c].astype(np.float32)
        lo, hi = channel.min(), channel.max()
        out[:, :, c] = (channel - lo) / (hi - lo) * 255.0 if hi > lo else channel
    return out


def calibrate_with_rfdetr(
    image_path: str,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    confidence: float = 0.3,
    flip_x: bool = False,
    flip_y: bool = False,
    detector: "RFDETRKeypointDetector" = None,
) -> Homography:
    """End-to-end: image -> detected named keypoints -> constraints -> fitted
    ``Homography``. Pass a pre-built ``detector`` to reuse across frames and
    skip the ONNX session/config load each call. ``flip_x``/``flip_y``: same
    per-frame gauge-freedom policy as ``pnlcalib.py`` -- this function does
    not guess the pitch orientation from a single frame; the caller resolves
    it (e.g. against a known reference point in the footage)."""
    if detector is None:
        detector = RFDETRKeypointDetector(weights_dir)

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"could not read image: {image_path}")

    detections = detector.detect(image_bgr, confidence=confidence)
    constraints = constraints_from_detections(detections, flip_x=flip_x, flip_y=flip_y)
    point_constraints = [c for c in constraints if isinstance(c, PointConstraint)]
    if len(point_constraints) < 4:
        raise ValueError(
            f"only {len(point_constraints)} confident point detections (need "
            f">=4 for a well-posed homography) -- try a lower `confidence` "
            f"threshold or a frame with more visible pitch markings"
        )
    seeds = [(c.pixel_xy, c.pitch_xy) for c in point_constraints]
    # loss='huber': plain L2 lets one badly-wrong point dominate the whole
    # fit (confirmed directly against a real failure -- see
    # docs/handoff_simpler_homography.md). f_scale=20 is in *weighted*
    # pitch-metre units (constraints_from_detections' default point_weight
    # is 10, and this session's own validated good fits ran 0.3-2m of raw
    # residual -- so up to ~20 weighted -- comfortably inside the
    # quadratic/trusted regime, while a genuine misdetection implying tens
    # of real metres of error lands far into the down-weighted regime).
    return Homography.from_constraints(
        constraints, seed_point_correspondences=seeds, loss="huber", f_scale=20.0
    )
