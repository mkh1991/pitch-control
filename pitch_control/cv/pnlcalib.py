"""Wires PnLCalib (external, GPL-2.0, `third_party/PnLCalib/`) in as a real
calibration path producing this project's own ``Homography``.

PnLCalib is a trained HRNet-based keypoint+line detector for single-image
soccer-pitch calibration -- see ``docs/handoff_homography_calibration.md``
("Round 6") for why it replaced this project's hand-built line-detection
approach. It lives in an isolated, gitignored clone with its own venv and is
invoked only via ``subprocess`` on ``third_party/PnLCalib/dump_params.py``
(that script's own docstring documents its exact CLI/JSON I/O) -- no
PnLCalib module is ever imported into ``pitch_control/``, keeping this
project's own source tree free of GPL-2.0 code.

**Coordinate conversion.** ``dump_params.py`` writes a 3x4 projection matrix
``P`` derived from PnLCalib's own solved camera parameters. Restricting to
the ground plane (z=0) drops P's third column: for ``P = [p1 p2 p3 p4]``,
``pixel_homog ~ [p1 p2 p4] @ [X, Y, 1]``, a 3x3 ground-plane homography
``H_pnl`` from pixel to PnLCalib's own world XY.

Empirically checked against this project's own SNGS-001/SNGS-078 reference
points (see ``docs/handoff_homography_calibration.md``, Round 7): PnLCalib's
own world coordinates coming out of ``dump_params.py`` are **already
centred at the pitch centre and already in metres** -- its internal
``keypoint_world_coords_2D`` table (``third_party/PnLCalib/utils/
utils_calib.py``) is shifted by ``(-52.5, -34)`` before any camera-parameter
solve happens, so no corner-origin/cm-to-m conversion is needed here (an
earlier, less precise characterization in this doc's Round 6 said
corner-origin/cm -- superseded by this direct empirical check of the actual
code path ``dump_params.py`` exercises). Two real differences remain:

1. **y-axis is sign-flipped** relative to this project's convention, and
   consistently so (confirmed on both reference frames: known
   pitch-y=+9.15 and pitch-y=-9.15 points both come back with the opposite
   sign from PnLCalib). This is corrected unconditionally.
2. **x-axis sign is a per-frame gauge freedom**, not a bug: PnLCalib has no
   way to know which goal a human would call "left" without extra
   information, so which end of the pitch prints as +x varies frame to
   frame (confirmed: SNGS-001's x already matched this project's own
   "home team on left" convention with no flip needed; SNGS-078's x was
   flipped relative to it). **Policy**: this function does NOT guess. It
   defaults to PnLCalib's raw x-sign unchanged (``flip_x=False``) and
   requires the caller to pass ``flip_x=True`` explicitly if their footage
   needs the opposite orientation to match this project's own
   "home team on left" convention (``CLAUDE.md``). Silently guessing here
   is exactly the trap this project's hand-built calibration attempts fell
   into repeatedly -- see the handoff doc.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .homography import Homography


def _ground_homography_from_projection_matrix(P: np.ndarray) -> np.ndarray:
    """3x4 projection matrix -> 3x3 pixel -> world-XY homography on z=0.

    ``P = [p1 p2 p3 p4]`` (columns); a world point ``(X, Y, 0)`` projects as
    ``P @ [X, Y, 0, 1] = p1*X + p2*Y + p4``, so ``[p1 p2 p4]`` is the
    z=0-plane's own **world-to-pixel** homography (``p3`` never contributes
    since z=0). ``Homography.pixel_to_pitch`` needs the opposite direction,
    pixel-to-world, so this returns the inverse.
    """
    P = np.asarray(P, dtype=np.float64)
    if P.shape != (3, 4):
        raise ValueError(f"expected a 3x4 projection matrix, got shape {P.shape}")
    world_to_pixel = P[:, [0, 1, 3]]
    return np.linalg.inv(world_to_pixel)


def homography_from_final_params_dict(
    final_params_dict: dict, flip_x: bool = False
) -> Homography:
    """Build this project's ``Homography`` from PnLCalib's ``final_params_dict``
    (the ``cam_params`` block ``dump_params.py`` writes), applying the
    coordinate conversion documented in this module's docstring.

    Split out from ``calibrate_with_pnlcalib`` so the coordinate-conversion
    math can be unit-tested against a fabricated ``final_params_dict``
    without running PnLCalib itself.
    """
    P = _projection_from_cam_params(final_params_dict)
    return homography_from_projection_matrix(P, flip_x=flip_x)


def homography_from_projection_matrix(P: np.ndarray, flip_x: bool = False) -> Homography:
    """Ground-plane 3x4 projection matrix -> this project's ``Homography``,
    applying the y-flip (always) and x-flip (per ``flip_x``) documented in
    this module's docstring."""
    h_pnl = _ground_homography_from_projection_matrix(P)
    sign_x = -1.0 if flip_x else 1.0
    # Affine world-coordinate change (PnLCalib XY, already centred+metres ->
    # this project's centred+metres convention): x *= sign_x, y *= -1. Its
    # third row is [0, 0, 1] (no perspective term), so composing it with the
    # ground homography by plain matrix multiplication is exact -- applying
    # it after cv2.perspectiveTransform's own homogeneous divide gives the
    # identical result, since the divide-by-w step commutes with an affine
    # map of the already-divided x, y.
    convert = np.array(
        [
            [sign_x, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return Homography(convert @ h_pnl)


def _projection_from_cam_params(final_params_dict: dict) -> np.ndarray:
    """Re-derives the 3x4 projection matrix from ``cam_params``, mirroring
    ``dump_params.py``'s own ``projection_from_cam_params`` (duplicated here,
    not imported, since importing from ``third_party/PnLCalib`` would pull
    GPL-2.0 code into this project's own source tree -- this is just the
    plain pinhole-camera math ``P = K @ R @ [I | -C]``, not PnLCalib-specific
    logic)."""
    cam_params = final_params_dict["cam_params"]
    x_focal_length = cam_params["x_focal_length"]
    y_focal_length = cam_params["y_focal_length"]
    principal_point = np.array(cam_params["principal_point"])
    position_meters = np.array(cam_params["position_meters"])
    rotation = np.array(cam_params["rotation_matrix"])

    extrinsics = np.eye(4)[:-1]
    extrinsics[:, -1] = -position_meters
    intrinsics = np.array(
        [
            [x_focal_length, 0, principal_point[0]],
            [0, y_focal_length, principal_point[1]],
            [0, 0, 1],
        ]
    )
    return intrinsics @ (rotation @ extrinsics)


def calibrate_with_pnlcalib(
    image_path: str,
    pnlcalib_dir: str = "third_party/PnLCalib",
    device: str = "cpu",
    flip_x: bool = False,
    kp_threshold: float = 0.3434,
    line_threshold: float = 0.7867,
) -> Homography:
    """Runs PnLCalib on ``image_path`` (via subprocess, in its own isolated
    venv) and returns a this-project ``Homography`` (pixel -> pitch metres,
    origin at pitch centre, same convention as everything else in
    ``pitch_control/cv``).

    Fixed/near-static camera only, same scoping as ``Homography.from_config``
    et al: this runs PnLCalib's two full HRNet-w48 backbones once per call
    (693ms/frame on MPS, 2.4s/frame on CPU per this project's own
    benchmarking -- see the handoff doc) and is meant to be called once per
    static-camera clip, not per frame.

    ``flip_x``: see this module's docstring -- PnLCalib's x-axis orientation
    is a per-frame gauge freedom it cannot resolve on its own. Defaults to
    ``False`` (PnLCalib's raw x-sign, unflipped); the caller is responsible
    for knowing whether their footage needs ``flip_x=True`` to match this
    project's own "home team on left" convention.

    Raises ``RuntimeError`` if the subprocess fails or PnLCalib's own
    ``heuristic_voting`` found no calibration (``final_params_dict`` is
    ``None`` in its output -- e.g. too few keypoints/lines detected).
    """
    pnlcalib_dir = Path(pnlcalib_dir).resolve()
    python_bin = pnlcalib_dir / ".venv" / "bin" / "python"
    dump_script = pnlcalib_dir / "dump_params.py"
    weights_kp = pnlcalib_dir / "weights" / "SV_kp"
    weights_line = pnlcalib_dir / "weights" / "SV_lines"
    if not python_bin.exists():
        raise RuntimeError(
            f"PnLCalib venv python not found at {python_bin} -- "
            f"is third_party/PnLCalib set up (see docs/handoff_homography_calibration.md)?"
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_json = Path(tmp_dir) / "pnlcalib_params.json"
        cmd = [
            str(python_bin),
            str(dump_script.name),
            "--weights_kp",
            str(weights_kp.resolve()),
            "--weights_line",
            str(weights_line.resolve()),
            "--kp_threshold",
            str(kp_threshold),
            "--line_threshold",
            str(line_threshold),
            "--pnl_refine",
            "--device",
            device,
            "--input_path",
            str(Path(image_path).resolve()),
            "--output_json",
            str(output_json.resolve()),
        ]
        result = subprocess.run(
            cmd, cwd=str(pnlcalib_dir), capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"PnLCalib subprocess failed (exit {result.returncode}):\n"
                f"stdout: {result.stdout}\nstderr: {result.stderr}"
            )
        with open(output_json) as fh:
            out = json.load(fh)

    final_params_dict = out.get("final_params_dict")
    if final_params_dict is None:
        raise RuntimeError(
            f"PnLCalib found no calibration for {image_path} "
            "(heuristic_voting returned None -- too few detected keypoints/lines)"
        )

    P = np.asarray(out["projection_matrix"], dtype=np.float64)
    return homography_from_projection_matrix(P, flip_x=flip_x)
