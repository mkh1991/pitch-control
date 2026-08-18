"""Fast calibration path: PnLCalib's raw point+line detections (skipping its
expensive ``heuristic_voting`` camera-pose solve entirely), converted into
this project's own ``PointConstraint``s and fit via ``Homography.
from_constraints`` -- the line-detector analogue of what
``calibrate_with_rfdetr.py`` already does for point-only detections, but
reusing PnLCalib's *trained, learned* line disambiguator (``model_l``,
23 named real pitch lines) instead of hand-rolled classical CV, which a full
day of investigation this session found couldn't reliably tell a painted
line apart from a mowing-stripe seam, a D-arc curve, or a player's boot --
see ``docs/handoff_calibration_robustness_pipeline.md``.

Same GPL-2.0 isolation boundary as ``pnlcalib.py``: this module imports
NOTHING from ``third_party/PnLCalib``, only the JSON that ``third_party/
PnLCalib/dump_raw_detections.py`` (a sibling to that module's own
``dump_params.py``, invoked identically via subprocess in the isolated
venv) writes to disk. No PnLCalib module is ever imported into
``pitch_control/``.

**World-coordinate tables below are independently transcribed public FIFA
pitch-geometry facts** (same policy already established by
``pitch_keypoints.py``'s and ``pnlcalib.py``'s own docstrings: only the
public dimension constants are shared, not any file's code or expression) --
they happen to numerically match ``third_party/PnLCalib/utils/
utils_calib.py``'s ``keypoint_world_coords_2D`` / ``keypoint_aux_world_
coords_2D`` / ``line_world_coords_3D`` tables (indexed 1:1 with PnLCalib's
own ``kp_dict``/``lines_dict`` keys) because both describe the same real,
public pitch markings -- verified numerically against this project's own
independent ``pitch_keypoints.py::PITCH_KEYPOINTS`` table in
``tests/test_cv_pnlcalib_lines.py`` (e.g. "Middle line"'s two endpoints
equal ``halfway_touchline_top``/``halfway_touchline_bottom``), not just
assumed to match by construction.

**Off-plane exclusion (critical correctness detail).** 6 of the 23 named
lines describe the goal frame and are NOT on the ground plane (nonzero z,
or a vertical post spanning z=0 to z=-2.44): ``"Goal left crossbar"``,
``"Goal left post left "`` (trailing space is real, from PnLCalib's own
``lines_list``), ``"Goal left post right"``, ``"Goal right crossbar"``,
``"Goal right post left"``, ``"Goal right post right"`` -- keys 7-12 in
``lines_dict``. A planar homography only represents z=0 points; feeding an
off-plane point in as if it were on the ground plane introduces real,
systematic error, not just noise. These are excluded unconditionally (see
``_OFF_PLANE_LINE_KEYS``). The analogous 4 off-plane *point* keys in
``keypoints_dict`` (``{12, 15, 16, 19}`` -- the elevated, z=-2.44 goalpost-
top keypoints PnLCalib's own ``get_keypoints_subsets`` also excludes from
its ``ground_plane`` mode) are excluded the same way
(``_OFF_PLANE_KEYPOINT_KEYS``).

**Coordinate conversion** follows the exact same policy ``pnlcalib.py``
documents for PnLCalib's solved camera parameters, because these raw
``kp_dict``/``lines_dict`` detections are expressed in the identical
PnLCalib-native world coordinate system (already centred at pitch-centre):
y-axis is unconditionally sign-flipped, x-axis sign is a per-frame gauge
freedom the caller resolves via ``flip_x`` (never guessed here).
"""

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .homography import Homography, PointConstraint, ransac_filter_point_constraints

# --- keypoint (kp_dict) world-coordinate tables -------------------------- #
# Transcribed from (not imported from) utils_calib.py's keypoint_world_
# coords_2D / keypoint_aux_world_coords_2D, already centred at pitch-centre
# (i.e. the `[x - 52.5, y - 34]` shift utils_calib.py itself applies at
# module load is baked in here directly). Index i (0-based) here
# corresponds to kp_dict key i+1 for the main table, and key i+1+57 for the
# aux table -- see _keypoint_pitch_xy.

_KEYPOINT_WORLD_COORDS: List[Tuple[float, float]] = [
    (x - 52.5, y - 34.0)
    for x, y in [
        (0.0, 0.0), (52.5, 0.0), (105.0, 0.0), (0.0, 13.84), (16.5, 13.84), (88.5, 13.84), (105.0, 13.84),
        (0.0, 24.84), (5.5, 24.84), (99.5, 24.84), (105.0, 24.84), (0.0, 30.34), (0.0, 30.34),
        (105.0, 30.34), (105.0, 30.34), (0.0, 37.66), (0.0, 37.66), (105.0, 37.66), (105.0, 37.66),
        (0.0, 43.16), (5.5, 43.16), (99.5, 43.16), (105.0, 43.16), (0.0, 54.16), (16.5, 54.16),
        (88.5, 54.16), (105.0, 54.16), (0.0, 68.0), (52.5, 68.0), (105.0, 68.0), (16.5, 26.68),
        (52.5, 24.85), (88.5, 26.68), (16.5, 41.31), (52.5, 43.15), (88.5, 41.31), (19.99, 32.29),
        (43.68, 31.53), (61.31, 31.53), (85.0, 32.29), (19.99, 35.7), (43.68, 36.46), (61.31, 36.46),
        (85.0, 35.7), (11.0, 34.0), (16.5, 34.0), (20.15, 34.0), (46.03, 27.53), (58.97, 27.53),
        (43.35, 34.0), (52.5, 34.0), (61.5, 34.0), (46.03, 40.47), (58.97, 40.47), (84.85, 34.0),
        (88.5, 34.0), (94.0, 34.0),
    ]
]  # 57 entries

_KEYPOINT_AUX_WORLD_COORDS: List[Tuple[float, float]] = [
    (x - 52.5, y - 34.0)
    for x, y in [
        (5.5, 0.0), (16.5, 0.0), (88.5, 0.0), (99.5, 0.0), (5.5, 13.84), (99.5, 13.84), (16.5, 24.84),
        (88.5, 24.84), (16.5, 43.16), (88.5, 43.16), (5.5, 54.16), (99.5, 54.16), (5.5, 68.0),
        (16.5, 68.0), (88.5, 68.0), (99.5, 68.0),
    ]
]  # 16 entries

# kp_dict keys with a nonzero z (z=-2.44, the elevated goalpost-top point) --
# same exclusion PnLCalib's own get_keypoints_subsets applies for its
# 'ground_plane' mode. Must be excluded from any PointConstraint.
_OFF_PLANE_KEYPOINT_KEYS = frozenset({12, 15, 16, 19})

# --- line (lines_dict) world-coordinate tables --------------------------- #
# Transcribed from (not imported from) utils_calib.py's line_world_coords_3D,
# already centred, z dropped (irrelevant for the 17 ground-plane lines; kept
# implicitly nonzero-aware via _OFF_PLANE_LINE_KEYS for the other 6). Names
# from utils_heatmap.py's complete_keypoints -- lines_list, kept here only
# for documentation/debugging (not used in the conversion math), and to make
# the off-plane exclusion self-evidently correct on inspection.

_LINE_NAMES: Dict[int, str] = {
    1: "Big rect. left bottom", 2: "Big rect. left main", 3: "Big rect. left top",
    4: "Big rect. right bottom", 5: "Big rect. right main", 6: "Big rect. right top",
    7: "Goal left crossbar", 8: "Goal left post left ", 9: "Goal left post right",
    10: "Goal right crossbar", 11: "Goal right post left", 12: "Goal right post right",
    13: "Middle line", 14: "Side line bottom", 15: "Side line left", 16: "Side line right",
    17: "Side line top", 18: "Small rect. left bottom", 19: "Small rect. left main",
    20: "Small rect. left top", 21: "Small rect. right bottom", 22: "Small rect. right main",
    23: "Small rect. right top",
}

# key -> ((x1, y1), (x2, y2)), centred, z dropped. Includes all 23 (matching
# the source table 1:1 for inspectability) -- callers MUST still consult
# _OFF_PLANE_LINE_KEYS before using entries 7-12, whose dropped z is
# nonzero (either a constant -2.44 crossbar height or a vertical post
# spanning z=0..-2.44, i.e. NOT actually a single ground-plane point pair).
_LINE_WORLD_COORDS: Dict[int, Tuple[Tuple[float, float], Tuple[float, float]]] = {
    key: (
        (x1 - 52.5, y1 - 34.0),
        (x2 - 52.5, y2 - 34.0),
    )
    for key, (x1, y1, x2, y2) in {
        1: (0.0, 54.16, 16.5, 54.16),
        2: (16.5, 13.84, 16.5, 54.16),
        3: (16.5, 13.84, 0.0, 13.84),
        4: (88.5, 54.16, 105.0, 54.16),
        5: (88.5, 13.84, 88.5, 54.16),
        6: (88.5, 13.84, 105.0, 13.84),
        7: (0.0, 37.66, 0.0, 30.34),  # OFF-PLANE (z=-2.44 both ends)
        8: (0.0, 37.66, 0.0, 37.66),  # OFF-PLANE (vertical post, z=0..-2.44)
        9: (0.0, 30.34, 0.0, 30.34),  # OFF-PLANE (vertical post, z=0..-2.44)
        10: (105.0, 37.66, 105.0, 30.34),  # OFF-PLANE (z=-2.44 both ends)
        11: (105.0, 30.34, 105.0, 30.34),  # OFF-PLANE (vertical post, z=0..-2.44)
        12: (105.0, 37.66, 105.0, 37.66),  # OFF-PLANE (vertical post, z=0..-2.44)
        13: (52.5, 0.0, 52.5, 68.0),
        14: (0.0, 68.0, 105.0, 68.0),
        15: (0.0, 0.0, 0.0, 68.0),
        16: (105.0, 0.0, 105.0, 68.0),
        17: (0.0, 0.0, 105.0, 0.0),
        18: (0.0, 43.16, 5.5, 43.16),
        19: (5.5, 43.16, 5.5, 24.84),
        20: (5.5, 24.84, 0.0, 24.84),
        21: (99.5, 43.16, 105.0, 43.16),
        22: (99.5, 43.16, 99.5, 24.84),
        23: (99.5, 24.84, 105.0, 24.84),
    }.items()
}

_OFF_PLANE_LINE_KEYS = frozenset({7, 8, 9, 10, 11, 12})

GROUND_PLANE_LINE_KEYS = frozenset(_LINE_WORLD_COORDS) - _OFF_PLANE_LINE_KEYS
assert len(GROUND_PLANE_LINE_KEYS) == 17, "expected exactly 17 ground-plane lines"


def _keypoint_pitch_xy(key: int) -> Optional[Tuple[float, float]]:
    """``kp_dict`` key -> centred pitch (x, y) in PnLCalib's own world
    convention (y not yet flipped), or ``None`` if ``key`` is off-plane or
    outside both tables' range."""
    if key in _OFF_PLANE_KEYPOINT_KEYS:
        return None
    if 1 <= key <= len(_KEYPOINT_WORLD_COORDS):
        return _KEYPOINT_WORLD_COORDS[key - 1]
    aux_idx = key - 1 - len(_KEYPOINT_WORLD_COORDS)
    if 0 <= aux_idx < len(_KEYPOINT_AUX_WORLD_COORDS):
        return _KEYPOINT_AUX_WORLD_COORDS[aux_idx]
    return None


def point_constraints_from_keypoints_dict(
    keypoints_dict: dict, flip_x: bool = False, weight: float = 10.0
) -> List[PointConstraint]:
    """``keypoints_dict``: PnLCalib's ``kp_dict`` (after ``cam.update()``'s
    denormalization to real pixel coords) -- ``{key: {'x':..,'y':..,'p':..}}``,
    JSON-loaded keys may be ``str`` or ``int``. Off-plane keys (see module
    docstring) are silently skipped, same forward-compatible-skip policy as
    ``pitch_keypoints.py::constraints_from_detections`` for unknown class
    names."""
    sign_x = -1.0 if flip_x else 1.0
    constraints = []
    for raw_key, det in keypoints_dict.items():
        pitch_xy = _keypoint_pitch_xy(int(raw_key))
        if pitch_xy is None:
            continue
        px, py = pitch_xy
        constraints.append(
            PointConstraint(
                pixel_xy=(float(det["x"]), float(det["y"])),
                pitch_xy=(px * sign_x, -py),  # y always flipped, x per flip_x
                weight=weight,
            )
        )
    return constraints


def point_constraints_from_lines_dict(
    lines_dict: dict, flip_x: bool = False, weight: float = 10.0
) -> List[PointConstraint]:
    """``lines_dict``: PnLCalib's ``lines_dict`` (after ``cam.update()``'s
    denormalization) -- ``{key: {'x_1':..,'y_1':..,'p_1':..,'x_2':..,
    'y_2':..,'p_2':..}}``. Each of the 17 ground-plane lines (see
    ``GROUND_PLANE_LINE_KEYS``) contributes 2 ``PointConstraint``s, one per
    endpoint -- each endpoint has a known fixed pitch coordinate, so it's an
    ordinary point correspondence, same treatment ``pitch_keypoints.py``
    gives RF-DETR's named-class point detections. The 6 off-plane lines
    (goal frame) are unconditionally skipped -- see module docstring."""
    sign_x = -1.0 if flip_x else 1.0
    constraints = []
    for raw_key, det in lines_dict.items():
        key = int(raw_key)
        if key not in GROUND_PLANE_LINE_KEYS:
            continue
        (wx1, wy1), (wx2, wy2) = _LINE_WORLD_COORDS[key]
        constraints.append(
            PointConstraint(
                pixel_xy=(float(det["x_1"]), float(det["y_1"])),
                pitch_xy=(wx1 * sign_x, -wy1),
                weight=weight,
            )
        )
        constraints.append(
            PointConstraint(
                pixel_xy=(float(det["x_2"]), float(det["y_2"])),
                pitch_xy=(wx2 * sign_x, -wy2),
                weight=weight,
            )
        )
    return constraints


def constraints_from_raw_detections(
    keypoints_dict: dict,
    lines_dict: dict,
    flip_x: bool = False,
    point_weight: float = 10.0,
    ransac_filter: bool = True,
    ransac_reproj_threshold_m: float = 2.0,
) -> List[PointConstraint]:
    """Combines ``point_constraints_from_keypoints_dict`` (PnLCalib's own
    ~57+16-point vocabulary) with ``point_constraints_from_lines_dict``
    (up to 34 extra endpoints from the 17 ground-plane named lines -- the
    real prize this module exists for, see the module docstring). Runs
    ``ransac_filter_point_constraints`` over the combined set by default --
    same reuse-not-reinvent policy as ``pitch_keypoints.py::
    constraints_from_detections`` (see that function's docstring for why
    this matters: with too few points there's zero redundancy for a robust
    *loss* to lean on, a bad point has to be hard-excluded before the fit)."""
    constraints = point_constraints_from_keypoints_dict(
        keypoints_dict, flip_x=flip_x, weight=point_weight
    ) + point_constraints_from_lines_dict(lines_dict, flip_x=flip_x, weight=point_weight)
    if ransac_filter:
        constraints = ransac_filter_point_constraints(
            constraints, reproj_threshold_m=ransac_reproj_threshold_m
        )
    return constraints


def homography_from_raw_detections(
    keypoints_dict: dict,
    lines_dict: dict,
    flip_x: bool = False,
    point_weight: float = 10.0,
    ransac_filter: bool = True,
    ransac_reproj_threshold_m: float = 2.0,
    loss: str = "huber",
    f_scale: float = 20.0,
) -> Homography:
    """``constraints_from_raw_detections`` -> fitted ``Homography``, same
    ``loss='huber'``/``f_scale=20.0`` defaults ``calibrate_with_rfdetr.py``
    uses (see that module for the rationale -- these are *weighted*
    pitch-metre units, comfortably above this project's own validated 0.3-2m
    raw-residual range and comfortably below a genuine misdetection's error)."""
    constraints = constraints_from_raw_detections(
        keypoints_dict,
        lines_dict,
        flip_x=flip_x,
        point_weight=point_weight,
        ransac_filter=ransac_filter,
        ransac_reproj_threshold_m=ransac_reproj_threshold_m,
    )
    if len(constraints) < 4:
        raise ValueError(
            f"only {len(constraints)} usable point correspondences from raw "
            f"PnLCalib detections (need >=4 for a well-posed homography)"
        )
    seeds = [(c.pixel_xy, c.pitch_xy) for c in constraints]
    return Homography.from_constraints(
        constraints, seed_point_correspondences=seeds, loss=loss, f_scale=f_scale
    )


def run_pnlcalib_raw_detections(
    image_path: str,
    pnlcalib_dir: str = "third_party/PnLCalib",
    device: str = "cpu",
    kp_threshold: float = 0.3434,
    line_threshold: float = 0.3434,
) -> dict:
    """Runs ``third_party/PnLCalib/dump_raw_detections.py`` (via subprocess,
    in its own isolated venv) and returns the parsed JSON:
    ``{"keypoints_dict": ..., "lines_dict": ..., "frame_width": ...,
    "frame_height": ...}``. Skips PnLCalib's expensive ``heuristic_voting``
    solve entirely -- see that script's own docstring.

    ``line_threshold`` defaults lower than ``dump_params.py``'s own default
    (0.7867, tuned for feeding an already-fragile joint camera-pose RANSAC
    solve, where a wrong line is disproportionately costly) -- matching
    ``kp_threshold``'s default instead, empirically checked directly on
    SNGS-078 frame 1: 0.7867 detects zero lines on that frame, 0.3434
    detects 8 (all ground-plane), which this module's own RANSAC point
    filter (see ``constraints_from_raw_detections``) can then robustly
    consume as ordinary points -- a much lower bar than 'trustworthy enough
    to anchor a whole pose solve.'"""
    pnlcalib_dir_path = Path(pnlcalib_dir).resolve()
    python_bin = pnlcalib_dir_path / ".venv" / "bin" / "python"
    dump_script = pnlcalib_dir_path / "dump_raw_detections.py"
    weights_kp = pnlcalib_dir_path / "weights" / "SV_kp"
    weights_line = pnlcalib_dir_path / "weights" / "SV_lines"
    if not python_bin.exists():
        raise RuntimeError(
            f"PnLCalib venv python not found at {python_bin} -- "
            f"is third_party/PnLCalib set up (see docs/handoff_homography_calibration.md)?"
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_json = Path(tmp_dir) / "pnlcalib_raw_detections.json"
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
            "--device",
            device,
            "--input_path",
            str(Path(image_path).resolve()),
            "--output_json",
            str(output_json.resolve()),
        ]
        result = subprocess.run(
            cmd, cwd=str(pnlcalib_dir_path), capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"PnLCalib subprocess failed (exit {result.returncode}):\n"
                f"stdout: {result.stdout}\nstderr: {result.stderr}"
            )
        with open(output_json) as fh:
            return json.load(fh)


def calibrate_with_pnlcalib_fast(
    image_path: str,
    pnlcalib_dir: str = "third_party/PnLCalib",
    device: str = "cpu",
    flip_x: bool = False,
    kp_threshold: float = 0.3434,
    line_threshold: float = 0.3434,
    point_weight: float = 10.0,
    ransac_filter: bool = True,
    ransac_reproj_threshold_m: float = 2.0,
    loss: str = "huber",
    f_scale: float = 20.0,
) -> Homography:
    """End-to-end fast path: image -> ``run_pnlcalib_raw_detections`` ->
    ``homography_from_raw_detections``. Skips PnLCalib's ``heuristic_voting``
    camera-pose solve entirely (see ``dump_raw_detections.py``'s docstring),
    the analogue of ``calibrate_with_rfdetr`` but sourcing points from
    PnLCalib's own trained point+line detectors instead of a fine-tuned
    RF-DETR classifier. ``flip_x``: same per-frame gauge-freedom policy as
    ``pnlcalib.calibrate_with_pnlcalib`` -- never guessed, caller-resolved."""
    raw = run_pnlcalib_raw_detections(
        image_path,
        pnlcalib_dir=pnlcalib_dir,
        device=device,
        kp_threshold=kp_threshold,
        line_threshold=line_threshold,
    )
    return homography_from_raw_detections(
        raw["keypoints_dict"],
        raw["lines_dict"],
        flip_x=flip_x,
        point_weight=point_weight,
        ransac_filter=ransac_filter,
        ransac_reproj_threshold_m=ransac_reproj_threshold_m,
        loss=loss,
        f_scale=f_scale,
    )
