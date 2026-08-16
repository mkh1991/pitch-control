"""Shared soccer-pitch keypoint vocabulary: maps named pitch-marking
landmarks to known real-world (x, y) pitch-metre coordinates, and converts
labeled point detections -- from any detector using this vocabulary, e.g.
a fine-tuned RF-DETR classifier trained on the ``football-field-mdvk6-
habbx`` Roboflow dataset (see ``docs/handoff_simpler_homography.md``) --
into constraints for ``Homography.from_constraints``.

Coordinates are derived from FIFA's published pitch dimensions (public
facts, not code from any specific project) -- the same values
``third_party/PnLCalib/sn_calibration/src/soccerpitch.py`` computes from
(GPL-2.0, not imported here: only the public dimension constants are
shared, independently re-derived, not that file's code or expression).
Cross-checked this session against this project's own from-scratch
measurements earlier in ``docs/handoff_homography_calibration.md`` (box
half-width 20.16m, six-yard half-width 9.16m, D-arc tangent points at
depth 5.5m/height 7.3125m from the penalty spot) -- all match.

Named-class semantics (which pixel maps to which fixed point) were
confirmed by inspecting real annotated images from the downloaded dataset
directly, not assumed from the class names alone -- see the session
transcript. One class, ``circle_side``, is *not* a fixed point: it's a
generic point sampled anywhere along the centre circle's visible arc
(confirmed by it being the only class besides ``corner_top`` that
sometimes appears >1 per image), so it maps to a ``CircleConstraint``
instead of a ``PointConstraint``.

**Per-frame gauge freedoms**: same two ambiguities ``pnlcalib.py``
documents for PnLCalib -- which end of the pitch is "near" (``flip_x``)
and which width-side is "top" (``flip_y``) aren't resolvable from a single
frame's detections alone. This module does not guess; the caller must
resolve them (e.g. by cross-checking against a known reference point in
the footage), same policy as ``pnlcalib.py``.
"""

from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

from .homography import (
    CircleConstraint,
    ParallelConstraint,
    PointConstraint,
    ransac_filter_point_constraints,
)

# FIFA regulation pitch dimensions (metres) -- public facts, not specific to
# any codebase.
GOAL_LINE_TO_PENALTY_MARK = 11.0
PENALTY_AREA_WIDTH = 40.32
PENALTY_AREA_LENGTH = 16.5
GOAL_AREA_WIDTH = 18.32
GOAL_AREA_LENGTH = 5.5
CENTER_CIRCLE_RADIUS = 9.15

_HALF_LENGTH = 105.0 / 2.0  # 52.5
_HALF_WIDTH = 68.0 / 2.0  # 34.0
_BOX_HALF_WIDTH = PENALTY_AREA_WIDTH / 2.0  # 20.16
_GOAL_AREA_HALF_WIDTH = GOAL_AREA_WIDTH / 2.0  # 9.16

# D-arc tangent points: where the penalty arc (radius CENTER_CIRCLE_RADIUS,
# centred on the penalty spot) meets the box's front edge. Same
# sqrt(r^2 - dx^2) derivation as this project's own from-scratch check
# earlier this session and as soccerpitch.py's top/bottom_*_16M_penalty_arc.
_ARC_DX = PENALTY_AREA_LENGTH - GOAL_LINE_TO_PENALTY_MARK  # 5.5
_ARC_DY = (CENTER_CIRCLE_RADIUS**2 - _ARC_DX**2) ** 0.5  # ~7.3125

# Canonical orientation this table is defined in: the visible penalty box
# is at the +x ("near") end of the pitch (goal line at x=+52.5), and "top"
# suffixed points are at -y. Real footage may need flip_x/flip_y to match
# -- see module docstring.
PITCH_KEYPOINTS: Dict[str, Tuple[float, float]] = {
    "corner_top": (_HALF_LENGTH, -_HALF_WIDTH),
    "penalty_box_goal_line_top": (_HALF_LENGTH, -_BOX_HALF_WIDTH),
    "penalty_box_goal_line_bot": (_HALF_LENGTH, _BOX_HALF_WIDTH),
    "penalty_box_field_side_top": (_HALF_LENGTH - PENALTY_AREA_LENGTH, -_BOX_HALF_WIDTH),
    "penalty_box_field_side_bot": (_HALF_LENGTH - PENALTY_AREA_LENGTH, _BOX_HALF_WIDTH),
    "goal_area_goal_line_top": (_HALF_LENGTH, -_GOAL_AREA_HALF_WIDTH),
    "goal_area_goal_line_bot": (_HALF_LENGTH, _GOAL_AREA_HALF_WIDTH),
    "goal_area_field_side_top": (_HALF_LENGTH - GOAL_AREA_LENGTH, -_GOAL_AREA_HALF_WIDTH),
    "goal_area_field_side_bot": (_HALF_LENGTH - GOAL_AREA_LENGTH, _GOAL_AREA_HALF_WIDTH),
    "penalty_arc_top": (_HALF_LENGTH - PENALTY_AREA_LENGTH, -_ARC_DY),
    "penalty_arc_bot": (_HALF_LENGTH - PENALTY_AREA_LENGTH, _ARC_DY),
    "halfway_touchline_top": (0.0, -_HALF_WIDTH),
    "halfway_touchline_bottom": (0.0, _HALF_WIDTH),
    "center_circle_top": (0.0, -CENTER_CIRCLE_RADIUS),
    "center_circle_bot": (0.0, CENTER_CIRCLE_RADIUS),
}

# name -> (pitch_center, pitch_radius). Not a fixed point -- see docstring.
CIRCLE_FEATURES: Dict[str, Tuple[Tuple[float, float], float]] = {
    "circle_side": ((0.0, 0.0), CENTER_CIRCLE_RADIUS),
}

# Groups of (name1, name2) pixel-point pairs whose PITCH_KEYPOINTS entries
# share a fixed pitch-x or pitch-y -- i.e. each pair is one straight pitch
# line, and every pair within the same group is mutually parallel (all
# "length direction": constant pitch-y, varying pitch-x; or all "width
# direction": constant pitch-x, varying pitch-y). Used by
# parallel_constraints_from_detections to add a ParallelConstraint (see
# homography.py) wherever >=2 lines from the same group both have their
# endpoints detected. Motivated by a real case (SNGS-078 frame 121, see
# docs/handoff_calibration_robustness_pipeline.md) neither the geometric
# cross-check nor RANSAC catches -- but note ParallelConstraint's own
# docstring for the honest follow-up: adding it measurably improved that
# frame's angular consistency without measurably improving its actual
# accuracy against an independent cross-check, which turned out to be more
# informative than the fix itself.
_LENGTH_DIRECTION_LINES = [  # constant pitch-y, varying pitch-x
    ("penalty_box_goal_line_top", "penalty_box_field_side_top"),
    ("penalty_box_goal_line_bot", "penalty_box_field_side_bot"),
    ("goal_area_goal_line_top", "goal_area_field_side_top"),
    ("goal_area_goal_line_bot", "goal_area_field_side_bot"),
]
_WIDTH_DIRECTION_LINES = [  # constant pitch-x, varying pitch-y
    ("penalty_box_goal_line_top", "penalty_box_goal_line_bot"),
    ("goal_area_goal_line_top", "goal_area_goal_line_bot"),
    ("penalty_box_field_side_top", "penalty_box_field_side_bot"),
    ("goal_area_field_side_top", "goal_area_field_side_bot"),
    ("halfway_touchline_top", "halfway_touchline_bottom"),
]
PARALLEL_LINE_FAMILIES = [_LENGTH_DIRECTION_LINES, _WIDTH_DIRECTION_LINES]


def parallel_constraints_from_detections(
    detections: Sequence[Tuple[str, Tuple[float, float]]],
) -> List[ParallelConstraint]:
    """A ``ParallelConstraint`` for every pair of same-family lines (see
    ``PARALLEL_LINE_FAMILIES``) whose 4 endpoints are all present in
    ``detections`` -- e.g. if a frame has both the six-yard-box's near
    side and the full box's near side detected, this emits one constraint
    tying their implied directions together. Silently produces nothing
    for a family with fewer than 2 available lines (nothing to compare).
    """
    pixel_by_name = {name: xy for name, xy in detections if name in PITCH_KEYPOINTS}
    constraints: List[ParallelConstraint] = []
    for family in PARALLEL_LINE_FAMILIES:
        available = [
            (n1, n2) for n1, n2 in family if n1 in pixel_by_name and n2 in pixel_by_name
        ]
        for i in range(len(available)):
            for j in range(i + 1, len(available)):
                (a1, a2), (b1, b2) = available[i], available[j]
                constraints.append(
                    ParallelConstraint(
                        pixel_a1=pixel_by_name[a1],
                        pixel_a2=pixel_by_name[a2],
                        pixel_b1=pixel_by_name[b1],
                        pixel_b2=pixel_by_name[b2],
                    )
                )
    return constraints


def _cross_2d(v1: np.ndarray, v2: np.ndarray) -> float:
    return float(v1[0] * v2[1] - v1[1] * v2[0])


def geometrically_consistent_detections(
    detections: Sequence[Tuple[str, Tuple[float, float]]],
    min_agreement: float = 0.5,
) -> List[Tuple[str, Tuple[float, float]]]:
    """Drop detections whose pixel-space position is geometrically
    impossible under *any* valid homography, before they ever reach a
    solver -- a pure combinatorial pre-filter, not a fit-quality judgment.

    Adapted from PnLCalib's ``refine_sanity_check`` (``third_party/
    PnLCalib/utils/utils_keypoints.py`` -- read directly, not from memory):
    a homography preserves the *sign* of the 2D cross product between two
    vectors sharing a common origin point. So for any three points A, B, P
    with known pitch coordinates, ``sign(cross(P-A, B-A))`` must match in
    pitch space and in pixel space -- if it doesn't, no valid homography
    can explain P's reported pixel position relative to A and B, full
    stop, regardless of how confidently the detector reported it (this is
    exactly what went wrong with a real frame this session: a keypoint
    misclassified ~1500px from its true position was confident enough to
    pass the score threshold and silently wrecked a plain-L2 fit).

    PnLCalib anchors this check on a single fixed reference point per
    frame; here every point is checked against *every* other pair
    (O(n^3), trivial at n<=16) and kept only if it agrees with at least
    ``min_agreement`` of those independent checks -- a single bad anchor
    point can't take down the whole check this way, which matters more
    for us since we don't have PnLCalib's line-intersection-derived
    "trusted" keypoints to anchor on. Near-collinear triples (either
    cross product near zero) are skipped as uninformative rather than
    counted as agreement or disagreement.

    **Orientation convention is data-derived, not assumed.** A homography
    with a reflection in its linear part (routine here -- image y
    conventionally increases downward, unlike this project's pitch-metre
    convention) flips cross-product sign *consistently* for every triple,
    not randomly. Assuming "matching sign" is 100% impossible-to-fit and
    got every single check wrong on a real (verified via a fully
    self-consistent synthetic homography, not a fluke): 0/85 comparisons
    agreed for one point, each by a large margin, not a noisy near-miss --
    proof it was a systematic convention mismatch, not real inconsistency.
    Fix: first pass computes the *global* same-sign vs. flipped-sign split
    across every valid triple in the whole detection set (majority vote,
    not a fixed assumption) to establish which convention this particular
    detection set/orientation is using; second pass checks each point
    against *that* convention. A minority of genuinely-bad points can't
    swing the global majority (that's the whole design), but a systematic
    reflection affecting every point washes out correctly either way.

    Only entries with a known ``PITCH_KEYPOINTS`` entry participate (not
    ``circle_side`` -- it has no single fixed pitch position to check
    against). Entries with an unknown class name pass through unfiltered
    (same forward-compatibility policy as ``constraints_from_detections``).
    """
    known = [
        (name, np.asarray(xy, dtype=np.float64))
        for name, xy in detections
        if name in PITCH_KEYPOINTS
    ]
    if len(known) < 3:
        return list(detections)

    world = {name: np.asarray(PITCH_KEYPOINTS[name], dtype=np.float64) for name, _ in known}

    # Pass 1: every valid triple in the whole set, to find the dataset's
    # actual orientation convention (same-sign-preserving or flipped).
    same_sign_count, flipped_sign_count = 0, 0
    n = len(known)
    for a in range(n):
        name_a, pix_a = known[a]
        world_a = world[name_a]
        for b in range(a + 1, n):
            name_b, pix_b = known[b]
            world_b = world[name_b]
            for p in range(n):
                if p == a or p == b:
                    continue
                name_p, pix_p = known[p]
                world_p = world[name_p]
                cross_world = _cross_2d(world_p - world_a, world_b - world_a)
                cross_pix = _cross_2d(pix_p - pix_a, pix_b - pix_a)
                if abs(cross_world) < 1e-9 or abs(cross_pix) < 1e-9:
                    continue
                if np.sign(cross_world) == np.sign(cross_pix):
                    same_sign_count += 1
                else:
                    flipped_sign_count += 1
    expect_flip = flipped_sign_count > same_sign_count

    # Pass 2: check each point against the established convention.
    keep_names = set()
    for p_idx, (name_p, pix_p) in enumerate(known):
        world_p = world[name_p]
        agree, total = 0, 0
        for i in range(len(known)):
            if i == p_idx:
                continue
            name_a, pix_a = known[i]
            world_a = world[name_a]
            for j in range(i + 1, len(known)):
                if j == p_idx:
                    continue
                name_b, pix_b = known[j]
                world_b = world[name_b]
                cross_world = _cross_2d(world_p - world_a, world_b - world_a)
                cross_pix = _cross_2d(pix_p - pix_a, pix_b - pix_a)
                if abs(cross_world) < 1e-9 or abs(cross_pix) < 1e-9:
                    continue  # near-collinear -- sign is noisy/undefined
                total += 1
                matches = np.sign(cross_world) == np.sign(cross_pix)
                if matches != expect_flip:
                    agree += 1
        if total == 0 or (agree / total) >= min_agreement:
            keep_names.add(name_p)

    return [
        d for d in detections if d[0] not in PITCH_KEYPOINTS or d[0] in keep_names
    ]


def constraints_from_detections(
    detections: Sequence[Tuple[str, Tuple[float, float]]],
    flip_x: bool = False,
    flip_y: bool = False,
    point_weight: float = 10.0,
    cross_check: bool = True,
    ransac_filter: bool = True,
    ransac_reproj_threshold_m: float = 2.0,
    parallel_constraints: bool = True,
) -> List[Union[PointConstraint, CircleConstraint, ParallelConstraint]]:
    """``detections``: ``[(class_name, pixel_xy), ...]``, e.g. box centres
    from a fine-tuned RF-DETR classifier. Unknown class names are silently
    skipped (forward-compatible with a detector vocabulary this table
    doesn't yet cover). ``circle_side`` detections need >=3 points to
    contribute a ``CircleConstraint``; fewer are dropped as uninformative
    (a circle needs 3 points to be constrained at all).

    ``cross_check``: run ``geometrically_consistent_detections`` first
    (default on) -- see that function's docstring. Disable only for
    debugging/comparison; there's no real cost to leaving it on (a
    genuinely consistent point set is never rejected, only impossible
    ones are).

    ``ransac_filter``: run ``ransac_filter_point_constraints`` on the
    resulting ``PointConstraint``s (default on) -- catches a bad point the
    (ordinal, sign-only) cross-check can't, via a metric reprojection-error
    consensus instead. See ``docs/handoff_calibration_robustness_
    pipeline.md`` for why both stay on together: this is what actually
    fixes the verified frame-125 zero-redundancy failure that robust loss
    alone provably can't.

    ``parallel_constraints``: add ``parallel_constraints_from_detections``'s
    output (default on) -- catches a *different* failure than either check
    above: several points that are each individually unremarkable (no
    single one is a gross outlier or on the wrong side of anything) but
    collectively imply inconsistent line directions where pitch geometry
    says they must agree. See ``ParallelConstraint`` in ``homography.py``
    for why this isn't redundant with the point targets themselves.
    """
    if cross_check:
        detections = geometrically_consistent_detections(detections)
    sign_x = -1.0 if flip_x else 1.0
    sign_y = -1.0 if flip_y else 1.0
    constraints: List[Union[PointConstraint, CircleConstraint, ParallelConstraint]] = []
    circle_points: Dict[str, List[Tuple[float, float]]] = {}

    for name, pixel_xy in detections:
        if name in PITCH_KEYPOINTS:
            px, py = PITCH_KEYPOINTS[name]
            constraints.append(
                PointConstraint(
                    pixel_xy=(float(pixel_xy[0]), float(pixel_xy[1])),
                    pitch_xy=(px * sign_x, py * sign_y),
                    weight=point_weight,
                )
            )
        elif name in CIRCLE_FEATURES:
            circle_points.setdefault(name, []).append(
                (float(pixel_xy[0]), float(pixel_xy[1]))
            )

    if ransac_filter:
        # Only PointConstraints exist in `constraints` at this point --
        # CircleConstraints/ParallelConstraints are appended below, after
        # filtering (ransac_filter_point_constraints assumes every item is
        # a PointConstraint).
        constraints = ransac_filter_point_constraints(
            constraints, reproj_threshold_m=ransac_reproj_threshold_m
        )

    if parallel_constraints:
        # Built from the cross-checked `detections`, not the RANSAC-
        # surviving PointConstraints -- a genuinely bad point used in a
        # pair here just produces a large (and appropriately down-
        # weighted, under huber loss) residual, which is a fine outcome,
        # not something that needs the same exact-subset bookkeeping
        # RANSAC filtering does.
        constraints = constraints + parallel_constraints_from_detections(detections)

    for name, pts in circle_points.items():
        if len(pts) < 3:
            continue
        center, radius = CIRCLE_FEATURES[name]
        constraints.append(
            CircleConstraint(
                pixel_points=np.array(pts, dtype=np.float64),
                pitch_center=(center[0] * sign_x, center[1] * sign_y),
                pitch_radius=radius,
            )
        )
    return constraints
