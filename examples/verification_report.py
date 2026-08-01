"""Headless verification report: exact vs reference surfaces, and fast-vs-exact.

Produces the artefacts referenced by ``docs/verification.md``:

1. A three-panel figure (our exact attacking surface, the vendored reference
   attacking surface, and their absolute difference) for one synthetic scenario
   and -- if Metrica fixtures are present -- one real tracking frame. Saved as
   PNG(s) under ``assets/``.
2. A printed table of how far the fast (softmax) model deviates from the
   vendored reference on each synthetic scenario (max / mean absolute deviation
   of the attacking surface, plus Pearson correlation). These are the numbers
   quoted in the methodology doc.

Run headless (no display required)::

    MPLBACKEND=Agg uv run python examples/verification_report.py
"""

import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")  # headless; must precede pyplot import

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Make the verification harness importable (it puts the reference on sys.path).
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VERIF_DIR = os.path.join(_ROOT, "tests", "verification")
if _VERIF_DIR not in sys.path:
    sys.path.insert(0, _VERIF_DIR)

from harness import (  # noqa: E402
    ALL_SCENARIOS,
    PITCH_LENGTH,
    PITCH_WIDTH,
    LaurieAdapter,
    our_exact_at_targets,
    our_fast_softmax_at_targets,
    pitch_targets,
    scenario_random_11v11,
    uniform_physics,
)

from pitch_control.core import PlayerState, Point, Position  # noqa: E402
from pitch_control.models import SpearmanConfig, SpearmanExactModel  # noqa: E402

ASSETS_DIR = os.path.join(_ROOT, "assets")
FIXTURES_DIR = os.path.join(_VERIF_DIR, "fixtures")

# Grid used for both the figures and the deviation table.
GRID_NX = 41
GRID_NY = 27


def _attacking(home, away, attacking_team):
    return home if attacking_team == "home" else away


def _extent():
    """imshow extent (x_min, x_max, y_min, y_max) matching pitch_targets margins."""
    return (
        -PITCH_LENGTH / 2 + 1.0,
        PITCH_LENGTH / 2 - 1.0,
        -PITCH_WIDTH / 2 + 1.0,
        PITCH_WIDTH / 2 - 1.0,
    )


def _render_panels(title, ours_att, ref_att, out_path):
    """Save a 3-panel heatmap figure: exact, reference, |difference|."""
    grid_ours = ours_att.reshape(GRID_NY, GRID_NX)
    grid_ref = ref_att.reshape(GRID_NY, GRID_NX)
    grid_diff = np.abs(grid_ours - grid_ref)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    fig.suptitle(title)
    extent = _extent()

    panels = [
        ("Our exact (attacking)", grid_ours, "viridis", 0.0, 1.0),
        ("Reference (attacking)", grid_ref, "viridis", 0.0, 1.0),
        ("|difference|", grid_diff, "magma", None, None),
    ]
    for ax, (label, grid, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(
            grid,
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(label)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(ASSETS_DIR, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    max_diff = float(np.max(grid_diff))
    print(f"Saved {out_path}  (max |diff| = {max_diff:.2e})")


def render_synthetic_figure(model):
    players, ball, attacking_team = scenario_random_11v11()
    targets = pitch_targets(GRID_NX, GRID_NY)
    ours_att, _ = our_exact_at_targets(model, players, ball, targets, attacking_team)
    ref_att, _ = LaurieAdapter(players, attacking_team).pitch_control_at_targets(
        targets, ball
    )
    _render_panels(
        "Exact vs reference -- synthetic random_11v11",
        ours_att,
        ref_att,
        os.path.join(ASSETS_DIR, "verification_exact_vs_reference.png"),
    )


def _load_metrica_frame(fixture_path):
    d = np.load(fixture_path)
    players = []
    for team, tag in (("home", "Home"), ("away", "Away")):
        jersey = d[f"{team}_jersey"]
        pos = d[f"{team}_pos"]
        vel = d[f"{team}_vel"]
        is_gk = d[f"{team}_is_gk"]
        for k in range(len(jersey)):
            pos_type = Position.GK if is_gk[k] == 1 else Position.CM
            players.append(
                PlayerState(
                    f"{tag}{jersey[k]}",
                    Point(float(pos[k, 0]), float(pos[k, 1])),
                    Point(float(vel[k, 0]), float(vel[k, 1])),
                    tag,
                    int(jersey[k]),
                    pos_type,
                    uniform_physics(),
                )
            )
    return players, tuple(float(v) for v in d["ball"]), str(d["attacking_team"])


def render_metrica_figure(model):
    fixtures = sorted(glob.glob(os.path.join(FIXTURES_DIR, "metrica_*.npz")))
    if not fixtures:
        print("No Metrica fixtures present; skipping real-frame figure.")
        return
    fixture_path = fixtures[0]
    players, ball, attacking_team = _load_metrica_frame(fixture_path)
    targets = pitch_targets(GRID_NX, GRID_NY)
    ours_att, _ = our_exact_at_targets(model, players, ball, targets, attacking_team)
    ref_att, _ = LaurieAdapter(players, attacking_team).pitch_control_at_targets(
        targets, ball
    )
    _render_panels(
        f"Exact vs reference -- Metrica frame ({os.path.basename(fixture_path)})",
        ours_att,
        ref_att,
        os.path.join(ASSETS_DIR, "verification_exact_vs_reference_metrica.png"),
    )


def fast_vs_reference_table(model):
    """Per-scenario deviation of the fast softmax from the vendored reference."""
    targets = pitch_targets(GRID_NX, GRID_NY)
    rows = []
    for name, builder in ALL_SCENARIOS.items():
        players, ball, attacking_team = builder()
        fast_home, fast_away = our_fast_softmax_at_targets(
            model, players, ball, targets, constant_tti=True
        )
        fast_att = _attacking(fast_home, fast_away, attacking_team)
        ref_att, _ = LaurieAdapter(players, attacking_team).pitch_control_at_targets(
            targets, ball
        )
        abs_dev = np.abs(fast_att - ref_att)
        pearson = float(np.corrcoef(fast_att, ref_att)[0, 1])
        rows.append((name, float(np.max(abs_dev)), float(np.mean(abs_dev)), pearson))

    print("\nFast (softmax) vs vendored reference -- attacking surface")
    print(f"grid = pitch_targets({GRID_NX}, {GRID_NY})  ({GRID_NX * GRID_NY} cells)")
    header = (
        f"{'scenario':<14} {'max abs dev':>12} {'mean abs dev':>13} {'pearson r':>11}"
    )
    print(header)
    print("-" * len(header))
    for name, max_dev, mean_dev, pearson in rows:
        print(f"{name:<14} {max_dev:>12.4f} {mean_dev:>13.4f} {pearson:>11.4f}")
    return rows


def main():
    model = SpearmanExactModel(config=SpearmanConfig(use_numba=True))
    render_synthetic_figure(model)
    render_metrica_figure(model)
    fast_vs_reference_table(model)


if __name__ == "__main__":
    main()
