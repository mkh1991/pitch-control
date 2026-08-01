# Verification methodology

This document describes how `pitch_control`'s Spearman implementation is verified,
what it is verified against, and the tolerances actually achieved.

## What is verified, and against what

The **golden oracle** is Laurie Shaw's `LaurieOnTracking`
(`calculate_pitch_control_at_target` and the `player` class), vendored read-only
under [`tests/reference/`](../tests/reference).

- Repo: <https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking>
- License: MIT (see `tests/reference/LICENSE`)
- Pinned commit: `7ed3ff857940d3f4611be55f3c08c79525c32171`

The reference is imported only by the verification harness (via a `sys.path`
insertion in `tests/verification/harness.py`); it is never imported by the
library itself. See `tests/reference/PROVENANCE.md` for the exact provenance and
the reference facts that were pinned during implementation.

The component under test is `SpearmanExactModel` (`algorithm="spearman_exact"`),
a faithful re-implementation of the integrated Spearman model. There is also a
fast, approximate default model `SpearmanModel` (`algorithm="spearman"`) whose
per-cell softmax normalisation is characterised — not asserted exact — below.

## Layered test strategy and tolerances achieved

Each layer isolates one part of the pipeline so that a drift can be localised to
geometry (TTI), ball timing, or the probability integration, rather than only
observed end-to-end. Tolerances below are the **worst-case max absolute error
measured** across the three synthetic scenarios (and, for the end-to-end layer,
the cached Metrica frames), alongside the (looser) tolerance the test asserts.

| Layer | Test | What it checks | Asserted tol | Achieved (max abs err) |
| --- | --- | --- | --- | --- |
| Time-to-intercept | `test_tti_golden.py` | constant-speed TTI vs reference | `1e-9` | ~`7e-15` |
| Ball travel time | `test_tti_golden.py` | straight-line distance / avg ball speed | `1e-12` | ~`9e-16` |
| Exact probability | `test_prob_golden.py` | exact (att, def) surface vs reference | `1e-9` | ~`1e-15` |
| Numba vs NumPy | `test_prob_golden.py` | the two exact backends agree | `1e-6` | ~`1e-15` |
| End-to-end (Metrica) | `test_endtoend_metrica.py` | full pipeline on real frames vs reference | `1e-6` | ~`1e-15` |
| Regression snapshot | `test_regression_snapshot.py` | exact surface vs committed baseline | `1e-9` | (drift guard) |

The exact model reproduces the reference to machine precision (~`1e-15`); the
asserted tolerances leave generous headroom so the tests remain robust to
platform-specific floating-point ordering without ever masking a real modelling
difference.

The **regression snapshot** is a committed `.npz`
(`tests/verification/snapshots/exact_surfaces.npz`) holding the exact model's
surfaces for all three synthetic scenarios on `pitch_targets(41, 27)`. Because it
is our own synthetic data (no Metrica), it is safe to commit. The test recomputes
and compares to `atol=1e-9`, catching silent model drift entirely offline. Skip
it (regenerate with `generate_snapshots.py`) only when a change is intended.

## Fast (softmax) vs exact characterisation

The default fast model is a genuinely different, cheaper model. On identical
(constant-TTI) geometry its softmax normalisation does not reproduce Spearman's
integration, and — because ball travel time is added equally to every player at a
cell — it is **ball-position-invariant** (the ball term cancels in the per-cell
normalisation). This is the honest cost of the approximation.

The table below reports, per synthetic scenario, the deviation of the fast
softmax **attacking** surface from the vendored reference on `pitch_targets(41,
27)` (1107 cells), reproduced by `examples/verification_report.py`:

| Scenario | Max abs dev | Mean abs dev | Pearson r |
| --- | --- | --- | --- |
| `2v2_gk` | 0.0597 | 0.0086 | 0.9994 |
| `offset_ball` | 0.0601 | 0.0085 | 0.9994 |
| `random_11v11` | 0.2941 | 0.0249 | 0.9948 |

The fast surface is very strongly rank-correlated with the reference (r ≈ 0.99+)
but deviates by up to ~0.06 in simple setups and ~0.29 in a crowded 11v11 — so it
is a fine visual approximation but not a substitute for the exact model where
absolute control values matter (or where ball position must matter).

## Modelling notes

- **Constant vs accelerated TTI.** All comparisons run in **constant-TTI** mode
  (`reaction_time + distance / max_speed`), which is what the reference uses.
  The library also supports an accelerated TTI (with an acceleration phase); that
  path is intentionally out of scope for the reference comparison because the
  reference has no equivalent.
- **Offside filtering is intentionally not applied.** The comparison isolates the
  core model, so no offside filter is layered on either side.
- **Goalkeeper asymmetry.** Only a *defending* GK receives the `lambda_gk` boost;
  an attacking-side GK uses the normal attacking rate — matching the reference.

## How to run everything

All commands use `uv`.

```bash
# Full suite (unit + verification). Metrica end-to-end tests run if fixtures
# are present, and skip cleanly otherwise.
uv run pytest tests/ -q --no-cov

# Just the verification layer.
uv run pytest tests/verification/ -q --no-cov

# (Re)generate the committed regression snapshot after an intentional change.
uv run python tests/verification/generate_snapshots.py

# (Re)generate the local Metrica fixtures (needs network for the sample data).
uv run python tests/verification/generate_metrica_fixtures.py

# Render the exact-vs-reference figures and print the fast-vs-exact table.
MPLBACKEND=Agg uv run python examples/verification_report.py
```

## Licensing and data notes

- The vendored reference (`tests/reference/`) is **MIT-licensed**, vendored
  read-only and pinned to a specific commit for reproducibility.
- The Metrica sample data has **no explicit upstream license**, so neither it nor
  any derivative is committed. The end-to-end fixtures
  (`tests/verification/fixtures/`) are **gitignored** and regenerated locally via
  `generate_metrica_fixtures.py`; the end-to-end tests **skip** when they are
  absent (e.g. CI without network).
