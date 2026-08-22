## pitch-control

A Python library for computing **pitch control** in football (soccer) --
the probability that a given team would win the ball first if it arrived at
any point on the pitch, given player positions, velocities, and physical
attributes. Built around a fast, physics-based model (Numba JIT, ~10x
speedup, verified against a published reference implementation to ~1e-15
tolerance), with an optional CV pipeline that produces the player-tracking
data pitch control needs directly from raw broadcast video, for cases where
you don't already have it from a provider.

![alt text](assets/spearman_pc_with_pitch.png)

## What's in this repo

Two things, usable independently:

1. **The core model** (`pitch_control/core/`, `pitch_control/models/`): given
   player positions/velocities and a ball position -- from any source, e.g.
   a tracking-data provider like Metrica -- compute a pitch control surface.
   This is the main deliverable of the library and what most of this README
   covers.
2. **A CV pipeline** (`pitch_control/cv/`, `pitch_control/render/`): if you
   only have raw match video and no tracking data, this detects players,
   tracks them, assigns teams, calibrates the camera to real pitch
   coordinates, and estimates velocities -- producing the same data format
   the core model consumes. See ["From Broadcast Video to Pitch
   Control"](#from-broadcast-video-to-pitch-control) below.

Both share one data contract, `BatchArrays`
(`pitch_control/data/metrica_match.py`) -- positions/velocities/team-ids
over time, whether they came from a Metrica export or from the CV pipeline
running on real footage.

## What is Pitch Control?

- The probability that a team (by convention, the home team -- away is
  `1 - home`) would control the ball first if it arrived at a given
  location, given the ball's position and every player's position, velocity,
  and physical attributes.
- First proposed by William Spearman in ["Beyond Expected
  Goals"](https://www.researchgate.net/publication/334849056_Quantifying_Pitch_Control)
  (2016) -- this library implements that model.
- The idea: each player has a "potential" to control the ball at any pitch
  location, similar to a potential field in physics, based on how quickly
  they (and the ball) could realistically get there. Summing/comparing these
  potentials across both teams gives a full pitch control surface, not just
  a single number.
- Alternatives in the wider literature include other physics-based models,
  kNN-style approaches, and hybrid ML models -- this library currently
  implements Spearman's model specifically (see [Roadmap](#roadmap)).

The image above is produced by `uv run python examples/basic_example.py`.

## Quick Start

**Already have tracking data** (positions/velocities for every player, e.g.
from Metrica or your own source):

```python
from pitch_control.core import Player, Point, Position
from pitch_control.models import SpearmanModel

home_player = Player(player_id="H1", name="Thierry Henry", team="Home", position_type=Position.FW, jersey_number=14)
away_player = Player(player_id="A1", name="Lionel Messi", team="Away", position_type=Position.AM, jersey_number=10)

players = [
    home_player.create_state(Point(10, 5), Point(2, -1)),   # position, velocity
    away_player.create_state(Point(-10, -5), Point(-1, 1)),
]

model = SpearmanModel()
result = model.calculate(players, ball_position=Point(0, 0))

print(f"Calculated in {result.calculation_time:.3f}s")
print(f"Home team controls {result.get_team_control_percentage('home'):.1f}% of the pitch")
# Calculated in 0.001s (after Numba's one-time ~100ms warmup)
# Home team controls 49.8% of the pitch
```

**Only have raw match video, no tracking data**: see ["From Broadcast Video
to Pitch Control"](#from-broadcast-video-to-pitch-control) -- the CV
pipeline turns video into the same player-state data the snippet above
consumes.

## Installation

```bash
# Using uv (recommended)
git clone https://github.com/mkh1991/pitch-control
cd pitch-control
uv sync --all-extras   # everything, including the CV video pipeline

# Using pip
git clone https://github.com/mkh1991/pitch-control
cd pitch-control
pip install -e .
```

Numba, matplotlib, and psutil are core dependencies (installed by the plain
commands above) -- the ~10x JIT speedup described under
[Performance](#performance) is always available once installed, no extra
step needed. Optional extras live in named groups in `pyproject.toml`,
installed via `uv sync --extra <name>` (or `--all-extras` for everything):

| Extra | Adds | For |
|---|---|---|
| `visualization` | plotly, bokeh, seaborn | Richer plotting beyond the built-in matplotlib tools |
| `acceleration` | jax | An alternative JIT backend to Numba |
| `cv` | RF-DETR, onnxruntime, transformers, supervision, trackers | The video -> tracking-data CV pipeline |
| `api` | fastapi, uvicorn, redis | Not yet built -- see [Roadmap](#roadmap) |
| `dev` | pytest, black, mypy, ruff | Running tests / contributing |

## Examples

| Script | What it shows |
|---|---|
| `examples/basic_example.py` | Minimal pitch-control calculation + plot (the Quick Start snippet above) |
| `examples/performance_comparison.py` | Numba vs. NumPy benchmarks across grid sizes and player counts |
| `examples/verification_report.py` | Reproduces the golden-oracle correctness comparison ([details](#verification)) |
| `examples/play_match.py` | Interactive pygame viewer for a Metrica match -- scrub, drag players, edit live |
| `examples/render_match.py` | Renders a Metrica match segment to an MP4 (cv2 + ffmpeg) |
| `examples/run_cv_pipeline.py` | Full CV pipeline (video -> tracking data) on real SoccerNet footage, rendered to MP4 |
| `examples/run_live_pipeline.py` | Same CV pipeline in streaming mode, with a live detection/tracking overlay video |
| `examples/render_demo_gif.py` | Generates the animated GIF below via headless pygame |
| `examples/render_detections.py` | Raw detection/tracking video via `supervision`'s annotators (no pitch-control math) |
| `examples/download_soccernet_clips.py` | One-time setup: fetches the SoccerNet sample clips the CV examples use |
| `examples/finetune_detector.py` | Smoke-test fine-tune of the RF-DETR player detector |
| `examples/sngs001_calibration.py` | Camera calibration config for one specific SoccerNet clip (imported by the CV examples, not run directly) |

## From Broadcast Video to Pitch Control

If you don't already have tracking data, the CV pipeline builds it from raw
video -- detection, tracking, team assignment, pitch calibration, and
velocity estimation, producing the same data the core model consumes above.
`examples/render_demo_gif.py` runs this on real SoccerNet footage and
renders it through the same interactive player used for live playback:

![CV pipeline demo](assets/cv_pipeline_demo.gif)

- **Detection**: a fine-tuned RF-DETR-nano (Apache-2.0) detects players,
  goalkeepers, referees, and the ball per frame (`pitch_control/cv/detect.py`).
- **Tracking**: IoU-based association gives stable per-player IDs across
  frames, tolerant of short occlusion gaps (`pitch_control/cv/track.py`).
- **Team assignment**: jersey-colour clustering assigns each tracked player
  to a team (`pitch_control/cv/team.py`).
- **Pitch calibration**: maps pixel coordinates to real pitch metres. Two
  independent calibration paths are available -- a fast fine-tuned RF-DETR
  pitch-keypoint detector (`calibrate_with_rfdetr.py`), and PnLCalib's own
  point *and* line detectors extracted as a richer, more disambiguated
  correspondence source (`pnlcalib_lines.py`) -- both layered with RANSAC
  consensus and a plausibility gate for robustness
  (`pitch_control/cv/homography.py`).
- **Velocity**: a causal Kalman filter smooths tracked positions into
  per-player velocities usable by the pitch-control model
  (`pitch_control/cv/velocity.py`, `kalman.py`).
- **Two pipelines**: an offline batch pipeline for whole clips
  (`pitch_control/cv/pipeline.py`) and a streaming live pipeline with
  event-driven recalibration on detected scene changes
  (`pitch_control/cv/live.py`).

See `docs/handoff_cv_object_detection.md` and
`docs/handoff_calibration_robustness_pipeline.md` for the full build/design
history of this pipeline.

## Verification

`SpearmanExactModel`, the faithful (non-approximate) implementation, is
checked against Laurie Shaw's own reference implementation -- the model this
library is based on -- at every layer: time-to-intercept, ball travel time,
the full probability surface, and end-to-end on real Metrica tracking
frames. Achieved tolerances are around 1e-15 (max absolute error), not just
"close enough." `SpearmanModel` (the fast, default, softmax-approximated
version) is separately characterised against the exact model. See
[`docs/verification.md`](docs/verification.md) for the full methodology and
`uv run python examples/verification_report.py` to reproduce it.

## Testing

```bash
uv run pytest tests/ -v --cov=pitch_control --cov-report=html
uv run pytest tests/ -x --tb=short   # quick smoke test, stop on first failure
```

## Performance

On an M3 MacBook Air (16GB RAM), default grid (105x68):

```
uv run python examples/performance_comparison.py
```
```
COMPARISON SUMMARY:
==================================================
Component            NumPy (ms)   Numba (ms)   Speedup
------------------------------------------------------
Physics                   9.5          0.3       33.8x
Ball                      0.6          0.4        1.7x
Probability               2.1          0.4        4.9x
------------------------------------------------------
TOTAL CORE               12.3          1.1       11.2x
```

22 players: ~0.4-1ms per calculation with Numba once warmed up (first call
pays a one-time ~100ms+ JIT compilation cost). Check
`result.metadata['use_numba']` to confirm it's active.

## Architecture

```
pitch_control/
├── core/           # Core abstractions (Player, Pitch, Physics)
├── models/         # Pitch control model implementations
├── speedup/        # Performance backends (Numba, NumPy fallback)
├── data/           # Tracking-data loaders (Metrica) and the shared BatchArrays contract
├── utils/          # Visualization and analysis tools
├── cv/             # Video -> BatchArrays: detect, track, team-ID,
│                   #   calibrate, velocity; offline + live pipelines
└── render/         # cv2/ffmpeg video rendering + pygame interactive player
```

## Troubleshooting

**Import errors**: `uv pip install -e .`, or `export PYTHONPATH=$PWD:$PYTHONPATH`

**Numba issues**: `uv run python -c "import numba; print(numba.__version__)"` to check it's installed; pass `SpearmanConfig(use_numba=False)` to force the NumPy fallback if needed.

**Missing extras** (visualization/cv/etc., see [Installation](#installation)):
```bash
uv sync --extra visualization
uv sync --extra cv
```

## Roadmap

- Support for other `kloppy`-supported tracking-data providers (Metrica
  loading already goes through `kloppy` internally -- broader provider
  support is the open part)
- Smoothing of externally-supplied tracking data (the CV pipeline already
  has this for its own tracks, via a causal Kalman filter)
- "Relevant" or weighted pitch control, valuing space by threat toward goal
- Other pitch control models: Fernández & Bornn (2018) "Wide Open Spaces",
  kNN-based methods, hybrid ML models
- A REST API (`api` extra is already defined in `pyproject.toml`; nothing's
  built on it yet)
- Whether interactive rendering should move to a browser-based tool instead
  of pygame -- open question, see `docs/handoff_browser_rendering.md`

## Documentation

- [Verification methodology](docs/verification.md) -- how correctness is checked against Laurie Shaw's reference implementation
- [`docs/`](docs/) -- design/build history for the CV video pipeline and calibration work
- [Examples](examples/)

## Contributing

Contributions welcome -- open an issue or a PR. No formal `CONTRIBUTING.md` yet.

## License

MIT License -- see [LICENSE](LICENSE) for details.

## Citation

If you use this library in research, please cite:

```bibtex
@software{pitch_control,
  title={Pitch Control: High-Performance Pitch Control Modeling for Football Analytics},
  author={Mayukh Samanta},
  year={2025},
  url={https://github.com/mkh1991/pitch-control}
}
```
