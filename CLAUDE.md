# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a high-performance Python library for calculating pitch control in football (soccer). It implements the Spearman physics-based model with significant optimizations using NumPy vectorization and Numba JIT compilation (10x+ speedup).

**Key concept**: Pitch control represents the probability that a team will control the ball at any location on the pitch, given player positions, velocities, and physical attributes.

## Working with Claude Code

When a chunk of work is genuinely independent (self-contained scope, doesn't need
the running conversation's context to complete or verify), hand it off to a
subagent via the Agent tool rather than doing it inline in the main chat.
Long-running or verbose work (e.g. training runs, large downloads, broad
searches) especially belongs in a subagent so its output doesn't pollute the
main conversation. Keep inline only the work that genuinely needs the
accumulated context of the conversation.

## Development Commands

### Running Tests
```bash
# Run all tests with coverage
uv run pytest tests/ -v --cov=pitch_control --cov-report=html

# Run specific test files
uv run pytest tests/test_vectorized_model.py -v    # Model tests
uv run pytest tests/test_core.py -v               # Core functionality

# Quick smoke test (stop on first failure)
uv run pytest tests/ -x --tb=short
```

### Running Examples
```bash
# Basic example with visualization
uv run python examples/basic_example.py

# Performance comparison (Numba vs NumPy)
uv run python examples/performance_comparison.py
```

### Code Quality
```bash
# Format code
uv run black pitch_control/ tests/ examples/

# Lint
uv run ruff check pitch_control/ tests/ examples/

# Type checking
uv run mypy pitch_control/
```

### Package Management
```bash
# Install all dependencies including dev tools
uv sync --all-extras

# Install specific dependency groups
uv add --group dev <package>           # Dev dependencies
uv add --group acceleration <package>  # Performance backends
uv add --group visualization <package> # Plotting tools
```

## Architecture

The codebase follows a clean separation of concerns:

### Core Module (`pitch_control/core/`)
Contains fundamental abstractions and data structures:

- **player.py**: `Player`, `PlayerState`, `PlayerPhysics`, `Position` enum
  - Position-specific physics parameters (GK, CB, FB, CM, etc.)
  - Player state includes position, velocity, team, jersey number

- **pitch.py**: `Pitch`, `Point`, `ControlSurface`
  - Coordinate system and pitch dimensions
  - Grid generation for control surface calculations

- **physics.py**: `PhysicsEngine`, `BallPhysics`
  - Movement calculations with realistic acceleration
  - Ball travel time physics

- **control.py**: `PitchControlModel`, `PitchControlResult`
  - Base abstractions for pitch control models

### Models Module (`pitch_control/models/`)
Implements specific pitch control algorithms:

- **base.py**: `OptimizedPitchControlModel`, `ModelConfig`
  - Abstract base classes for models

- **spearman.py**: `SpearmanModel`, `SpearmanConfig`
  - Spearman (2018) physics-based implementation
  - Uses vectorized calculations with Numba acceleration
  - Key parameters: `sigma`, `lambda_att`, `lambda_def`, `average_ball_speed`

### Speedup Module (`pitch_control/speedup/`)
Performance optimization backends:

- **vectorized.py**: `NumpyVectorizedBackend`
  - Pure NumPy fallback (no JIT compilation)
  - Produces identical results to Numba version

- **numba_backend.py**: Numba JIT compilation support
  - ~10x speedup for typical calculations
  - First run slower due to compilation, subsequent runs fast

### Utils Module (`pitch_control/utils/`)
Visualization and analysis tools:

- **visualization.py**: Plotting functions using matplotlib
  - `plot_combined_control()`: Basic pitch control heatmap
  - `plot_combined_control_with_pitch()`: Overlays players on pitch

## Key Implementation Details

### Physics Model
The time-to-intercept calculation follows Laurie Shaw's approach with acceleration support:
1. Player continues at current velocity during reaction time
2. Calculate distance from reaction position to target
3. Sprint phase accounts for acceleration to max speed (if applicable)

### Vectorization Strategy
Both Numba and NumPy backends use broadcasting to avoid nested loops:
- Player positions: `(n_players, 2)` array
- Grid points: `(n_grid, 2)` array
- Times calculated: `(n_players, n_grid)` array

The key is computing all player-to-grid-point times in parallel.

### Numba Optimization
Functions decorated with `@jit(nopython=True, parallel=True, cache=True, fastmath=True)` in `spearman.py`:
- `calculate_times_vectorized()`: Player intercept times
- `calculate_ball_travel_times_numba()`: Ball travel times
- `calculate_probabilities_numba()`: Control probabilities

### Model Configuration
`SpearmanConfig` allows customization:
- `use_numba`: Toggle Numba acceleration (defaults to True if available)
- Grid resolution via `Pitch` configuration
- Physics parameters for different tactical scenarios

## Testing Philosophy

Tests verify:
1. **Correctness**: Numba and NumPy backends produce identical results
2. **Performance**: Numba provides expected speedup (see `test_performance_improvement`)
3. **Physics**: Realistic player movement and ball travel times
4. **Position-specific behavior**: Different physics for GK vs FW, etc.

## Common Patterns

### Creating Players
```python
# Method 1: Manual physics
player = Player(
    player_id="H1",
    name="Player Name",
    team="Home",
    position_type=Position.FW,
    jersey_number=10,
    physics=PlayerPhysics(max_speed=9.0, acceleration=4.5)
)

# Method 2: Position-based defaults
player = Player(
    player_id="H1",
    name="Player Name",
    team="Home",
    position_type=Position.FW,
    jersey_number=10,
    physics=PlayerPhysics.for_position(Position.FW)
)

# Create state snapshot
state = player.create_state(position=Point(10, 5), velocity=Point(2, -1))
```

### Running Calculations
```python
from pitch_control.models import SpearmanModel, SpearmanConfig
from pitch_control.core import Point

# Default configuration
model = SpearmanModel()

# Custom configuration
config = SpearmanConfig(
    use_numba=True,
    sigma=0.45,
    lambda_att=4.3,
    average_ball_speed=15.0
)
model = SpearmanModel(config=config)

# Calculate
result = model.calculate(player_states, ball_position=Point(0, 0))

# Access results
print(f"Calculation time: {result.calculation_time:.3f}s")
print(f"Home control: {result.get_team_control_percentage('Home'):.1f}%")
print(f"Numba used: {result.metadata['use_numba']}")
```

## Performance Expectations

On Apple M3 (16 GB RAM) with default grid (105x68):
- 22 players: ~0.4-1 ms with Numba, ~10-12 ms with NumPy
- First run: 100+ ms (Numba compilation overhead)
- Subsequent runs: <1 ms typical

Performance scales roughly linearly with number of players and grid resolution.

## Coordinate System

- Origin (0, 0) at pitch center
- Standard pitch: 105m x 68m
- Home team typically on left (negative x)
- Away team typically on right (positive x)
- Coordinates in meters

## Future Extensions

When adding new models:
1. Inherit from `OptimizedPitchControlModel` in `models/base.py`
2. Define model-specific config inheriting from `ModelConfig`
3. Implement `calculate()` method returning `PitchControlResult`
4. Add corresponding tests in `tests/`
5. Update `models/__init__.py` exports
