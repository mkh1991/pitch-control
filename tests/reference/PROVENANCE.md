# Vendored reference: LaurieOnTracking

These files are the **golden oracle** for verifying `pitch_control`'s Spearman
implementation against the original. They are used only by the verification
test suite (`tests/verification/`) and are **not** imported by the library.

## Source

- Repo: https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking
- Author: Laurie Shaw (@EightyFivePoint)
- License: MIT (see `LICENSE` in this directory)
- Pinned commit: `7ed3ff857940d3f4611be55f3c08c79525c32171` (master @ 2026-08-01)

## Files

| File                      | Role in verification                                          |
| ------------------------- | ------------------------------------------------------------- |
| `Metrica_PitchControl.py` | The reference model: `calculate_pitch_control_at_target`, the `player` class, `default_model_params`. This is what we diff against. |
| `Metrica_IO.py`           | Metrica CSV loading + coordinate conversion (end-to-end fixtures). |
| `Metrica_Velocities.py`   | Savitzky-Golay velocity smoothing (matches how Laurie derives player velocities). |

## Do not edit

Treat these as read-only. To update the oracle, re-download at a new pinned
commit and update the SHA above so the comparison stays reproducible.

## Key reference facts pinned from this source (used by Stage 1)

Read directly from `Metrica_PitchControl.py` at the pinned SHA — these corrected
two assumptions from the planning sketch:

1. **Goalkeeper lambda is asymmetric.** `player.lambda_att` is always
   `lambda_att` (even for a GK); only `player.lambda_def` becomes `lambda_gk`
   for a GK. So an attacking-side GK uses the normal attacking rate; only a
   *defending* GK gets the goalkeeper boost.
2. **Ball travel time is not folded into `time_to_intercept`.** The integration
   clock starts at `ball_travel_time - int_dt` and steps by `int_dt`; the
   interception logistic is `f(T - tti)` with `tti` the pure player arrival
   time. Our exact path must replicate this rather than pre-adding ball time.
3. **Short-circuit vetoes** (`time_to_control_att/def`) and the
   far-player filter (`tti - tau_min >= time_to_control`) must be replicated for
   end-to-end tolerances to close.
