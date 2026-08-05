# Handoff: making pitch-keypoint calibration faster without giving up accuracy

**Status: not started. This is a fresh investigation, seeded by a prior
session's benchmarking work.** Read `docs/handoff_homography_calibration.md`
in full first -- it's the complete history of how the current system was
built and validated, and this doc assumes that context.

## Where things stand

`pitch_control/cv/pnlcalib.py`'s `calibrate_with_pnlcalib()` is the current,
real, validated calibration path: it shells out to PnLCalib (external,
GPL-2.0, isolated in `third_party/PnLCalib/` with its own venv, never
imported into this project's own source) and returns this project's own
`Homography`. It is genuinely accurate -- validated against two different
SoccerNet sequences, correctly resolves ambiguities (e.g. distinguishing a
penalty-box edge from the pitch's halfway line, which look collinear from
some camera angles) that a hand-built classical-CV approach could not, no
matter how much manual tuning it got.

The problem: **it is slow**. Measured directly on the dev machine (M-series
Mac, no CUDA, MPS available):

| | latency (warm, per frame) |
|---|---|
| PnLCalib (2x HRNet-w48 backbones) | 693ms (MPS) / 2404ms (CPU) |
| Roboflow YOLOv8-Pose (32 fixed keypoints) | 104ms (MPS) / 382ms (CPU) |
| This project's own player detector (RF-DETR-nano) | 67ms |

PnLCalib's cost is architectural, not incidental: it runs two full
resolution-preserving HRNet-w48 backbones (one for keypoint heatmaps, one
for line heatmaps) because sub-pixel line-extremity localization is
necessary -- a few pixels of error near the far/compressed part of a frame
becomes *metres* of real-world error under perspective foreshortening (this
was directly observed this session: a hand-measured penalty-box far corner
came out multiple metres wrong from a few pixels of detection noise). This
precision requirement is genuinely why the network can't just be "made
smaller" without a real accuracy cost -- the faster candidate tried
(YOLOv8-Pose) confirmed this directly: 6.3-6.5x faster, but 10-20x *worse*
localization (SNGS-001: 13.99m +/- 0.43m vs. true 9.15m; SNGS-078: 1.2-2.0m
mean reprojection error vs. PnLCalib's 0.117m). Not a viable drop-in
replacement as tested.

This is currently a non-problem *in scope*: this project's actual use case
is calibrating once per static-camera clip, not per frame, so even 2.4s/call
is a non-issue as things stand. The reason to still chase a faster system:
per the original `/goal` framing this session worked under, the *next*
phase (not yet started) is change-detection-triggered recalibration for
multi-shot broadcast footage -- and a faster calibrator makes that phase
meaningfully easier/cheaper even with good change-detection gating it,
since the cost of a triggered re-calibration still matters (e.g. you don't
want a several-second stall every time the broadcast cuts to a new camera).

## What's already been tried or investigated (don't redo)

1. **A lighter model (Roboflow YOLOv8-Pose)** -- benchmarked directly, see
   above and `docs/handoff_homography_calibration.md` round 6. Faster, but
   its fixed 32-keypoint plain-coordinate-regression output (no heatmap/
   sub-pixel refinement stage) is measurably too imprecise for a
   competitive homography fit via naive point correspondence.
   **Unexplored angle worth revisiting**: the benchmarking agent's own
   verdict was that this model's output *could* be viable as a fast
   first-pass input into this project's own `Homography.from_constraints`
   (the generalized points/lines/circles joint solver already built and
   tested in `pitch_control/cv/homography.py`) rather than a naive
   `cv2.findHomography` point fit -- treating its 32 keypoints as
   *approximate* seeds/anchors with appropriately low weight, or combining
   it with a cheap local refinement pass, rather than trusting its raw
   coordinates directly. This was flagged, not built. Real engineering, not
   a trivial swap -- worth scoping carefully before starting.

2. **ONNX export of PnLCalib**, to get its GPL-2.0 code path down to a
   one-time offline conversion with `onnxruntime`-only inference afterward
   (removing `torch`/PnLCalib-source from the ongoing runtime path
   entirely, not just isolating it). Attempted; the agent doing it
   explicitly declined the step that required porting PnLCalib's
   heatmap-decoding post-processing logic into new files, judging that to
   be a real GPL-2.0 derivative-work gray area needing an actual decision,
   not something to guess at unilaterally. **This is a genuine, unresolved
   open question** -- someone (the user, or with actual legal input) needs
   to decide whether porting that specific post-processing logic is
   acceptable before an agent attempts it again. Note: ONNX export doesn't
   directly address the *speed* problem either (the model architecture is
   unchanged, `onnxruntime` vs `torch` inference speed for the same HRNet-w48
   weights is unlikely to differ by more than maybe 1.2-1.5x) -- its value
   is licensing cleanliness, not latency, and shouldn't be conflated with
   the "make it faster" goal.

3. **Literature search (2026-current)** for faster comparably-accurate
   models:
   - **TacticalCalib** (Fan et al., WACV 2026) -- claims *better* accuracy
     than PnLCalib (state-of-the-art on SoccerNet-2023 + WorldCup2014 by
     Jaccard Index), with an architecture specifically built around
     occlusion-robust sub-pixel keypoint refinement. **No public code found**
     at time of this session -- worth checking again, code sometimes
     follows a paper's acceptance with a delay. If it's fast *and* accurate,
     it may simply obsolete this whole investigation.
   - **GloFANet** (2025, IEEE) -- reports 85.86% mAP on soccer field
     keypoints, but no inference-speed numbers were found in this session's
     search, and its stated focus is data-efficiency (training on less
     labeled data), not speed. Worth a deeper look (read the actual paper,
     not just search snippets) if pursuing this.
   - No other lighter-weight, comparably-accurate, *and available* option
     was found. This doesn't mean one doesn't exist -- the search was not
     exhaustive.

## Promising directions not yet tried at all

- **Model distillation**: train a smaller student network (e.g. HRNet-w18,
  or a MobileNet/ResNet18-based heatmap head) on PnLCalib's own outputs as
  pseudo-labels, or directly on the public SoccerNet-Calibration dataset
  PnLCalib itself trains on. This is the standard approach for "I have an
  accurate-but-slow model and want a fast one with similar accuracy" and
  wasn't attempted this session at all (out of scope for a single session,
  but the most principled path if serious speed is needed).
- **Reduced input resolution**: PnLCalib resizes to 960px wide before
  inference (check `third_party/PnLCalib/inference.py`'s `transform2` for
  the exact pipeline). Whether accuracy degrades gracefully or catastrophically
  at e.g. 640px or 480px was never tested -- a single afternoon's experiment
  could tell you if there's a free lunch here (lower resolution -> proportionally
  cheaper HRNet forward pass) before investing in anything heavier.
- **Quantization** (INT8 post-training quantization via `onnxruntime`'s own
  quantization tools) of the *existing* PnLCalib weights, once exported.
  Distinct from the ONNX-export blocker above in one important way: pure
  quantization of an already-exported model's *weights* doesn't require
  porting or reproducing any of PnLCalib's own *logic* (the heatmap decode
  step that was the actual sticking point) -- it's a mechanical
  transformation of numeric weights. Worth explicitly re-litigating whether
  this sidesteps the earlier GPL concern, since it's a meaningfully
  different operation than what was declined.
- **Avoid the need for speed at all via change detection** (the
  originally-scoped "next phase" this session deliberately deferred): if a
  static/PTZ camera only needs *occasional* recalibration (on a detected
  shot cut, per `docs/handoff_homography_calibration.md`'s discussion of
  PySceneDetect + BroadTrack-style tripod-constrained tracking), then
  PnLCalib's actual cost only needs to be "affordable for one call every
  few seconds/minutes of a broadcast," which it already easily is. This
  reframes "make the model faster" as possibly unnecessary if the *trigger*
  system does its job well -- worth deciding whether this whole
  faster-model investigation is even the right next step, versus building
  the trigger system first and re-evaluating whether speed is still a
  problem once per-frame cost is no longer the relevant number.

## Constraints to carry forward

- Same GPL-2.0/AGPL-3.0 isolation discipline as established: any new
  external model gets `third_party/<name>/`, own venv, gitignored, never
  imported into `pitch_control/`, never added to this project's own
  `pyproject.toml`/`uv.lock`. See `pitch_control/cv/pnlcalib.py`'s module
  docstring and `docs/handoff_homography_calibration.md` round 6 for the
  established pattern and reasoning.
- Validate against the same reference numbers used throughout this
  investigation, not just "it runs": SNGS-001 centre-circle arc distance
  should land near 9.15-9.23m from centre (true radius 9.15m); SNGS-078's
  visible goalkeeper should map near the goal mouth, not somewhere
  physically implausible. Render and actually look at overlay images before
  trusting a number -- this session caught more than one case where a
  reported-good number came from a subtly broken fit that only a rendered
  image revealed.
- Background agents in this environment have stalled/failed mid-task
  multiple times this session (a stream/process issue, not a task-quality
  issue) -- if delegating this work to a subagent, check actual repo state
  after a stall before assuming nothing happened; several stalls this
  session left substantial real progress behind that was worth resuming
  rather than restarting from scratch.
