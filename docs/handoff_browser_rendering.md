# Handoff: should interactive rendering move to a browser tool?

**Status: not started -- an open question, not a decided plan.** Raised at
the end of a session that did a lot of *other* work (see "Other things this
session did" at the bottom for pointers, since none of it is directly
related to this question). This doc exists so a future session can pick up
the *rendering* question specifically, cold.

## The question

This project currently has two rendering paths, both real and working:

- `pitch_control/render/video.py`: draws frames with OpenCV, pipes raw
  frames to an `ffmpeg` subprocess (`libx264`) to produce an MP4. Used for
  batch/offline rendering of a whole clip (`render_match_video`,
  `examples/run_cv_pipeline.py`, `examples/render_match.py`).
- `pitch_control/render/live.py`: a **pygame** interactive player
  (`MatchPlayer`) -- a real desktop window with play/pause, scrubbing,
  player-dragging to edit positions live, a control-% HUD, velocity
  readout, hover-inspect, etc. (`examples/play_match.py`,
  `examples/run_live_pipeline.py`).

Both share the same backend-agnostic compute path
(`pitch_control/render/scene.py`/`draw.py` -- `render_frame()` composes a
plain RGB array; video.py hands that to ffmpeg, live.py blits it into a
pygame surface and draws its own HUD on top). This is good, real
architecture -- neither path duplicates the actual rendering logic.

**The question raised (not answered) this session**: should the
*interactive* path (currently pygame) instead be a browser-based tool
(Canvas/WebGL frontend, some kind of local server), the way closer
competitors in this space (e.g. Second Spectrum-style sports-analytics
products) typically do it?

## What's known so far (this session's quick take, not a researched answer)

- Most production CV tools split the same way this project already does:
  **batch/offline output** is almost universally cv2-draw + ffmpeg-encode
  (or PyAV, or `imageio` for lighter use) -- this project's `video.py` is
  already the standard pattern, not an outlier. **Interactive review**
  is where tools diverge: desktop apps use pygame/Qt/similar; web-based
  analytics products render client-side (Canvas/WebGL) and export via the
  browser's `MediaRecorder` API or server-side headless-browser capture.
- This project's actual workflow today is `uv sync && uv run python
  examples/...` -- a single Python process, no build step, no server. A
  browser tool would introduce a genuinely new stack (JS/frontend tooling,
  either a local dev server or a headless-browser capture path) for what is
  currently a python-only research/analysis library.
- **Quick recommendation, not a final decision**: lean against moving the
  *interactive* path to a browser tool *for the current use case*
  (a researcher running local scripts). The case for it is real but
  conditional: it would pay off if the actual goal is a shareable/deployed
  product (send a teammate a link, no python env needed to view a replay)
  rather than a local analysis tool -- that's the question a future session
  should actually settle first, before picking an implementation.

## What a future session should actually do first

**Don't start building a browser renderer without first answering**: what's
the actual use case driving this? Concretely:
- Is this about *sharing* a rendered replay/analysis with someone who
  doesn't have this repo set up (favors browser)?
- Is this about *editing/scrubbing ergonomics* specifically -- i.e. is
  pygame's interaction model (drag-to-edit, scrub bar, keyboard shortcuts)
  actually lacking something a browser UI would do better? (If so, what,
  specifically -- this wasn't identified this session, just speculated
  about in the abstract.)
- Is this about wanting richer UI/styling than pygame's immediate-mode
  drawing conveniently supports?

If the answer turns out to be "not really, pygame is fine for local use,"
this whole thread may just close as "not worth it" -- that's a legitimate
outcome, not a failure to find an answer.

## If it does turn out to be worth pursuing

Rough shape, not a commitment:
- A **local server** (e.g. FastAPI) serving already-computed `BatchArrays`
  (positions/velocities/control surfaces) as JSON or a binary frame format
  to a **Canvas or WebGL frontend** is the natural architecture -- compute
  stays in Python (reuse the existing `SpearmanModel`/`pitch_control.cv`
  pipeline unchanged), only the *rendering* moves to the browser. Porting
  the actual pitch-control computation to run client-side (JS/WASM) would
  be a much bigger, probably-not-worth-it undertaking -- don't conflate
  "render in a browser" with "compute in a browser."
- This session has access to an artifact/dataviz tool (the `Artifact`
  publishing capability) that could prototype a cheap, throwaway
  Canvas-based mockup of a single rendered frame or a short clip *before*
  committing to a real build, to sanity-check the interaction/visual
  feasibility question. Worth doing that first if this thread gets picked
  up, rather than jumping straight to a real server+frontend build.
- Don't rip out `render/live.py` preemptively -- it's real, tested, and
  serves the current local-analysis workflow. Any browser tool should be
  additive (a new option) until there's a concrete reason to deprecate the
  pygame path.

## Reusable context

- `pitch_control/render/scene.py`/`draw.py`: the shared, backend-agnostic
  compose-a-frame logic both existing renderers already build on -- reuse
  for a browser path too (e.g. serve its output as an image/frame stream)
  rather than reimplementing pitch/player drawing a third time.
- `pitch_control/cv/live.py::LiveMatchPipeline`: the existing streaming
  pipeline (frame-by-frame, event-driven recalibration) -- if a browser
  tool needs *live* (not just replay) rendering, this is what it would sit
  on top of.
- `examples/render_demo_gif.py` (new this session): shows the pattern for
  driving `MatchPlayer` headlessly, useful reference for understanding
  exactly what `render_frame()`/`_draw_hud()` currently produce per frame.

## Other things this session did (unrelated to this question, context only)

Merged the calibration-robustness pipeline to `main`, extracted PnLCalib's
own line-detection model as a fast constraint source
(`pitch_control/cv/pnlcalib_lines.py`), found and fixed a real latency
bottleneck (a persistent PnLCalib worker, `pitch_control/cv/
pnlcalib_worker.py`, ~3-9x faster warm calls), and tried + ruled out CoreML
conversion for PnLCalib (architectural blocker, see
`docs/handoff_faster_homography.md`). None of this touches rendering --
see that doc and `docs/handoff_calibration_robustness_pipeline.md` if
picking up calibration/latency work instead of this rendering question.
