# Handoff: video → tracking dataset (object detection stage)

**Goal.** Turn ordinary match video into the input this library already consumes,
so pitch control (and the interactive player/renderer) works on any footage, not
just Metrica. This doc focuses on the **object-detection stage** and the models to
use, but frames it in the full pipeline and the data contract so the piece drops
into place.

> Knowledge cutoff for these recommendations is early 2026. Version numbers move
> fast — re-check the latest release of each model before committing.

---

## The contract you're producing

Everything downstream in this repo consumes a single structure,
`pitch_control.data.metrica_match.BatchArrays`, in **pitch metres, centre origin**:

| field | shape | meaning | from CV |
|---|---|---|---|
| `positions` | (F, P, 2) | player x,y in metres | detect → track → homography |
| `velocities` | (F, P, 2) | m/s | finite-diff of tracks + Savitzky-Golay |
| `team_ids` | (F, P) | 0=home,1=away,-1=absent | team classification of each track |
| `is_gk` | (F, P) | goalkeeper flag | heuristic (deepest field player) or class |
| `ball` | (F, 2) | ball x,y in metres | ball detection/tracking → homography |
| `possession` | (F,) | 0/1/-1 | nearest player to ball, or a possession model |
| `jersey_numbers` | (P,) | shirt number | OCR (optional) or just track-id labels |
| `times`,`periods`,`home_score`,`away_score` | (F,) | clock/score | video timecode; score is manual/OCR |

**So the CV job is: produce a `VideoMatch` class with a `to_batch_arrays()` that
mirrors `MetricaMatch.to_batch_arrays()`.** Once it emits `BatchArrays`, the
verified model, batched kernels, video renderer, and live player all work
unchanged. That's the whole integration surface — keep it as the north star.

The pipeline is a one-time **offline** pass over the video (produce tracks →
`BatchArrays`), so favour accuracy over real-time. Real-time is the *player's*
job, and it's already solved (streams at ~200fps).

---

## Pipeline stages (detection stage in bold)

1. **Decode video** → frames (`pyav`/`decord`/OpenCV).
2. **Detect players, referees, ball per frame.**  ← this handoff
3. **Track** detections → consistent IDs → per-track trajectories.
4. **Assign teams** to each track.
5. **Pitch registration** (pixels → metres homography).
6. **Ball trajectory** (usually a separate small-object model).
7. **Velocities** (finite diff + Savitzky-Golay — reuse `_calc_velocities` logic).
8. **Assemble `BatchArrays`** → done.

---

## Detection models — recommendation

For a **laptop (esp. Apple Silicon)**, "SOTA that's sufficient" means a strong
real-time detector fine-tuned on soccer, not the absolute top of a leaderboard.
Players are easy; the **ball is the hard part** and usually needs its own path.

### Players + referees (easy, pick one)
- **Ultralytics YOLO11 (m or l), or YOLO12** — the pragmatic default. Trivial to
  fine-tune, great tooling, exports to **CoreML/MPS** for fast on-Mac inference,
  and `model.track()` gives you tracking for free (stage 3). A fine-tuned `m` is
  more than enough for 22 players + refs.
- **RF-DETR (Roboflow)** — transformer real-time detector, strong accuracy,
  laptop-friendly, easy fine-tune. Good alternative if you want DETR-style.
- **RT-DETRv2** — another solid real-time DETR.

**Recommendation: fine-tune YOLO11m** (or RF-DETR base) on a soccer dataset. On an
M-series Mac, run via PyTorch **MPS** or export to **CoreML**. Since the pass is
offline, you can even use `l`/`x` for extra accuracy.

### Ball (the crux — treat separately)
The ball is ~5–15px, fast, motion-blurred, and occluded, so a general detector
misses it. Options, roughly in order of effort/robustness:
- **SAHI (Slicing Aided Hyper Inference)** over your YOLO detector — tiles the
  frame so small objects survive. Cheapest win; try first.
- **A dedicated ball model** — a separate YOLO trained *only* on the ball with
  heavy small-object augmentation.
- **TrackNet-style heatmap model** (TrackNetV2/V3) — purpose-built for tiny fast
  sports balls (shuttlecock/tennis/soccer); predicts a heatmap per frame and
  handles motion blur/occlusion via temporal context. Most robust, more setup.
- **Fallback:** if ball detection is flaky, the *fast* pitch-control model ignores
  the ball entirely, and possession can come from "nearest player + motion." You
  only strictly need the ball for the **exact** model's travel time and for a
  clean possession signal. Ship players-first, add ball later.

### Team assignment (needed for `team_ids`, not detection per se)
Crop each player box → embed with **CLIP/SigLIP** → reduce (UMAP) → **KMeans(k=2)**.
Kit colour clustering also works but is brittle to lighting; embeddings are more
robust. Referees and keepers fall out as outliers / small clusters. GK: the field
player nearest each goal line, or a dedicated class.

### Tracking
**BoT-SORT** (with ReID) or **ByteTrack** — both built into Ultralytics
`model.track(...)`. BoT-SORT+ReID is more robust to the occlusions you get when
players cluster. Output: stable per-player IDs → trajectories → velocities.

### Pitch registration (pixels → metres)
The other genuinely hard part. Two regimes:
- **Fixed tactical/wide camera (recommended start):** calibrate the homography
  **once** (click ≥4 known pitch points, or a keypoint model on frame 1). Then
  every frame maps with one matrix. Vastly simpler — **start here.**
- **Broadcast (moving/cutting camera):** needs **per-frame** pitch keypoint/line
  detection + homography. See TVCalib, PnLCalib, "No Bells Just Whistles" (2024),
  or Roboflow's pitch-keypoints model. Defer until fixed-cam works end to end.

---

## Fastest path to a prototype

Lean on **Roboflow's `sports` repo** (github.com/roboflow/sports) — it implements
almost exactly this pipeline for soccer: player detection (fine-tuned YOLO), team
classification (SigLIP + UMAP + KMeans), ball detection, and pitch-keypoint
homography for a radar view. Plus **`supervision`** for detection/tracking/annotate
utilities. Reproduce their radar (players in pitch coords), then adapt the output
into our `BatchArrays` instead of their visualization.

**Datasets for fine-tune + eval:** **SoccerNet** (tracking, calibration, re-id,
ball challenges) and Roboflow's football datasets.

---

## Suggested milestones (a self-contained CV session)

1. Decode a test clip; stand up a `VideoMatch` skeleton with a stubbed
   `to_batch_arrays()` returning a couple of hand-placed frames → confirm it plays
   in our existing player. (Proves the contract before any ML.)
2. Player+ref detection (fine-tuned YOLO11m) → boxes per frame.
3. BoT-SORT tracking → stable IDs → trajectories.
4. Team assignment (SigLIP+KMeans) → `team_ids`; GK heuristic.
5. Fixed-camera homography → pixels→metres → fill `positions`.
6. Velocities (reuse the Savitzky-Golay logic in `metrica_match._calc_velocities`).
7. Ball: SAHI first, then dedicated/TrackNet if needed → `ball` + possession.
8. Emit real `BatchArrays`; run the verified model + player on live footage.
9. (Later) broadcast-camera per-frame registration; jersey-number OCR.

## Risks / gotchas
- **Ball detection** is the #1 risk — plan the fallback (players-first, exact model
  optional).
- **ID switches** when players overlap → use BoT-SORT+ReID; smooth/interpolate.
- **Homography drift** on moving cameras → start fixed-cam.
- **Team confusion** on similar kits / lighting → SigLIP embeddings > colour hist.
- **Jersey numbers**: from video you have track IDs, not shirt numbers. Either OCR
  the numbers (hard at broadcast resolution) or relabel `jersey_numbers` with
  track IDs — the renderer only uses them as labels.
- **Coordinate conventions**: match our centre-origin metres and single playing
  direction (`metrica_match` flips the second half); get axes right early.

## Why this is low-integration-risk
The model/render/player stack is fully decoupled from data via `BatchArrays`. This
CV pipeline is a new *producer* of that structure — nothing downstream changes.
`MetricaMatch.to_batch_arrays()` is the reference implementation to mirror.
