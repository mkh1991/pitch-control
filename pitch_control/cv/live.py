"""Live/streaming variant of the CV pipeline: process one frame at a time.

The offline pipeline (``pipeline.py``) assumes the whole clip is already
decoded -- in particular, team clustering runs once across every track in
the entire clip. A live feed doesn't have "the whole clip" yet, so three
things change shape here (everything else -- detection, tracking, homography
-- is already per-frame and reused as-is):

1. **Team assignment: bootstrap, then freeze.** Accumulate torso-crop
   embeddings for the first ``team_bootstrap_frames`` frames, run
   ``KMeans(k=2)`` once (same as the offline path), then freeze the two
   cluster centroids. Every track after that point (including one that
   wasn't visible during bootstrap -- entering the frame late, a
   substitution) is assigned by nearest centroid instead of re-clustering.
2. **Velocity smoothing is inherently causal.** This is exactly what
   ``kalman.py``'s ``TrackVelocityEstimator`` already is -- ``velocity.py``
   loops it over a known frame list; this module calls the identical
   ``.update()`` once per frame instead. Same estimator either way.
3. **No fixed frame range for ``BatchArrays``.** Instead of building one
   ``VideoMatch`` over N known frames, ``LiveMatchPipeline`` keeps a rolling
   buffer of recent ``TrackedFrame``s and can emit a ``BatchArrays`` window
   from it on demand via :meth:`recent_batch`.

Goalkeeper flagging runs continuously off a running per-track mean (cheap:
O(tracks) per frame) rather than the offline path's one-shot mean over the
whole clip, so it converges as more frames accumulate rather than being
computed once at the end.
"""

import concurrent.futures
import os
import tempfile
from collections import defaultdict, deque
from typing import Any, DefaultDict, Deque, Dict, List, Optional, Tuple

import numpy as np
import supervision as sv

import cv2

from ..data.metrica_match import BatchArrays
from ..data.video_match import TrackedFrame, TrackedPlayer, VideoMatch
from .config import VideoMatchConfig
from .detect import BALL_CLASS_ID, REFEREE_CLASS_ID, detect
from .homography import (
    Homography,
    PointConstraint,
    foot_point,
    is_plausible_homography,
)
from .kalman import TrackVelocityEstimator
from .pitch_keypoints import constraints_from_detections
from .pnlcalib_worker import PnLCalibWorker
from .scene_change import DEFAULT_CHANGE_THRESHOLD, SceneChangeDetector
from .team import TeamEmbedder, torso_crop
from .track import build_tracker


def _pnlcalib_probe_points(image_shape: Tuple[int, int]) -> np.ndarray:
    """A generic 3x3 grid of pixel points, inset 15% from the image edges,
    used only to sanity-check a PnLCalib-produced homography against
    ``is_plausible_homography``'s extent/jump checks.

    Unlike the RF-DETR fast path (which validates against the *real*
    detected keypoints that determined its fit), PnLCalib's subprocess I/O
    contract (``dump_params.py``'s JSON output, see ``pnlcalib.py``) only
    returns the final projection matrix, not which keypoints it used
    internally -- extending that contract was out of scope for wiring in
    the fallback path itself. Insetting 15% avoids ``is_plausible_
    homography``'s own documented image-corner pitfall (a broadcast
    camera's outer edges are disproportionately likely to be crowd/stands,
    not ground plane -- see that function's docstring)."""
    height, width = image_shape[:2]
    xs = np.linspace(0.15 * width, 0.85 * width, 3)
    ys = np.linspace(0.15 * height, 0.85 * height, 3)
    return np.array([(x, y) for y in ys for x in xs])


class LiveMatchPipeline:
    """Streaming detect -> track -> team -> homography -> velocity pipeline.

    Call :meth:`process_frame` once per incoming frame, in order. Each call
    returns that frame's :class:`TrackedFrame` and also appends it to an
    internal rolling buffer (see :meth:`recent_batch`).

    **Homography**: seeded once from ``config.homography_points`` (same as
    the offline pipeline), then optionally kept fresh via re-calibration if
    ``keypoint_detector`` is given -- a fixed/near-static camera can still
    pan/zoom slowly over a long-running stream, unlike the offline
    pipeline's single short clip (see ``docs/handoff_simpler_homography.md``
    for where ``keypoint_detector`` -- e.g.
    ``pitch_control.cv.calibrate_with_rfdetr.RFDETRKeypointDetector`` --
    comes from). Re-calibration is triggered two ways, either sufficient on
    its own (an OR, not an AND -- see ``docs/handoff_calibration_
    robustness_pipeline.md``'s DAG):

    1. **Event-driven** (``change_detection_threshold``, on by default; or
       ``expected_drift_m`` to specify the same value in real metres of
       homography drift instead of an arbitrary pixel-intensity unit --
       see ``scene_change.py``'s calibration table -- mutually exclusive
       with an explicitly-passed ``change_detection_threshold``):
       ``scene_change.py``'s ``SceneChangeDetector`` runs on *every* frame
       (~1.5ms, cheap enough not to matter) and only triggers the actual
       ~52-102ms RF-DETR forward pass when the frame has drifted enough
       from the last-triggered reference to likely be worth re-checking --
       this is what makes recalibration responsive to a real camera pan
       (which drifts continuously, not in discrete jumps) without paying
       RF-DETR's cost every single frame. Pass ``change_detection_
       threshold=None`` to disable.
    2. **Periodic backstop** (``recalibrate_every_n_frames``, off by
       default): fires regardless of the event-driven check, so a stream
       still gets refreshed periodically even if the change detector's
       pixel-based signal somehow misses something (e.g. genuine drift
       that doesn't show up much in raw pixel intensity).

    A full keypoint-detection forward pass on every single frame would be
    pure waste for something that only needs to track drift, not react
    frame-to-frame -- hence both triggers being cheap/conditional rather
    than unconditional. Any re-calibration attempt that fails outright (too
    few confident keypoints -- heavy occlusion, a replay graphic) or throws
    is silently discarded and the previous, known-good homography is kept
    -- this must never crash the live pipeline or accept a wild jump on one
    bad frame.

    **PnLCalib fallback**: when the fast RF-DETR path fails outright or its
    result fails :func:`~pitch_control.cv.homography.is_plausible_homography`,
    and ``pnlcalib_dir`` is given, a slower-but-more-sophisticated PnLCalib
    calibration runs in a background thread instead -- genuinely async,
    since PnLCalib's own two-HRNet-w48 inference cost (~0.8-2.9s/frame, see
    ``third_party/PnLCalib/profile_steps.py``) would otherwise stall
    ``process_frame`` for multiple frames' worth of real time (see
    ``docs/handoff_calibration_robustness_pipeline.md``). At most one
    PnLCalib job runs at a time; its result is picked up and validated (same
    plausibility gate, against a generic probe grid rather than real
    detected keypoints -- see ``_pnlcalib_probe_points``) on a later
    recalibration tick, whenever it's ready. Until then, ``self.homog``
    keeps serving the last known-good fit -- this fallback never blocks or
    degrades the live loop, only potentially improves a future frame's
    calibration.

    The actual calibration runs through a **persistent worker**
    (:class:`~pitch_control.cv.pnlcalib_worker.PnLCalibWorker`), not a fresh
    subprocess per call -- a real, measured ~2.9x (CPU) / ~9.2x (MPS) per-call
    speedup on repeat calls, since the one-shot path's dominant cost is
    reloading ~530MB of weights from disk every time (see
    ``docs/handoff_faster_homography.md``). One worker process is started
    lazily on first use and lives for the pipeline's lifetime; call
    :meth:`close` when done with the pipeline to shut it down explicitly
    (it also cleans up best-effort on GC, but explicit cleanup is
    preferred for a long-lived subprocess).
    """

    def __init__(
        self,
        config: VideoMatchConfig,
        detector_model: Any,
        frame_rate: float = 25.0,
        team_bootstrap_frames: int = 125,
        buffer_size: int = 2500,
        embedder: Optional[TeamEmbedder] = None,
        keypoint_detector: Optional[Any] = None,
        recalibrate_every_n_frames: Optional[int] = None,
        calibration_confidence: float = 0.3,
        calibration_flip_x: bool = False,
        calibration_flip_y: bool = False,
        pnlcalib_dir: Optional[str] = None,
        pnlcalib_device: str = "cpu",
        pnlcalib_flip_x: bool = False,
        change_detection_threshold: Optional[float] = DEFAULT_CHANGE_THRESHOLD,
        expected_drift_m: Optional[float] = None,
    ):
        self.config = config
        self.model = detector_model
        self.frame_rate = frame_rate
        self.homog = Homography.from_config(config)
        self.tracker = build_tracker(config, frame_rate=frame_rate)
        self.embedder = embedder or TeamEmbedder()
        self.velocity_estimator = TrackVelocityEstimator(
            config.occlusion_gap_frames,
            config.max_player_speed,
            process_noise=config.kalman_process_noise,
            measurement_noise=config.kalman_measurement_noise,
        )

        self.keypoint_detector = keypoint_detector
        self.recalibrate_every_n_frames = recalibrate_every_n_frames
        self.calibration_confidence = calibration_confidence
        self.calibration_flip_x = calibration_flip_x
        self.calibration_flip_y = calibration_flip_y
        self._calibration_frame_count = 0
        self.last_calibration_frame_id: Optional[int] = None
        # change_detection_threshold=None disables event-driven triggering
        # entirely (pure periodic cadence, the old behaviour); only
        # meaningful when a keypoint detector is actually configured, so
        # don't bother instantiating it otherwise. expected_drift_m is an
        # alternative way to specify the same underlying value in metres
        # (via SceneChangeDetector's own calibrated conversion) instead of
        # an arbitrary pixel-intensity unit -- mutually exclusive with an
        # explicitly-passed change_detection_threshold (leaving the latter
        # at its default is fine, that's the "didn't ask for pixel-score
        # control" case).
        if expected_drift_m is not None and change_detection_threshold != DEFAULT_CHANGE_THRESHOLD:
            raise ValueError(
                "pass at most one of change_detection_threshold, expected_drift_m -- not both"
            )
        self._scene_change_detector: Optional[SceneChangeDetector] = None
        if keypoint_detector is not None:
            if expected_drift_m is not None:
                self._scene_change_detector = SceneChangeDetector(expected_drift_m=expected_drift_m)
            elif change_detection_threshold is not None:
                self._scene_change_detector = SceneChangeDetector(threshold=change_detection_threshold)

        self.pnlcalib_dir = pnlcalib_dir
        self.pnlcalib_device = pnlcalib_device
        self.pnlcalib_flip_x = pnlcalib_flip_x
        self._pnlcalib_executor: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1)
            if pnlcalib_dir is not None
            else None
        )
        # Lazily started by PnLCalibWorker itself on first .calibrate() call
        # (inside the background thread, not here) -- constructing it here
        # just records the config; no subprocess exists yet.
        self._pnlcalib_worker: Optional[PnLCalibWorker] = (
            PnLCalibWorker(pnlcalib_dir=pnlcalib_dir, device=pnlcalib_device)
            if pnlcalib_dir is not None
            else None
        )
        self._pnlcalib_future: Optional[concurrent.futures.Future] = None
        self._pnlcalib_image_shape: Optional[Tuple[int, int]] = None

        self._detection_frame_count = 0
        self._last_detections: Optional[sv.Detections] = None

        self.team_bootstrap_frames = team_bootstrap_frames
        self._frames_seen = 0
        self._teams_frozen = False
        self._bootstrap_crops: DefaultDict[int, List[np.ndarray]] = defaultdict(list)
        self._team_centroids: Optional[np.ndarray] = None  # (2, D) once frozen
        self._team_by_track: Dict[int, int] = {}

        self._pitch_x_sum: DefaultDict[int, float] = defaultdict(float)
        self._pitch_x_count: DefaultDict[int, int] = defaultdict(int)
        self._goalkeepers: set = set()
        self._last_seen_frame: Dict[int, int] = {}

        self.buffer: Deque[TrackedFrame] = deque(maxlen=buffer_size)
        self.last_tracked: Optional[Any] = (
            None  # pixel-space sv.Detections from the most recent process_frame call
        )

    def _freeze_teams(self) -> None:
        from sklearn.cluster import KMeans  # type: ignore[import-untyped]

        track_embeddings = {}
        for tid, crops in self._bootstrap_crops.items():
            embeddings = self.embedder.embed(crops)
            if len(embeddings):
                track_embeddings[tid] = embeddings.mean(axis=0)

        if len(track_embeddings) < 2:
            return  # not enough tracks seen yet -- keep bootstrapping

        ids = list(track_embeddings)
        x = np.stack([track_embeddings[tid] for tid in ids])
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(x)
        self._team_centroids = km.cluster_centers_
        self._team_by_track.update(dict(zip(ids, (int(label) for label in km.labels_))))
        self._teams_frozen = True
        self._bootstrap_crops.clear()  # no longer needed once frozen

    def _assign_team(self, track_id: int, crop: np.ndarray) -> int:
        if track_id in self._team_by_track:
            return self._team_by_track[track_id]
        if not self._teams_frozen or self._team_centroids is None:
            return -1  # unresolved -- still bootstrapping
        embedding = self.embedder.embed([crop])
        if not len(embedding):
            return -1
        distances = np.linalg.norm(self._team_centroids - embedding[0], axis=1)
        team_id = int(np.argmin(distances))
        self._team_by_track[track_id] = team_id
        return team_id

    def _try_recalibrate(self, image_rgb: np.ndarray, frame_id: int) -> None:
        """Best-effort: on any failure, keep ``self.homog`` unchanged. See
        the class docstring for why this must never raise or accept a
        degenerate fit. Also polls for a completed background PnLCalib job
        (see :meth:`_poll_pnlcalib_fallback`) and, if the fast RF-DETR path
        below doesn't succeed, triggers a new one (see
        :meth:`_maybe_trigger_pnlcalib_fallback`) -- both no-ops when
        ``pnlcalib_dir`` wasn't configured."""
        self._poll_pnlcalib_fallback(frame_id)

        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        fast_path_succeeded = False
        try:
            detections = self.keypoint_detector.detect(
                image_bgr, confidence=self.calibration_confidence
            )
            constraints = constraints_from_detections(
                detections,
                flip_x=self.calibration_flip_x,
                flip_y=self.calibration_flip_y,
            )
            point_constraints = [c for c in constraints if isinstance(c, PointConstraint)]
            if len(point_constraints) < 4:
                pass  # not enough visible markings this frame -- fall through to fallback
            else:
                seeds = [(c.pixel_xy, c.pitch_xy) for c in point_constraints]
                # loss='huber'/f_scale=20.0: same robust-refit policy as
                # calibrate_with_rfdetr.py (see that module for the rationale --
                # this path was silently missing it, plain L2 by omission,
                # before this fix). constraints_from_detections' default
                # ransac_filter=True has already hard-excluded any point that
                # fails the metric consensus check by this point.
                new_homog = Homography.from_constraints(
                    constraints, seed_point_correspondences=seeds, loss="huber", f_scale=20.0
                )
                inlier_pixel_points = np.array([c.pixel_xy for c in point_constraints])
                if is_plausible_homography(
                    new_homog,
                    inlier_pixel_points,
                    pitch_dimensions=self.config.pitch_dimensions,
                    previous=self.homog,
                ):
                    self.homog = new_homog
                    self.last_calibration_frame_id = frame_id
                    fast_path_succeeded = True
        except Exception:
            pass  # keep current homography on any calibration failure

        if not fast_path_succeeded:
            self._maybe_trigger_pnlcalib_fallback(image_bgr)

    def _poll_pnlcalib_fallback(self, frame_id: int) -> None:
        """Non-blocking: if a background PnLCalib job (see
        :meth:`_maybe_trigger_pnlcalib_fallback`) has finished, validate its
        result and accept it if plausible. Always a no-op if no job is
        in flight -- cheap enough to call unconditionally at the top of
        every :meth:`_try_recalibrate` tick."""
        future = self._pnlcalib_future
        if future is None or not future.done():
            return
        self._pnlcalib_future = None
        try:
            new_homog = future.result()
        except Exception:
            return  # PnLCalib itself failed -- keep current homog, same as the fast path
        probe_points = _pnlcalib_probe_points(self._pnlcalib_image_shape)
        if is_plausible_homography(
            new_homog,
            probe_points,
            pitch_dimensions=self.config.pitch_dimensions,
            previous=self.homog,
        ):
            self.homog = new_homog
            self.last_calibration_frame_id = frame_id

    def _maybe_trigger_pnlcalib_fallback(self, image_bgr: np.ndarray) -> None:
        """Kicks off PnLCalib in the background -- never blocks
        ``process_frame``. No-op if ``pnlcalib_dir`` wasn't configured, or
        if a job is already in flight (at most one at a time; see the class
        docstring). The frame is written to a temp file since PnLCalib's
        worker process takes a file path, not in-memory image bytes, over
        its JSON protocol (see ``pnlcalib_worker.py``) -- the background job
        deletes it once done. Runs through the persistent
        :class:`PnLCalibWorker` (see class docstring), not a fresh
        subprocess per call."""
        if self._pnlcalib_executor is None or self._pnlcalib_future is not None:
            return
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        cv2.imwrite(tmp.name, image_bgr)
        tmp.close()
        self._pnlcalib_image_shape = image_bgr.shape[:2]

        worker = self._pnlcalib_worker
        flip_x = self.pnlcalib_flip_x

        def _job() -> Homography:
            try:
                return worker.calibrate(tmp.name, flip_x=flip_x)
            finally:
                os.remove(tmp.name)

        self._pnlcalib_future = self._pnlcalib_executor.submit(_job)

    def close(self) -> None:
        """Releases background resources: shuts down the PnLCalib fallback's
        thread pool (waiting for any in-flight job) and its persistent
        worker subprocess, if either was ever created (both no-ops when
        ``pnlcalib_dir`` wasn't configured). Safe to call multiple times.
        Not required for correctness -- both clean up best-effort on GC --
        but preferred for a long-lived worker subprocess rather than relying
        on garbage collection timing."""
        if self._pnlcalib_executor is not None:
            self._pnlcalib_executor.shutdown(wait=True)
        if self._pnlcalib_worker is not None:
            self._pnlcalib_worker.close()

    def __enter__(self) -> "LiveMatchPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def process_frame(
        self, image_rgb: np.ndarray, frame_id: int, time_s: float
    ) -> TrackedFrame:
        if self.keypoint_detector is not None:
            # Event-driven and periodic-backstop triggers are independent
            # (an OR): either alone is sufficient to fire a recalibration
            # attempt. update() runs unconditionally on every frame -- it's
            # the ~1.5ms cheap check that decides whether the ~52-102ms
            # RF-DETR pass is worth running this frame, not something to
            # skip for "efficiency" (that would defeat its purpose).
            changed = (
                self._scene_change_detector.update(image_rgb)
                if self._scene_change_detector is not None
                else False
            )
            cadence_due = bool(
                self.recalibrate_every_n_frames
                and self._calibration_frame_count % self.recalibrate_every_n_frames == 0
            )
            if changed or cadence_due:
                self._try_recalibrate(image_rgb, frame_id)
            self._calibration_frame_count += 1

        # Detection only runs every config.detect_every_n_frames'th frame --
        # see that field's docstring for the kinematic argument. Skipped
        # frames reuse the most recent real detection verbatim; the tracker
        # still runs every frame so track IDs stay stable via consecutive
        # IoU association, and the velocity Kalman filter downstream
        # smooths away any staleness in the raw box position regardless.
        detect_every = max(1, self.config.detect_every_n_frames)
        if self._detection_frame_count % detect_every == 0 or self._last_detections is None:
            self._last_detections = detect(self.model, image_rgb, self.config)
        self._detection_frame_count += 1
        detections = self._last_detections
        tracked = self.tracker.update(detections)
        self.last_tracked = (
            tracked  # pixel-space detections, for introspection/visualization
        )

        class_ids: np.ndarray = (
            tracked.class_id if tracked.class_id is not None else np.array([])
        )
        tracker_ids: np.ndarray = (
            tracked.tracker_id if tracked.tracker_id is not None else np.array([])
        )

        if not self._teams_frozen:
            for xyxy, cid, tid in zip(tracked.xyxy, class_ids, tracker_ids):
                if (
                    tid is None
                    or int(tid) < 0
                    or int(cid) in (BALL_CLASS_ID, REFEREE_CLASS_ID)
                ):
                    continue
                if (
                    len(self._bootstrap_crops[int(tid)])
                    < self.config.team_crops_per_track
                ):
                    crop = torso_crop(image_rgb, xyxy)
                    if crop.size:
                        self._bootstrap_crops[int(tid)].append(crop)
            self._frames_seen += 1
            if self._frames_seen >= self.team_bootstrap_frames:
                self._freeze_teams()

        players = []
        ball: Optional[Tuple[float, float]] = None
        for xyxy, cid, tid in zip(tracked.xyxy, class_ids, tracker_ids):
            cid = int(cid)
            if cid == BALL_CLASS_ID:
                px = foot_point(xyxy.reshape(1, 4))
                pt = self.homog.pixel_to_pitch(px)[0]
                ball = (float(pt[0]), float(pt[1]))
                continue
            if cid == REFEREE_CLASS_ID or tid is None or int(tid) < 0:
                continue
            tid = int(tid)

            px = foot_point(xyxy.reshape(1, 4))
            pt = self.homog.pixel_to_pitch(px)[0]
            x, y = float(pt[0]), float(pt[1])

            team_id = self._team_by_track.get(tid, -1)
            if team_id < 0:
                crop = torso_crop(image_rgb, xyxy)
                if crop.size:
                    team_id = self._assign_team(tid, crop)

            prev_frame_id = self._last_seen_frame.get(tid)
            dt = (
                0.0
                if prev_frame_id is None
                else (frame_id - prev_frame_id) / self.frame_rate
            )
            self._last_seen_frame[tid] = frame_id
            vx, vy = self.velocity_estimator.update(tid, frame_id, dt, (x, y))
            vx = 0.0 if np.isnan(vx) else vx
            vy = 0.0 if np.isnan(vy) else vy

            self._pitch_x_sum[tid] += x
            self._pitch_x_count[tid] += 1

            players.append(
                TrackedPlayer(track_id=tid, x=x, y=y, vx=vx, vy=vy, team_id=team_id)
            )

        self._update_goalkeepers()
        for p in players:
            p.is_gk = p.track_id in self._goalkeepers

        frame = TrackedFrame(
            frame_id=frame_id, time_s=time_s, players=players, ball=ball
        )
        self.buffer.append(frame)
        return frame

    def _update_goalkeepers(self) -> None:
        mean_x = {
            tid: self._pitch_x_sum[tid] / self._pitch_x_count[tid]
            for tid in self._pitch_x_sum
            if tid in self._team_by_track
        }
        goalkeepers = set()
        for team in set(self._team_by_track.values()):
            members = [
                tid
                for tid, t in self._team_by_track.items()
                if t == team and tid in mean_x
            ]
            if members:
                goalkeepers.add(max(members, key=lambda tid: abs(mean_x[tid])))
        self._goalkeepers = goalkeepers

    def recent_batch(self, last_n_frames: Optional[int] = None) -> BatchArrays:
        """``BatchArrays`` over the rolling buffer (or its last N frames)."""
        frames = list(self.buffer)
        if last_n_frames is not None:
            frames = frames[-last_n_frames:]
        return VideoMatch(
            frames, pitch_dimen=self.config.pitch_dimensions
        ).to_batch_arrays()
