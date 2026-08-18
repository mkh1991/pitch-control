"""Persistent-worker client for PnLCalib calibration.

Both existing PnLCalib call paths in this package (``pnlcalib.py``'s
``calibrate_with_pnlcalib`` and ``pnlcalib_lines.py``'s
``calibrate_with_pnlcalib_fast``/``run_pnlcalib_raw_detections``) spawn a
*fresh* ``third_party/PnLCalib/.venv/bin/python`` subprocess on every call,
which re-imports torch/cv2, reconstructs both HRNet-w48 architectures, and
reloads ~530MB of weights from disk before doing any actual inference --
measured at ~1.9s (CPU) / ~3.6s (MPS) one-time setup, dwarfing the ~0.8-2.7s
per-frame inference itself (see ``third_party/PnLCalib/profile_steps.py``).
That's fine for an occasional one-off calibration, but wasteful when
calibrating many frames/clips close together in time.

This module amortizes that setup cost by talking to
``third_party/PnLCalib/worker.py``: a long-lived subprocess (started once,
lazily, via :class:`PnLCalibWorker`) that loads both models ONCE and then
serves calibration requests over its lifetime via line-delimited JSON on
stdin/stdout (see ``worker.py``'s own docstring for the exact protocol).
Same GPL-2.0 isolation boundary as its siblings: this module imports
NOTHING from ``third_party/PnLCalib``, only JSON over a pipe -- no
PnLCalib module is ever imported into ``pitch_control/``.

One :class:`PnLCalibWorker` instance serves BOTH existing use cases, since
they share the same two loaded models:

- :meth:`PnLCalibWorker.calibrate` is the persistent-worker analogue of
  ``pnlcalib.calibrate_with_pnlcalib`` (full solve, ``heuristic_voting``),
  reusing ``homography_from_projection_matrix`` for the identical
  coordinate conversion.
- :meth:`PnLCalibWorker.calibrate_fast` is the persistent-worker analogue
  of ``pnlcalib_lines.calibrate_with_pnlcalib_fast`` (raw detections only,
  skips the solve), reusing ``homography_from_raw_detections``.
- :meth:`PnLCalibWorker.raw_detections` is the persistent-worker analogue
  of ``pnlcalib_lines.run_pnlcalib_raw_detections``, for callers that want
  the raw ``keypoints_dict``/``lines_dict`` themselves.

This is a new, additional, **opt-in** code path -- ``calibrate_with_pnlcalib``,
``calibrate_with_pnlcalib_fast``, and ``run_pnlcalib_raw_detections`` all
keep working exactly as before, unchanged, and ``live.py``'s existing
PnLCalib fallback wiring is untouched (still uses the one-shot path).
"""

import json
import subprocess
import threading
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

from .homography import Homography
from .pnlcalib import homography_from_projection_matrix
from .pnlcalib_lines import homography_from_raw_detections


class PnLCalibWorkerError(RuntimeError):
    """Raised when the persistent PnLCalib worker process fails to start,
    crashes, times out responding to a request, or reports a request-level
    error (e.g. ``heuristic_voting`` found no calibration)."""


class PnLCalibWorker:
    """Manages one persistent PnLCalib subprocess
    (``third_party/PnLCalib/worker.py``, run inside its own isolated venv).

    Lazily started on first use (:meth:`calibrate`/:meth:`calibrate_fast`/
    :meth:`raw_detections`); call :meth:`close` (or use as a context
    manager) to shut it down explicitly. If left open, ``__del__`` makes a
    best-effort attempt to close it too, but explicit cleanup is preferred.

    Not thread-safe: requests are sent/received serially over one pair of
    pipes (protected by an internal lock so concurrent callers won't
    corrupt the protocol), so concurrent calls from multiple threads will
    simply queue up behind each other rather than parallelize -- this
    worker has no internal concurrency, matching ``worker.py``'s own
    strictly-one-request-at-a-time loop.
    """

    def __init__(
        self,
        pnlcalib_dir: str = "third_party/PnLCalib",
        device: str = "cpu",
        startup_timeout: float = 60.0,
        request_timeout: float = 30.0,
    ):
        self.pnlcalib_dir = Path(pnlcalib_dir).resolve()
        self.device = device
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._next_id = 0
        self._stderr_lines: deque = deque(maxlen=200)

    # -- lifecycle ---------------------------------------------------------

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return

        python_bin = self.pnlcalib_dir / ".venv" / "bin" / "python"
        worker_script = self.pnlcalib_dir / "worker.py"
        weights_kp = self.pnlcalib_dir / "weights" / "SV_kp"
        weights_line = self.pnlcalib_dir / "weights" / "SV_lines"
        if not python_bin.exists():
            raise PnLCalibWorkerError(
                f"PnLCalib venv python not found at {python_bin} -- "
                f"is third_party/PnLCalib set up (see docs/handoff_homography_calibration.md)?"
            )

        cmd = [
            str(python_bin),
            str(worker_script.name),
            "--weights_kp",
            str(weights_kp.resolve()),
            "--weights_line",
            str(weights_line.resolve()),
            "--device",
            self.device,
        ]
        self._stderr_lines = deque(maxlen=200)
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.pnlcalib_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # line-buffered
        )
        self._proc = proc
        self._start_stderr_drain(proc)

        # Wait for worker.py's own startup "ready" line (model construction
        # + weight loading -- ~1.9s CPU/~3.6s MPS per this project's own
        # profiling, see the module docstring) instead of racing the first
        # real request against it.
        ready = self._read_response_line(timeout=self.startup_timeout)
        if ready is None or not ready.get("ok"):
            self._fail_and_cleanup("PnLCalib worker did not report ready at startup")

    def _start_stderr_drain(self, proc: subprocess.Popen) -> None:
        """Continuously drains the worker's stderr into a bounded ring
        buffer on a background thread. Without this, if the worker (or a
        library it imports) writes enough to stderr, the OS pipe buffer
        can fill up and block the worker process entirely -- a real
        deadlock risk for a long-lived process, not just a cosmetic
        concern. Keeping the last N lines also gives useful context if the
        worker later crashes."""

        def _drain():
            try:
                for line in proc.stderr:
                    self._stderr_lines.append(line)
            except Exception:
                pass

        threading.Thread(target=_drain, daemon=True).start()

    def _fail_and_cleanup(self, message: str) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc = None
        stderr = "".join(self._stderr_lines)
        raise PnLCalibWorkerError(f"{message}\nworker stderr (tail):\n{stderr}")

    def _read_response_line(self, timeout: float) -> Optional[dict]:
        """Reads one line from the worker's stdout, with a timeout, off a
        background thread (subprocess pipes offer no native readline
        timeout on all platforms). Returns ``None`` on timeout or EOF
        (process died/closed stdout) -- callers should treat that as
        fatal."""
        proc = self._proc
        result = {}

        def _reader():
            try:
                result["line"] = proc.stdout.readline()
            except Exception as e:
                result["error"] = e

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            # Timed out -- the reader thread is leaked (daemon, harmless;
            # it'll unblock once the process eventually writes or dies) but
            # the worker is presumed hung, so the caller should give up on
            # it rather than wait indefinitely.
            return None
        if "error" in result:
            raise PnLCalibWorkerError(f"error reading from PnLCalib worker: {result['error']}")
        line = result.get("line", "")
        if not line:
            return None  # EOF -- process exited
        return json.loads(line)

    def close(self) -> None:
        """Shuts the worker down cleanly: sends ``{"cmd": "shutdown"}`` and
        waits briefly for the process to exit on its own, killing it if it
        doesn't. Safe to call multiple times, and safe to call on a
        never-started worker."""
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is None or proc.poll() is not None:
                return
            try:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5.0)
            except Exception:
                proc.kill()

    def __enter__(self) -> "PnLCalibWorker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        # Best-effort cleanup if a caller forgets close()/the context
        # manager -- never raise out of __del__.
        try:
            self.close()
        except Exception:
            pass

    # -- request/response ----------------------------------------------------

    def _request(self, payload: dict) -> dict:
        with self._lock:
            self._ensure_started()
            self._next_id += 1
            req_id = self._next_id
            payload = dict(payload, id=req_id)
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                self._fail_and_cleanup(f"failed writing to PnLCalib worker stdin: {e}")

            response = self._read_response_line(timeout=self.request_timeout)
            if response is None:
                self._fail_and_cleanup(
                    f"PnLCalib worker did not respond within {self.request_timeout}s "
                    f"(request id={req_id}, cmd={payload.get('cmd')}) -- treating as dead"
                )
            if response.get("id") != req_id:
                self._fail_and_cleanup(
                    f"PnLCalib worker response id mismatch (sent {req_id}, "
                    f"got {response.get('id')}) -- protocol desync"
                )
            if not response.get("ok"):
                raise PnLCalibWorkerError(
                    f"PnLCalib worker request failed: {response.get('error')}"
                )
            return response

    # -- public calibration API --------------------------------------------

    def calibrate(
        self,
        image_path: str,
        flip_x: bool = False,
        kp_threshold: float = 0.3434,
        line_threshold: float = 0.7867,
        pnl_refine: bool = True,
    ) -> Homography:
        """Full-solve path -- the persistent-worker analogue of
        ``pnlcalib.calibrate_with_pnlcalib``. Runs PnLCalib's
        ``heuristic_voting`` camera-pose solve (same defaults
        ``calibrate_with_pnlcalib`` uses: ``pnl_refine=True``) and converts
        the result via the identical ``homography_from_projection_matrix``
        this package's one-shot path uses, so results agree numerically.

        Raises :class:`PnLCalibWorkerError` if ``heuristic_voting`` found
        no calibration for this frame (too few detected keypoints/lines).
        """
        response = self._request(
            {
                "cmd": "calibrate",
                "input_path": str(Path(image_path).resolve()),
                "kp_threshold": kp_threshold,
                "line_threshold": line_threshold,
                "pnl_refine": pnl_refine,
            }
        )
        if response.get("final_params_dict") is None:
            raise PnLCalibWorkerError(
                f"PnLCalib found no calibration for {image_path} "
                "(heuristic_voting returned None -- too few detected keypoints/lines)"
            )
        P = np.asarray(response["projection_matrix"], dtype=np.float64)
        return homography_from_projection_matrix(P, flip_x=flip_x)

    def raw_detections(
        self,
        image_path: str,
        kp_threshold: float = 0.3434,
        line_threshold: float = 0.3434,
    ) -> dict:
        """Raw-detection path -- the persistent-worker analogue of
        ``pnlcalib_lines.run_pnlcalib_raw_detections``. Skips PnLCalib's
        ``heuristic_voting`` solve entirely. Returns
        ``{"keypoints_dict": ..., "lines_dict": ..., "frame_width": ...,
        "frame_height": ...}``, the same shape ``run_pnlcalib_raw_detections``
        returns."""
        response = self._request(
            {
                "cmd": "raw_detections",
                "input_path": str(Path(image_path).resolve()),
                "kp_threshold": kp_threshold,
                "line_threshold": line_threshold,
            }
        )
        return {
            "keypoints_dict": response["keypoints_dict"],
            "lines_dict": response["lines_dict"],
            "frame_width": response["frame_width"],
            "frame_height": response["frame_height"],
        }

    def calibrate_fast(
        self,
        image_path: str,
        flip_x: bool = False,
        kp_threshold: float = 0.3434,
        line_threshold: float = 0.3434,
        point_weight: float = 10.0,
        ransac_filter: bool = True,
        ransac_reproj_threshold_m: float = 2.0,
        loss: str = "huber",
        f_scale: float = 20.0,
    ) -> Homography:
        """``raw_detections()`` -> ``homography_from_raw_detections`` -- the
        persistent-worker analogue of
        ``pnlcalib_lines.calibrate_with_pnlcalib_fast``, same defaults."""
        raw = self.raw_detections(
            image_path, kp_threshold=kp_threshold, line_threshold=line_threshold
        )
        return homography_from_raw_detections(
            raw["keypoints_dict"],
            raw["lines_dict"],
            flip_x=flip_x,
            point_weight=point_weight,
            ransac_filter=ransac_filter,
            ransac_reproj_threshold_m=ransac_reproj_threshold_m,
            loss=loss,
            f_scale=f_scale,
        )
