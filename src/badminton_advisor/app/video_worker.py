"""Entry points of the two video child processes (started with multiprocessing "spawn").

* `vision_entry`  - torch-only: YOLO pose + ShuttleNet over the video -> tracks.pkl
* `coach_entry`   - LightGBM-only: hits, strokes, outcomes, planner feedback -> report.json

PyTorch and LightGBM never share a process (on macOS their OpenMP runtimes crash each other).
Each child watches its parent and exits if the API server dies (no orphans after a crash or a
force-quit), and ignores Ctrl+C (the server stops it cleanly on shutdown instead).
Keep the imports at the top of this module free of torch AND lightgbm.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path


def _watch_parent(parent_pid: int) -> None:
    def loop():
        while True:
            time.sleep(1.0)
            try:
                if os.getppid() != parent_pid:
                    os._exit(3)
                if sys.platform != "win32":
                    os.kill(parent_pid, 0)
            except OSError:
                os._exit(3)

    threading.Thread(target=loop, name="parent-watchdog", daemon=True).start()


def _child_setup(parent_pid: int) -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):
        pass
    _watch_parent(parent_pid)


def write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


class _ProgressWriter:
    def __init__(self, job_dir: Path, lo: float, hi: float):
        self.path = job_dir / "progress.json"
        self.lo, self.hi = lo, hi
        self.t0 = time.time()
        self._last = 0.0

    def __call__(self, d: dict) -> None:
        now = time.time()
        if now - self._last < 0.4 and d.get("progress", 0) < 0.999:
            return
        self._last = now
        p = self.lo + (self.hi - self.lo) * float(d.get("progress", 0))
        out = {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool, type(None)))}
        out["progress"] = p
        out["t"] = now
        write_json_atomic(self.path, out)


def _fail(job_dir: Path, e: BaseException) -> None:
    from ..video.io import VideoError

    msg = str(e) if isinstance(e, VideoError) else f"Analysis failed: {type(e).__name__}: {e}"
    write_json_atomic(job_dir / "error.json", {"message": msg, "user_error": isinstance(e, VideoError),
                                               "trace": traceback.format_exc()[-4000:]})


def vision_entry(video_path: str, job_dir: str, preset: str, parent_pid: int, kind_override=None) -> None:
    _child_setup(parent_pid)
    jd = Path(job_dir)
    try:
        from ..video.vision_stage import run

        info = run(video_path, job_dir, preset=preset, progress_cb=_ProgressWriter(jd, 0.0, 0.97), kind_override=kind_override)
        write_json_atomic(jd / "vision_done.json", {"ok": True, **info, "torch_loaded": "torch" in sys.modules,
                                                    "lightgbm_loaded": "lightgbm" in sys.modules})
    except BaseException as e:  # noqa: BLE001
        _fail(jd, e)
        os._exit(1)


def coach_entry(job_dir: str, parent_pid: int, accuracy="advanced", kind_override=None, opp_level=None,
                recoach: bool = False) -> None:
    """The coach step. With recoach=True (the levels were changed after the analysis) it re-runs only the
    coaching on the saved tracks: no progress.json (the job stays 'done'), its own done / error files."""
    _child_setup(parent_pid)
    jd = Path(job_dir)
    try:
        from ..video.coach import run

        pw = None if recoach else _ProgressWriter(jd, 0.97, 1.0)

        def cb(f):
            if pw is not None:
                pw({"stage": "coach", "label": "Writing the coach's notes…", "progress": f})

        info = run(str(jd / "tracks.pkl"), str(jd / "report.json"), accuracy=accuracy, level=opp_level, progress_cb=cb,
                   kind_override=kind_override)
        write_json_atomic(jd / ("recoach_done.json" if recoach else "coach_done.json"),
                          {"ok": True, **info, "torch_loaded": "torch" in sys.modules, "lightgbm_loaded": "lightgbm" in sys.modules})
    except BaseException as e:  # noqa: BLE001
        if recoach:
            write_json_atomic(jd / "recoach_error.json", {"message": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-4000:]})
        else:
            _fail(jd, e)
        os._exit(1)
