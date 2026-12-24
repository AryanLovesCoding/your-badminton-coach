"""Run the vision pipeline (PyTorch: YOLO pose + shuttle net) in its own process.

On macOS, PyTorch and LightGBM each ship their own OpenMP runtime. Loading both into one
process makes LightGBM segfault or deadlock as soon as it predicts. The fix used here is
process isolation: the API process only ever loads LightGBM / scikit-learn, and a single
persistent worker process (started with "spawn") only ever loads PyTorch. The models stay
warm in the worker, so the cost per request is just pickling the image and the result.

Isolation is on by default on macOS and off elsewhere. Override with the environment variable
BSA_VISION_SUBPROCESS=1 (force on) or BSA_VISION_SUBPROCESS=0 (force off).
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

log = logging.getLogger(__name__)

_pool: ProcessPoolExecutor | None = None
_lock = threading.Lock()


def use_subprocess() -> bool:
    v = os.environ.get("BSA_VISION_SUBPROCESS")
    if v is not None:
        return v.strip().lower() not in ("0", "false", "no", "")
    return sys.platform == "darwin"


def _worker_init() -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:  # exit if the API server dies (no orphaned worker after a crash or a kill)
        from .video_worker import _watch_parent

        _watch_parent(os.getppid())
    except Exception:  # noqa: BLE001
        pass


def _warm() -> bool:
    from ..vision.pose import get_detector
    from ..vision.shuttle import get_shuttle_detector

    get_detector()
    get_shuttle_detector()
    return True


def _analyze(img, corners=None, swap=False):
    from ..vision.pipeline import analyze_image

    return analyze_image(img, corners=corners, swap=swap)


def _get_pool() -> ProcessPoolExecutor:
    global _pool
    with _lock:
        if _pool is None:
            _pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"), initializer=_worker_init)
        return _pool


def _reset_pool() -> None:
    global _pool
    with _lock:
        if _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None


def warm_up() -> None:
    """Start the worker and load its models in the background (non-blocking)."""
    if use_subprocess():
        try:
            _get_pool().submit(_warm)
        except Exception as e:  # noqa: BLE001
            log.warning("vision worker warm-up failed: %s", e)


def run_vision(img, corners=None, swap: bool = False) -> dict:
    """Same signature and result as vision.pipeline.analyze_image."""
    if not use_subprocess():
        return _analyze(img, corners, swap)
    for attempt in (1, 2):
        try:
            return _get_pool().submit(_analyze, img, corners, swap).result()
        except BrokenProcessPool:
            log.warning("vision worker crashed (attempt %d); restarting it", attempt)
            _reset_pool()
    raise RuntimeError("The vision worker process keeps crashing; see the server log.")


def shutdown() -> None:
    _reset_pool()
