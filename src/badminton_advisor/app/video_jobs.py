"""Background video jobs for the API process.

A job lives in its own folder (JOBS_DIR/<id>/: the upload, progress.json, tracks.pkl, report.json,
clips/). Jobs run one at a time in two spawned child processes (app/video_worker.py): a torch-only
vision process, then a LightGBM-only coach process. The API process itself loads neither torch nor
any video model, so the photo mode and the Playground stay responsive while a match is analysed.
State is on disk, so a browser refresh (or reopening the job URL) finds the job again.
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

log = logging.getLogger("badminton_advisor.video")

JOBS_DIR = Path(os.environ.get("BSA_JOBS_DIR", Path(tempfile.gettempdir()) / "rally-read-jobs"))
MAX_UPLOAD_MB = int(os.environ.get("BSA_MAX_UPLOAD_MB", "8192"))
KEEP_JOBS = int(os.environ.get("BSA_KEEP_JOBS", "8"))
MAX_AGE_H = float(os.environ.get("BSA_JOB_MAX_AGE_H", "48"))
PRESETS = ("fast", "detailed")


def _read(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def _write(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, p)


class JobManager:
    def __init__(self, root: Path = JOBS_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._queue: list[str] = []
        self._procs: dict[str, mp.Process] = {}
        self._cancel: set[str] = set()
        self._runner: threading.Thread | None = None
        self._recoach: dict[str, dict] = {}       # job -> {"running": bool, "pending": (you, opp) | None}
        self._stop = False
        self._ctx = mp.get_context("spawn")
        self.recover()

    # ------------------------------------------------------------------ housekeeping
    def recover(self) -> None:
        """After a server restart: jobs that were running can't be resumed -> mark failed."""
        for d in self.root.iterdir() if self.root.exists() else []:
            meta = _read(d / "job.json")
            if not meta:
                continue
            if meta.get("state") in ("queued", "running"):
                meta["state"] = "failed"
                meta["error"] = "The server was restarted while this video was being analysed. Upload it again."
                _write(d / "job.json", meta)
        self.cleanup()

    def cleanup(self) -> None:
        dirs = [d for d in self.root.iterdir() if d.is_dir() and (d / "job.json").exists()]
        dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        now = time.time()
        for i, d in enumerate(dirs):
            meta = _read(d / "job.json") or {}
            if meta.get("state") in ("queued", "running"):
                continue
            if i >= KEEP_JOBS or now - d.stat().st_mtime > MAX_AGE_H * 3600:
                shutil.rmtree(d, ignore_errors=True)

    def job_dir(self, job_id: str) -> Path:
        if not job_id or not all(c in "0123456789abcdef" for c in job_id) or len(job_id) > 32:
            raise KeyError(job_id)
        d = self.root / job_id
        if not (d / "job.json").exists():
            raise KeyError(job_id)
        return d

    # ------------------------------------------------------------------ lifecycle
    def new_job(self, filename: str, preset: str = "fast", accuracy: str = "advanced") -> tuple[str, Path]:
        self.cleanup()
        job_id = uuid.uuid4().hex[:16]
        d = self.root / job_id
        d.mkdir(parents=True)
        ext = Path(filename or "video.mp4").suffix.lower() or ".mp4"
        meta = {"id": job_id, "state": "uploading", "filename": filename, "ext": ext, "preset": preset,
                "accuracy": accuracy, "created": time.time(), "input": f"input{ext}"}
        _write(d / "job.json", meta)
        return job_id, d / f"input{ext}"

    def submit(self, job_id: str) -> None:
        d = self.job_dir(job_id)
        meta = _read(d / "job.json")
        meta["state"] = "queued"
        meta["queued"] = time.time()
        _write(d / "job.json", meta)
        with self._lock:
            self._queue.append(job_id)
            if self._runner is None or not self._runner.is_alive():
                self._runner = threading.Thread(target=self._run_queue, name="video-jobs", daemon=True)
                self._runner.start()

    def discard(self, job_id: str) -> None:
        shutil.rmtree(self.root / job_id, ignore_errors=True)

    def cancel(self, job_id: str) -> dict:
        d = self.job_dir(job_id)
        meta = _read(d / "job.json")
        with self._lock:
            self._cancel.add(job_id)
            if job_id in self._queue:
                self._queue.remove(job_id)
            p = self._procs.get(job_id)
        if p is not None and p.is_alive():
            p.terminate()
        if meta.get("state") in ("queued", "running", "uploading"):
            meta["state"] = "cancelled"
            meta["error"] = "Cancelled."
            _write(d / "job.json", meta)
        return meta

    def set_kind(self, job_id: str, kind: str) -> dict:
        d = self.job_dir(job_id)
        rep = _read(d / "report.json")
        if rep is None:
            raise FileNotFoundError("no report yet")
        vt = rep["video_type"]
        vt.setdefault("kind_detected", vt["kind"])
        vt["kind"] = kind
        vt["overridden"] = kind != vt["kind_detected"]
        _write(d / "report.json", rep)
        return vt

    # ------------------------------------------------------------------ levels changed: coach step only
    def recoach(self, job_id: str, you_level: float, opp_level: float | None) -> dict:
        """Re-run the coaching (LightGBM coach process, never the vision step) with new levels. Requests that
        arrive while one is running replace each other: only the latest one runs next."""
        d = self.job_dir(job_id)
        meta = _read(d / "job.json") or {}
        if meta.get("state") != "done" or not (d / "tracks.pkl").exists():
            raise FileNotFoundError("The analysis isn't finished yet.")
        with self._lock:
            st = self._recoach.setdefault(job_id, {"running": False, "pending": None, "seq": int(meta.get("levels_seq", 0))})
            st["seq"] += 1
            st["pending"] = (float(you_level), None if opp_level is None else float(opp_level), st["seq"])
            seq = st["seq"]
            start = not st["running"]
            if start:
                st["running"] = True
        done = (meta.get("recoach") or {}).get("done_seq", 0)
        meta.update(levels_seq=seq, recoach={"state": "running", "seq": seq, "done_seq": done, "you": you_level, "opponent": opp_level})
        _write(d / "job.json", meta)
        if start:
            threading.Thread(target=self._recoach_loop, args=(job_id,), name=f"recoach-{job_id}", daemon=True).start()
        return {"state": "running", "seq": seq}

    def _recoach_loop(self, job_id: str) -> None:
        from .video_worker import coach_entry

        d = self.root / job_id
        while not self._stop:
            with self._lock:
                st = self._recoach[job_id]
                job = st["pending"]
                st["pending"] = None
                if job is None:
                    st["running"] = False
                    return
            you, opp, seq = job
            rep = _read(d / "report.json") or {}
            vt = rep.get("video_type") or {}
            kind = vt.get("kind") if vt.get("overridden") else None
            for f in ("recoach_done.json", "recoach_error.json"):
                (d / f).unlink(missing_ok=True)
            p = self._ctx.Process(target=coach_entry, args=(str(d), os.getpid(), you, kind, opp, True), daemon=True)
            p.start()
            p.join()
            err = _read(d / "recoach_error.json")
            meta = _read(d / "job.json") or {}
            with self._lock:
                newer = self._recoach[job_id]["pending"] is not None
            state = "failed" if (p.exitcode != 0 or err) else ("running" if newer else "done")
            meta["recoach"] = {"state": state, "seq": meta.get("levels_seq", seq), "done_seq": seq,
                               "you": you, "opponent": opp, "error": (err or {}).get("message")}
            meta["levels"] = {"you": you, "opponent": opp}
            _write(d / "job.json", meta)

    def shutdown(self) -> None:
        self._stop = True
        with self._lock:
            procs = list(self._procs.values())
            self._queue.clear()
        for p in procs:
            try:
                if p.is_alive():
                    p.terminate()
            except (AssertionError, ValueError):
                pass
        for p in procs:
            try:
                p.join(timeout=3)
                if p.is_alive():
                    p.kill()
            except (AssertionError, ValueError):
                pass

    # ------------------------------------------------------------------ status
    def status(self, job_id: str) -> dict:
        d = self.job_dir(job_id)
        meta = _read(d / "job.json") or {}
        out = {"id": job_id, "state": meta.get("state"), "filename": meta.get("filename"), "preset": meta.get("preset"),
               "created": meta.get("created")}
        if meta.get("state") == "queued":
            with self._lock:
                ahead = self._queue.index(job_id) if job_id in self._queue else 0
            out.update(stage="queue", label="Waiting for the court…" if ahead else "Starting…", progress=0.0, queue_position=ahead)
        prog = _read(d / "progress.json")
        if prog and meta.get("state") == "running":
            out.update({k: prog.get(k) for k in ("stage", "label", "progress", "eta", "rally", "n_candidates", "elapsed")})
            # ETA from the overall progress rate as a fallback
            if out.get("eta") is None and prog.get("progress", 0) > 0.04 and meta.get("started"):
                el = time.time() - meta["started"]
                out["eta"] = el / prog["progress"] * (1 - prog["progress"])
        if meta.get("state") == "done":
            out.update(progress=1.0, stage="done", label="Full time", elapsed=meta.get("finished", 0) - meta.get("started", 0))
        if meta.get("state") in ("failed", "cancelled"):
            out["error"] = meta.get("error") or "The analysis failed."
        if meta.get("info"):
            out["info"] = meta["info"]
        if meta.get("recoach"):
            out["recoach"] = meta["recoach"]
        return out

    # ------------------------------------------------------------------ runner
    def _run_queue(self) -> None:
        while not self._stop:
            with self._lock:
                if not self._queue:
                    self._runner = None
                    return
                job_id = self._queue.pop(0)
            try:
                self._run_job(job_id)
            except Exception as e:  # noqa: BLE001
                log.exception("video job %s crashed", job_id)
                try:
                    d = self.root / job_id
                    meta = _read(d / "job.json") or {}
                    meta.update(state="failed", error=f"Internal error: {e}")
                    _write(d / "job.json", meta)
                except Exception:  # noqa: BLE001
                    pass

    def _spawn(self, job_id: str, target, args) -> int:
        p = self._ctx.Process(target=target, args=args, daemon=True)
        p.start()
        with self._lock:
            self._procs[job_id] = p
        if self._stop or job_id in self._cancel:
            p.terminate()
        p.join()
        with self._lock:
            self._procs.pop(job_id, None)
        return p.exitcode

    def _run_job(self, job_id: str) -> None:
        from .video_worker import coach_entry, vision_entry

        d = self.root / job_id
        meta = _read(d / "job.json")
        if job_id in self._cancel or meta is None:
            return
        meta.update(state="running", started=time.time())
        _write(d / "job.json", meta)
        video = str(d / meta["input"])
        code = self._spawn(job_id, vision_entry, (video, str(d), meta.get("preset", "fast"), os.getpid(), None))
        if self._finish_if_failed(job_id, d, code, "vision"):
            return
        code = self._spawn(job_id, coach_entry, (str(d), os.getpid(), meta.get("accuracy", "advanced"), None,
                                                 meta.get("opp_level")))
        if self._finish_if_failed(job_id, d, code, "coach"):
            return
        meta = _read(d / "job.json")
        vis = _read(d / "vision_done.json") or {}
        coach = _read(d / "coach_done.json") or {}
        meta.update(state="done", finished=time.time(), info={"vision": vis, "coach": coach})
        _write(d / "job.json", meta)

    def _finish_if_failed(self, job_id, d: Path, code, stage) -> bool:
        if job_id in self._cancel or self._stop:
            meta = _read(d / "job.json") or {}
            meta.update(state="cancelled", error="Cancelled." if job_id in self._cancel else "The server stopped.")
            _write(d / "job.json", meta)
            return True
        if code == 0:
            return False
        err = _read(d / "error.json") or {}
        meta = _read(d / "job.json") or {}
        msg = err.get("message") or f"The {stage} step stopped unexpectedly (exit code {code})."
        meta.update(state="failed", error=msg, finished=time.time())
        _write(d / "job.json", meta)
        if err.get("trace") and not err.get("user_error"):
            log.error("video job %s failed in %s:\n%s", job_id, stage, err["trace"])
        return True


_MANAGER: JobManager | None = None


def manager() -> JobManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = JobManager()
    return _MANAGER


def shutdown() -> None:
    if _MANAGER is not None:
        _MANAGER.shutdown()
