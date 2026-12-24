"""Video ingest: probe, sparse/dense frame reading and clip cutting.

Readers
* OpenCV (`cv2.VideoCapture`, FFmpeg backend bundled in the opencv-python wheels): used for exact
  frame-indexed reading in pass 2. `grab()` skips frames without the colour conversion.
* FFmpeg binary (from the `imageio-ffmpeg` wheel, or a system ffmpeg): used for the fast pass-1
  scan (`-skip_loop_filter all`, the fps filter and scaling happen inside ffmpeg, so frames we do not
  need are never converted or copied) and as a fallback reader when OpenCV cannot decode a file
  (some iPhone HEVC .mov files on some builds).
Nothing here imports torch or lightgbm.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
MAX_WORK_WIDTH = 1280      # pass-2 frames are downscaled to at most this width (ShuttleNet's scale)


class VideoError(RuntimeError):
    """A user-facing problem with the uploaded video (message is shown in the UI)."""


@dataclass
class VideoInfo:
    path: str
    fps: float
    n_frames: int
    duration: float
    width: int
    height: int
    backend: str           # "opencv" or "ffmpeg"
    rotation: int = 0
    # presentation time of the first video frame (s). Browsers report <video>.currentTime on the file's
    # own timeline, so every analysis timestamp is start_time + (time since the first frame).
    start_time: float = 0.0
    vfr: bool = False      # variable frame rate: timestamps then come from the decoder, not index / fps

    def to_dict(self) -> dict:
        return asdict(self)


def ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:  # noqa: BLE001
        pass
    return shutil.which("ffmpeg")


def _ffprobe_stream(path: str) -> dict | None:
    """start_time and frame rates of the first video stream (ffprobe when available)."""
    exe = shutil.which("ffprobe")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=start_time,r_frame_rate,avg_frame_rate", "-of", "json", path],
                           capture_output=True, text=True, timeout=30)
        import json

        st = json.loads(r.stdout)["streams"][0]
    except Exception:  # noqa: BLE001
        return None

    def rate(v):
        try:
            a, b = str(v).split("/")
            return float(a) / float(b) if float(b) else None
        except Exception:  # noqa: BLE001
            return None

    try:
        start = float(st.get("start_time"))
    except (TypeError, ValueError):
        start = None
    return {"start_time": start, "r_fps": rate(st.get("r_frame_rate")), "avg_fps": rate(st.get("avg_frame_rate"))}


def _ffmpeg_probe(path: str) -> dict | None:
    exe = ffmpeg_exe()
    if exe is None:
        return None
    r = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True, text=True, timeout=60)
    err = r.stderr
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    m_vid = re.search(r"Stream #.*Video:.*?(\d{2,5})x(\d{2,5})", err)
    m_fps = re.search(r"([\d.]+)\s*fps", err)
    m_rot = re.search(r"rotate\s*:\s*(-?\d+)|rotation of (-?[\d.]+)", err)
    m_start = re.search(r"Duration:.*?start:\s*(-?[\d.]+)", err)
    if not (m_dur and m_vid):
        return None
    dur = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
    fps = float(m_fps.group(1)) if m_fps else 30.0
    rot = 0
    if m_rot:
        rot = int(round(float(m_rot.group(1) or m_rot.group(2)))) % 360
    w, h = int(m_vid.group(1)), int(m_vid.group(2))
    if rot in (90, 270):
        w, h = h, w
    return {"duration": dur, "fps": fps, "width": w, "height": h, "rotation": rot,
            "start_time": float(m_start.group(1)) if m_start else 0.0}


def _time_base(path: str, meta: dict | None) -> tuple[float, bool]:
    """(start_time of the video stream, variable frame rate?)."""
    fp = _ffprobe_stream(path)
    start = None
    vfr = False
    if fp:
        start = fp["start_time"]
        if fp["r_fps"] and fp["avg_fps"]:
            vfr = abs(fp["r_fps"] - fp["avg_fps"]) / fp["r_fps"] > 0.01
    if start is None and meta:
        start = meta.get("start_time", 0.0)
    return float(start or 0.0), vfr


def probe(path: str | Path) -> VideoInfo:
    path = str(path)
    if not Path(path).exists():
        raise VideoError("The uploaded video file is missing.")
    cap = cv2.VideoCapture(path)
    ok_cv = cap.isOpened()
    frame = None
    if ok_cv:
        ok, frame = cap.read()
        ok_cv = bool(ok and frame is not None)
    if ok_cv:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        h, w = frame.shape[:2]
        cap.release()
        if not (1 <= fps <= 300):
            fps = 30.0
        meta = _ffmpeg_probe(path)
        if n <= 0 and meta:
            n = int(meta["duration"] * fps)
        if n <= 0:
            raise VideoError("Could not work out how long this video is.")
        start, vfr = _time_base(path, meta)
        return VideoInfo(path, fps, n, n / fps, w, h, "opencv", 0, start, vfr)
    cap.release()
    meta = _ffmpeg_probe(path)
    if meta is None:
        if ffmpeg_exe() is None:
            raise VideoError("This video can't be decoded by OpenCV, and no ffmpeg is available as a fallback. "
                             "Install imageio-ffmpeg (pip install imageio-ffmpeg) or convert the video to H.264 MP4.")
        raise VideoError("This file doesn't look like a video we can read. Try an MP4 or MOV (H.264 or HEVC).")
    n = int(meta["duration"] * meta["fps"])
    start, vfr = _time_base(path, meta)
    return VideoInfo(path, meta["fps"], n, meta["duration"], meta["width"], meta["height"], "ffmpeg", meta["rotation"],
                     start, vfr)


def work_scale(info: VideoInfo, max_width: int = MAX_WORK_WIDTH) -> float:
    return min(1.0, max_width / float(info.width))


# --------------------------------------------------------------------------- readers
def _ffmpeg_frames(path: str, t0: float, t1: float | None, fps: float, width: int, height: int,
                   fast: bool = True, start_time: float = 0.0) -> Iterator[tuple[float, np.ndarray]]:
    """Frames at a fixed rate from ffmpeg (scaled inside ffmpeg). Yields (time_s, BGR uint8).
    t0 / t1 and the yielded times are on the file's presentation timeline (what <video>.currentTime
    reports); ffmpeg's -ss counts from the first frame, hence the start_time offset."""
    exe = ffmpeg_exe()
    if exe is None:
        raise VideoError("ffmpeg is not available")
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if fast:   # pass-1 scan: skip deblocking and non-reference frames (we only need ~2 fps anyway)
        cmd += ["-skip_loop_filter", "all", "-skip_frame", "noref"]
    t0 = max(t0, start_time)
    if t0 - start_time > 0:
        cmd += ["-ss", f"{t0 - start_time:.3f}"]
    cmd += ["-i", path]
    if t1 is not None:
        cmd += ["-t", f"{max(0.05, t1 - t0):.3f}"]
    cmd += ["-an", "-sn", "-vf", f"fps={fps:.4f},scale={width}:{height}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=width * height * 3 * 4)
    size = width * height * 3
    k = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield t0 + k / fps, np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            k += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def scan_frames(info: VideoInfo, fps: float, width: int) -> Iterator[tuple[float, np.ndarray]]:
    """Pass-1 scan: the whole video at `fps`, `width` px wide. ffmpeg when available (fastest),
    otherwise OpenCV with grab() for the skipped frames."""
    height = int(round(info.height * width / info.width / 2)) * 2
    if ffmpeg_exe() is not None:
        got = False
        for t, f in _ffmpeg_frames(info.path, info.start_time, None, fps, width, height, start_time=info.start_time):
            got = True
            yield t, f
        if got:
            return
    for t, f in read_range(info, info.start_time, info.start_time + info.duration, fps, width):
        yield t, f


def read_range(info: VideoInfo, t0: float, t1: float, fps: float, width: int | None = None, all_frames: bool = False
               ) -> Iterator[tuple]:
    """Frames in [t0, t1) at ~fps (exact source frames, nearest to the requested rate).

    Times are presentation times on the file's timeline (= <video>.currentTime in the browser):
    start_time + the decoder's timestamp of the frame. Yields (t, frame) or, with all_frames=True,
    every source frame as (t, frame, sampled) where sampled marks the ~fps subset; non-sampled frames
    are NOT resized (the caller resizes the few it needs)."""
    width = width or int(round(info.width * work_scale(info)))
    height = int(round(info.height * width / info.width / 2)) * 2
    st = float(getattr(info, "start_time", 0.0) or 0.0)
    if info.backend == "ffmpeg":
        for t, f in _ffmpeg_frames(info.path, t0, t1, fps, width, height, fast=False, start_time=st):
            yield (t, f, True) if all_frames else (t, f)
        return
    cap = cv2.VideoCapture(info.path)
    f0 = max(0, int(round((t0 - st) * info.fps)))
    f1 = min(info.n_frames, int(round((t1 - st) * info.fps)))
    step = max(1.0, info.fps / fps)
    if f0 > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    nxt = float(f0)
    i = f0
    try:
        while i < f1:
            if not cap.grab():
                break
            sampled = i >= int(round(nxt))
            if sampled or all_frames:
                ok, frame = cap.retrieve()
                if sampled:
                    nxt += step
                if ok and frame is not None:
                    # decoder timestamp (ms since the first frame): exact for variable frame rate files
                    ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    t_rel = ms / 1000.0 if (getattr(info, "vfr", False) and ms and np.isfinite(ms) and ms > 0) else i / info.fps
                    t = st + t_rel
                    if sampled and frame.shape[1] != width:
                        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                    yield (t, frame, sampled) if all_frames else (t, frame)
            i += 1
    finally:
        cap.release()


def to_width(frame: np.ndarray, width: int) -> np.ndarray:
    if frame.shape[1] == width:
        return frame
    h = int(round(frame.shape[0] * width / frame.shape[1] / 2)) * 2
    return cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)


def read_frame_at(info: VideoInfo, t: float, width: int | None = None) -> np.ndarray | None:
    for _, f in read_range(info, t, t + 1.5 / info.fps + 1e-3, info.fps, width):
        return f
    return None


# --------------------------------------------------------------------------- clips
def cut_clip(src: str, dst: str, t0: float, t1: float, start_time: float = 0.0) -> bool:
    """Cut [t0, t1] (presentation times) into an H.264 MP4 that plays in Safari. False when no ffmpeg."""
    exe = ffmpeg_exe()
    if exe is None:
        return False
    t0, t1 = t0 - start_time, t1 - start_time
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", f"{max(0, t0):.3f}", "-i", src,
           "-t", f"{max(0.1, t1 - t0):.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k", dst]
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0:  # e.g. a build without libx264: copy streams instead (keyframe-aligned)
        cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", f"{max(0, t0):.3f}", "-i", src,
               "-t", f"{max(0.1, t1 - t0):.3f}", "-c", "copy", "-movflags", "+faststart", dst]
        r = subprocess.run(cmd, capture_output=True, timeout=600)
    return r.returncode == 0 and Path(dst).exists()
