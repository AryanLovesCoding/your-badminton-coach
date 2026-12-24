"""FastAPI backend (v2): photo analysis, rally planning, live what-if updates, and the web UI."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
from fastapi.concurrency import run_in_threadpool
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import ASSETS_DIR, COURT_LENGTH, COURT_WIDTH, NET_Y, REPORTS_DIR, SHOT_LABELS, SHOT_TYPES, SINGLES_MARGIN, SKILL_LEVELS
from ..court import DEFAULT_OPP_BASE, court_lines, zone_name, zone_rect
from ..data.tracknet import REAL_FRAMES_DIR
from ..models.advisor import BUNDLE_FILE, EXECUTION_SIGMA, Advisor
from ..models import levels as LV
from ..models.planner import INCOMING_TYPES, Planner
from .vision_worker import run_vision, shutdown as shutdown_vision, warm_up as warm_up_vision
from . import video_jobs

log = logging.getLogger("badminton_advisor")
STATIC_DIR = Path(__file__).parent / "static"
SAMPLE_IMAGE = ASSETS_DIR / "sample_frame.jpg"

@asynccontextmanager
async def _lifespan(_app):
    warm_up_vision()  # start the vision worker and load its models in the background
    yield
    video_jobs.shutdown()
    shutdown_vision()


app = FastAPI(title="Your Badminton Coach", version="6.0.0", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@lru_cache(maxsize=1)
def get_planner() -> Planner:
    if not BUNDLE_FILE.exists():
        raise RuntimeError("Model bundle missing - run `python scripts/train.py` first.")
    return Planner(Advisor.load())


def _samples() -> list[dict]:
    out = [{"id": p.stem, "kind": "synthetic", "url": f"/api/sample/{p.stem}"} for p in sorted(ASSETS_DIR.glob("sample_frame*.jpg"))]
    if REAL_FRAMES_DIR.exists():
        out += [{"id": p.stem, "kind": "real", "url": f"/api/sample/{p.stem}"} for p in sorted(REAL_FRAMES_DIR.glob("*.jpg"))]
    return out


def _sample_path(sid: str) -> Path:
    for base in (ASSETS_DIR, REAL_FRAMES_DIR):
        p = base / f"{sid}.jpg"
        if p.exists() and p.resolve().parent == base.resolve():
            return p
    raise HTTPException(404, "unknown sample")


class Incoming(BaseModel):
    type: Optional[str] = None
    landing: list[float] = Field(min_length=2, max_length=2)


class PlanBody(BaseModel):
    a_pos: list[float] = Field(default_factory=lambda: [3.05, 10.6], min_length=2, max_length=2)
    b_pos: list[float] = Field(default_factory=lambda: list(DEFAULT_OPP_BASE), min_length=2, max_length=2)
    incoming: Optional[Incoming] = None
    b_stance: Optional[dict] = None
    level_override: Optional[Union[float, str]] = None    # the opponent's level (name or 0..3); kept for old clients
    accuracy: Union[float, str] = "advanced"              # your level (name or 0..3); kept for old clients
    you_level: Optional[float] = Field(None, ge=0, le=3)  # 0 beginner .. 3 professional (the sliders)
    opp_level: Optional[float] = Field(None, ge=0, le=3)
    ball_round: int = Field(6, ge=1, le=60)
    target: Optional[list[float]] = None
    shot: Optional[str] = None


class WhatIfBody(BaseModel):
    contact: list[float] = Field(min_length=3, max_length=3)
    b_pos: list[float] = Field(min_length=2, max_length=2)
    prev_shot: str = "unknown"
    level: Union[float, str] = "advanced"      # the opponent's level
    accuracy: Union[float, str] = "advanced"   # your level
    ball_round: int = 6
    b_stance: Optional[dict] = None
    target: list[float] = Field(min_length=2, max_length=2)
    shot: Optional[str] = None


def _level_ok(v, what: str):
    if v is None or v == "":
        return
    try:
        LV.level_value(v)
    except (ValueError, TypeError):
        raise HTTPException(422, f"{what} must be one of {list(EXECUTION_SIGMA)} or a number from 0 to 3")


def _check(body):
    _level_ok(getattr(body, "accuracy", "advanced"), "accuracy")
    _level_ok(getattr(body, "level_override", None), "level_override")
    _level_ok(getattr(body, "level", None), "level")
    shot = getattr(body, "shot", None)
    if shot and shot not in SHOT_TYPES:
        raise HTTPException(422, f"shot must be one of {SHOT_TYPES}")
    inc = getattr(body, "incoming", None)
    if inc is not None and inc.type and inc.type not in INCOMING_TYPES:
        raise HTTPException(422, f"incoming.type must be one of {INCOMING_TYPES}")


def _clean(o):
    """JSON-safe: NaN / inf -> None, numpy scalars -> python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _plan_state(plan: dict, ball_round: int, b_stance) -> dict:
    """What /api/whatif needs to reuse the plan's candidate grid (levels as numbers 0..3)."""
    return {"contact": plan["contact"], "b_pos": plan["b_pos"], "prev_shot": plan["incoming"]["type"],
            "level": plan["levels"]["opponent"], "accuracy": plan["levels"]["you"], "ball_round": ball_round,
            "b_stance": b_stance}


def _lv(v):
    """A level from a form / JSON field: numbers stay numbers, names stay names, '' -> None."""
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_bundle": BUNDLE_FILE.exists(), "samples": len(_samples())}


@app.get("/api/meta")
def meta():
    metrics = {}
    mf = REPORTS_DIR / "metrics.json"
    if mf.exists():
        m = json.loads(mf.read_text())
        metrics = {"data": m.get("data"), "win_auc": m["win_model"]["lightgbm_calibrated"]["auc"]}
    return {
        "court": {"length": COURT_LENGTH, "width": COURT_WIDTH, "net_y": NET_Y, "singles_margin": SINGLES_MARGIN,
                  "lines": court_lines(), "opp_base": DEFAULT_OPP_BASE},
        "zones": {h: [{"id": z, "name": zone_name(z), "rect": zone_rect(z, h)} for z in range(9)] for h in ("opponent", "hitter")},
        "shot_types": SHOT_TYPES, "shot_labels": SHOT_LABELS, "incoming_types": INCOMING_TYPES,
        "skill_levels": SKILL_LEVELS, "accuracy_levels": list(EXECUTION_SIGMA), "metrics": metrics,
        "levels": {"min": 0, "max": 3, "stops": [LV.NAMES[i] for i in range(4)], "default_you": LV.DEFAULT_YOU},
        "samples": _samples(),
    }


@app.get("/api/samples")
def samples():
    return _samples()


@app.get("/api/sample/{sid}")
def sample(sid: str):
    return FileResponse(_sample_path(sid), media_type="image/jpeg")


@app.post("/api/plan")
def plan(body: PlanBody):
    _check(body)
    lo = _lv(body.level_override)
    p = get_planner().plan(
        body.a_pos, body.b_pos, incoming=body.incoming.model_dump() if body.incoming else None, b_stance=body.b_stance,
        level_override=lo if isinstance(lo, str) else None, accuracy=_lv(body.accuracy), ball_round=body.ball_round,
        target=body.target, shot=body.shot, you_level=body.you_level,
        opp_level=body.opp_level if body.opp_level is not None else (lo if isinstance(lo, float) else None))
    p["state"] = _plan_state(p, body.ball_round, body.b_stance)
    return JSONResponse(_clean(p))


@app.post("/api/whatif")
def whatif(body: WhatIfBody):
    _check(body)
    st = body.model_dump()
    st["level"], st["accuracy"] = _lv(st["level"]), _lv(st["accuracy"])
    return JSONResponse(_clean(get_planner().whatif(st, body.target, body.shot)))


_VCACHE: "OrderedDict[str, tuple]" = OrderedDict()
_VLOCK = threading.Lock()


def _vision_cache_get(key):
    with _VLOCK:
        v = _VCACHE.get(key)
        if v is not None:
            _VCACHE.move_to_end(key)
        return v


def _vision_cache_put(key, val):
    with _VLOCK:
        _VCACHE[key] = val
        while len(_VCACHE) > 6:
            _VCACHE.popitem(last=False)


@app.post("/api/analyze")
async def analyze(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    corners: Optional[str] = Form(None),
    swap: bool = Form(False),
    level_override: Optional[str] = Form(None),
    accuracy: str = Form("advanced"),
    you_level: Optional[float] = Form(None, ge=0, le=3),
    opp_level: Optional[float] = Form(None, ge=0, le=3),
):
    t0 = time.time()
    _level_ok(accuracy, "accuracy")
    _level_ok(level_override, "level_override")
    if file is not None:
        raw = await file.read()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "Could not read that file as an image.")
        ckey = hashlib.md5(raw).hexdigest()
    elif sample_id:
        img = cv2.imread(str(_sample_path(sample_id)))
        ckey = f"sample:{sample_id}"
    else:
        raise HTTPException(400, "Send an image file or a sample_id.")
    ckey = f"{ckey}|{bool(swap)}|{corners or ''}"
    scale = 1.0
    if max(img.shape[:2]) > 1920 or img.shape[1] < 960:
        scale = 1280 / img.shape[1]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    pts = None
    if corners:
        try:
            pts = np.asarray(json.loads(corners), dtype=float).reshape(4, 2) * scale
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, f"corners must be a JSON list of 4 [x, y] points: {e}")
    hit = _vision_cache_get(ckey)
    if hit is None:
        vision = await run_in_threadpool(run_vision, img, pts, swap)
        cam = vision.pop("_cam")
        vision["scale"] = scale
        _vision_cache_put(ckey, (copy.deepcopy(vision), cam))
    else:   # the same photo again (a level slider moved): only the planning runs
        vision, cam = copy.deepcopy(hit[0]), hit[1]
    result = {"vision": vision, "plan": None}
    if vision["gate"]["is_rally"]:
        lo = _lv(level_override)
        p = get_planner().plan_from_vision(vision, cam, level_override=lo if isinstance(lo, str) else None,
                                           accuracy=_lv(accuracy), you_level=you_level,
                                           opp_level=opp_level if opp_level is not None else (lo if isinstance(lo, float) else None))
        p["state"] = _plan_state(p, 6, vision["players"]["B"]["stance"])
        result["plan"] = p
    result["ms"] = round(1000 * (time.time() - t0))
    return JSONResponse(_clean(result))


# ============================================================================ video analysis
VIDEO_MIME = {".mp4": "video/mp4", ".m4v": "video/x-m4v", ".mov": "video/quicktime", ".webm": "video/webm",
              ".mkv": "video/x-matroska", ".avi": "video/x-msvideo"}


def _job_dir(job_id: str) -> Path:
    try:
        return video_jobs.manager().job_dir(job_id)
    except KeyError:
        raise HTTPException(404, "No such video job (it may have been cleaned up). Upload the video again.")


@app.get("/api/video/capabilities")
def video_capabilities():
    from ..video.io import VIDEO_EXTS, ffmpeg_exe

    return {"ffmpeg": ffmpeg_exe() is not None, "max_upload_mb": video_jobs.MAX_UPLOAD_MB, "presets": list(video_jobs.PRESETS),
            "extensions": sorted(VIDEO_EXTS)}


@app.post("/api/video")
async def video_upload(request: Request, filename: Optional[str] = None, preset: str = "fast", accuracy: str = "advanced"):
    """Upload a video. Either a multipart form with a `file` field (curl -F file=@match.mp4), or the raw
    bytes as the request body with ?filename=... (what the web UI does). Streamed to disk."""
    from ..video.io import VIDEO_EXTS

    if preset not in video_jobs.PRESETS:
        raise HTTPException(422, f"preset must be one of {list(video_jobs.PRESETS)}")
    _level_ok(accuracy, "accuracy")
    limit = video_jobs.MAX_UPLOAD_MB * 1024 * 1024
    clen = request.headers.get("content-length")
    if clen and clen.isdigit() and int(clen) > limit + 1024 * 1024:
        raise HTTPException(413, f"That file is larger than the {video_jobs.MAX_UPLOAD_MB} MB limit. "
                                 "Export it at 1080p or 720p, or trim it, and try again.")
    ctype = request.headers.get("content-type", "")
    mgr = video_jobs.manager()
    written = 0
    if ctype.startswith("multipart/form-data"):
        try:
            form = await request.form(max_part_size=limit)
        except TypeError:  # older Starlette
            form = await request.form()
        up = form.get("file")
        if up is None or not hasattr(up, "read"):
            raise HTTPException(400, "Send the video in a form field called 'file'.")
        name = up.filename or "video.mp4"
        preset = str(form.get("preset") or preset)
        if preset not in video_jobs.PRESETS:
            raise HTTPException(422, f"preset must be one of {list(video_jobs.PRESETS)}")
    else:
        up = None
        name = filename or "video.mp4"
    ext = Path(name).suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(415, f"'{ext or name}' isn't a video format we read. Use MP4, MOV, M4V or WebM.")
    job_id, dest = mgr.new_job(name, preset, accuracy)
    try:
        with open(dest, "wb") as f:
            if up is not None:
                while True:
                    chunk = await up.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > limit:
                        raise HTTPException(413, f"That file is larger than the {video_jobs.MAX_UPLOAD_MB} MB limit.")
                    f.write(chunk)
            else:
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > limit:
                        raise HTTPException(413, f"That file is larger than the {video_jobs.MAX_UPLOAD_MB} MB limit.")
                    f.write(chunk)
    except HTTPException:
        mgr.discard(job_id)
        raise
    except Exception as e:  # noqa: BLE001 - e.g. the browser went away mid-upload
        mgr.discard(job_id)
        raise HTTPException(400, f"The upload didn't finish: {e}")
    if written < 1024:
        mgr.discard(job_id)
        raise HTTPException(400, "The uploaded file is empty.")
    mgr.submit(job_id)
    return {"job_id": job_id, "bytes": written}


@app.get("/api/video/{job_id}/status")
def video_status(job_id: str):
    _job_dir(job_id)
    return JSONResponse(_clean(video_jobs.manager().status(job_id)))


@app.post("/api/video/{job_id}/cancel")
def video_cancel(job_id: str):
    _job_dir(job_id)
    m = video_jobs.manager().cancel(job_id)
    return {"id": job_id, "state": m.get("state")}


@app.get("/api/video/{job_id}/report")
def video_report(job_id: str):
    d = _job_dir(job_id)
    p = d / "report.json"
    if not p.exists():
        st = video_jobs.manager().status(job_id)
        raise HTTPException(409 if st["state"] in ("queued", "running") else 404,
                            st.get("error") or "The report isn't ready yet.")
    return FileResponse(p, media_type="application/json", headers={"Cache-Control": "no-store"})


@app.post("/api/video/{job_id}/kind")
def video_kind(job_id: str, kind: str = Form(...)):
    _job_dir(job_id)
    if kind not in ("rally", "match"):
        raise HTTPException(422, "kind must be 'rally' or 'match'")
    try:
        return video_jobs.manager().set_kind(job_id, kind)
    except FileNotFoundError:
        raise HTTPException(409, "The report isn't ready yet.")


class LevelsBody(BaseModel):
    you_level: float = Field(LV.DEFAULT_YOU, ge=0, le=3)
    opp_level: Optional[float] = Field(None, ge=0, le=3)    # None: the level estimated from their stance


@app.post("/api/video/{job_id}/levels")
def video_levels(job_id: str, body: LevelsBody):
    """Change your level and the opponent's for a finished video: re-runs only the coaching step (the LightGBM
    coach process, a few seconds; the vision step is not repeated). Poll /status until recoach.state is 'done'
    with recoach.done_seq == the returned seq, then fetch /report again."""
    _job_dir(job_id)
    try:
        return video_jobs.manager().recoach(job_id, body.you_level, body.opp_level)
    except FileNotFoundError as e:
        raise HTTPException(409, str(e))


def _range_response(path: Path, request: Request, media_type: str, filename: Optional[str] = None):
    """Serve a file with HTTP Range support (Safari requires 206 partial responses for <video>)."""
    size = path.stat().st_size
    rng = request.headers.get("range")
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
    if filename:
        headers["Content-Disposition"] = f'attachment; filename="{filename}"'

    def stream(start: int, end: int, chunk: int = 1024 * 1024):
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                b = f.read(min(chunk, left))
                if not b:
                    break
                left -= len(b)
                yield b

    if not rng or not rng.strip().lower().startswith("bytes="):
        headers["Content-Length"] = str(size)
        return StreamingResponse(stream(0, size - 1), media_type=media_type, headers=headers)
    spec = rng.strip()[6:].split(",")[0].strip()
    try:
        a, b = spec.split("-", 1)
        if a == "":                       # suffix range: last N bytes
            n = int(b)
            start, end = max(0, size - n), size - 1
        else:
            start = int(a)
            end = int(b) if b else size - 1
    except ValueError:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    if start >= size or start > end:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    end = min(end, size - 1)
    headers.update({"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(end - start + 1)})
    return StreamingResponse(stream(start, end), status_code=206, media_type=media_type, headers=headers)


@app.get("/api/video/{job_id}/media")
def video_media(job_id: str, request: Request):
    d = _job_dir(job_id)
    meta = json.loads((d / "job.json").read_text())
    p = d / meta["input"]
    if not p.exists():
        raise HTTPException(404, "The video file is gone.")
    return _range_response(p, request, VIDEO_MIME.get(meta["ext"], "application/octet-stream"))


@app.head("/api/video/{job_id}/media")
def video_media_head(job_id: str):
    d = _job_dir(job_id)
    meta = json.loads((d / "job.json").read_text())
    p = d / meta["input"]
    return Response(headers={"Accept-Ranges": "bytes", "Content-Length": str(p.stat().st_size)},
                    media_type=VIDEO_MIME.get(meta["ext"], "application/octet-stream"))


@app.get("/api/video/{job_id}/clip/{n}")
async def video_clip(job_id: str, n: int, request: Request):
    """Cut rally n out of the original video (ffmpeg) and send it as a download."""
    from ..video.io import cut_clip, ffmpeg_exe

    d = _job_dir(job_id)
    if ffmpeg_exe() is None:
        raise HTTPException(501, "Clip download needs ffmpeg (pip install imageio-ffmpeg).")
    rp = d / "report.json"
    if not rp.exists():
        raise HTTPException(409, "The report isn't ready yet.")
    rep = json.loads(rp.read_text())
    if not 0 <= n < len(rep["rallies"]):
        raise HTTPException(404, "No such rally.")
    r = rep["rallies"][n]
    meta = json.loads((d / "job.json").read_text())
    out = d / "clips" / f"rally_{n + 1:03d}.mp4"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        st = float((rep.get("time_base") or {}).get("start_time") or 0.0)
        ok = await run_in_threadpool(cut_clip, str(d / meta["input"]), str(out), max(st, r["t0"] - 1.0), r["t1"] + 1.0, st)
        if not ok:
            raise HTTPException(500, "ffmpeg couldn't cut this clip.")
    stem = Path(meta.get("filename") or "match").stem.replace('"', "")[:40]
    return _range_response(out, request, "video/mp4", filename=f"{stem}-rally-{n + 1}.mp4")


def _shot(d: Path, n: int, k: int):
    """(report, rally, shot, clip window) for rally n, shot k; 404 if missing."""
    rp = d / "report.json"
    if not rp.exists():
        raise HTTPException(409, "The report isn't ready yet.")
    rep = json.loads(rp.read_text())
    if not 0 <= n < len(rep["rallies"]):
        raise HTTPException(404, "No such rally.")
    r = rep["rallies"][n]
    if not 0 <= k < len(r["shots"]):
        raise HTTPException(404, "No such shot.")
    s = r["shots"][k]
    clip = next((c for c in r.get("shot_clips") or [] if c["shot"] == k), None)
    if clip is None:   # any shot: from 1.2 s before the previous hit to 1 s after this one, inside the rally
        prev = r["shots"][k - 1]["t"] if k > 0 else s["t"] - 1.0
        clip = {"t0": max(r["t0"], prev - 1.2), "t1": min(r["t1"], s["t"] + 1.0)}
    return rep, r, s, clip


def make_thumb(video_path: str, t: float, out: Path, width: int = 320) -> bool:
    """A still at time t (presentation time), JPEG, OpenCV only (runs in the API process: no torch)."""
    from ..video.io import probe, read_frame_at

    info = probe(video_path)
    f = read_frame_at(info, max(info.start_time, t), width)
    if f is None:
        return False
    out.parent.mkdir(exist_ok=True)
    return bool(cv2.imwrite(str(out), f, [cv2.IMWRITE_JPEG_QUALITY, 84]))


@app.get("/api/video/{job_id}/thumb/{n}/{k}")
async def video_thumb(job_id: str, n: int, k: int):
    """Thumbnail of rally n, shot k: the frame at your contact (cached in the job folder)."""
    d = _job_dir(job_id)
    _, _, s, _ = _shot(d, n, k)
    out = d / "thumbs" / f"r{n:03d}_s{k:03d}.jpg"
    if not out.exists():
        meta = json.loads((d / "job.json").read_text())
        ok = await run_in_threadpool(make_thumb, str(d / meta["input"]), float(s["t"]), out)
        if not ok:
            raise HTTPException(500, "Couldn't read that frame of the video.")
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/video/{job_id}/shotclip/{n}/{k}")
async def video_shot_clip(job_id: str, n: int, k: int, request: Request):
    """Cut just one shot (from before the opponent's previous hit to just after yours) as a download."""
    from ..video.io import cut_clip, ffmpeg_exe

    d = _job_dir(job_id)
    if ffmpeg_exe() is None:
        raise HTTPException(501, "Clip download needs ffmpeg (pip install imageio-ffmpeg).")
    rep, _, _, clip = _shot(d, n, k)
    meta = json.loads((d / "job.json").read_text())
    out = d / "clips" / f"shot_r{n + 1:03d}_s{k + 1:03d}.mp4"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        st = float((rep.get("time_base") or {}).get("start_time") or 0.0)
        ok = await run_in_threadpool(cut_clip, str(d / meta["input"]), str(out), clip["t0"], clip["t1"], st)
        if not ok:
            raise HTTPException(500, "ffmpeg couldn't cut this clip.")
    stem = Path(meta.get("filename") or "match").stem.replace('"', "")[:40]
    return _range_response(out, request, "video/mp4", filename=f"{stem}-rally-{n + 1}-shot-{k + 1}.mp4")


def main():  # console entry point: `badminton-advisor`
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run("badminton_advisor.app.server:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
