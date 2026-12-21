"""FastAPI backend (v2): photo analysis, rally planning, live what-if updates, and the web UI."""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi.concurrency import run_in_threadpool
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import ASSETS_DIR, COURT_LENGTH, COURT_WIDTH, NET_Y, REPORTS_DIR, SHOT_LABELS, SHOT_TYPES, SINGLES_MARGIN, SKILL_LEVELS
from ..court import DEFAULT_OPP_BASE, court_lines, zone_name, zone_rect
from ..data.tracknet import REAL_FRAMES_DIR
from ..models.advisor import BUNDLE_FILE, EXECUTION_SIGMA, Advisor
from ..models.planner import INCOMING_TYPES, Planner
from .vision_worker import run_vision, shutdown as shutdown_vision, warm_up as warm_up_vision

log = logging.getLogger("badminton_advisor")
STATIC_DIR = Path(__file__).parent / "static"
SAMPLE_IMAGE = ASSETS_DIR / "sample_frame.jpg"

@asynccontextmanager
async def _lifespan(_app):
    warm_up_vision()  # start the vision worker and load its models in the background
    yield
    shutdown_vision()


app = FastAPI(title="Badminton Shot Advisor", version="2.0.0", lifespan=_lifespan)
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
    level_override: Optional[str] = None
    accuracy: str = "advanced"
    ball_round: int = Field(6, ge=1, le=60)
    target: Optional[list[float]] = None
    shot: Optional[str] = None


class WhatIfBody(BaseModel):
    contact: list[float] = Field(min_length=3, max_length=3)
    b_pos: list[float] = Field(min_length=2, max_length=2)
    prev_shot: str = "unknown"
    level: str = "advanced"
    accuracy: str = "advanced"
    ball_round: int = 6
    b_stance: Optional[dict] = None
    target: list[float] = Field(min_length=2, max_length=2)
    shot: Optional[str] = None


def _check(body):
    acc = getattr(body, "accuracy", "advanced")
    if acc not in EXECUTION_SIGMA:
        raise HTTPException(422, f"accuracy must be one of {list(EXECUTION_SIGMA)}")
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


def _plan_state(plan: dict, accuracy: str, ball_round: int, b_stance) -> dict:
    return {"contact": plan["contact"], "b_pos": plan["b_pos"], "prev_shot": plan["incoming"]["type"],
            "level": plan["level"], "accuracy": accuracy, "ball_round": ball_round, "b_stance": b_stance}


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
    p = get_planner().plan(
        body.a_pos, body.b_pos, incoming=body.incoming.model_dump() if body.incoming else None, b_stance=body.b_stance,
        level_override=body.level_override, accuracy=body.accuracy, ball_round=body.ball_round,
        target=body.target, shot=body.shot)
    p["state"] = _plan_state(p, body.accuracy, body.ball_round, body.b_stance)
    return JSONResponse(_clean(p))


@app.post("/api/whatif")
def whatif(body: WhatIfBody):
    _check(body)
    st = body.model_dump()
    return JSONResponse(_clean(get_planner().whatif(st, body.target, body.shot)))


@app.post("/api/analyze")
async def analyze(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    corners: Optional[str] = Form(None),
    swap: bool = Form(False),
    level_override: Optional[str] = Form(None),
    accuracy: str = Form("advanced"),
):
    t0 = time.time()
    if file is not None:
        img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "Could not read that file as an image.")
    elif sample_id:
        img = cv2.imread(str(_sample_path(sample_id)))
    else:
        raise HTTPException(400, "Send an image file or a sample_id.")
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
    vision = await run_in_threadpool(run_vision, img, pts, swap)
    cam = vision.pop("_cam")
    vision["scale"] = scale
    result = {"vision": vision, "plan": None}
    if vision["gate"]["is_rally"]:
        p = get_planner().plan_from_vision(vision, cam, level_override=level_override, accuracy=accuracy)
        p["state"] = _plan_state(p, accuracy, 6, vision["players"]["B"]["stance"])
        result["plan"] = p
    result["ms"] = round(1000 * (time.time() - t0))
    return JSONResponse(_clean(result))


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
