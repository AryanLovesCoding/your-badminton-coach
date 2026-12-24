"""Image -> court state: calibration, gate, players (A/B), B's stance, shuttle pixel, 3-D camera."""
from __future__ import annotations

import time

import cv2
import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y
from ..court import rotate_180
from ..features.stance import COCO17_TO_JOINTS, stance_features
from .camera import COURT_CORNERS_M, CourtCamera, apply_h, homography_from_corners, order_corners
from .court_detect import _Scorer, court_mat_mask, detect_court, white_line_mask
from .gate import evaluate_gate
from .pose import Person, get_detector
from .shuttle import get_shuttle_detector

KP_CONF_MIN = 0.3


def _person_dict(p: Person, H, swap: bool) -> dict:
    fx, fy = p.feet_px()
    cx, cy = apply_h(H, [[fx, fy]])[0] if H is not None else (np.nan, np.nan)
    if swap and H is not None:
        cx, cy = rotate_180(cx, cy)
    d = {
        "bbox": [round(float(v), 1) for v in p.bbox],
        "score": round(p.score, 3),
        "feet_px": [round(fx, 1), round(fy, 1)],
        "court_xy": None if H is None else [round(float(cx), 3), round(float(cy), 3)],
        "keypoints": None if p.keypoints is None else np.round(p.keypoints, 2).tolist(),
        "stance": None,
    }
    if p.keypoints is not None:
        kp = p.keypoints[COCO17_TO_JOINTS]
        if kp[:, 2].mean() > KP_CONF_MIN and (kp[:, 2] > 0.15).all():
            st = stance_features(kp[:, :2])
            if swap:
                st["lateral_lean"] = -st["lateral_lean"]
                st["racket_side"] = "left" if st["racket_side"] == "right" else "right"
            d["stance"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}
    return d


def _user_corner_court(img, corners) -> dict:
    corners = order_corners(corners)
    mat = court_mat_mask(img)
    scorer = _Scorer(white_line_mask(img, mat), mat)
    Hm2i, _ = cv2.findHomography(COURT_CORNERS_M, corners)
    return {"corners": corners, "score": max(scorer.score(Hm2i), 0.61), "mat_fraction": 0.0 if mat is None else float(mat.mean()),
            "user": True}


def analyze_image(img: np.ndarray, corners=None, swap: bool = False) -> dict:
    t0 = time.time()
    h, w = img.shape[:2]
    timings = {}
    court = _user_corner_court(img, corners) if corners is not None else detect_court(img)
    timings["court_ms"] = round(1000 * (time.time() - t0))
    corners_ok = court["corners"] is not None
    H = homography_from_corners(court["corners"]) if corners_ok else None      # image -> court
    t1 = time.time()
    det = get_detector()
    people = det.detect(img)
    timings["pose_ms"] = round(1000 * (time.time() - t1))

    feet = []
    for p in people:
        feet.append(tuple(apply_h(H, [p.feet_px()])[0]) if H is not None else None)
    gate = evaluate_gate(court, feet)

    shuttle = None
    cam = None
    if H is not None:
        H_c2i = np.linalg.inv(H)
        cam = CourtCamera(H_c2i, w, h)
        if swap:  # planner works in the hitter frame: rotate world points before projecting
            M = np.array([[-1, 0, 0, COURT_WIDTH], [0, -1, 0, COURT_LENGTH], [0, 0, 1, 0], [0, 0, 0, 1.0]])
            cam.P = cam.P @ M
        t2 = time.time()
        boxes = [p.bbox for p in people]
        sd = get_shuttle_detector().detect(img, court_poly=court["corners"], people_boxes=boxes)
        timings["shuttle_ms"] = round(1000 * (time.time() - t2))
        shuttle = {"px": None if sd.xy is None else [round(sd.xy[0], 1), round(sd.xy[1], 1)], "score": round(sd.score, 3),
                   "method": sd.method, "candidates": [[round(c[0], 1), round(c[1], 1), round(c[2], 3)] for c in sd.candidates[:5]]}

    near = far = None
    doubles = {"detected": False, "near": 0, "far": 0}
    if H is not None:
        cands = [(p, xy) for p, xy in zip(people, feet)
                 if -1.2 <= xy[0] <= COURT_WIDTH + 1.2 and -1.5 <= xy[1] <= COURT_LENGTH + 1.5]
        inside = [(p, xy) for p, xy in cands if -0.3 <= xy[0] <= COURT_WIDTH + 0.3 and -0.5 <= xy[1] <= COURT_LENGTH + 0.5]
        n_near = sum(1 for _, xy in inside if xy[1] > NET_Y)
        n_far = len(inside) - n_near
        # doubles: two people inside the court on both sides of the net
        doubles = {"detected": bool(n_near >= 2 and n_far >= 2), "near": n_near, "far": n_far}
        spx = shuttle["px"] if shuttle and shuttle.get("px") else None

        # inside-the-lines people first (umpires & line judges stand outside), then confidence; in
        # doubles the player closest to the shuttle is the one playing it ("you" on the near side)
        def rank(c):
            x, y = c[1]
            ins = 0 <= x <= COURT_WIDTH and 0 <= y <= COURT_LENGTH
            if doubles["detected"] and spx is not None:
                b = c[0].bbox
                d = np.hypot((b[0] + b[2]) / 2 - spx[0], (b[1] + b[3]) / 2 - spx[1])
                return (ins, -d)
            return (ins, c[0].score)
        nc = [c for c in cands if c[1][1] > NET_Y]
        fc = [c for c in cands if c[1][1] <= NET_Y]
        near = max(nc, key=rank)[0] if nc else None
        far = max(fc, key=rank)[0] if fc else None
    a_p, b_p = (far, near) if swap else (near, far)
    players = {n: (None if p is None else _person_dict(p, H, swap)) for n, p in (("A", a_p), ("B", b_p))}

    H_hitter = None
    if H is not None:
        H_hitter = H
        if swap:
            R = np.array([[-1, 0, COURT_WIDTH], [0, -1, COURT_LENGTH], [0, 0, 1.0]])
            H_hitter = R @ H
    timings["total_ms"] = round(1000 * (time.time() - t0))
    return {
        "image_size": [w, h],
        "corners": None if not corners_ok else np.round(court["corners"], 2).tolist(),
        "corners_source": "user" if court.get("user") else ("auto" if corners_ok else "none"),
        "court_fit": round(float(court["score"]), 3),
        "homography": None if H_hitter is None else (H_hitter / H_hitter[2, 2]).tolist(),
        "camera": None if cam is None else {"P": cam.P.tolist(), "f": cam.f, "swap": swap},
        "swap": swap,
        "gate": gate,
        "pose_backend": det.backend,
        "people": [{"bbox": [round(float(v), 1) for v in p.bbox], "score": round(p.score, 3),
                    "court_xy": None if xy is None else [round(float(xy[0]), 2), round(float(xy[1]), 2)]} for p, xy in zip(people, feet)],
        "players": players,
        "doubles": doubles,
        "shuttle": shuttle,
        "timings": timings,
        "_cam": cam,
    }
