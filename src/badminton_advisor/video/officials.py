"""Reading the officials after a rally: line judges' arm signals (pure numpy, no torch, no LightGBM).

BWF line judges sit on chairs outside the court, in line with the line they watch, and signal every
call the moment the shuttle lands:

* OUT        - both arms extended horizontally to the sides
* IN         - the right arm extended down toward the line (pointing at the floor)
* UNSIGHTED  - both hands covering the eyes

The vision worker runs YOLO pose on the frames from ~0.2 s to ~3 s after the shuttle lands (until the
broadcast cuts away) and on a few frames just before the landing (each judge's resting pose), and
stores the raw people. This module, used by the coach process, keeps the seated people outside the
court on the extension of a line, classifies their arm pose from the COCO keypoints (angles of the
shoulder-elbow-wrist chain relative to the torso), votes over the frames, ignores a pose the judge
was already in before the landing, and associates the call with the line nearest the landing.

The umpire (the high chair at the net post) is detected, and a clearly raised arm is recorded, but it
is never used to decide a point: from a camera behind the baseline the direction the umpire points
(toward the near or the far half) is foreshortened and can't be read reliably.
"""
from __future__ import annotations

import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y, SINGLES_MARGIN

# COCO-17 keypoints
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
KP_MIN = 0.3            # keypoint confidence to use it
CALLS = ("out", "in", "unsighted")
MIN_FRAMES = 2          # a call needs this many frames that agree
MIN_FRAMES_IN = 3       # IN (one arm pointing down) is the subtle signal: a hand resting on a lap can look alike
LINE_ASSOC = 0.75       # m: a judge's call is used when their line is this close to where the shuttle came down
LINE_TOL = 1.3          # m: a person counts as "in line with" a line within this distance of its extension
OFF_COURT = 0.6         # m: and at least this far outside the doubles court


def _ang(a, b) -> float:
    """Angle between 2-D vectors (degrees)."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def _ok(kp, *idx) -> bool:
    return all(kp[i, 2] >= KP_MIN for i in idx)


def arm_features(kp, side: str) -> dict | None:
    """One arm ('left' = the person's left, COCO 5/7/9; 'right' = 6/8/10) relative to the torso.

    Returns {'from_up': angle of shoulder->wrist from the torso's up axis (0 = straight up, 90 = out to
    the side, 180 = straight down), 'elbow': elbow angle (180 = straight), 'reach': shoulder->wrist
    distance in shoulder widths, 'lateral': wrist distance outward from the shoulder along the
    shoulder line, in shoulder widths (positive = away from the body)} or None."""
    kp = np.asarray(kp, float)
    sh, el, wr = (L_SH, L_EL, L_WR) if side == "left" else (R_SH, R_EL, R_WR)
    other = R_SH if side == "left" else L_SH
    if not _ok(kp, sh, el, wr, other):
        return None
    S, E, Wr, O = kp[sh, :2], kp[el, :2], kp[wr, :2], kp[other, :2]
    sw = float(np.linalg.norm(S - O))
    if sw < 2.0:
        return None
    mid_sh = (S + O) / 2
    if _ok(kp, L_HIP, R_HIP):
        up = mid_sh - (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2
    else:
        up = np.array([0.0, -1.0]) * sw * 1.5
    # a torso shorter than ~0.6 shoulder widths is foreshortened or wrongly detected: use image up
    if np.linalg.norm(up) < 0.6 * sw:
        up = np.array([0.0, -1.0]) * sw * 1.5
    out = (S - O) / sw                                   # unit vector from the other shoulder to this one
    v = Wr - S
    return {"from_up": _ang(v, up), "elbow": _ang(S - E, Wr - E), "reach": float(np.linalg.norm(v)) / sw,
            "lateral": float(np.dot(v, out)) / sw}


def classify_signal(kp) -> tuple[str, float]:
    """Arm pose of one person -> ('out' | 'in' | 'unsighted' | 'none', confidence 0..1).

    The rules follow the BWF signals; thresholds were set on rendered stick poses (tests) and checked on
    broadcast frames by eye."""
    kp = np.asarray(kp, float).reshape(-1, 3)
    if kp.shape[0] < 13 or not _ok(kp, L_SH, R_SH):
        return "none", 0.0
    sw = float(np.linalg.norm(kp[L_SH, :2] - kp[R_SH, :2]))
    if sw < 2.0:
        return "none", 0.0
    L, R = arm_features(kp, "left"), arm_features(kp, "right")
    # UNSIGHTED: both wrists at the eyes (within ~0.6 shoulder widths of the eye / nose), elbows bent
    face = [kp[i, :2] for i in (L_EYE, R_EYE, NOSE) if kp[i, 2] >= KP_MIN]
    if face and _ok(kp, L_WR, R_WR):
        fc = np.mean(face, axis=0)
        dl = np.linalg.norm(kp[L_WR, :2] - fc) / sw
        dr = np.linalg.norm(kp[R_WR, :2] - fc) / sw
        bent = (L is None or L["elbow"] < 110) and (R is None or R["elbow"] < 110)
        if dl < 0.65 and dr < 0.65 and bent:
            return "unsighted", float(np.clip(1.15 - 0.6 * max(dl, dr), 0.5, 0.95))
    # OUT: both arms straight and horizontal, out to the sides
    if L is not None and R is not None:
        def horiz(a):
            return (60 <= a["from_up"] <= 120) and a["elbow"] >= 140 and a["lateral"] >= 0.9 and a["reach"] >= 1.0
        if horiz(L) and horiz(R):
            dev = max(abs(L["from_up"] - 90), abs(R["from_up"] - 90))
            return "out", float(np.clip(0.95 - dev / 60, 0.55, 0.95))
    # IN: the right arm straight and pointing down (at the line), reaching away from the hip, while the
    # left arm is NOT also held out (that would be a half-made OUT)
    if R is not None and R["from_up"] >= 140 and R["elbow"] >= 150 and R["reach"] >= 1.25:
        left_out = L is not None and 60 <= L["from_up"] <= 120 and L["elbow"] >= 140 and L["lateral"] >= 0.9
        if not left_out:
            # a relaxed arm hangs at the side, touching the body: a pointed arm is clearly away from the hip
            away = abs(R["lateral"]) >= 0.35 or R["from_up"] <= 165
            if away:
                return "in", float(np.clip(0.55 + (R["reach"] - 1.25) * 0.4, 0.5, 0.85))
    return "none", 0.0


def umpire_raised_arm(kp) -> str | None:
    """'left' / 'right' (image side) if one arm is clearly raised above the head, else None. Recorded only."""
    kp = np.asarray(kp, float).reshape(-1, 3)
    for side, (sh, wr) in (("left", (L_SH, L_WR)), ("right", (R_SH, R_WR))):
        if _ok(kp, sh, wr, L_SH, R_SH):
            sw = float(np.linalg.norm(kp[L_SH, :2] - kp[R_SH, :2]))
            if sw > 2 and kp[wr, 1] < kp[sh, 1] - 1.2 * sw:
                return "left" if kp[wr, 0] < kp[sh, 0] else "right"
    return None


# ------------------------------------------------------------------------------------ who is who
SIDE_LINES = {"left sideline": SINGLES_MARGIN, "right sideline": COURT_WIDTH - SINGLES_MARGIN}
BASE_LINES = {"far baseline": 0.0, "near baseline": COURT_LENGTH}


def role_of(court_xy) -> dict | None:
    """Where an off-court person sits -> {'role': 'line_judge', 'line': name, 'orient': 'side'|'base', 'value'}
    or {'role': 'umpire'}; None for anyone else (coaches, crowd, players)."""
    x, y = float(court_xy[0]), float(court_xy[1])
    in_x = -OFF_COURT <= x <= COURT_WIDTH + OFF_COURT
    in_y = -OFF_COURT <= y <= COURT_LENGTH + OFF_COURT
    if in_x and in_y:
        return None
    if not in_x and abs(y - NET_Y) < 1.3 and abs(x - (0.0 if x < 0 else COURT_WIDTH)) < 3.5:
        return {"role": "umpire"}
    if y < -1.0 or y > COURT_LENGTH + 1.0:          # behind a baseline, in line with a sideline
        for name, lx in SIDE_LINES.items():
            if abs(x - lx) < LINE_TOL:
                return {"role": "line_judge", "line": name, "orient": "side", "value": lx,
                        "end": "far" if y < NET_Y else "near"}
    if x < -1.0 or x > COURT_WIDTH + 1.0:           # beside the court, in line with a baseline
        for name, ly in BASE_LINES.items():
            if abs(y - ly) < LINE_TOL:
                return {"role": "line_judge", "line": name, "orient": "base", "value": ly,
                        "end": "far" if ly < NET_Y else "near"}
    return None


def lines_near(landing, tol: float = LINE_ASSOC):
    """The singles boundaries within `tol` m of a landing point, or of any point of a landing segment
    [[x0, y0], [x1, y1]]. None when the landing is unknown (any judge's call is then considered)."""
    if landing is None:
        return None
    L = np.asarray(landing, float)
    if not np.all(np.isfinite(L)):
        return None
    pts = [L] if L.ndim == 1 else [L[0] + f * (L[1] - L[0]) for f in np.linspace(0, 1, 9)]
    out = set()
    for q in pts:
        x, y = float(q[0]), float(q[1])
        d = {"left sideline": abs(x - SINGLES_MARGIN), "right sideline": abs(x - (COURT_WIDTH - SINGLES_MARGIN)),
             "far baseline": abs(y), "near baseline": abs(y - COURT_LENGTH)}
        out |= {k for k, v in d.items() if v <= tol}
        out.add(min(d, key=d.get))
    return out


def nearest_line(xy) -> tuple[str, float]:
    """The singles boundary nearest a landing point and the distance to it (m)."""
    x, y = float(xy[0]), float(xy[1])
    d = {"left sideline": abs(x - SINGLES_MARGIN), "right sideline": abs(x - (COURT_WIDTH - SINGLES_MARGIN)),
         "far baseline": abs(y - 0.0), "near baseline": abs(y - COURT_LENGTH)}
    k = min(d, key=d.get)
    return k, d[k]


def _feet(bbox, kp):
    kp = None if kp is None else np.asarray(kp, float).reshape(-1, 3)
    if kp is not None and kp.shape[0] >= 17:
        ank = kp[[15, 16]]
        good = ank[ank[:, 2] > 0.3]
        if len(good):
            return float(good[:, 0].mean()), float(good[:, 1].max())
    return (bbox[0] + bbox[2]) / 2, bbox[3]


def _feet_seen(kp) -> bool:
    kp = np.asarray(kp, float).reshape(-1, 3)
    return kp.shape[0] >= 17 and bool((kp[[15, 16], 2] > 0.3).any())


def _people_roles(geom, people):
    out = []
    for bbox, score, kp in people:
        if kp is None or score < 0.25:
            continue
        cxy = geom.to_court([_feet(bbox, kp)])[0]
        if not np.all(np.isfinite(cxy)):
            continue
        ro = role_of(cxy)
        if ro is None:
            continue
        out.append({"bbox": list(map(float, bbox)), "court_xy": [float(cxy[0]), float(cxy[1])], "kp": np.asarray(kp, float),
                    "feet": _feet_seen(kp), **ro})
    return out


def _match(tracks, item, tol_px):
    cx, cy = (item["bbox"][0] + item["bbox"][2]) / 2, (item["bbox"][1] + item["bbox"][3]) / 2
    best, bd = None, tol_px
    for k, t in enumerate(tracks):
        d = np.hypot(t["c"][0] - cx, t["c"][1] - cy)
        if d < bd:
            best, bd = k, d
    return best


def read_officials(raw: dict | None, geom, landing_xy=None) -> dict:
    """Votes the line judges' signals after one rally.

    raw: {'pre': [(t, people)], 'post': [(t, people)], 'cut_at': t | None} from the vision worker, people
    = [(bbox, score, keypoints (17, 3))] in work-scale pixels. landing_xy: where the shuttle came down
    (court m), to pick the judge of the nearest line.
    Returns {'call': 'in'|'out'|'unsighted'|None, 'confidence', 'line', 'judges_visible', 'frames_after',
    'judges': [...], 'umpire': {...}|None, 'note'}."""
    res = {"call": None, "confidence": 0.0, "line": None, "judges_visible": 0, "frames_after": 0, "judges": [],
           "umpire": None, "note": ""}
    if not raw or geom is None:
        res["note"] = "no frames after the landing"
        return res
    post = raw.get("post") or []
    res["frames_after"] = len(post)
    if not post:
        res["note"] = "the broadcast cut away as the shuttle landed" if raw.get("cut_at") is not None else "no frames after the landing"
        return res
    tol_px = 0.05 * geom.diag
    tracks: list[dict] = []
    for phase in ("pre", "post"):
        for t, people in raw.get(phase) or []:
            for it in _people_roles(geom, people):
                k = _match(tracks, it, tol_px)
                lab, conf = classify_signal(it["kp"])
                up = umpire_raised_arm(it["kp"]) if it["role"] == "umpire" else None
                c = ((it["bbox"][0] + it["bbox"][2]) / 2, (it["bbox"][1] + it["bbox"][3]) / 2)
                if k is None:
                    tracks.append({"c": c, "role": it["role"], "line": it.get("line"), "value": it.get("value"),
                                   "orient": it.get("orient"), "end": it.get("end"), "court_xy": it["court_xy"],
                                   "pre": [], "post": [], "umpire_arm": [], "feet": 0})
                    k = len(tracks) - 1
                tr = tracks[k]
                tr["c"] = c
                tr[phase].append((lab, conf))
                tr["feet"] += int(it["feet"])
                if up:
                    tr["umpire_arm"].append(up)
    judges = [t for t in tracks if t["role"] == "line_judge" and t["post"]]
    res["judges_visible"] = len(judges)
    ump = [t for t in tracks if t["role"] == "umpire" and t["post"]]
    if ump:
        arms = [a for t in ump for a in t["umpire_arm"]]
        res["umpire"] = {"visible": True, "raised_arm": max(set(arms), key=arms.count) if arms else None, "used": False}
    want = lines_near(landing_xy)
    votes = []
    cut = raw.get("cut_at") is not None
    for t in judges:
        seq = [l for l, _ in t["post"]]
        labs = [l for l in seq if l != "none"]
        if not labs:
            res["judges"].append({"line": t["line"], "end": t["end"], "call": None, "frames": len(t["post"])})
            continue
        top = max(set(labs), key=labs.count)
        # the longest run of frames holding that signal (one missed frame allowed inside the run)
        best, run, gap = 0, 0, 0
        for l in seq:
            if l == top:
                run, gap = run + 1, 0
            elif gap == 0 and run:
                gap = 1
            else:
                run, gap = 0, 0
            best = max(best, run)
        n = best
        ends_held = seq[-1] == top
        pre_same = sum(1 for l, _ in t["pre"] if l == top)
        conf = float(np.mean([c for l, c in t["post"] if l == top]))
        ok = n >= MIN_FRAMES and pre_same <= max(0, len(t["pre"]) // 3)
        if top == "in":
            ok = ok and n >= MIN_FRAMES_IN and t["feet"] >= n
        if not ok and n == 1 and pre_same == 0 and (len(seq) == 1 or (cut and ends_held)):
            # one frame only, right as the broadcast cut away: accept only the unmistakable signals
            ok = top in ("out", "unsighted") and conf >= 0.75
        res["judges"].append({"line": t["line"], "end": t["end"], "call": top if ok else None, "frames": len(t["post"]),
                              "agree": n, "already_before": pre_same})
        if ok and (want is None or t["line"] in want):
            votes.append((top, conf * min(1.0, n / 3), t["line"]))
    if not votes:
        res["note"] = ("no line judge visible" if not judges else
                       "the line judge for that line didn't signal clearly" if want else "no clear signal")
        return res
    calls = [v[0] for v in votes]
    if len(set(calls)) > 1:
        res["note"] = "the line judges disagree"
        return res
    res.update(call=calls[0], confidence=round(float(np.mean([v[1] for v in votes])), 3), line=votes[0][2],
               note=f"{len(votes)} line judge{'s' if len(votes) > 1 else ''} signalled {calls[0].upper()}")
    return res
