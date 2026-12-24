"""Coaching helpers for the video report (pure numpy: no torch, no LightGBM).

* `normalise_corners`  - court corners always in the near-side-camera order (near baseline at the
                         bottom of the image, x = 0 on the image left), so a fit that came out rotated
                         or mirrored can't swap the halves.
* `fit_to_view`        - squash the height of a flight so it stays inside the frame (a clear's 7 m apex
                         is above a broadcast frame: drawn as-is it points "into the stands").
* `draw_check`         - should a recommendation be drawn ON the footage? Only when the camera fit is
                         good and the target ring lands inside the detected court in the image.
* `phase_windows`      - incoming / outgoing phases of the near player ("you") from the hit times.
* `explain_rally`      - why a point was lost (or won), in plain language, from the recovery distance,
                         reach physics, the last shots' win chances and the outcome.
* `rate_shots`         - GOOD / OK / FIX for each of your shots, so the coaching only speaks up when it matters
                         (a well-played shot gets a quiet "well played" instead of a correction).
* `rank_shot_clips`    - your FIX shots per rally (up to 3) and the match's top shots to fix.
* `did_well`           - one "what you did well" line for the match report.
"""
from __future__ import annotations

import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y, SINGLES_MARGIN
from ..physics.reach import Mover, intercept, time_to_cover

FIT_MIN = 0.6           # court_fit below this: don't draw on the footage
RING_R = 0.42           # radius of the yellow target ring (m)
TOP_MARGIN = 0.04       # flights are squashed to stay this far (fraction of the height) below the top edge
MAX_RISE = 0.22         # ... and to rise at most this far (fraction of the height) above their higher end
REPLY_LEAD = 0.4        # the reply line and the recovery ring appear this long before your contact
LATE_M = 1.2
# shot ratings (win chance given away against the best option from the same contact; tuned on the real
# stitched match so that about a fifth of your shots are flagged, README "Feedback thresholds")
GOOD_GAP = 0.08         # within 8 points of the best option (or the best itself): GOOD
FIX_GAP = 0.15          # 15 points or more given away: FIX
LED_TO_LOSS_GAP = 0.08  # your last shot before their winner, if it gave away more than a GOOD shot would: FIX
LABEL = {"net_shot": "Net shot", "net_kill": "Net kill", "push": "Push", "drive": "Drive", "drop": "Drop",
         "smash": "Smash", "clear": "Clear", "lift": "Lift", "serve": "Serve", "unknown": "Shot"}
VERB = {"smash": "smashed", "drop": "dropped", "clear": "cleared", "lift": "lifted", "drive": "drove it",
        "push": "pushed", "net_shot": "played a net shot", "net_kill": "killed it at the net", "serve": "served",
        "unknown": "hit it"}
WHY_BEST = {
    "smash": "a steep shot from that height gives them the least time",
    "clear": "it pushes them to the back and buys you time to recover",
    "lift": "it buys you time to get back to the middle",
    "drop": "it brings them forward while you hold the centre",
    "net_shot": "a tight net shot forces them to lift",
    "push": "it keeps them under pressure without giving them an easy lift",
    "drive": "a flat, fast shot keeps them on the back foot",
    "net_kill": "the shuttle was above the tape, so you could hit down",
}


def article(w: str) -> str:
    return "an" if w[:1].lower() in "aeiou" else "a"


# ------------------------------------------------------------------------------------ geometry
def normalise_corners(corners) -> np.ndarray:
    """Reorder 4 court corners (image px, in COURT_CORNERS_M order: (0,0), (W,0), (W,L), (0,L)) so the
    near baseline (y = L) is the lower one in the image and x = 0 is on the image left. A fit that
    came out rotated by 180 deg or mirrored is turned back; a correct one is returned unchanged."""
    c = np.asarray(corners, float).reshape(4, 2).copy()
    if (c[2, 1] + c[3, 1]) / 2 < (c[0, 1] + c[1, 1]) / 2:     # halves swapped: rotate by 180 deg
        c = c[[2, 3, 0, 1]]
    if c[0, 0] > c[1, 0]:                                       # mirrored left-right
        c = c[[1, 0, 3, 2]]
    return c


def in_poly(pts, poly) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(-1, 2)
    poly = np.asarray(poly, float).reshape(-1, 2)
    inside = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > pts[:, 1]) != (yj > pts[:, 1])) & (
            pts[:, 0] < (xj - xi) * (pts[:, 1] - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def ring_points(x, y, r=RING_R, n=24) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([x + r * np.cos(a), y + r * np.sin(a), np.zeros(n)])


def fit_to_view(geom, path3d, top: float = TOP_MARGIN, max_rise: float = MAX_RISE):
    """Squash the flight's height above the straight line between its end heights until its image
    projection stays below the top edge and rises at most `max_rise` of the frame height above its
    higher end (an illustration that stays calm). Returns (path3d, squash factor 0..1)."""
    P = np.asarray(path3d, float).reshape(-1, 3)
    if len(P) < 2:
        return P, 1.0
    ends_v = geom.project3d(P[[0, -1]])[:, 1]
    limit = max(top * geom.h, float(ends_v.min()) - max_rise * geom.h)
    t = np.linspace(0, 1, len(P))
    base = P[0, 2] + (P[-1, 2] - P[0, 2]) * t
    lift = P[:, 2] - base

    def at(f):
        Q = P.copy()
        Q[:, 2] = base + f * lift
        return float(np.min(geom.project3d(Q)[:, 1])) >= limit, Q

    good, Q = at(1.0)
    if good:
        return Q, 1.0
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = (lo + hi) / 2
        if at(mid)[0]:
            lo = mid
        else:
            hi = mid
    return at(lo)[1], lo


def camera_sane(geom) -> tuple[bool, float]:
    """The 3-D camera must reproduce the court corners it was fitted to, with the near half lower."""
    uv = geom.project3d(np.column_stack([[0, COURT_WIDTH, COURT_WIDTH, 0], [0, 0, COURT_LENGTH, COURT_LENGTH], np.zeros(4)]))
    err = float(np.max(np.hypot(*(uv - geom.corners).T))) / geom.diag
    near_below = (geom.corners[2, 1] + geom.corners[3, 1]) > (geom.corners[0, 1] + geom.corners[1, 1])
    return bool(err < 0.01 and near_below), err


def draw_check(geom, court_fit, target_xy, flight3d=None) -> dict:
    """Can the recommendation be drawn on the footage? -> {'ok', 'reason'}.

    Needs a good court fit, a sane camera, the target ring (projected) inside the detected court
    polygon and the image, and the (squashed) flight inside the frame."""
    if court_fit is not None and court_fit < FIT_MIN:
        return {"ok": False, "reason": "court_fit"}
    sane, _ = camera_sane(geom)
    if not sane:
        return {"ok": False, "reason": "camera"}
    ring = geom.project3d(ring_points(target_xy[0], target_xy[1]))
    if not in_poly(ring, geom.corners).all():
        return {"ok": False, "reason": "off_court"}
    if flight3d is not None and len(flight3d):
        uv = geom.project3d(np.asarray(flight3d, float))
        tol = 0.01
        if (uv[:, 0].min() < -tol * geom.w or uv[:, 0].max() > (1 + tol) * geom.w or uv[:, 1].min() < -tol * geom.h
                or uv[:, 1].max() > (1 + tol) * geom.h):
            return {"ok": False, "reason": "off_frame"}
    return {"ok": True, "reason": None}


def clamp_court(xy, half: str, margin: float = 0.1):
    """Clamp a court point into the singles court on one half ('near' or 'far'), for drawing."""
    x = float(np.clip(xy[0], SINGLES_MARGIN + margin, COURT_WIDTH - SINGLES_MARGIN - margin))
    if half == "near":
        y = float(np.clip(xy[1], NET_Y + margin, COURT_LENGTH - margin))
    else:
        y = float(np.clip(xy[1], margin, NET_Y - margin))
    return [round(x, 2), round(y, 2)]


# ------------------------------------------------------------------------------------ phases
def phase_windows(shots, t0: float, t1: float, side: str = "near") -> list[dict]:
    """Phases of `side`'s play from the hit times.

    incoming: from the opponent's hit to your contact (your recommendation is shown here; the reply
              line and recovery ring from REPLY_LEAD s before your contact). Ends AT your contact.
    outgoing: from your contact to the opponent's next hit (or the end of the rally): nothing is
              recommended on the footage (the shuttle is on its way to their side)."""
    out = []
    for k, s in enumerate(shots):
        if s["side"] != side:
            continue
        tk = float(s["t"])
        if k > 0 and shots[k - 1]["side"] != side:
            a = float(shots[k - 1]["t"])
            out.append({"kind": "incoming", "shot": k, "t0": round(a, 3), "t1": round(tk, 3),
                        "reply_from": round(max(a, tk - REPLY_LEAD), 3)})
        nxt = shots[k + 1]["t"] if k + 1 < len(shots) else t1
        out.append({"kind": "outgoing", "shot": k, "t0": round(tk, 3), "t1": round(float(max(tk, nxt)), 3)})
    return out


# ------------------------------------------------------------------------------------ language
def side_word(xy, receiver: str) -> str:
    """forehand / backhand / body side of a right-handed receiver for a landing at court xy."""
    x = float(xy[0])
    left = x < COURT_WIDTH / 2 - 0.8
    right = x > COURT_WIDTH / 2 + 0.8
    if not (left or right):
        return "body"
    # the near player faces away from the camera (their left = image left = small x); the far one faces it
    if receiver == "near":
        return "backhand" if left else "forehand"
    return "forehand" if left else "backhand"


def depth_word(xy) -> str:
    d = abs(float(xy[1]) - NET_Y)
    return "front" if d < 2.2 else ("mid" if d < 4.5 else "rear")


def place(xy, receiver: str) -> str:
    """'backhand rear corner', 'forehand side', 'front of the court', ..."""
    sw, dw = side_word(xy, receiver), depth_word(xy)
    if sw == "body":
        return {"front": "front of the court", "mid": "body", "rear": "back of the court"}[dw]
    return {"rear": f"{sw} rear corner", "front": f"{sw} side at the net", "mid": f"{sw} side"}[dw]


def _pct(x) -> str:
    return f"{round(100 * x)}%"


def _opp_reach(opp_shot, start_xy, level="advanced"):  # level: yours (name or 0..3)
    """Could you reach the opponent's shot from start_xy (their contact = time 0)? -> intercept dict."""
    path = opp_shot.get("path3d")
    if not path or start_xy is None:
        return None
    P = np.asarray(path, float)
    dt = float(opp_shot.get("path_dt") or 0.05)
    tt = np.arange(len(P)) * dt
    try:
        return intercept(P, tt, np.asarray(start_xy, float), 0.0, Mover.for_level(level))
    except Exception:  # noqa: BLE001
        return None


def explain_rally(rally, level="advanced") -> dict | None:
    """`level`: YOUR level (name or 0..3), for your movement physics."""
    """Why the point was lost or won, concretely. -> {'title', 'text', 'facts'} or None."""
    shots = rally.get("shots") or []
    o = rally.get("outcome") or {}
    w = o.get("winner")
    if w is None or not shots:
        return None
    how = o.get("how")
    mine = [k for k, s in enumerate(shots) if s["side"] == "near"]
    theirs = [k for k, s in enumerate(shots) if s["side"] == "far"]
    last = shots[-1]
    facts = {"how": how}
    parts = []
    if w == "far":
        title = "Why you lost the point"
        if last["side"] == "near" and how in ("out", "net"):
            fb = last.get("feedback") or {}
            what = "went into the net" if how == "net" else "landed out"
            if how == "out" and o.get("inside_m") is not None and o["inside_m"] < 0:
                what = f"landed {abs(o['inside_m']):.1f} m out"
            parts.append(f"Your {LABEL.get(last['type'], 'shot').lower()} from {last.get('contact_z', 0):.1f} m {what}.")
            if fb and fb.get("delta", 0) > 0.03:
                b = fb["best"]
                parts.append(f"{article(b['label']).capitalize()} {b['label'].lower()} to the {b['zone'].replace('-', ' ')} "
                             f"was the safer choice (+{round(100 * fb['delta'])}%).")
            else:
                parts.append("The choice was fine: aim half a metre inside the lines and clear the tape with height to spare.")
            return {"title": title, "text": " ".join(parts), "facts": facts}
        k_opp = theirs[-1] if theirs else None
        if k_opp is None:
            return {"title": title, "text": o.get("reason") or "Your opponent won the point.", "facts": facts}
        os_ = shots[k_opp]
        land = o.get("landing") if o.get("landing") and o["landing"][1] > NET_Y else None
        where = f" to your {place(land, 'near')}" if land else ""
        parts.append(f"They {VERB.get(os_['type'], 'hit it')} from {os_.get('contact_z', 0):.1f} m{where}.")
        k_me = max([k for k in mine if k < k_opp], default=None)
        if k_me is not None:
            fb = shots[k_me].get("feedback") or {}
            rc = fb.get("recovery") or {}
            d = rc.get("distance_m")
            if d is not None:
                mv = Mover.for_level(level)
                late_s = float(time_to_cover(max(0.0, d - 0.3), mv.accel, mv.vmax))
                facts.update(recovery_m=d, late_s=round(late_s, 2))
                if d > 0.6:
                    parts.append(f"You were {d:.1f} m from the recovery spot when they hit, about {late_s:.1f} s of running behind.")
                else:
                    parts.append(f"You had recovered well ({d:.1f} m from the ideal spot).")
                r_act = _opp_reach(os_, rc.get("actual"), level)
                r_ideal = _opp_reach(os_, rc.get("ideal"), level)
                if r_act is not None and r_ideal is not None:
                    facts.update(reach_actual=bool(r_act["reachable"]), reach_ideal=bool(r_ideal["reachable"]))
                    if r_ideal["reachable"] and not r_act["reachable"]:
                        parts.append(f"From the recovery spot you could have reached it ({max(0.0, r_ideal['margin']):.2f} s to spare).")
                    elif not r_ideal["reachable"] and d > 0.6:
                        parts.append("Even from the ideal spot it was hard to reach, so the shot before set it up.")
            if fb and fb.get("delta", 0) > 0.03:
                b, p = fb["best"], fb["played"]
                if b["shot"] == p["shot"]:
                    parts.append(f"Your {p['label'].lower()} placed to the {b['zone'].replace('-', ' ')} instead of the "
                                 f"{p['zone'].replace('-', ' ')} would have kept you in the rally (+{round(100 * fb['delta'])}%).")
                else:
                    parts.append(f"{article(b['label']).capitalize()} {b['label'].lower()} to the {b['zone'].replace('-', ' ')} instead of your "
                                 f"{p['label'].lower()} would have kept you in the rally (+{round(100 * fb['delta'])}%).")
        return {"title": title, "text": " ".join(parts), "facts": facts}
    title = "How you won the point"
    if last["side"] == "far" and how in ("out", "net"):
        parts.append(f"Their {LABEL.get(last['type'], 'shot').lower()} {'went into the net' if how == 'net' else 'landed out'}.")
        k_me = max([k for k in mine if k < len(shots) - 1], default=None)
        if k_me is not None and shots[k_me].get("feedback"):
            p = shots[k_me]["feedback"]["played"]
            parts.append(f"Your {p['label'].lower()} before it put them under pressure ({_pct(p['p_win'])} win chance).")
        return {"title": title, "text": " ".join(parts), "facts": facts}
    k_me = mine[-1] if mine else None
    if k_me is None:
        return {"title": title, "text": o.get("reason") or "You won the point.", "facts": facts}
    s = shots[k_me]
    land = o.get("landing") if o.get("landing") and o["landing"][1] < NET_Y else None
    where = f" to their {place(land, 'far')}" if land else ""
    frm = f" from {s['contact_z']:.1f} m" if s.get("contact_z") else ""
    dist = o.get("receiver_distance_m")
    txt = f"Your {LABEL.get(s['type'], 'shot').lower()}{frm} went{where}" if where else f"Your {LABEL.get(s['type'], 'shot').lower()}{frm} won it"
    txt += f"; they were {dist:.1f} m from it." if dist is not None else "."
    parts.append(txt)
    return {"title": title, "text": " ".join(parts), "facts": facts}


# ------------------------------------------------------------------------------------ shot clips
def _verdict(s, own_error: str | None) -> str:
    fb = s.get("feedback") or {}
    name = LABEL.get(s.get("stroke") or s["type"], "Shot")
    z = s.get("contact_z")
    frm = f" from {z:.1f} m" if z else ""
    p = fb.get("played") or {}
    if own_error:
        head = f"{name} {'into the net' if own_error == 'net' else 'out'}{frm}"
    else:
        head = f"{name} to the {p['zone'].replace('-', ' ')}" if p.get("zone") else f"{name}{frm}"
    if fb and fb.get("delta", 0) > 0.03:
        b = fb["best"]
        if b["shot"] == p.get("shot"):
            return f"{head}: to the {b['zone'].replace('-', ' ')} was +{round(100 * fb['delta'])}%"
        return f"{head}: {article(b['label'])} {b['label'].lower()} was +{round(100 * fb['delta'])}%"
    if (fb.get("recovery") or {}).get("late"):
        return f"{head}, then a late recovery ({fb['recovery']['distance_m']:.1f} m off)"
    return head


def explain_shot(s, own_error: str | None = None, rec_actual: dict | None = None) -> str:
    """2-3 sentences: what you did, what to do instead and why, and how to recover."""
    fb = s.get("feedback") or {}
    adv = s.get("advice") or {}
    name = LABEL.get(s.get("stroke") or s["type"], "Shot").lower()
    z = s.get("contact_z")
    out = []
    p = fb.get("played")
    what = f"You played {article(name)} {name}" + (f" from {z:.1f} m" if z else "")
    if p:
        what += f" to their {p['zone'].replace('-', ' ')} ({_pct(p['p_win'])} win chance)"
    if own_error:
        what += ", and it " + ("went into the net" if own_error == "net" else "landed out")
    out.append(what + ".")
    b = fb.get("best") or adv.get("best")
    if b and (not p or fb.get("delta", 0) > 0.03):
        why = WHY_BEST.get(b["shot"], "it scores better from there")
        same = p is not None and b["shot"] == p["shot"]
        lead = (f"The same shot to the {b['zone'].replace('-', ' ')} was better ({_pct(b['p_win'])})" if same else
                f"{article(b['label']).capitalize()} {b['label'].lower()} to the {b['zone'].replace('-', ' ')} was better ({_pct(b['p_win'])})")
        out.append(f"{lead}: {why}.")
    elif p:
        out.append("The choice was right; the problem came after it.")
    rep = adv.get("reply") or {}
    tail = f" Expect {article(rep['label'])} {rep['label'].lower()} back." if rep.get("label") else ""
    if own_error:
        if (adv.get("recovery") or {}).get("point"):
            out.append("With the safer shot, get back to the white ring before they hit.")
    elif rec_actual and rec_actual.get("distance_m") is not None and rec_actual.get("late"):
        out.append(f"Then get back to the white ring: you were {rec_actual['distance_m']:.1f} m from it when they hit.{tail}")
    elif (adv.get("recovery") or {}).get("point"):
        out.append(f"Then get back to the white ring before they hit.{tail}")
    return " ".join(out[:3])


def rank_shot_clips(rallies, per_rally: int = 3, top: int = 10, pre: float = 1.2, post: float = 1.0):
    """Your worst shots: win chance given away, the shot that lost the point, and late recovery before
    a lost point. Sets rally['shot_clips'] (0-3 per rally) and returns the match's top `top`.
    A clip runs from `pre` s before the opponent's previous hit to `post` s after your hit,
    clamped to the rally."""
    allc = []
    for ri, r in enumerate(rallies):
        shots = r.get("shots") or []
        o = r.get("outcome") or {}
        lost = r.get("result") == "lost" or o.get("winner") == "far"
        mine = [k for k, s in enumerate(shots) if s["side"] == "near" and k > 0]
        last_mine = mine[-1] if mine else None
        cl = []
        for k in mine:
            s = shots[k]
            fb = s.get("feedback") or {}
            if not fb and not (lost and k == last_mine):
                continue
            if s.get("rating") and s["rating"]["rating"] != "fix":
                continue    # only shots that really need fixing
            score = max(0.0, float(fb.get("delta") or 0.0))
            own_error = None
            if lost and k == len(shots) - 1 and o.get("how") in ("out", "net"):
                own_error = o["how"]
                score += 0.15
            rc = fb.get("recovery") or {}
            if lost and k == last_mine and not own_error:
                score += 0.05
                if rc.get("late"):
                    score += 0.08
            if score < 0.05:
                continue
            prev_t = shots[k - 1]["t"]
            t0 = max(float(r["t0"]), float(prev_t) - pre)
            t1 = min(float(r["t1"]), float(s["t"]) + post)
            t1 = max(t1, min(float(r["t1"]), float(s["t"]) + 0.2))
            cl.append({"rally": ri, "shot": k, "t": round(float(s["t"]), 3), "t0": round(t0, 3), "t1": round(t1, 3),
                       "score": round(score, 3), "own_error": own_error, "verdict": _verdict(s, own_error),
                       "explanation": explain_shot(s, own_error, rc if rc else None)})
        cl.sort(key=lambda c: -c["score"])
        r["shot_clips"] = sorted(cl[:per_rally], key=lambda c: c["t"])
        allc += cl[:per_rally]
    allc.sort(key=lambda c: -c["score"])
    return allc[:top]


# ------------------------------------------------------------------------------------ GOOD / OK / FIX
ZONE_WORDS = {"rear": "the back", "mid": "the middle", "front": "the net"}


def _zone_phrase(zone: str | None) -> str:
    z = (zone or "").replace("-", " ")
    if not z:
        return ""
    depth, _, side = z.partition(" ")
    if depth == "rear" and side in ("left", "right"):
        return f"the rear {side} corner"
    if depth == "front" and side in ("left", "right"):
        return f"the {side} side of the net"
    if side == "centre":
        return {"rear": "deep down the middle", "mid": "the middle", "front": "the middle of the net"}.get(depth, z)
    return f"the {z}"


def praise(s, won_point: bool = False, k: int = 0) -> str:
    """A short positive note for a GOOD shot, worded from the shot, where it went and what happened."""
    fb = s.get("feedback") or {}
    p = fb.get("played") or {}
    shot = s.get("stroke") or s.get("type") or "shot"
    name = LABEL.get(shot, "Shot").lower()
    where = _zone_phrase(p.get("zone"))
    if won_point:
        opts = [f"Well played: that {name} won the point", f"Winner! The {name}{' to ' + where if where else ''} was too good for them"]
        return opts[k % 2]
    best = fb.get("best") or {}
    spot_on = fb.get("delta") is not None and fb["delta"] <= 0.01 and best.get("shot") == p.get("shot")
    if spot_on:
        opts = [f"Spot on: the best shot from there{', to ' + where if where else ''}",
                f"Exactly right: {article(name)} {name}{' to ' + where if where else ''} was the best option"]
        return opts[k % 2]
    if shot in ("smash", "net_kill", "drive", "push"):
        opts = [f"Nice: that {name} kept them under pressure", f"Good attack: the {name}{' to ' + where if where else ''} took time away from them"]
    elif shot in ("clear", "lift"):
        opts = [f"Well played: good placement to {where}" if where else "Well played: good length",
                f"Good reset: the {name}{' to ' + where if where else ''} bought you time"]
    elif shot in ("drop", "net_shot"):
        opts = [f"Nice touch: the {name}{' to ' + where if where else ''} made them come forward",
                f"Well played: the placement was right{', ' + where if where else ''}"]
    else:
        opts = [f"Well played: good placement{' to ' + where if where else ''}", "Good shot: that kept you in control"]
    return opts[k % len(opts)]


def rate_shots(rally) -> dict:
    """Rate each of your shots (near side, after the serve): GOOD / OK / FIX. Sets shot['rating'] =
    {'rating', 'why', 'note'} and returns the counts.

    FIX:  an error into the net / out that lost the point, or >= FIX_GAP win chance given away against the
          best option, or your last shot before their winner when it gave away >= LED_TO_LOSS_GAP.
    GOOD: the shot that won you the point, or within GOOD_GAP of the best option.
    OK:   everything in between (and shots we couldn't compare)."""
    shots = rally.get("shots") or []
    o = rally.get("outcome") or {}
    res = rally.get("result") or ("won" if o.get("winner") == "near" else "lost" if o.get("winner") == "far" else "unclear")
    mine = [k for k, s in enumerate(shots) if s["side"] == "near" and k > 0]
    last_mine = mine[-1] if mine else None
    counts = {"good": 0, "ok": 0, "fix": 0}
    for k in mine:
        s = shots[k]
        fb = s.get("feedback") or {}
        d = fb.get("delta")
        own_error = res == "lost" and k == len(shots) - 1 and o.get("how") in ("out", "net")
        won_it = res == "won" and k == last_mine and o.get("how") in ("winner", "forced_error", "out", "net") \
            and (o.get("how") in ("winner", "forced_error") or k < len(shots) - 1)
        led_to_loss = res == "lost" and k == last_mine and not own_error and d is not None and d >= LED_TO_LOSS_GAP
        if own_error:
            r, why = "fix", "net" if o.get("how") == "net" else "out"
        elif d is not None and d >= FIX_GAP:
            r, why = "fix", "gap"
        elif led_to_loss:
            r, why = "fix", "led_to_loss"
        elif won_it and (d is None or d < FIX_GAP):
            r, why = "good", "won_point"
        elif d is not None and d <= GOOD_GAP:
            r, why = "good", "close_to_best"
        else:
            r, why = "ok", "gap" if d is not None else "not_compared"
        note = praise(s, why == "won_point", k) if r == "good" else ("Fine choice" if r == "ok" else None)
        s["rating"] = {"rating": r, "why": why, "note": note, "delta": None if d is None else round(float(d), 3)}
        counts[r] += 1
    rally["ratings"] = counts
    return counts


def did_well(rallies) -> dict | None:
    """'Your clears to the rear corners were well placed: 7 of 9 rated good.' -> {'title', 'text', ...} or None."""
    by = {}
    for r in rallies:
        for s in r.get("shots") or []:
            rt = (s.get("rating") or {}).get("rating")
            if s["side"] != "near" or rt is None:
                continue
            d = by.setdefault(s.get("stroke") or s["type"], {"n": 0, "good": 0, "zones": {}})
            d["n"] += 1
            if rt == "good":
                d["good"] += 1
                z = ((s.get("feedback") or {}).get("played") or {}).get("zone")
                if z:
                    d["zones"][z] = d["zones"].get(z, 0) + 1
    cand = [(st, d) for st, d in by.items() if d["n"] >= 3 and d["good"] / d["n"] >= 0.5]
    tot = sum(d["n"] for d in by.values())
    good = sum(d["good"] for d in by.values())
    if not cand:
        if tot >= 3 and good:
            return {"title": "What you did well", "text": f"{good} of your {tot} shots were rated good: close to the best option, or they won the point.",
                    "good": good, "n": tot}
        return None
    st, d = max(cand, key=lambda t: (t[1]["good"] / t[1]["n"]) * np.sqrt(t[1]["good"]))
    name = LABEL.get(st, st).lower()
    plural_name = name + ("es" if name.endswith(("sh", "ch")) else "s")
    zs = d["zones"]
    where = ""
    if zs:
        z = max(zs, key=zs.get)
        corners = sum(v for k2, v in zs.items() if k2 in ("rear-left", "rear-right"))
        rear = sum(v for k2, v in zs.items() if k2.startswith("rear"))
        if zs[z] >= 0.7 * d["good"]:
            where = f" to {_zone_phrase(z)}"
        elif corners >= 0.6 * d["good"]:
            where = " to the rear corners"
        elif rear >= 0.6 * d["good"]:
            where = " to the back"
    verb = "well placed" if st in ("clear", "lift", "drop", "net_shot", "push") else "well chosen"
    text = f"Your {plural_name}{where} were {verb}: {d['good']} of {d['n']} rated good."
    return {"title": "What you did well", "text": text, "stroke": st, "good": d["good"], "n": d["n"],
            "all_good": good, "all_n": tot}
