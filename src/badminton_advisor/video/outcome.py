"""Who won the point. Pure numpy.

Decision order (`decide`):
  1. the scoreboard change (the official result), when the score box is legible and changes;
  2. the officials: a line judge's IN / OUT signal (video/officials.py) on the half where the shuttle came down;
  3. where the shuttle landed, from tracking: IN / OUT only when the landing's uncertainty ellipse
     (2 sigma, at least 10 cm) is clear of the line, or the net;
  4. otherwise "Too close to call": the point is not counted for either player.

The winner follows from WHERE the shuttle came down, not from who hit it last (hit attribution is the
noisiest part of the pipeline): inside the court on side X -> X failed to return it, X loses (this
includes a shot into the net that drops on the hitter's own side); outside the lines on side X -> the
opponent hit it out, X wins. The last hitter is only used for the wording ("You hit it out").
"""
from __future__ import annotations

import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y, SINGLES_MARGIN

LINE_TOL = 0.12      # metres: closer than this to a line -> "close call" (line_call, kept for the doubles path)
LINE_MIN = 0.10      # m: tracking never calls IN / OUT closer than this to a line, whatever its sigma
PX_SIGMA = 3.0       # px: where the shuttle rests on the floor, in the image (detection + rest-frame choice)
H_SIGMA = 0.04       # m: court-fit error at the lines
FIT_SIGMA = 0.6      # m: a landing extrapolated from the flight fit (the shuttle was lost before the floor)
FALL_SPEED = 6.7     # m/s: a falling shuttle at terminal velocity (Cohen et al. 2015)
NET_ZONE = 0.35      # m: closer than this to the net, the side it fell on can't be told from one camera
SOURCE_LABEL = {"scoreboard": "From the scoreboard", "officials": "Called by the line judge",
                "landing": "From where the shuttle landed", "unclear": "Too close to call"}


def line_call(xy, singles: bool = True) -> dict:
    """IN / OUT / CLOSE for a landing point, with the signed distance inside the lines (m)."""
    x, y = float(xy[0]), float(xy[1])
    x0 = SINGLES_MARGIN if singles else 0.0
    x1 = COURT_WIDTH - x0
    inside = min(x - x0, x1 - x, y - 0.0, COURT_LENGTH - y)
    call = "IN" if inside > LINE_TOL else ("OUT" if inside < -LINE_TOL else "CLOSE")
    return {"call": call, "inside_m": round(inside, 2)}


def physics_outcome(hits, end, players_xy_at, singles=True, landing_fit=None) -> dict:
    """hits: [{'side', 't', ...}] (chronological); end: rally_end() dict; players_xy_at(side, t)
    -> court xy of the (nearest) player of that side; landing_fit: the last stroke's fitted landing.
    Returns {'winner': 'near'|'far'|None, 'reason', 'how', 'landing', 'call', 'confidence'}."""
    if not hits or end.get("kind") == "none":
        return {"winner": None, "how": "unclear", "reason": "The shuttle track ends too early to call this point.",
                "confidence": 0.0}
    last = hits[-1]
    s = last["side"]
    other = "far" if s == "near" else "near"
    conf = 0.75 if end.get("kind") == "floor" else 0.45
    land = np.asarray(end["court_xy"], float)
    if end.get("kind") != "floor" and landing_fit is not None:
        land = np.asarray(landing_fit, float)
        conf = 0.5
    if not np.all(np.isfinite(land)):
        return {"winner": None, "how": "unclear", "reason": "Lost the shuttle at the end of the rally.", "confidence": 0.0}
    on_side = "near" if land[1] > NET_Y else "far"
    near_net = abs(land[1] - NET_Y) < 0.55
    lc = line_call(land, singles)
    out = {"landing": land.round(2).tolist(), "call": lc["call"], "inside_m": lc["inside_m"], "last_hitter": s}
    if on_side == s or (near_net and on_side == s):
        out.update(winner=other, how="net", reason=f"{_who(s)} put it into the net.", confidence=conf * 0.9)
        return out
    if near_net and lc["call"] != "OUT":
        # dropped just over the net on the other side: a tight net shot that wasn't returned
        pass
    if lc["call"] == "OUT":
        out.update(winner=other, how="out", reason=f"{_who(s)} hit it out ({-lc['inside_m']:.2f} m over the line).",
                   confidence=conf * min(1.0, 0.6 + abs(lc["inside_m"])))
        return out
    rx = players_xy_at(other, end.get("t", last["t"]))
    dist = float(np.hypot(*(np.asarray(rx) - land))) if rx is not None and np.all(np.isfinite(rx)) else np.nan
    if np.isfinite(dist) and dist < 1.3:
        how = "forced_error"
        reason = f"{_who(other)} got there but couldn't return it."
    else:
        how = "winner"
        reason = f"Clean winner by {_who(s, obj=True)}." if s == "near" else f"Clean winner by your opponent."
    if lc["call"] == "CLOSE":
        conf *= 0.6
        reason += " Close to the line."
    out.update(winner=s, how=how, reason=reason, confidence=conf, receiver_distance_m=None if not np.isfinite(dist) else round(dist, 2))
    return out


def _who(side, obj=False):
    return ("you" if obj else "You") if side == "near" else "Your opponent"


def score_winners(rallies_scores, physics_winners):
    """Map score changes to rally winners.

    rallies_scores: per rally (score_before, score_after, game) where scores are (row1, row2) or None.
    physics_winners: per rally 'near'/'far'/None (with confidence) used to learn which scoreboard row
    is the near-side player in each game (players change ends between games, and at 11 in game 3).
    Returns per rally {'winner_row': 0/1 or None, 'winner': side or None, 'source': 'scoreboard'}.
    """
    n = len(rallies_scores)
    rows = [None] * n
    for i, (b, a, g) in enumerate(rallies_scores):
        if b is None or a is None:
            continue
        d0, d1 = a[0] - b[0], a[1] - b[1]
        if (d0, d1) == (1, 0):
            rows[i] = 0
        elif (d0, d1) == (0, 1):
            rows[i] = 1
        elif max(a) == 0 and max(b) >= 20:   # the game ended on this rally: the bigger score won
            rows[i] = 0 if b[0] > b[1] else 1
    # learn row->side per "end" (game; game 3 splits at 11)
    def end_key(i):
        b, a, g = rallies_scores[i]
        g = g or 1
        sc = b or a
        if g >= 3 and sc is not None and max(sc) >= 11:
            return (g, 1)
        return (g, 0)

    votes = {}
    for i in range(n):
        pw = physics_winners[i]
        if rows[i] is None or pw is None or pw[0] is None:
            continue
        k = end_key(i)
        v = votes.setdefault(k, [0.0, 0.0])   # weight for "row 0 is near", "row 0 is far"
        row0_near = (rows[i] == 0) == (pw[0] == "near")
        v[0 if row0_near else 1] += pw[1]
    # players change ends at every end boundary (each game, and at 11 in game 3), so the mapping alternates
    # from one end to the next: pool the votes of ALL ends into one decision (a single wrong call can't flip
    # an end on its own), each end's votes counted with its parity
    keys = sorted({end_key(i) for i in range(n)})
    total = 0.0
    for j, k in enumerate(keys):
        if k in votes:
            total += (votes[k][0] - votes[k][1]) * (1 if j % 2 == 0 else -1)
    first_row0_near = total >= 0
    how = "vote" if votes and total != 0 else "assumed"
    mapping = {k: (how, first_row0_near == (j % 2 == 0)) for j, k in enumerate(keys)}
    out = []
    for i in range(n):
        if rows[i] is None:
            out.append({"winner_row": None, "winner": None, "source": None})
            continue
        how, row0_near = mapping[end_key(i)]
        near_row = 0 if row0_near else 1
        out.append({"winner_row": rows[i], "winner": "near" if rows[i] == near_row else "far", "source": "scoreboard",
                    "mapping": how})
    return out


# ------------------------------------------------------------------------------------ v6: decision chain
def landing_sigma(geom, px, kind: str, court_fit=None) -> tuple[float, float]:
    """1-sigma uncertainty (m) of a landing in court x and y. A shuttle resting on the floor: PX_SIGMA
    pixels through the homography's local Jacobian plus the court-fit error; a landing extrapolated from
    the flight fit: FIT_SIGMA."""
    if kind != "floor" or geom is None or px is None:
        return FIT_SIGMA, FIT_SIGMA
    p = np.asarray(px, float)
    c0 = geom.to_court([p])[0]
    cx = geom.to_court([p + [1.0, 0.0]])[0] - c0
    cy = geom.to_court([p + [0.0, 1.0]])[0] - c0
    J = np.column_stack([cx, cy])
    cov = PX_SIGMA ** 2 * J @ J.T
    hs = H_SIGMA * (1.5 if court_fit is not None and court_fit < 0.8 else 1.0)
    sx, sy = np.sqrt(max(cov[0, 0], 0) + hs ** 2), np.sqrt(max(cov[1, 1], 0) + hs ** 2)
    return float(sx), float(sy)


def margin_call(xy, sigma_xy=(0.08, 0.08), singles: bool = True) -> dict:
    """IN / OUT / CLOSE with the landing's uncertainty: the call needs the 2-sigma ellipse (and at least
    LINE_MIN) clear of the nearest line. -> {'call', 'inside_m', 'line', 'line_m', 'margin_m'}"""
    x, y = float(xy[0]), float(xy[1])
    x0 = SINGLES_MARGIN if singles else 0.0
    x1 = COURT_WIDTH - x0
    d = {"left sideline": (x - x0, sigma_xy[0]), "right sideline": (x1 - x, sigma_xy[0]),
         "far baseline": (y - 0.0, sigma_xy[1]), "near baseline": (COURT_LENGTH - y, sigma_xy[1])}
    inside = min(v[0] for v in d.values())
    if inside >= 0:
        line = min(d, key=lambda k: d[k][0])
    else:   # outside: the line it is furthest beyond decides (beyond the corner counts for both)
        line = min(d, key=lambda k: d[k][0])
    dist, sg = d[line]
    m = max(LINE_MIN, 2.0 * sg)
    call = "IN" if inside > m else ("OUT" if inside < -m else "CLOSE")
    return {"call": call, "inside_m": round(inside, 3), "line": line, "line_m": round(abs(dist), 3), "margin_m": round(m, 3)}


def landing_outcome(hits, end, players_xy_at, singles=True, landing_fit=None, sigma_xy=None, segment=None) -> dict:
    """Signal 3: who won from where the shuttle came down (tracking), with its uncertainty.
    `segment` ({'p0', 'p1', 'h_max'} from unseen_landing): the shuttle was never seen at rest, so the landing is
    anywhere on that stretch of the camera ray's footprint. The flight-fit extrapolation (`landing_fit`) is
    only used for the wording, never to decide.
    -> {'winner': side | None, 'how', 'reason', 'landing', 'call', 'inside_m', 'line', 'line_m', 'margin_m',
        'side', 'last_hitter', 'confidence', 'kind'}"""
    if not hits or end.get("kind") == "none":
        return {"winner": None, "how": "unclear", "reason": "The shuttle track ends too early to see where it came down.",
                "confidence": 0.0, "kind": "none"}
    last = hits[-1]
    s = last["side"]
    kind = end.get("kind")
    if kind != "floor":
        if segment is None:
            return {"winner": None, "how": "unclear", "reason": "We lost the shuttle before it came down.", "confidence": 0.0,
                    "kind": kind, "last_hitter": s}
        p0 = np.asarray(segment["p0"], float)
        gone = "the camera cut away" if segment.get("cut") else "we lost it"
        if not (-2.0 <= p0[0] <= COURT_WIDTH + 2.0 and -2.5 <= p0[1] <= COURT_LENGTH + 2.5):
            # even at floor height the ray lands far off the court: the shuttle was still high in the air
            return {"winner": None, "how": "unclear", "confidence": 0.0, "kind": "seen_high", "last_hitter": s,
                    "reason": f"We last saw the shuttle high in the air before {gone}, so we can't tell where it landed."}
        sc = segment_call(segment["p0"], segment["p1"], sigma_xy or (0.08, 0.08), singles)
        mid = (np.asarray(segment["p0"]) + np.asarray(segment["p1"])) / 2
        out = {"landing": np.round(segment["p0"], 2).tolist(), "landing_segment": [np.round(segment["p0"], 2).tolist(),
               np.round(segment["p1"], 2).tolist()], "call": sc["call"], "inside_m": sc["inside_m"], "line": sc["line"],
               "line_m": sc["line_m"], "margin_m": max(sc["margin_m"], round(sc["spread_m"] / 2, 2)), "side": sc["side"],
               "last_hitter": s, "kind": "seen_falling", "h_max": segment["h_max"]}
        if sc["side"] is None:
            near_net = abs(float(mid[1]) - NET_Y) < 1.5
            out.update(winner=None, how="close", confidence=0.0,
                       reason=("The shuttle came down by the net and we couldn't see which side it fell on." if near_net else
                               f"We last saw the shuttle in the air just before {gone}, so we can't tell where it landed."))
            return out
        side = sc["side"]
        other = "far" if side == "near" else "near"
        if sc["call"] == "CLOSE":
            out.update(winner=None, how="close", confidence=0.0,
                       reason=f"The shuttle was last seen falling near the {sc['line']}, and {gone} before it landed")
            return out
        if sc["call"] == "OUT":
            out.update(winner=side, how="out", confidence=0.6,
                       reason=f"{_who(other)} hit it out (it came down beyond the {sc['line']}).")
            return out
        out.update(winner=other, how="winner", confidence=0.6,
                   reason="Clean winner by you." if other == "near" else "Clean winner by your opponent.")
        return out
    land = np.asarray(end.get("court_xy", [np.nan, np.nan]), float)
    if not np.all(np.isfinite(land)):
        return {"winner": None, "how": "unclear", "reason": "We lost the shuttle before it came down.", "confidence": 0.0,
                "kind": kind, "last_hitter": s}
    sigma_xy = sigma_xy or (0.08, 0.08)
    side = "near" if land[1] > NET_Y else "far"
    other = "far" if side == "near" else "near"
    near_net = abs(land[1] - NET_Y) < 0.55
    mc = margin_call(land, sigma_xy, singles)
    out = {"landing": land.round(2).tolist(), "call": mc["call"], "inside_m": mc["inside_m"], "line": mc["line"],
           "line_m": mc["line_m"], "margin_m": mc["margin_m"], "side": side, "last_hitter": s, "kind": kind,
           "sigma_m": [round(float(sigma_xy[0]), 3), round(float(sigma_xy[1]), 3)]}
    if abs(land[1] - NET_Y) < NET_ZONE:
        out.update(winner=None, how="close", confidence=0.0, side=None,
                   reason="The shuttle came down right at the net and we couldn't see which side it fell on.")
        return out
    if near_net and s == side:
        out.update(winner=other, how="net", reason=f"{_who(s)} put it into the net.", confidence=0.7)
        return out
    if mc["call"] == "CLOSE":
        out.update(winner=None, how="close", confidence=0.0,
                   reason=f"The shuttle came down {100 * mc['line_m']:.0f} cm from the {mc['line']}, closer than we can measure "
                          f"from this camera (about ±{100 * mc['margin_m']:.0f} cm).")
        return out
    conf = 0.8
    if mc["call"] == "OUT":
        hitter = other   # only the opponent's shot lands on (beyond) this side
        out.update(winner=side, how="out", confidence=conf * min(1.0, 0.6 + abs(mc["inside_m"])),
                   reason=f"{_who(hitter)} hit it out ({abs(mc['inside_m']):.2f} m beyond the {mc['line']}).")
        return out
    rx = players_xy_at(side, end.get("t", last["t"])) if players_xy_at else None
    dist = float(np.hypot(*(np.asarray(rx) - land))) if rx is not None and np.all(np.isfinite(rx)) else np.nan
    if np.isfinite(dist) and dist < 1.3:
        how, reason = "forced_error", f"{_who(side)} got there but couldn't return it."
    else:
        how = "winner"
        reason = "Clean winner by you." if other == "near" else "Clean winner by your opponent."
    out.update(winner=other, how=how, reason=reason, confidence=conf,
               receiver_distance_m=None if not np.isfinite(dist) else round(dist, 2))
    return out


def officials_outcome(off: dict | None, land_out: dict) -> dict | None:
    """Signal 2: a line judge's IN / OUT on the half where the shuttle came down -> outcome dict, or None."""
    if not off or off.get("call") not in ("in", "out") or off.get("confidence", 0) < 0.15:
        return None
    side = land_out.get("side")
    if side is None:
        return None
    other = "far" if side == "near" else "near"
    line = off.get("line") or "line"
    if off["call"] == "out":
        who = "you hit it" if other == "near" else "your opponent hit it"
        return {"winner": side, "how": "out", "confidence": 0.9, "reason": f"The line judge called it OUT: {who} beyond the {line}."}
    return {"winner": other, "how": "winner", "confidence": 0.85, "reason": f"The line judge called it IN at the {line}."}


def unclear_text(land_out: dict, off: dict | None) -> str:
    """Plain words for a point we don't count."""
    o = land_out or {}
    if not off or not off.get("judges_visible"):
        who = "the line judge wasn't visible"
    elif off.get("frames_after", 0) <= 2:
        who = "the broadcast cut away before the line judge's signal"
    else:
        who = "the line judge's signal wasn't clear"
    if o.get("how") == "close" and o.get("line") and o.get("kind") == "floor":
        cm = max(1, round(100 * o.get("line_m", 0.0)))
        return f"The shuttle landed within {max(10, 5 * round(cm / 5 + 0.49))} cm of the {o['line']} and {who}, so we haven't counted this point."
    what = (o.get("reason") or "We couldn't see where the shuttle came down").rstrip(".")
    if o.get("split"):
        return f"{what}."
    if not off or not off.get("judges_visible"):
        tail = "The line judge wasn't visible either"
    elif off.get("frames_after", 0) <= 2 or "cut away" in what:
        tail = "No line judge's signal was on screen either"
    else:
        tail = "The line judge's signal wasn't clear either"
    return f"{what}. {tail}, so we haven't counted this point."


def decide(land_out: dict, off: dict | None = None, scoreboard_winner: str | None = None) -> dict:
    """Combine the signals in order (scoreboard > officials > landing > too close to call) -> outcome dict
    with 'source', 'source_label', 'evidence' and, for an unclear point, 'unclear_reason'."""
    lo = dict(land_out or {})
    ev = {"landing": {k: lo.get(k) for k in ("call", "inside_m", "line", "line_m", "margin_m", "side", "kind", "landing",
                                             "sigma_m", "winner")},
          "officials": None if not off else {k: off.get(k) for k in ("call", "confidence", "line", "judges_visible",
                                                                     "frames_after", "note", "umpire")},
          "scoreboard": scoreboard_winner}
    base = {k: lo.get(k) for k in ("landing", "call", "inside_m", "line", "line_m", "last_hitter", "receiver_distance_m")
            if lo.get(k) is not None}
    if scoreboard_winner in ("near", "far"):
        how = lo.get("how") if lo.get("winner") == scoreboard_winner else "unclear"
        out = {**base, "winner": scoreboard_winner, "how": how or "unclear", "confidence": 0.95, "source": "scoreboard",
               "reason": "Scoreboard: " + ("you won the point." if scoreboard_winner == "near" else "your opponent won the point.")}
        if lo.get("winner") and lo["winner"] != scoreboard_winner:
            out["reason"] += " (Where the shuttle landed suggested otherwise.)"
            out["call"] = None
    else:
        oo = officials_outcome(off, lo)
        if oo is not None:
            out = {**base, **oo, "source": "officials", "call": oo["how"].upper() if oo["how"] == "out" else "IN"}
        elif lo.get("winner") in ("near", "far"):
            out = {**base, "winner": lo["winner"], "how": lo["how"], "reason": lo["reason"], "confidence": lo.get("confidence", 0.6),
                   "source": "landing"}
        else:
            out = {**base, "winner": None, "how": "unclear", "confidence": 0.0, "source": "unclear",
                   "reason": unclear_text(lo, off), "close_call": lo.get("how") == "close"}
            out["unclear_reason"] = out["reason"]
            if lo.get("how") == "close":
                out["call"] = "CLOSE"
    out["source_label"] = SOURCE_LABEL[out["source"]]
    out["evidence"] = ev
    return out


def ray_footprint(P, px, h: float):
    """Court xy under the point at height h (m) on the camera ray through image pixel px."""
    P = np.asarray(P, float)
    u, v = float(px[0]), float(px[1])
    A = np.array([[P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]], [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]]])
    b = -np.array([P[0, 2] * h + P[0, 3] - u * (P[2, 2] * h + P[2, 3]), P[1, 2] * h + P[1, 3] - v * (P[2, 2] * h + P[2, 3])])
    return np.linalg.solve(A, b)


def last_fall_height(P, track_px, track_t, max_gap: float = 0.2) -> float | None:
    """How far the shuttle fell in one sample just before its last sighting (m), from the track: the image
    displacement of the last step, divided by the image length of 1 m of height at that spot. Only for a track
    that was continuous (3+ samples, no gap over `max_gap`) and descending into its last sighting; None otherwise."""
    q = np.asarray(track_px, float)
    t = np.asarray(track_t, float)
    if len(q) < 3 or np.any(np.diff(t[-3:]) > max_gap) or not (q[-1, 1] > q[-2, 1] > q[-3, 1]):
        return None
    P = np.asarray(P, float)
    foot = ray_footprint(P, q[-1], 0.0)

    def proj(x, y, z):
        v = P @ np.array([x, y, z, 1.0])
        return v[:2] / v[2]

    px_per_m = float(np.hypot(*(proj(foot[0], foot[1], 1.0) - proj(foot[0], foot[1], 0.0))))
    if px_per_m < 1e-6:
        return None
    step = float(np.hypot(*(q[-1] - q[-2])))
    return step / px_per_m


def unseen_landing(P, px, gap_s: float, sample_dt: float = 0.125, fall_m: float | None = None, cut: bool = False) -> dict:
    """The shuttle was last seen at pixel px, `gap_s` before the rally ended (a camera cut, or the end of the
    track), and never at rest on the floor. It can have been up to FALL_SPEED x (time it still had) high
    there, so the landing lies on the camera ray's floor footprint between height 0 and that height: a
    segment, long in depth for a broadcast camera. -> {'p0', 'p1', 'h_max'}"""
    if fall_m is not None:      # tracked continuously down to the last sighting: one more step of the observed fall
        h_max = float(np.clip(1.15 * fall_m, 0.15, 1.6))
    else:
        h_max = float(np.clip(FALL_SPEED * max(gap_s, sample_dt), 0.15, 1.6))
    return {"p0": ray_footprint(P, px, 0.0).tolist(), "p1": ray_footprint(P, px, h_max).tolist(), "h_max": round(h_max, 2),
            "cut": bool(cut)}


def segment_call(p0, p1, sigma=(0.08, 0.08), singles: bool = True) -> dict:
    """IN / OUT / CLOSE for a landing anywhere on the segment p0-p1 (each end with its own sigma): a call
    needs the whole segment on one side of the line, and the side of the net only counts when the whole
    segment is on that side, clear of the net."""
    pts = [np.asarray(p0, float) + f * (np.asarray(p1, float) - np.asarray(p0, float)) for f in np.linspace(0, 1, 9)]
    calls = [margin_call(q, sigma, singles) for q in pts]
    kinds = {c["call"] for c in calls}
    call = calls[0]["call"] if len(kinds) == 1 else "CLOSE"
    ys = [float(q[1]) for q in pts]
    side = None
    if all(y > NET_Y + NET_ZONE for y in ys):
        side = "near"
    elif all(y < NET_Y - NET_ZONE for y in ys):
        side = "far"
    worst = min(calls, key=lambda c: abs(c["inside_m"]))
    return {"call": call, "side": side, "inside_m": worst["inside_m"], "line": worst["line"], "line_m": worst["line_m"],
            "margin_m": worst["margin_m"], "spread_m": round(float(np.hypot(*(np.asarray(p1) - np.asarray(p0)))), 2)}
