"""Hit detection, hitter attribution, and the rally-ending landing (pure numpy).

A hit is a sharp change of the shuttle's image velocity (direction or speed) that happens close
to a player's racket zone. Candidates are scored, then a dynamic programme picks the best
sequence in which consecutive hits come from opposite sides of the net and are at least
MIN_GAP_S apart. Each hit time is refined to sub-sample precision by intersecting straight-line
fits of the incoming and outgoing track segments.
"""
from __future__ import annotations

import numpy as np

MIN_GAP_S = 0.32
ANGLE_MIN = 32.0           # degrees of direction change that count as a candidate
SPEED_RATIO = 1.9


def _vel(times, xy, i, d):
    """Velocity between samples i and i+d (d = +-1, +-2) if both exist."""
    j = i + d
    if j < 0 or j >= len(xy) or not (np.isfinite(xy[i, 0]) and np.isfinite(xy[j, 0])):
        return None
    dt = times[j] - times[i]
    return (xy[j] - xy[i]) / dt if abs(dt) > 1e-6 else None


def racket_zone_distance(px, bbox, wrist):
    """Distance (in units of the player's box height) from the shuttle to the racket zone:
    the box extended upward by 55% of its height and sideways by 45% of its width; 0 inside."""
    if bbox is None or not np.all(np.isfinite(bbox)):
        return np.inf
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, max(1.0, y2 - y1)
    zx1, zx2, zy1, zy2 = x1 - 0.45 * w, x2 + 0.45 * w, y1 - 0.55 * h, y2 - 0.25 * h
    dx = max(zx1 - px[0], 0, px[0] - zx2)
    dy = max(zy1 - px[1], 0, px[1] - zy2)
    d = np.hypot(dx, dy) / h
    if wrist is not None and np.all(np.isfinite(wrist)):
        d = min(d, max(0.0, np.hypot(px[0] - wrist[0], px[1] - wrist[1]) / h - 0.45))
    return float(d)


def hit_candidates(times, xy, obs, players):
    """Score every sample as a potential hit. players: list of resampled tracks (bbox, wrist, side)."""
    T = len(times)
    cands = []
    for i in range(1, T - 1):
        if not np.isfinite(xy[i, 0]):
            continue
        vin = _vel(times, xy, i - 1, 1) if np.isfinite(xy[i - 1, 0]) else _vel(times, xy, i, -2)
        vout = _vel(times, xy, i, 1)
        if vin is None or vout is None:
            continue
        sin, sout = np.hypot(*vin), np.hypot(*vout)
        if max(sin, sout) < 25:  # px/s: basically still -> not a hit
            continue
        cosang = float(np.dot(vin, vout) / max(1e-6, sin * sout))
        ang = float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
        ratio = max(sout, 1) / max(sin, 1)
        s_kin = max(0.0, (ang - ANGLE_MIN) / 60.0) + max(0.0, np.log(ratio / SPEED_RATIO))
        # a sudden reversal of the vertical image motion is the classic broadcast hit signature
        if vin[1] * vout[1] < 0 and abs(vout[1]) > 60:
            s_kin += 0.35
        if s_kin <= 0:
            continue
        # every player whose racket zone is close enough is a possible hitter (players overlap in
        # the image for cameras behind the baseline); the alternation in select_hits decides
        j = min(len(xy) - 1, i + 3)
        vy = (xy[j, 1] - xy[i, 1]) / max(1e-3, times[j] - times[i]) if np.isfinite(xy[j, 1]) else 0.0
        for k, p in enumerate(players):
            d = racket_zone_distance(xy[i], p["bbox"][i], p["wrist"][i])
            if d > 0.6:
                continue
            # weak direction prior: shots by the near player head away from the camera (up in the
            # image), shots by the far player come toward it (except the rising part of lifts/clears)
            sgn = -1.0 if p["side"] == "near" else 1.0
            dir_s = 0.2 * np.tanh(sgn * vy / 200.0)
            score = s_kin * (1.0 - d / 0.75) * (1.0 if obs[i] else 0.6) * (1.0 + dir_s)
            cands.append({"i": i, "t": float(times[i]), "player": k, "side": p["side"], "score": float(score),
                          "angle": ang, "ratio": float(ratio), "zone_d": float(d)})
    return cands


def select_hits(cands, min_gap: float = MIN_GAP_S, alternate: bool = True):
    """Best-scoring subsequence with alternating sides and a minimum time gap (DP over candidates)."""
    n = len(cands)
    if n == 0:
        return []
    best = [c["score"] for c in cands]
    prev = [-1] * n
    for j in range(n):
        for i in range(j):
            if cands[j]["t"] - cands[i]["t"] < min_gap:
                continue
            if alternate and cands[i]["side"] == cands[j]["side"]:
                continue
            if best[i] + cands[j]["score"] > best[j]:
                best[j] = best[i] + cands[j]["score"]
                prev[j] = i
    j = int(np.argmax(best))
    seq = []
    while j >= 0:
        seq.append(cands[j])
        j = prev[j]
    return seq[::-1]


def refine_time(times, xy, i):
    """Sub-sample hit time: intersect line fits of the 2-3 samples before and after sample i."""
    def fit(idx):
        idx = [k for k in idx if 0 <= k < len(xy) and np.isfinite(xy[k, 0])]
        if len(idx) < 2:
            return None
        t = times[idx]
        return np.polyfit(t, xy[idx, 0], 1), np.polyfit(t, xy[idx, 1], 1)

    a = fit([i - 3, i - 2, i - 1, i])
    b = fit([i, i + 1, i + 2, i + 3])
    if a is None or b is None:
        return float(times[i])
    ts = np.linspace(times[max(0, i - 1)], times[min(len(times) - 1, i + 1)], 41)
    d = np.hypot(np.polyval(a[0], ts) - np.polyval(b[0], ts), np.polyval(a[1], ts) - np.polyval(b[1], ts))
    return float(ts[int(np.argmin(d))])


def detect_hits(times, xy, obs, players, alternate=True):
    if len(players) == 0:
        return []
    cands = hit_candidates(times, xy, obs, players)
    hits = select_hits(cands, alternate=alternate)
    for h in hits:
        h["t"] = refine_time(times, xy, h["i"])
    return hits


def rally_end(times, xy, obs, geom):
    """Where and how the rally ended, from the tail of the shuttle track.

    Returns {'t', 'px', 'court_xy', 'kind': 'floor' | 'lost' | 'none', 'still': bool}. The last
    observed position is taken as the floor contact when the shuttle stops moving there (>= 2
    samples nearly still) or vanishes low in the court area.
    """
    idx = np.where(obs)[0]
    if len(idx) < 3:
        return {"kind": "none"}
    last = idx[-1]
    # stillness at the end: the last few observations within a few pixels of each other
    tail = idx[-4:]
    spread = float(np.max(np.hypot(*(xy[tail] - xy[tail].mean(0)).T)))
    still = spread < 0.006 * geom.diag and times[tail[-1]] - times[tail[0]] >= 0.15
    # first sample of the final stillness (the landing moment)
    k = last
    if still:
        for j in idx[::-1]:
            if np.hypot(*(xy[j] - xy[last])) < 0.008 * geom.diag:
                k = j
            else:
                break
    px = xy[k]
    cxy = geom.to_court([px])[0]
    return {"t": float(times[k]), "px": px.tolist(), "court_xy": cxy.tolist(), "kind": "floor" if still else "lost",
            "still": bool(still)}


def first_rest(times, xy, obs, after_t: float, diag: float, min_still_s: float = 0.4, geom=None):
    """Time the shuttle first comes to rest after `after_t` (in play it never stops; after the rally
    it lies on the floor). A shuttle hanging at the apex of a high clear also looks still for a few
    tenths of a second, so the rest must last >= min_still_s and (with geom) be on the floor area of
    the court in the image. Returns None if it never rests in the window."""
    idx = [i for i in np.where(obs)[0] if times[i] > after_t]
    tol = 0.004 * diag
    on_floor = None
    if geom is not None:
        far_y = float(np.min(geom.corners[:, 1]))
        def on_floor(p):  # noqa: E306
            if p[1] < far_y - 0.01 * diag:
                return False
            cx, cy = geom.to_court([p])[0]
            return -1.5 <= cx <= 7.6 and -1.5 <= cy <= 14.9
    for a in range(len(idx)):
        i = idx[a]
        j = a
        while j + 1 < len(idx) and np.hypot(*(xy[idx[j + 1]] - xy[i])) < tol and times[idx[j + 1]] - times[idx[j]] < 0.35:
            j += 1
        if times[idx[j]] - times[i] >= min_still_s and (on_floor is None or on_floor(xy[i])):
            return float(times[i])
    return None
