"""Doubles (EXPERIMENTAL, heuristic only).

All tactical models in this project were trained on professional SINGLES (ShuttleSet), so none of
them is applied here. For doubles we report what can be measured from geometry alone:
* formation of each pair over time: front/back ("attack") vs side-by-side ("defence"),
* who hit last, how the rally ended (same physics line calls as singles),
* the coverage gap when the shuttle landed: distance from the landing to the nearest defender, and
  the largest empty spot on the losing pair's half.
Pure numpy (imported by the LightGBM-side coach process, but uses no model).
"""
from __future__ import annotations

import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y
from .geometry import CourtGeom
from .hits import detect_hits, first_rest, rally_end
from .outcome import physics_outcome


def formation(p1, p2) -> str | None:
    """'attack' (front/back), 'defence' (side by side) or None if unclear."""
    if p1 is None or p2 is None or not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
        return None
    dx, dy = abs(p1[0] - p2[0]), abs(p1[1] - p2[1])
    if dy > 1.2 and dy > 1.3 * dx:
        return "attack"
    if dx > 1.2 and dx > 1.3 * dy:
        return "defence"
    return None


def largest_gap(players_xy, half: str, step: float = 0.25):
    """Point of the half that is furthest from both players, and that distance (m)."""
    xs = np.arange(0.2, COURT_WIDTH - 0.1, step)
    ys = np.arange(NET_Y + 0.3, COURT_LENGTH - 0.1, step) if half == "near" else np.arange(0.2, NET_Y - 0.3, step)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    P = np.array([p for p in players_xy if p is not None and np.all(np.isfinite(p))])
    if len(P) == 0:
        return None, None
    d = np.min(np.hypot(pts[:, None, 0] - P[None, :, 0], pts[:, None, 1] - P[None, :, 1]), axis=1)
    i = int(np.argmax(d))
    return pts[i].round(2).tolist(), round(float(d[i]), 2)


def _xy_at(p, times, t):
    i = int(np.clip(np.searchsorted(times, t), 0, len(times) - 1))
    v = p["xy"][i]
    return v if np.all(np.isfinite(v)) else None


def analyse_doubles_rally(r) -> dict:
    g = r["geom"]
    geom = CourtGeom(np.asarray(g["corners"]), g["w"], g["h"])
    times, xy, obs = r["times"], r["xy"], r["obs"]
    m = (times >= r["t0"] - 0.05) & (times <= r["t1"] + 0.05)
    players = r["players"]
    hits = detect_hits(times[m], xy[m], obs[m], players, alternate=True) if len(players) >= 2 else []
    t_rest = first_rest(times[m], xy[m], obs[m], hits[0]["t"] + 0.3, geom.diag, geom=geom) if hits else None
    if t_rest is not None and t_rest < r["t1"] - 0.2:
        r = dict(r, t1=t_rest + 0.3)
        m = (times >= r["t0"] - 0.05) & (times <= r["t1"] + 0.05)
        hits = [h for h in hits if h["t"] < t_rest - 0.05]
    end = rally_end(times[m], xy[m], obs[m], geom)
    teams = {s: [p for p in players if p["side"] == s][:2] for s in ("near", "far")}
    form = {"near": [], "far": []}
    for i in np.where(m)[0]:
        for s in ("near", "far"):
            ps = teams[s]
            f = formation(ps[0]["xy"][i], ps[1]["xy"][i]) if len(ps) == 2 else None
            form[s].append(f)
    frac = {s: {"attack": round(float(np.mean([f == "attack" for f in v])), 3) if v else 0.0,
                "defence": round(float(np.mean([f == "defence" for f in v])), 3) if v else 0.0} for s, v in form.items()}

    def nearest(side, t):
        c = [_xy_at(p, times, t) for p in teams[side]]
        c = [v for v in c if v is not None]
        if not c:
            return None
        if end.get("court_xy") is None:
            return c[0]
        land = np.asarray(end["court_xy"])
        return min(c, key=lambda v: np.hypot(*(np.asarray(v) - land)))

    outcome = physics_outcome([{"side": h["side"], "t": h["t"]} for h in hits], end, nearest, singles=False)
    outcome["source"] = "landing" if outcome.get("winner") else "unclear"
    outcome["source_label"] = "From where the shuttle landed" if outcome.get("winner") else "Too close to call"
    gap = None
    if outcome.get("landing") and outcome.get("winner"):
        loser = "far" if outcome["winner"] == "near" else "near"
        t_end = end.get("t", r["t1"])
        pts = [_xy_at(p, times, t_end) for p in teams[loser]]
        spot, dist = largest_gap(pts, loser)
        land = np.asarray(outcome["landing"])
        dn = [float(np.hypot(*(np.asarray(p) - land))) for p in pts if p is not None]
        gap = {"side": loser, "largest_gap_xy": spot, "largest_gap_m": dist, "landing_to_nearest_m": round(min(dn), 2) if dn else None}
    end_form = {s: next((f for f in reversed(form[s]) if f), None) for s in ("near", "far")}
    track = [[round(float(times[i]), 3), round(float(xy[i, 0]) / geom.w, 4), round(float(xy[i, 1]) / geom.h, 4), int(obs[i])]
             for i in np.where(m)[0] if np.isfinite(xy[i, 0])]
    pl = {}
    for p in players:
        key = f"{p['side']}{p['id']}"
        f = np.where(np.isfinite(p["xy"][:, 0]) & m)[0][::3]
        feet = geom.to_image(p["xy"][f]) if len(f) else np.zeros((0, 2))
        pl[key] = [[round(float(times[i]), 2), round(float(u[0]) / geom.w, 4), round(float(u[1]) / geom.h, 4),
                    round(float(p["xy"][i, 0]), 2), round(float(p["xy"][i, 1]), 2)] for i, u in zip(f, feet)]
    return {"t0": round(r["t0"], 2), "t1": round(r["t1"], 2), "mode": "doubles",
            "shots": [{"t": round(h["t"], 3), "side": h["side"], "type": "shot", "stroke": "unknown",
                       "px": [round(float(xy[h["i"] + np.where(m)[0][0], 0]) / geom.w, 4),
                              round(float(xy[h["i"] + np.where(m)[0][0], 1]) / geom.h, 4)]} for h in hits],
            "outcome": outcome, "formation": frac, "end_formation": end_form, "coverage_gap": gap,
            "end": {k: v for k, v in end.items() if k != "px"}, "track": track, "players": pl,
            "geom": {"corners_n": [[round(float(c[0]) / geom.w, 4), round(float(c[1]) / geom.h, 4)] for c in geom.corners],
                     "P": geom.cam.P.tolist(), "w": geom.w, "h": geom.h},
            "quality": {"shuttle_obs": round(float(obs[m].mean()), 3) if m.any() else 0.0, "n_hits": len(hits)}}


def doubles_summary(rallies) -> dict:
    won = sum(r["result"] == "won" for r in rallies)
    lost = sum(r["result"] == "lost" for r in rallies)
    by_form = {}
    zones = {"won": [], "lost": []}
    gaps = []
    for r in rallies:
        f = r.get("end_formation", {}).get("near") or "unclear"
        d = by_form.setdefault(f, {"won": 0, "lost": 0})
        if r["result"] in ("won", "lost"):
            d[r["result"]] += 1
            if r["outcome"].get("landing"):
                zones[r["result"]].append(r["outcome"]["landing"])
        g = r.get("coverage_gap")
        if g and g["side"] == "near" and g.get("landing_to_nearest_m") is not None:
            gaps.append(g["landing_to_nearest_m"])
    lost_how = {}
    for r in rallies:
        if r["result"] == "lost":
            k = {"out": "your_out", "net": "your_net", "winner": "opp_winner", "forced_error": "forced"}.get(r["outcome"].get("how"), "unclear")
            lost_how[k] = lost_how.get(k, 0) + 1
    rl = []
    for a, b in [(1, 4), (5, 8), (9, 12), (13, 99)]:
        rs = [r for r in rallies if a <= len(r["shots"]) <= b and r["result"] != "unclear"]
        rl.append({"label": f"{a}-{b}" if b < 99 else f"{a}+", "n": len(rs), "won": sum(r["result"] == "won" for r in rs)})
    att = [r["formation"]["near"]["attack"] for r in rallies if r.get("formation")]
    txt = []
    if gaps:
        txt.append({"title": "Coverage", "text": f"When you lost the point, the shuttle landed on average {np.mean(gaps):.1f} m from the nearer of you two. "
                                                 "Talk early about who takes the middle."})
    if att:
        txt.append({"title": "Formation", "text": f"Your pair stood front-and-back (attacking) {100 * np.mean(att):.0f}% of the time. "
                                                  "Switch to side-by-side as soon as you lift."})
    txt.append({"title": "Experimental", "text": "Doubles analysis is heuristic and was only tested on synthetic footage."})
    return {"points": {"won": won, "lost": lost, "unclear": len(rallies) - won - lost, "total": len(rallies)},
            "by_end_formation": by_form, "landings": zones, "takeaways": txt[:3], "lost_how": lost_how, "rally_length": rl,
            "lost_how_labels": {"your_out": "Your pair hit out", "your_net": "Your pair hit the net", "opp_winner": "Their winner",
                                "forced": "Forced error", "unclear": "Unclear"},
            "coverage_gap_m": round(float(np.mean(gaps)), 2) if gaps else None,
            "attack_share": round(float(np.mean(att)), 3) if att else None,
            "key_moments": [{"rally": r["index"], "why": ["Lost point"]} for r in rallies if r["result"] == "lost"][:8],
            "rally_shots": [len(r["shots"]) for r in rallies]}
