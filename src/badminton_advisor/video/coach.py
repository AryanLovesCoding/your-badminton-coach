"""Coach stage: tracks -> shots, outcomes, shot-by-shot feedback and the match report.

Runs in a LightGBM-only process (it uses the ShuttleSet planner). Never import torch here.
The user is ALWAYS the near-side player ("near"); after an end change the advice follows
whoever is on the near side.
"""
from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y, SHOT_LABELS
from ..court import rotate_180, zone_index, zone_name
from . import advice as ADV
from .doubles import analyse_doubles_rally, doubles_summary
from .geometry import CourtGeom
from .hits import detect_hits, first_rest, rally_end
from .officials import read_officials
from .outcome import decide, landing_outcome, landing_sigma, last_fall_height, score_winners, unseen_landing
from .strokes import contact_height, fit_shot

log = logging.getLogger(__name__)

REPORT_VERSION = 3   # v6: outcome sources, officials, shot ratings, levels
LATE_M = 1.2
LABEL = {**SHOT_LABELS, "net_kill": "Net kill", "lift": "Lift", "serve": "Serve", "unknown": "Shot"}
HOW_LABEL = {"out": "hit out", "net": "into the net", "winner": "clean winner", "forced_error": "forced error",
             "unclear": "unclear"}


def _geom(d):
    # corners in the near-camera order (a rotated / mirrored fit would swap the halves)
    return CourtGeom(ADV.normalise_corners(d["corners"]), d["w"], d["h"])


def _at(arr, times, t):
    i = int(np.clip(np.searchsorted(times, t), 0, len(times) - 1))
    if i > 0 and abs(times[i - 1] - t) < abs(times[i] - t):
        i -= 1
    return arr[i]


def _main_players(r):
    """Singles: the longest track per side. Returns {'near': trk, 'far': trk} (may miss one)."""
    out = {}
    for side in ("near", "far"):
        cand = [p for p in r["players"] if p["side"] == side]
        if cand:
            out[side] = max(cand, key=lambda p: np.isfinite(p["xy"][:, 0]).sum())
    return out


def _side_xy(players, side, times, t):
    p = players.get(side)
    if p is None:
        return None
    xy = _at(p["xy"], times, t)
    if not np.all(np.isfinite(xy)):
        f = np.where(np.isfinite(p["xy"][:, 0]))[0]
        if len(f) == 0:
            return None
        xy = p["xy"][f[np.argmin(np.abs(times[f] - t))]]
    return np.asarray(xy, float)


def _norm(px, geom):
    return [round(float(px[0]) / geom.w, 4), round(float(px[1]) / geom.h, 4)]


def _project_path(geom, path3d):
    if path3d is None or len(path3d) == 0:
        return []
    uv = geom.project3d(np.asarray(path3d, float))
    return [_norm(p, geom) for p in uv]


# ---------------------------------------------------------------------------- per rally
def analyse_singles_rally(r, planner, accuracy="advanced", level="advanced", use_officials=True):
    geom = _geom(r["geom"])
    times, xy, obs = r["times"], r["xy"], r["obs"]
    m = (times >= r["t0"] - 0.05) & (times <= r["t1"] + 0.05)
    players = _main_players(r)
    plist = [players[s] for s in ("near", "far") if s in players]
    hits = detect_hits(times[m], xy[m], obs[m], plist) if len(plist) == 2 else []
    # the rally is over once the shuttle comes to rest (players then pick it up and walk around)
    t_rest = first_rest(times[m], xy[m], obs[m], hits[0]["t"] + 0.3, geom.diag, geom=geom) if hits else None
    if t_rest is not None and t_rest < r["t1"] - 0.2:
        r = dict(r, t1=t_rest + 0.3)
        m = (times >= r["t0"] - 0.05) & (times <= r["t1"] + 0.05)
        hits = [h for h in hits if h["t"] < t_rest - 0.05]
    end = rally_end(times[m], xy[m], obs[m], geom)
    shots = []
    for k, h in enumerate(hits):
        side = h["side"]
        hxy = _side_xy(players, side, times, h["t"])
        spx = _at(xy, times, h["t"])
        if hxy is None or not np.all(np.isfinite(spx)):
            continue
        z0 = contact_height(geom, hxy, spx)
        nxt = hits[k + 1] if k + 1 < len(hits) else None
        end_d = None
        if nxt is not None:
            rxy = _side_xy(players, nxt["side"], times, nxt["t"])
            npx = _at(xy, times, nxt["t"])
            if rxy is not None and np.all(np.isfinite(npx)):
                end_d = {"t": nxt["t"], "xy": rxy, "z": contact_height(geom, rxy, npx)}
        elif end.get("kind") == "floor":
            end_d = {"t": end["t"], "xy": end["court_xy"], "z": 0.0}
        t_hi = nxt["t"] if nxt is not None else (end.get("t", h["t"] + 2.0))
        mm = obs & (times > h["t"]) & (times < t_hi)
        fit = fit_shot(geom, hxy, z0, h["t"], times[mm], xy[mm], end_d, seed=k)
        shots.append({"t": round(h["t"], 3), "side": side, "hitter_xy": np.round(hxy, 2).tolist(), "px": _norm(spx, geom),
                      "type": fit["type"] if k > 0 else "serve", "stroke": fit["type"], "type_probs": fit["probs"],
                      "confidence": fit["confidence"], "contact_z": round(fit["contact_z"], 2),
                      "speed_kmh": round(fit["speed_kmh"]), "apex_m": round(fit["apex_m"], 2),
                      "landing_fit": fit["landing_xy"], "end": None if end_d is None else
                      {"t": round(end_d["t"], 3), "xy": np.round(end_d["xy"], 2).tolist()},
                      "path_px": _project_path(geom, fit["path"]), "n_obs": fit["n_obs"],
                      "path3d": np.round(np.asarray(fit["path"], float), 2).tolist(), "path_dt": round(float(fit["path_dt"]), 4)})
    land_fit = shots[-1]["landing_fit"] if shots else None
    sig = landing_sigma(geom, end.get("px"), end.get("kind", "none"), r.get("court_fit"))
    segment = None
    if end.get("kind") == "lost" and end.get("px") is not None:
        # never seen at rest (the camera cut away, or the track ended): the landing is somewhere on the camera ray
        end_t = r.get("cut_at") or r["t1"]
        mo = m & obs & (times <= end["t"] + 1e-6)
        fall = last_fall_height(geom.cam.P, xy[mo][-4:], times[mo][-4:]) if mo.sum() >= 3 else None
        cut = r.get("cut_at") is not None and float(r["cut_at"]) - float(end["t"]) < 0.6
        segment = unseen_landing(geom.cam.P, end["px"], max(0.0, float(end_t) - float(end["t"])), fall_m=fall, cut=cut)
        sig = landing_sigma(geom, end["px"], "floor", r.get("court_fit"))
    land_out = landing_outcome([{"side": s["side"], "t": s["t"]} for s in shots], end,
                               lambda side, t: _side_xy(players, side, times, t), singles=True, landing_fit=land_fit,
                               sigma_xy=sig, segment=segment)
    off = None
    if use_officials:
        try:
            off = read_officials(r.get("officials_raw"), geom, land_out.get("landing_segment") or land_out.get("landing"))
        except Exception as e:  # noqa: BLE001
            log.warning("officials failed: %s", e)
    outcome = decide(land_out, off)
    feedback_for_rally(shots, players, times, planner, accuracy, level, geom, r.get("court_fit"))
    track = []
    for i in np.where(m)[0]:
        if np.isfinite(xy[i, 0]):
            track.append([round(float(times[i]), 3)] + _norm(xy[i], geom) + [1 if obs[i] else 0])
    pl = {}
    for side, p in players.items():
        ss = [s for s in r["player_samples"] if s["id"] == p["id"]]
        if ss:
            s0 = ss[0]
            feet = geom.to_image(s0["xy"])
            pl[side] = [[round(float(t), 2)] + _norm(f, geom) + np.round(c, 2).tolist() for t, f, c in zip(s0["t"], feet, s0["xy"])
                        if r["t0"] - 0.5 <= t <= r["t1"] + 0.5]
    return {"t0": round(r["t0"], 2), "t1": round(r["t1"], 2), "mode": "singles", "shots": shots, "outcome": outcome,
            "landing_outcome": land_out, "officials": off,
            "end": {k: v for k, v in end.items() if k != "px"} | ({"px": _norm(end["px"], geom)} if "px" in end else {}),
            "track": track, "players": pl, "geom": {"corners_n": [_norm(c, geom) for c in geom.corners], "P": geom.cam.P.tolist(),
                                                    "w": geom.w, "h": geom.h},
            "phases": ADV.phase_windows(shots, r["t0"], r["t1"]),
            "quality": {"shuttle_obs": round(float(obs[m].mean()), 3) if m.any() else 0.0, "n_hits": len(hits),
                        "court_fit": r.get("court_fit")}}


def _to_hitter_frame(side, p):
    """Planner works with the hitter on the near half: rotate far-side situations by 180 deg."""
    if side == "near":
        return np.asarray(p, float)
    x, y = rotate_180(p[0], p[1])
    return np.array([float(x), float(y)])


REPLY_Z = {"clear": 2.6, "lift": 2.4, "smash": 1.0, "drive": 1.4, "push": 1.0, "drop": 0.8, "net_shot": 0.6, "net_kill": 0.5}


def _draw_path(geom, path3d):
    """Project a flight for drawing on the footage, squashed to stay inside the frame."""
    p3, squash = ADV.fit_to_view(geom, np.asarray(path3d, float))
    return p3, _project_path(geom, p3), round(float(squash), 2)


def _advice(planner, grid, rec, contact, geom, court_fit):
    """Everything the INCOMING-phase overlay needs for your contact: the recommended shot (target
    inside the court with a margin, flight squashed to the frame), the opponent's most likely reply
    to it, your recovery spot after it, and whether all of it can be drawn on the footage."""
    tgt = ADV.clamp_court(rec["target"], "far", margin=0.3)
    path3d = np.asarray(planner.shot_path(contact, tgt, rec["shot"]), float)
    p3, path_px, squash = _draw_path(geom, path3d[::2])
    rep = planner.reply(grid["S"], rec["shot"], tgt)
    rcv = planner.recovery(grid["S"], rec["shot"], tgt, rep)
    reply = None
    if rep["top"]:
        t0 = rep["top"][0]
        land = ADV.clamp_court(t0["landing"], "near", margin=0.25)
        rpath = np.asarray(planner.shot_path((tgt[0], tgt[1], REPLY_Z.get(rec["shot"], 1.2)), land, t0["shot"]), float)
        _, rpx, _ = _draw_path(geom, rpath[::2])
        reply = {"shot": t0["shot"], "label": LABEL.get(t0["shot"], t0["label"]), "prob": round(float(t0["prob"]), 3),
                 "zone": t0["zone_name"], "landing": land, "path_px": rpx,
                 "no_return": round(float(rep.get("no_return", 0.0)), 3)}
    rec_pt = ADV.clamp_court(rcv["point"], "near", margin=0.2)
    draw = ADV.draw_check(geom, court_fit, tgt, p3)
    return {"best": {"shot": rec["shot"], "label": LABEL.get(rec["shot"], rec["label"]), "p_win": round(rec["p_win"], 3),
                     "zone": rec["zone_name"], "target_court": [round(tgt[0], 2), round(tgt[1], 2)], "path_px": path_px,
                     "height_squash": squash},
            "reply": reply, "recovery": {"point": rec_pt, "px": _norm(geom.to_image([rec_pt])[0], geom)},
            "contact": [round(float(c), 2) for c in contact], "draw": draw}


def feedback_for_rally(shots, players, times, planner, accuracy, level, geom, court_fit=None):
    """Shot-by-shot: what was played vs what the planner recommends, the win-probability delta,
    and (for your shots) where you recovered vs the ideal recovery spot. Your contacts also get
    `advice`, the recommendation shown on the footage BEFORE the contact (incoming phase)."""
    if planner is None:
        return
    for k, s in enumerate(shots):
        if k == 0:
            continue    # serves: no comparison
        side = s["side"]
        if s["end"] is None and side != "near":
            continue    # the unfinished last shot: nothing to compare
        other = "far" if side == "near" else "near"
        hxy = _to_hitter_frame(side, s["hitter_xy"])
        toward = -0.4
        contact = (round(float(hxy[0]), 2), round(float(np.clip(hxy[1] + toward, NET_Y + 0.25, 14.2)), 2),
                   round(float(np.clip(s["contact_z"], 0.2, 3.2)), 2))
        oxy = _side_xy(players, other, times, s["t"])
        if oxy is None:
            continue
        oxy = _to_hitter_frame(side, oxy)
        b_xy = (float(np.clip(oxy[0], -0.3, 6.4)), float(np.clip(oxy[1], -0.8, NET_Y - 0.3)))
        prev = shots[k - 1]["stroke"] if k > 1 else "serve"
        try:
            grid = planner.shot_grid(contact, b_xy, prev if prev in LABEL else "unknown", min(k + 1, 30), accuracy, level, None)
        except Exception as e:  # noqa: BLE001
            log.warning("planner failed: %s", e)
            continue
        agg = grid["agg"]
        if agg.empty:
            continue
        best = agg.sort_values("p_final", ascending=False).iloc[0]
        rec = planner._option(best, np.array(contact))
        if side == "near":
            try:
                s["advice"] = _advice(planner, grid, rec, contact, geom, court_fit)
            except Exception as e:  # noqa: BLE001
                log.warning("advice failed: %s", e)
        if s["end"] is None:
            continue
        tgt = _to_hitter_frame(side, s["end"]["xy"])
        tgt = [float(np.clip(tgt[0], 0.2, 5.9)), float(np.clip(tgt[1], 0.2, NET_Y - 0.2))]
        act = planner.whatif_option(grid, np.array(contact), tgt, s["stroke"])
        fb = {"played": {"shot": s["stroke"], "label": LABEL.get(s["stroke"], s["stroke"]), "p_win": round(act["p_win"], 3),
                         "zone": act["zone_name"], "landing": [round(float(v), 2) for v in s["end"]["xy"]]},
              "best": {"shot": rec["shot"], "label": LABEL.get(rec["shot"], rec["label"]), "p_win": round(rec["p_win"], 3), "zone": rec["zone_name"],
                       "target": rec["target"]},
              "delta": round(rec["p_win"] - act["p_win"], 3), "prev": prev}
        # the recommended flight drawn on the video (convert back to the real court frame)
        path = np.asarray(rec["path"], float)
        if side == "far":
            px, py = rotate_180(path[:, 0], path[:, 1])
            path = np.column_stack([px, py, path[:, 2]])
            bt = rotate_180(rec["target"][0], rec["target"][1])
            fb["best"]["target_court"] = [round(float(bt[0]), 2), round(float(bt[1]), 2)]
        else:
            fb["best"]["target_court"] = [round(rec["target"][0], 2), round(rec["target"][1], 2)]
        fb["best"]["path_px"] = _draw_path(geom, path[::2])[1]
        fb["options"] = [{"shot": o["shot"], "label": LABEL.get(o["shot"], o["shot"]), "p_win": round(float(o["p_final"]), 3)}
                         for _, o in agg.sort_values("p_final", ascending=False).groupby("shot", sort=False).head(1).head(4).iterrows()]
        if side == "near":
            try:
                rep = planner.reply(grid["S"], act["shot"], act["target"])
                recv = planner.recovery(grid["S"], act["shot"], act["target"], rep)
                ideal = np.asarray(ADV.clamp_court(recv["point"], "near", 0.2), float)
                nxt_t = shots[k + 1]["t"] if k + 1 < len(shots) else s["end"]["t"]
                actual = _side_xy(players, "near", times, nxt_t)
                rec_d = None if actual is None else float(np.hypot(*(actual - ideal)))
                fb["recovery"] = {"ideal": np.round(ideal, 2).tolist(), "actual": None if actual is None else np.round(actual, 2).tolist(),
                                  "distance_m": None if rec_d is None else round(rec_d, 2),
                                  "late": None if rec_d is None else bool(rec_d > LATE_M), "at_t": round(nxt_t, 3),
                                  "ideal_px": _norm(geom.to_image([ideal])[0], geom),
                                  "reply": rep["top"][0]["label"] if rep["top"] else None}
            except Exception as e:  # noqa: BLE001
                log.warning("recovery failed: %s", e)
        s["feedback"] = fb


def win_timeline(shots):
    """Your chance of winning the rally after each shot (from the played shot's win probability)."""
    out = []
    for s in shots:
        fb = s.get("feedback")
        if not fb:
            continue
        p = fb["played"]["p_win"]
        out.append({"t": s["t"], "p_you": round(p if s["side"] == "near" else 1 - p, 3), "side": s["side"]})
    return out


def rally_story(rally):
    shots = rally["shots"]
    tl = win_timeline(shots)
    rally["win_timeline"] = tl
    turn = None
    for a, b in zip(tl[:-1], tl[1:]):
        d = b["p_you"] - a["p_you"]
        if turn is None or d < turn["drop"]:
            turn = {"t": b["t"], "drop": round(d, 3), "side": b["side"]}
    rally["turning_point"] = turn if turn and turn["drop"] < -0.05 else None
    mine = [s for s in shots if s["side"] == "near" and s.get("feedback")]
    worst = max(mine, key=lambda s: s["feedback"]["delta"], default=None)
    # only a real miss (beyond what still counts as a good shot) is called out
    rally["biggest_miss"] = None if worst is None or worst["feedback"]["delta"] <= ADV.GOOD_GAP else {
        "t": worst["t"], "played": worst["feedback"]["played"]["label"], "best": worst["feedback"]["best"]["label"],
        "same_shot": worst["feedback"]["played"]["shot"] == worst["feedback"]["best"]["shot"],
        "best_zone": worst["feedback"]["best"]["zone"].replace("-", " "), "delta": worst["feedback"]["delta"]}
    o = rally["outcome"]
    rally["n_shots"] = len(shots)
    rally["result"] = "won" if o.get("winner") == "near" else ("lost" if o.get("winner") == "far" else "unclear")


# ---------------------------------------------------------------------------- match report
def _zone_of(xy, half):
    return int(zone_index(xy[0], xy[1], half))


def match_report(rallies, singles=True):
    won = [r for r in rallies if r["result"] == "won"]
    lost = [r for r in rallies if r["result"] == "lost"]
    unclear = [r for r in rallies if r["result"] == "unclear"]
    rep = {"points": {"won": len(won), "lost": len(lost), "unclear": len(unclear), "total": len(rallies)}}
    # how points were lost
    how = {}
    by_shot_lost, by_shot_won = {}, {}
    lost_land, won_land = [], []
    opp_winner_zones = np.zeros(9)
    for r in rallies:
        o = r["outcome"]
        mine = [s for s in r["shots"] if s["side"] == "near"]
        last_mine = mine[-1]["type"] if mine else None
        if r["result"] == "lost":
            key = {"out": "your_out", "net": "your_net", "winner": "opp_winner", "forced_error": "forced"}.get(o.get("how"), "unclear")
            how[key] = how.get(key, 0) + 1
            if last_mine:
                by_shot_lost[last_mine] = by_shot_lost.get(last_mine, 0) + 1
            if o.get("landing"):
                lost_land.append(o["landing"])
                if o.get("how") in ("winner", "forced_error") and o["landing"][1] > NET_Y:
                    opp_winner_zones[_zone_of(o["landing"], "hitter")] += 1
        elif r["result"] == "won":
            if last_mine:
                by_shot_won[last_mine] = by_shot_won.get(last_mine, 0) + 1
            if o.get("landing"):
                won_land.append(o["landing"])
    rep["lost_how"] = how
    rep["lost_how_labels"] = {"your_out": "You hit out", "your_net": "You hit the net", "opp_winner": "Their winner",
                              "forced": "Forced error", "unclear": "Unclear"}
    rep["by_last_shot"] = {s: {"won": by_shot_won.get(s, 0), "lost": by_shot_lost.get(s, 0), "label": LABEL.get(s, s)}
                           for s in sorted(set(by_shot_won) | set(by_shot_lost))}
    rep["landings"] = {"lost": lost_land, "won": won_land}
    rep["opp_winner_zones"] = opp_winner_zones.astype(int).tolist()
    rep["zone_names"] = [zone_name(z) for z in range(9)]
    # rally length
    buckets = [(1, 4), (5, 8), (9, 12), (13, 99)]
    rl = []
    for a, b in buckets:
        rs = [r for r in rallies if a <= r["n_shots"] <= b and r["result"] != "unclear"]
        rl.append({"label": f"{a}-{b}" if b < 99 else f"{a}+", "n": len(rs), "won": sum(r["result"] == "won" for r in rs)})
    rep["rally_length"] = rl
    rep["rally_shots"] = [r["n_shots"] for r in rallies]
    # shot quality by type (your shots)
    q = {}
    for r in rallies:
        for s in r["shots"]:
            fb = s.get("feedback")
            if s["side"] != "near" or not fb:
                continue
            d = q.setdefault(s["stroke"], {"n": 0, "delta": 0.0, "p": 0.0, "better": {}, "zones": {}})
            d["n"] += 1
            d["delta"] += fb["delta"]
            d["p"] += fb["played"]["p_win"]
            if fb["delta"] > 0.04:
                if fb["best"]["shot"] != s["stroke"]:
                    d["better"][fb["best"]["shot"]] = d["better"].get(fb["best"]["shot"], 0) + 1
                else:
                    d["zones"][fb["best"]["zone"]] = d["zones"].get(fb["best"]["zone"], 0) + 1
    rep["shot_quality"] = {s: {"n": d["n"], "label": LABEL.get(s, s), "avg_p_win": round(d["p"] / d["n"], 3),
                               "avg_missed": round(d["delta"] / d["n"], 3),
                               "better_choice": max(d["better"], key=d["better"].get) if d["better"] else None,
                               "better_zone": max(d["zones"], key=d["zones"].get).replace("-", " ") if d["zones"] else None}
                           for s, d in q.items()}
    # recovery
    recs = [s["feedback"]["recovery"] for r in rallies for s in r["shots"]
            if s.get("feedback") and s["feedback"].get("recovery") and s["feedback"]["recovery"]["distance_m"] is not None]
    rep["recovery"] = {"n": len(recs), "avg_distance_m": round(float(np.mean([x["distance_m"] for x in recs])), 2) if recs else None,
                       "late_pct": round(100 * float(np.mean([x["late"] for x in recs])), 1) if recs else None,
                       "ideal_mean": np.round(np.mean([x["ideal"] for x in recs], 0), 2).tolist() if recs else None}
    # coverage heat-map of the near player (court positions during rallies), 6 x 7 grid on the near half
    H = np.zeros((7, 6))
    for r in rallies:
        for row in r["players"].get("near", []):
            x, y = row[3], row[4]
            if 0 <= x <= COURT_WIDTH and NET_Y <= y <= COURT_LENGTH:
                H[min(6, int((y - NET_Y) / (COURT_LENGTH - NET_Y) * 7)), min(5, int(x / COURT_WIDTH * 6))] += 1
    rep["coverage"] = {"grid": (H / max(1, H.sum())).round(4).tolist(), "rows": "net->baseline", "cols": "left->right"}
    rep["takeaways"] = takeaways(rep, rallies)
    rep["key_moments"] = key_moments(rallies)
    rep["did_well"] = ADV.did_well(rallies)
    rc = {"good": 0, "ok": 0, "fix": 0}
    for r in rallies:
        for k, v in (r.get("ratings") or {}).items():
            rc[k] = rc.get(k, 0) + v
    rep["ratings"] = rc
    rep["unclear_points"] = [{"rally": i, "reason": (r.get("outcome") or {}).get("reason")} for i, r in enumerate(rallies)
                             if r["result"] == "unclear"]
    return rep


def takeaways(rep, rallies):
    """Top 3 coaching points in plain badminton language, ranked by how many points they cost."""
    cands = []
    lost = rep["points"]["lost"]
    how = rep["lost_how"]
    shot_lost = {s: v["lost"] for s, v in rep["by_last_shot"].items()}
    if lost:
        if how.get("your_out", 0) + how.get("your_net", 0) >= max(2, 0.3 * lost):
            n_err = how.get("your_out", 0) + how.get("your_net", 0)
            worst = max(shot_lost, key=shot_lost.get) if shot_lost else None
            kind = "long or wide" if how.get("your_out", 0) >= how.get("your_net", 0) else "into the net"
            txt = f"{n_err} of your {lost} lost points were your own errors, mostly {kind}"
            if worst:
                txt += f", often off a {LABEL.get(worst, worst).lower()}"
            txt += ". Give yourself more margin: aim half a metre inside the lines and clear the tape with height to spare."
            cands.append((n_err * 1.2, "Cut the free points", txt))
        if how.get("opp_winner", 0) >= max(2, 0.25 * lost):
            z = int(np.argmax(rep["opp_winner_zones"])) if sum(rep["opp_winner_zones"]) else None
            where = f" They found your {zone_name(z).replace('-', ' ')} most" if z is not None else ""
            txt = f"Your opponent hit {how['opp_winner']} clean winners.{where}. Get back to your base faster after each shot and stay low."
            cands.append((how["opp_winner"], "Close the gaps", txt))
    rc = rep["recovery"]
    if rc["n"] >= 3 and rc["late_pct"] is not None and rc["late_pct"] >= 30:
        txt = (f"You were more than {LATE_M:.1f} m from the ideal recovery spot on {rc['late_pct']:.0f}% of your shots "
               f"(average {rc['avg_distance_m']:.1f} m). After you hit, push back toward the middle of your half before they strike.")
        cands.append((rc["late_pct"] / 10, "Recover sooner", txt))
    sq = [(s, d) for s, d in rep["shot_quality"].items() if d["n"] >= 2 and (d["better_choice"] or d["better_zone"]) and d["avg_missed"] > ADV.GOOD_GAP]
    if sq:
        s, d = max(sq, key=lambda t: t[1]["avg_missed"] * t[1]["n"])
        txt = f"Your {d['label'].lower()}s gave away about {100 * d['avg_missed']:.0f}% win chance each on average. "
        if d["better_choice"]:
            txt += f"In those spots a {LABEL.get(d['better_choice'], d['better_choice']).lower()} usually scored better."
        else:
            txt += f"The stroke was right but the placement wasn't: aim more for the {d['better_zone']}."
        cands.append((d["avg_missed"] * d["n"] * 10, "Pick the better shot", txt))
    rl = [b for b in rep["rally_length"] if b["n"] >= 2]
    if len(rl) >= 2:
        short, long_ = rl[0], rl[-1]
        ws, wl = short["won"] / short["n"], long_["won"] / long_["n"]
        if ws - wl > 0.25:
            cands.append(((ws - wl) * 6, "Win the long rallies",
                          f"You win {ws:.0%} of short rallies but only {wl:.0%} of long ones ({long_['label']} shots). "
                          "In long exchanges, use clears and lifts to the corners to reset rather than forcing the attack."))
        elif wl - ws > 0.25:
            cands.append(((wl - ws) * 6, "Start stronger",
                          f"You win {wl:.0%} of long rallies but only {ws:.0%} of short ones. Tighten your serve and first return."))
    if not cands:
        if rep["points"]["total"] <= 1:
            cands.append((1, "One rally", "One rally isn't enough for patterns. Upload a longer stretch of the match for match-level advice."))
        else:
            cands.append((1, "Solid match", "No single weakness stands out. Use the key moments below to review your choices shot by shot."))
    cands.sort(key=lambda c: -c[0])
    return [{"title": t, "text": x} for _, t, x in cands[:3]]


def key_moments(rallies, k_max=8):
    """The most instructive rallies: lost points with an avoidable choice, big swings, long rallies."""
    scored = []
    for i, r in enumerate(rallies):
        s = 0.0
        why = []
        if r["result"] == "lost":
            s += 1.0
            why.append("Lost point")
        if r.get("biggest_miss"):
            s += 6 * r["biggest_miss"]["delta"]
            bm = r["biggest_miss"]
            if bm.get("same_shot"):
                why.append(f"{bm['played']} to the {bm['best_zone']} was +{100 * bm['delta']:.0f}%")
            else:
                why.append(f"{bm['played']} where a {bm['best'].lower()} was +{100 * bm['delta']:.0f}%")
        if r.get("turning_point"):
            s += 3 * -r["turning_point"]["drop"]
            why.append("Big momentum swing")
        if r["n_shots"] >= 12:
            s += 0.6
            why.append(f"Long rally ({r['n_shots']} shots)")
        if r["result"] == "won" and r["outcome"].get("how") == "winner":
            s += 0.4
            why.append("Your winner")
        if s > 0:
            scored.append((s, i, why))
    scored.sort(key=lambda t: -t[0])
    n = min(k_max, max(1, len(rallies) // 3 + 2)) if len(rallies) > 2 else len(scored)
    return [{"rally": i, "score": round(s, 2), "why": why} for s, i, why in sorted(scored[:n], key=lambda t: t[1])]


def scoreboard_pass(rallies, raw, use_scoreboard: bool = True):
    """Signal 1: the broadcast scoreboard (when readable and it changes) names the point winner; otherwise
    the officials, then where the shuttle landed (outcome.decide). Returns the number of rallies decided
    by the scoreboard. use_scoreboard=False is the ablation used to evaluate the other signals."""
    seq = []
    for i, r in enumerate(raw):
        before = r.get("score_start")
        after = raw[i + 1].get("score_start") if i + 1 < len(raw) else r.get("score_end")
        if after is None:
            after = r.get("score_end")
        g = (before or after or {}).get("game")
        seq.append((tuple(before["scores"]) if before else None, tuple(after["scores"]) if after else None, g))
    if not use_scoreboard or not any(b for b, a, g in seq):
        return 0
    phys = [(r["outcome"].get("winner"), r["outcome"].get("confidence", 0)) for r in rallies]
    sw = score_winners(seq, phys)
    n = 0
    for r, s, sc in zip(rallies, sw, seq):
        r["score"] = {"before": sc[0], "after": sc[1], "game": sc[2], "winner_row": s["winner_row"], "mapping": s.get("mapping")}
        if s["winner"] is not None:
            n += 1
            prev = r["outcome"]
            r["outcome"] = decide(r.get("landing_outcome") or {}, r.get("officials"), s["winner"]) if r.get("mode") != "doubles" \
                else {**prev, "winner": s["winner"], "source": "scoreboard", "source_label": "From the scoreboard", "confidence": 0.95}
            r["outcome"]["physics_winner"] = prev.get("winner")
    return n


def is_doubles(n_players) -> bool:
    """Doubles when two people stand inside the court on BOTH sides in at least half the rallies."""
    n_pl = np.asarray(n_players, float).reshape(-1, 2)
    return bool(len(n_pl) and np.mean((n_pl[:, 0] >= 2) & (n_pl[:, 1] >= 2)) >= 0.5)


def estimate_opponent_level(raw, planner) -> dict | None:
    """The far-side player's level from their stance over the match (the photo mode's skill model on a few
    pose samples per rally, probabilities averaged). -> {'level', 'probabilities', 'n_poses'} or None."""
    if planner is None:
        return None
    from ..features.stance import COCO17_TO_JOINTS, stance_features
    from ..models import levels as LV
    from ..models.skill import predict_skill

    probs = []
    for r in raw:
        for kp in (r.get("kp_samples") or {}).get("far", []):
            kp = np.asarray(kp, float)
            if kp.shape[0] < 17 or np.mean(kp[:, 2] > 0.3) < 0.7:
                continue
            try:
                st = stance_features(kp[COCO17_TO_JOINTS, :2])
                sk = predict_skill(planner.b["skill"], st, None, None)
            except Exception:  # noqa: BLE001
                continue
            if sk.get("evidence") != "no evidence":
                probs.append([sk["probabilities"][k] for k in ("beginner", "intermediate", "advanced", "professional")])
    if len(probs) < 3:
        return None
    P = np.mean(probs, axis=0)
    pr = dict(zip(("beginner", "intermediate", "advanced", "professional"), P.tolist()))
    return {"level": round(LV.expected_level(pr), 3), "probabilities": {k: round(v, 3) for k, v in pr.items()}, "n_poses": len(probs)}


def run(tracks_path: str, out_path: str, accuracy="advanced", level=None, progress_cb=None,
        kind_override: str | None = None, use_scoreboard: bool = True, use_officials: bool = True) -> dict:
    """tracks.pkl -> report.json. `accuracy`: YOUR level, `level`: the opponent's (names or 0..3; None = the
    level estimated from the far player's stance, or advanced). The vision step is never re-run here, so the
    levels can be changed afterwards in a few seconds (POST /api/video/<id>/levels)."""
    from ..models import levels as LV

    t0 = time.time()
    with open(tracks_path, "rb") as f:
        data = pickle.load(f)
    raw = data["rallies"]
    # singles vs doubles: four people inside the court on most rallies
    doubles = is_doubles([r["n_players"] for r in raw])
    planner = None
    if not doubles:
        from ..models.advisor import BUNDLE_FILE, Advisor
        from ..models.planner import Planner

        if BUNDLE_FILE.exists():
            planner = Planner(Advisor.load())
    opp_est = estimate_opponent_level(raw, planner) if not doubles else None
    you_v = LV.level_value(accuracy, LV.DEFAULT_YOU)
    if level is None or level == "":
        opp_v, opp_src = (opp_est["level"], "estimated") if opp_est else (2.0, "default")
    else:
        opp_v, opp_src = LV.level_value(level), "set"
    accuracy, level = you_v, opp_v
    rallies = []
    for i, r in enumerate(raw):
        if progress_cb:
            progress_cb(i / max(1, len(raw)))
        try:
            ra = analyse_doubles_rally(r) if doubles else analyse_singles_rally(r, planner, accuracy, level, use_officials)
        except Exception as e:  # noqa: BLE001 - one bad rally must not sink the report
            log.exception("rally %d failed: %s", i, e)
            continue
        ra["index"] = len(rallies)
        ra["_raw"] = i
        rallies.append(ra)
    raw_kept = [raw[ra.pop("_raw")] for ra in rallies]
    # a rally whose "end" is only a tracking dropout (the next one starts within a second, with no camera cut
    # in between) isn't a point: the point is the one that follows
    for a, b, ra in zip(raw_kept[:-1], raw_kept[1:], rallies[:-1]):
        if ra.get("mode") != "doubles" and a.get("cut_at") is None and b["t0"] - a["t1"] < 1.5:
            lo = dict(ra.get("landing_outcome") or {})
            lo.update(winner=None, how="unclear", split=True,
                      reason="The rally carried on after we lost the shuttle for a moment, so this part isn't a point of its own")
            ra["landing_outcome"] = lo
            ra["outcome"] = decide(lo, None)
            ra["outcome"]["split"] = True
    if not doubles:
        for ra in rallies:
            rally_story(ra)
    else:
        for ra in rallies:
            o = ra["outcome"]
            ra["result"] = "won" if o.get("winner") == "near" else ("lost" if o.get("winner") == "far" else "unclear")
            ra["n_shots"] = len(ra["shots"])
    n_sb = scoreboard_pass(rallies, raw_kept, use_scoreboard) if rallies else 0
    for ra in rallies:
        o = ra["outcome"]
        ra["result"] = "won" if o.get("winner") == "near" else ("lost" if o.get("winner") == "far" else "unclear")
    shots_to_fix = []
    if not doubles:
        for ra in rallies:
            try:
                ADV.rate_shots(ra)
            except Exception as e:  # noqa: BLE001
                log.warning("rating failed: %s", e)
            try:
                ra["why"] = ADV.explain_rally(ra, you_v)
            except Exception as e:  # noqa: BLE001
                log.warning("explain failed: %s", e)
                ra["why"] = None
        shots_to_fix = ADV.rank_shot_clips(rallies)
    vtype = dict(data["video_type"])
    if kind_override in ("rally", "match"):
        vtype.setdefault("kind_detected", vtype["kind"])
        vtype["kind"] = kind_override
        vtype["overridden"] = True
    report = {
        "version": REPORT_VERSION, "mode": "doubles" if doubles else "singles", "experimental": doubles,
        "video": data["video"], "video_type": vtype, "preset": data["preset"],
        "user_side": "near",
        "user_note": "You = near-side player (after an end change, the advice follows whoever is near side).",
        "rallies": rallies,
        "summary": doubles_summary(rallies) if doubles else match_report(rallies),
        "levels": {"you": round(you_v, 3), "opponent": round(opp_v, 3), "opponent_source": opp_src,
                   "opponent_estimate": opp_est, "you_label": LV.label(you_v), "opponent_label": LV.label(opp_v)},
        "outcome_sources": _sources(rallies),
        "officials_summary": _officials_summary(rallies),
        "shots_to_fix": shots_to_fix,
        "time_base": {"start_time": data["video"].get("start_time", 0.0), "fps": data["video"].get("fps"),
                      "note": "all times are <video>.currentTime on the file's own timeline"},
        "scoreboard": {"rallies_with_score": n_sb, "used": n_sb > 0},
        "final_score": _final_score(rallies),
        "timings": {**data["timings"], "coach_s": round(time.time() - t0, 2)},
    }
    if doubles:
        report["doubles_note"] = ("The tactical models were trained on pro singles, so there is no "
                                  "shot-by-shot advice here: only formations, coverage gaps and rally outcomes, from heuristics.")
    tmp = Path(str(out_path) + ".tmp")
    tmp.write_text(json.dumps(_clean(report)))
    import os

    os.replace(tmp, out_path)     # atomic: the API may be serving the previous report meanwhile
    return {"rallies": len(rallies), "mode": report["mode"]}


def _sources(rallies) -> dict:
    out = {"scoreboard": 0, "officials": 0, "landing": 0, "unclear": 0}
    for r in rallies:
        k = (r.get("outcome") or {}).get("source") or ("landing" if (r.get("outcome") or {}).get("winner") else "unclear")
        out[k] = out.get(k, 0) + 1
    return out


def _officials_summary(rallies) -> dict:
    offs = [r.get("officials") for r in rallies if r.get("mode") != "doubles"]
    offs = [o for o in offs if o]
    return {"rallies": len(offs), "judges_visible": sum(1 for o in offs if o.get("judges_visible")),
            "signal_read": sum(1 for o in offs if o.get("call") in ("in", "out")),
            "frames_after_median": float(np.median([o.get("frames_after", 0) for o in offs])) if offs else 0.0}


def _final_score(rallies):
    sb = [r.get("score") for r in rallies if r.get("score") and (r["score"].get("after") or r["score"].get("before"))]
    won = sum(r["result"] == "won" for r in rallies)
    lost = sum(r["result"] == "lost" for r in rallies)
    out = {"you": won, "opponent": lost, "unclear": sum(r["result"] == "unclear" for r in rallies), "source": "estimated"}
    if sb:
        last = sb[-1].get("after") or sb[-1].get("before")
        out["scoreboard"] = list(last)
        out["game"] = sb[-1].get("game")
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o
