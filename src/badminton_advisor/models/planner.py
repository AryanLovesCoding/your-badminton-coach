"""v2 rally planner: incoming shuttle -> can A reach it -> best shot to a continuous target ->
B's likely reply -> where A should recover.

Learned pieces (ShuttleSet): rally-win & exchange-outcome models, pro shot-choice policy, return
type/zone models, pro recovery positions, landing densities. Physics: shuttle flight + reachability.
Rules (explicit, documented): which shots are physically playable from a contact height/position.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict

import numpy as np
import pandas as pd

from ..config import ATTACKING_SHOTS, NET_Y, SHOT_LABELS, SHOT_TYPES, SKILL_LEVELS
from ..court import DEFAULT_OPP_BASE, rotate_180, zone_center, zone_index, zone_name
from ..features.stance import readiness_score
from ..features.state import SHOT_CATS, add_action, state_frame
from ..physics.flight import SHOT_PRIORS, in_singles, infer_incoming, solve_to_target
from ..physics.reach import Mover, intercept, p_reach_from_margin
from .advisor import (
    CONTACT_HEIGHT,
    EXECUTION_SIGMA,
    LEVEL_BACKHAND_BONUS,
    LEVEL_REAR_BONUS,
    SHOT_APEX,
    VALID_ZONES,
    Advisor,
    _logit,
    _sigmoid,
)
from .skill import predict_skill

INCOMING_TYPES = ["clear", "drop", "smash", "drive", "lift", "net_shot", "push"]
# pessimistic shrinkage toward the value of the position: pseudo-count of a (shot, zone) pair =
# SUPPORT_SCALE * P_pro(shot | state) * P(zone | shot) * playability. Low support => shrunk hard.
SUPPORT_SCALE = 60.0
SHRINK_K = 10.0
N_EXEC = 5


def playability(shot: str, z: float, dist_net: float) -> float:
    """Can this stroke be played from a contact at height z (m), dist_net (m) from the net?

    Soft 0..1 rules from basic badminton biomechanics: overhead strokes (smash, clear, drop) need
    a contact above ~2 m; a smash close to the net is a net kill; net shots / lifts are underarm;
    net kills need the shuttle above the tape near the net.
    """
    def ramp(v, lo, hi):
        return float(np.clip((v - lo) / (hi - lo), 0, 1))

    if shot == "smash":
        return ramp(z, 1.75, 2.15) * ramp(dist_net, 1.6, 2.4)
    if shot in ("clear", "drop"):
        return ramp(z, 1.55, 1.95)
    if shot == "net_kill":
        return ramp(z, 1.35, 1.6) * (1 - ramp(dist_net, 2.0, 2.8))
    if shot == "net_shot":
        return (1 - ramp(z, 1.5, 1.9)) * (1 - ramp(dist_net, 2.4, 3.4))
    if shot == "lift":
        return 1 - ramp(z, 1.6, 2.1)
    if shot == "push":
        return ramp(z, 0.7, 0.95) * (1 - ramp(z, 1.9, 2.3)) * (1 - ramp(dist_net, 3.2, 4.2))
    if shot == "drive":
        return ramp(z, 0.7, 0.95) * (1 - ramp(z, 2.2, 2.6))
    return 1.0


def near_box(px, bbox, grow=0.35) -> bool:
    """Shuttle at the opponent's racket: B is striking right now, so its flight has not started.
    (A single frame cannot tell 'about to hit' from 'just hit'; both mean the full flight is ahead.)"""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return x1 - grow * w <= px[0] <= x2 + grow * w and y1 - 0.6 * h <= px[1] <= y2


def _rot(xy):
    x, y = rotate_180(xy[0], xy[1])
    return float(x), float(y)


class Planner:
    def __init__(self, advisor: Advisor):
        self.adv = advisor
        self.b = advisor.b
        d = self.b["density"]
        self.gx = np.array(d["x"])
        self.gy = np.array(d["y"])
        GX, GY = np.meshgrid(self.gx, self.gy)
        self.cells = np.column_stack([GX.ravel(), GY.ravel()])
        self.cell_zone = zone_index(self.cells[:, 0], self.cells[:, 1], "opponent")
        self.dens = {s: np.array(d["density"][s]).ravel() for s in SHOT_TYPES}
        self._cache: "OrderedDict[str, dict]" = OrderedDict()
        # pro landing densities rotated onto A's half = aim prior for B's incoming shots
        rx, ry = rotate_180(self.cells[:, 0], self.cells[:, 1])
        a_cells = np.column_stack([rx, ry])
        self.aim_density = {s: (a_cells, self.dens[s] / self.dens[s].sum()) for s in SHOT_TYPES}

    # ------------------------------------------------------------------ priors
    def b_shot_prior(self, a_xy, b_xy) -> dict:
        """What would a pro B play from here? (policy model, from B's point of view)."""
        S = state_frame(*_rot(b_xy), *_rot(a_xy), "unknown", 6, tuple(self.b["opp_base"]))
        p = self.adv.policy(S)
        pri = {t: float(p[SHOT_TYPES.index(t)]) for t in INCOMING_TYPES}
        pri = {t: 0.15 / len(pri) + 0.85 * v / sum(pri.values()) for t, v in pri.items()}  # keep all alive
        return pri

    # ------------------------------------------------------------------ candidate grid
    def shot_grid(self, contact, b_xy, prev_shot, ball_round, accuracy, level, stance):
        key = hashlib.md5(json.dumps([np.round(contact, 2).tolist(), np.round(b_xy, 2).tolist(), prev_shot,
                                      ball_round, accuracy, level, bool(stance)]).encode()).hexdigest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        cx, cy, cz = contact
        base = tuple(self.b["opp_base"])
        S = state_frame(cx, cy, b_xy[0], b_xy[1], prev_shot, ball_round, base)
        pol = self.adv.policy(S)
        dist_net = cy - NET_Y
        play = {s: playability(s, cz, dist_net) for s in SHOT_TYPES}
        # the policy model only sees positions, not the contact height: renormalise it over the
        # strokes that are actually playable from this contact
        pp = np.array([pol[i] * play[s] for i, s in enumerate(SHOT_TYPES)])
        pol = pp / pp.sum() if pp.sum() > 1e-9 else pol
        freq = self.b["landing"]["zone_freq"]
        sigma = EXECUTION_SIGMA.get(accuracy, 0.38)
        rng = np.random.default_rng(1)
        rows_shot, rows_cell, pts = [], [], []
        for s in SHOT_TYPES:
            if play[s] < 0.05:
                continue
            dn = self.dens[s] / self.dens[s].max()
            valid = np.where((dn > 0.06) & np.isin(self.cell_zone, list(VALID_ZONES[s])))[0]
            for c in valid:
                tgt = self.cells[c]
                noise = rng.normal(0, sigma, (N_EXEC, 2))
                pts.append(tgt + noise)
                rows_shot += [s] * N_EXEC
                rows_cell += [c] * N_EXEC
        pts = np.vstack(pts)
        X = add_action(S.loc[np.zeros(len(pts), dtype=int)].reset_index(drop=True), np.array(rows_shot, dtype=object),
                       pts[:, 0], pts[:, 1])
        wm, om = self.b["win"], self.b["outcome"]
        p_win = wm["calibrator"].predict(wm["model"].predict_proba(X[wm["features"]])[:, 1])
        P_out = om["model"].predict_proba(X[om["features"]])
        df = pd.DataFrame({"shot": rows_shot, "cell": rows_cell, "p": p_win, "w": P_out[:, 0], "l": P_out[:, 1],
                           "out": ~in_singles(pts, "far")})
        agg = df.groupby(["shot", "cell"], sort=False).mean().reset_index()
        agg["zone"] = self.cell_zone[agg["cell"]]
        agg["policy"] = [pol[SHOT_TYPES.index(s)] for s in agg["shot"]]
        agg["play"] = [play[s] for s in agg["shot"]]
        agg["zfreq"] = [freq[s].get(int(z), 0.0) for s, z in zip(agg["shot"], agg["zone"])]
        support = SUPPORT_SCALE * agg["policy"] * np.maximum(agg["zfreq"], 0.01) * agg["play"]
        v0 = float(np.average(agg["p"], weights=agg["policy"] * agg["zfreq"] * agg["play"] + 1e-9))
        agg["p_shrunk"] = (support * agg["p"] + SHRINK_K * v0) / (support + SHRINK_K)
        # playability also directly scales the chance (a barely playable stroke is a weak stroke)
        agg["p_adj"] = _sigmoid(_logit(agg["p_shrunk"]) + np.log(np.maximum(agg["play"], 0.05)) * 0.6)
        # level / stance modifiers (heuristic, explicit)
        bonus = np.zeros(len(agg))
        depth = agg["zone"].to_numpy() // 3
        side = agg["zone"].to_numpy() % 3
        backhand = 2 if (stance or {}).get("racket_side", "left") == "left" else 0
        bonus += np.where(depth == 2, LEVEL_REAR_BONUS[level], 0)
        bonus += np.where((depth == 2) & (side == backhand), LEVEL_BACKHAND_BONUS[level], 0)
        if stance:
            r = readiness_score(stance)
            tx = self.cells[agg["cell"], 0]
            ty = self.cells[agg["cell"], 1]
            dist_b = np.hypot(tx - b_xy[0], ty - b_xy[1])
            bonus += np.clip(0.3 * (0.55 - r) * np.clip(dist_b / 3, 0, 1), -0.35, 0.35)
        agg["bonus"] = bonus
        agg["p_final"] = _sigmoid(_logit(agg["p_adj"]) + bonus)
        out = {"agg": agg, "policy": {s: float(p) for s, p in zip(SHOT_TYPES, pol)}, "play": play, "value": v0,
               "S": S}
        self._cache[key] = out
        while len(self._cache) > 64:
            self._cache.popitem(last=False)
        return out

    # ------------------------------------------------------------------ returns & recovery
    def reply(self, S, shot, target):
        X = add_action(S, np.array([shot], dtype=object), [target[0]], [target[1]])
        r = self.b["returns"]
        Pt = r["type_model"].predict_proba(X[r["type_features"]])[0]
        classes = r["type_classes"]
        Xz = pd.concat([X] * len(SHOT_TYPES), ignore_index=True)
        Xz["ret_shot"] = pd.Categorical(SHOT_TYPES, dtype=SHOT_CATS)
        Pz = r["zone_model"].predict_proba(Xz[r["zone_features"]])
        joint = Pz * np.array([Pt[classes.index(t)] for t in SHOT_TYPES])[:, None]
        top = sorted(((float(joint[i, z]), SHOT_TYPES[i], z) for i in range(len(SHOT_TYPES)) for z in range(9)), reverse=True)[:3]
        zone_marg = joint.sum(0) / max(joint.sum(), 1e-9)
        zxy = r["zone_xy"]
        return {
            "no_return": float(Pt[classes.index("no_return")]),
            "type_probs": {c: float(p) for c, p in zip(classes, Pt)},
            "zone_probs": zone_marg.round(4).tolist(),
            "zone_xy": zxy,
            "top": [{"shot": s, "label": SHOT_LABELS[s], "zone": int(z), "zone_name": zone_name(int(z)), "prob": p,
                     "landing": zxy[z] if zxy[z] and np.isfinite(zxy[z][0]) else list(zone_center(z, "hitter"))}
                    for p, s, z in top],
        }

    def recovery(self, S, shot, target, rep):
        m = self.b["recovery"]
        X = add_action(S, np.array([shot], dtype=object), [target[0]], [target[1]])
        rx = float(m["models"]["rec_x"].predict(X[m["features"]])[0])
        ry = float(m["models"]["rec_y"].predict(X[m["features"]])[0])
        # expected distance from the recovery point to B's likely returns (diagnostic)
        zxy = np.array([z if z and np.isfinite(z[0]) else zone_center(i, "hitter") for i, z in enumerate(rep["zone_xy"])])
        w = np.array(rep["zone_probs"])
        exp_d = float((w * np.hypot(zxy[:, 0] - rx, zxy[:, 1] - ry)).sum())
        return {"point": [rx, ry], "expected_distance_to_reply_m": round(exp_d, 2)}

    # ------------------------------------------------------------------ shot trajectory for drawing
    @staticmethod
    def shot_path(contact, target, shot, n=40):
        x0, y0, h0 = contact
        x1, y1 = target
        apex = SHOT_APEX[shot]
        t = np.linspace(0, 1, n)
        x = x0 + (x1 - x0) * t
        y = y0 + (y1 - y0) * t
        if apex <= 0:
            z = h0 * (1 - t) ** 1.15
        else:
            peak = max(apex, h0 + 0.3)
            tp = 0.5 if shot in ("clear", "lift") else 0.38
            z = np.where(t <= tp, h0 + (peak - h0) * (1 - ((t - tp) / tp) ** 2), peak * (1 - ((t - tp) / (1 - tp)) ** 2))
        # keep the path above the net tape where it crosses
        k = np.argmin(np.abs(y - NET_Y))
        if z[k] < 1.7:
            z = z + (1.7 - z[k]) * np.exp(-((t - t[k]) ** 2) / 0.05)
        return np.round(np.column_stack([x, y, np.maximum(z, 0)]), 3).tolist()

    # ------------------------------------------------------------------ main
    def plan(self, a_xy, b_xy, incoming=None, b_stance=None, level_override=None, accuracy="advanced",
             ball_round=6, target=None, shot=None, cam=None, shuttle_px=None, evidence_note=None) -> dict:
        t0 = time.time()
        a_xy = (float(np.clip(a_xy[0], -0.5, 6.6)), float(np.clip(a_xy[1], NET_Y + 0.2, 14.5)))
        b_xy = (float(np.clip(b_xy[0], -0.5, 6.6)), float(np.clip(b_xy[1], -1.0, NET_Y - 0.2)))
        base = tuple(self.b["opp_base"])

        # ---- skill of B. Positioning is only evidence once B has had time to recover after
        # hitting (ShuttleSet positions are recorded when A strikes); right after B's own stroke
        # B is legitimately far from base, so we then rely on stance only.
        exp_b = self.adv.expected_opp_position(a_xy, "unknown", ball_round)
        resid = float(np.hypot(b_xy[0] - exp_b[0], b_xy[1] - exp_b[1]))
        d_base = float(np.hypot(b_xy[0] - base[0], b_xy[1] - base[1]))
        use_pos = cam is not None and shuttle_px is not None and evidence_note is None
        skill = predict_skill(self.b["skill"], b_stance, resid if use_pos else None, d_base if use_pos else None)
        level = level_override if level_override in SKILL_LEVELS else skill["level"]

        # ---- incoming shuttle
        prior = self.b_shot_prior(a_xy, b_xy)
        if incoming and incoming.get("landing") is not None:
            itype = incoming.get("type") or max(prior, key=prior.get)
            traj, tt, land, lt = solve_to_target(b_xy, incoming["landing"], itype)
            est = None
            inc = {"type": itype, "type_probs": {itype: 1.0}, "landing": land.tolist(), "landing_sd": [0.15, 0.15],
                   "landing_cov": [[0.0225, 0], [0, 0.0225]], "t_now": 0.0, "time_to_land": lt, "evidence": "user",
                   "traj": traj[:: max(1, len(traj) // 80)].round(3).tolist(), "traj_dt": float(tt[1] - tt[0]) * max(1, len(traj) // 80),
                   "shuttle_now": traj[0].tolist(), "p_out": float(not in_singles(land, "near")), "p_net": 0.0}
            t_now = 0.0
        else:
            est = infer_incoming(cam, shuttle_px, b_xy, prior, aim_density=self.aim_density)
            traj, tt = est.map_traj, est.map_t
            land = est.landing_mean
            step = max(1, len(traj) // 80)
            sd = np.sqrt(np.maximum(np.diag(est.landing_cov), 1e-6))
            w = est.sample_weights
            idx = np.random.default_rng(0).choice(len(w), size=min(120, len(w)), p=w)
            inc = {"type": est.map_type, "type_probs": est.type_probs, "landing": traj[-1, :2].tolist(),
                   "landing_mean": land.tolist(), "landing_sd": sd.round(3).tolist(),
                   "landing_cov": est.landing_cov.round(4).tolist(),
                   "landing_cloud": np.round(est.landing_samples[idx], 2).tolist(),
                   "t_now": est.t_now, "time_to_land": est.time_to_land, "evidence": est.evidence,
                   "traj": traj[::step].round(3).tolist(), "traj_dt": float(tt[1] - tt[0]) * step,
                   "shuttle_now": np.round(est.shuttle_now, 3).tolist(), "p_out": est.p_out, "p_net": est.p_net,
                   "fit_px": est.fit_px}
            t_now = est.t_now
            if evidence_note:
                inc["evidence"] = evidence_note
        inc["label"] = SHOT_LABELS.get(inc["type"], inc["type"])

        # ---- reachability (A at pro or chosen level for movement)
        mover = Mover.for_level("professional" if accuracy == "professional" else accuracy)
        it = intercept(np.asarray(traj), np.asarray(tt), a_xy, t_now, mover)
        land_xy = np.asarray(inc["landing"])
        p_land_in = 1.0 - inc["p_out"] - inc["p_net"]
        landing_in = bool(in_singles(land_xy, "near"))
        if inc["p_net"] > 0.6:
            verdict = {"kind": "net", "headline": "B's shot is going into the net", "detail": "Stay ready - no need to play it."}
        elif not landing_in and inc["p_out"] > 0.5:
            verdict = {"kind": "leave", "headline": "Let it go - likely OUT",
                       "detail": f"Predicted landing is outside the singles lines (P(out) {inc['p_out']:.0%})."}
        elif not it["reachable"]:
            verdict = {"kind": "unreachable", "headline": "You can't reach this cleanly - dive / defend",
                       "detail": f"Short by {-it['margin']:.2f} s even at full pro speed."}
        else:
            verdict = {"kind": "play", "headline": "", "detail": ""}
        p_reach = float(p_reach_from_margin(it["best_margin"])) if it.get("index") is not None else 0.0

        # ---- contact point for our shot
        if it.get("index") is not None:
            contact = np.array(it["point"], float)
            body = it.get("body_xy", a_xy)
        else:
            contact = np.array([a_xy[0], a_xy[1], 1.0])
            body = a_xy
        contact[1] = max(contact[1], NET_Y + 0.25)
        prev_shot = inc["type"] if inc["type"] in SHOT_TYPES else "unknown"
        grid = self.shot_grid(tuple(np.round(contact, 2)), b_xy, prev_shot, ball_round, accuracy, level, b_stance)
        agg = grid["agg"]

        best_by_shot = agg.sort_values("p_final", ascending=False).groupby("shot", sort=False).head(1)
        options = []
        for _, r in best_by_shot.iterrows():
            options.append(self._option(r, contact))
        options.sort(key=lambda o: -o["p_win"])
        rec = options[0]
        chosen = rec
        if target is not None:
            chosen = self.whatif_option(grid, contact, target, shot)

        S = grid["S"]
        rep = self.reply(S, chosen["shot"], chosen["target"])
        recov = self.recovery(S, chosen["shot"], chosen["target"], rep)

        # heat-map (best over shot types, and per type) on the target grid for live dragging
        heat_best = np.full(len(self.cells), np.nan)
        per_type = {}
        for s in SHOT_TYPES:
            sub = agg[agg["shot"] == s]
            if sub.empty:
                continue
            arr = np.full(len(self.cells), np.nan)
            arr[sub["cell"].to_numpy()] = sub["p_final"].to_numpy()
            per_type[s] = np.where(np.isnan(arr), None, np.round(arr, 4)).tolist()
            heat_best = np.fmax(heat_best, arr)

        if verdict["kind"] == "play":
            verdict["headline"] = f"Hit a {chosen['label'].lower()} to the {chosen['zone_name'].replace('-', ' ')} - {chosen['p_win']:.0%} win chance"
            verdict["detail"] = (f"Intercept at {contact[2]:.1f} m height, {it['margin']:.2f} s to spare. "
                                 + ("Keep attacking." if chosen["attacking"] else "Neutral shot - reset the rally."))

        story = [
            {"step": "Incoming", "text": f"B's {inc['label'].lower()} lands {'IN' if landing_in else 'OUT'} in {inc['time_to_land']:.2f} s"},
            {"step": "Your shot", "text": f"{chosen['label']} to {chosen['zone_name']} ({chosen['p_win']:.0%})"},
            {"step": "Their reply", "text": f"{rep['top'][0]['label']} to your {rep['top'][0]['zone_name']} ({rep['top'][0]['prob']:.0%})"
             if rep["top"] else "-"},
            {"step": "Recover", "text": f"move to ({recov['point'][0]:.1f}, {recov['point'][1]:.1f}) m"},
        ]
        return {
            "a_pos": a_xy, "b_pos": b_xy, "level": level, "skill": {**skill, "level_used": level},
            "incoming": inc,
            "reach": {**it, "p_reach": p_reach, "body_xy": body, "mover": mover.__dict__, "landing_in": landing_in,
                      "p_landing_in": p_land_in},
            "verdict": verdict, "contact": contact.round(3).tolist(),
            "options": options, "recommendation": rec, "chosen": chosen,
            "reply": rep, "recovery": recov, "story": story,
            "policy": grid["policy"], "playability": grid["play"], "position_value": grid["value"],
            "grid": {"x": self.gx.tolist(), "y": self.gy.tolist(), "best": np.where(np.isnan(heat_best), None, np.round(heat_best, 4)).tolist(),
                     "per_type": per_type},
            "b_expected_pos": list(exp_b), "ms": round(1000 * (time.time() - t0), 1),
        }

    def _option(self, r, contact) -> dict:
        tgt = self.cells[int(r["cell"])]
        return {
            "shot": r["shot"], "label": SHOT_LABELS[r["shot"]], "target": [float(tgt[0]), float(tgt[1])],
            "zone": int(r["zone"]), "zone_name": zone_name(int(r["zone"])),
            "p_win": float(r["p_final"]), "p_win_model": float(r["p"]), "p_win_outright": float(r["w"]),
            "p_lose_exchange": float(r["l"]), "p_out": float(r["out"]), "pro_policy": float(r["policy"]),
            "playability": float(r["play"]), "bonus": float(r["bonus"]),
            "attacking": r["shot"] in ATTACKING_SHOTS,
            "path": self.shot_path(contact, tgt, r["shot"]),
        }

    def whatif_option(self, grid, contact, target, shot=None) -> dict:
        agg = grid["agg"]
        d = np.hypot(self.cells[agg["cell"], 0] - target[0], self.cells[agg["cell"], 1] - target[1])
        sub = agg.assign(d=d)
        if shot:
            s2 = sub[sub["shot"] == shot]
            sub = s2 if not s2.empty else sub
        near = sub[sub["d"] <= sub["d"].min() + 1e-6]
        r = near.sort_values("p_final", ascending=False).iloc[0]
        o = self._option(r, contact)
        o["target"] = [float(target[0]), float(target[1])]
        o["path"] = self.shot_path(contact, target, o["shot"])
        o["snap_distance_m"] = float(r["d"])
        return o

    def plan_from_vision(self, vision: dict, cam, level_override=None, accuracy="advanced") -> dict:
        """Plan from the photo pipeline's output (players, shuttle pixel, calibrated camera)."""
        A, B = vision["players"]["A"], vision["players"]["B"]
        px = vision["shuttle"]["px"] if vision.get("shuttle") else None
        at_b = px is not None and near_box(px, B["bbox"])
        return self.plan(A["court_xy"], B["court_xy"], b_stance=B["stance"], level_override=level_override,
                         accuracy=accuracy, cam=cam, shuttle_px=None if at_b else px,
                         evidence_note="at_b_racket" if at_b else None)

    def whatif(self, plan_state: dict, target, shot=None) -> dict:
        """Fast update for a dragged target: reuses the cached candidate grid."""
        t0 = time.time()
        contact = np.array(plan_state["contact"], float)
        b_xy = tuple(plan_state["b_pos"])
        grid = self.shot_grid(tuple(np.round(contact, 2)), b_xy, plan_state["prev_shot"], plan_state.get("ball_round", 6),
                              plan_state.get("accuracy", "advanced"), plan_state["level"], plan_state.get("b_stance"))
        o = self.whatif_option(grid, contact, target, shot)
        rep = self.reply(grid["S"], o["shot"], o["target"])
        rec = self.recovery(grid["S"], o["shot"], o["target"], rep)
        return {"chosen": o, "reply": rep, "recovery": rec, "ms": round(1000 * (time.time() - t0), 1)}
