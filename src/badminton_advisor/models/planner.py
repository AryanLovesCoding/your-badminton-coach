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

from ..config import ATTACKING_SHOTS, COURT_WIDTH, NET_Y, SHOT_LABELS, SHOT_TYPES, SINGLES_MARGIN, SKILL_LEVELS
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
from . import levels as LV
from .skill import predict_skill

INCOMING_TYPES = ["clear", "drop", "smash", "drive", "lift", "net_shot", "push"]
# pessimistic shrinkage toward the value of the position: pseudo-count of a (shot, zone) pair =
# SUPPORT_SCALE * P_pro(shot | state) * P(zone | shot) * playability. Low support => shrunk hard.
SUPPORT_SCALE = 60.0
SHRINK_K = 10.0
N_EXEC = 5
# every recommended target lies inside the singles court on the opponent's half with this margin (m):
# the model never advises aiming at a line (execution noise would put a third of those out)
TARGET_MARGIN = 0.3


def safe_target_mask(xy, margin: float = TARGET_MARGIN):
    """True where a target is inside the opponent's singles half with `margin` metres to spare."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    return ((xy[:, 0] >= SINGLES_MARGIN + margin) & (xy[:, 0] <= COURT_WIDTH - SINGLES_MARGIN - margin)
            & (xy[:, 1] >= margin) & (xy[:, 1] <= NET_Y - margin))


def clamp_target(xy, margin: float = TARGET_MARGIN):
    """Nearest point of the safe target area (for anything that is drawn as a target)."""
    x, y = float(xy[0]), float(xy[1])
    return [float(np.clip(x, SINGLES_MARGIN + margin, COURT_WIDTH - SINGLES_MARGIN - margin)),
            float(np.clip(y, margin, NET_Y - margin))]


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


LEAVE_P_OUT = 0.8      # "let it go" only when the posterior says OUT this strongly (photo inference)


def _descending_on_a(traj, tt, t_now) -> bool:
    """Is the shuttle already over A's half and coming down (a photo can't see direction otherwise)?"""
    traj = np.asarray(traj, float)
    tt = np.asarray(tt, float)
    if len(traj) < 3:
        return False
    i = int(np.clip(np.searchsorted(tt, t_now), 0, len(tt) - 2))
    j = int(np.clip(np.searchsorted(tt, t_now + 0.12), i + 1, len(tt) - 1))
    return bool(traj[i, 1] > NET_Y + 0.3 and traj[j, 2] < traj[i, 2])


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
        self.cell_safe = safe_target_mask(self.cells)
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
        """Every playable (shot, target cell) from this contact, scored. `accuracy` is YOUR level and `level`
        the opponent's: a level name or a continuous value 0 (beginner) .. 3 (professional)."""
        acc_v = LV.key(LV.level_value(accuracy, LV.DEFAULT_YOU))
        opp_v = LV.key(LV.level_value(level, 2.0))
        key = hashlib.md5(json.dumps([np.round(contact, 2).tolist(), np.round(b_xy, 2).tolist(), prev_shot,
                                      ball_round, acc_v, opp_v, bool(stance)]).encode()).hexdigest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        cx, cy, cz = contact
        base = tuple(self.b["opp_base"])
        S = state_frame(cx, cy, b_xy[0], b_xy[1], prev_shot, ball_round, base)
        pol = self.adv.policy(S)
        dist_net = cy - NET_Y
        # physically playable from this contact, times how playable the stroke is at your level
        play = {s: playability(s, cz, dist_net) * LV.skill_playability(s, cz, acc_v) for s in SHOT_TYPES}
        # the policy model only sees positions, not the contact height: renormalise it over the
        # strokes that are actually playable from this contact
        pp = np.array([pol[i] * play[s] for i, s in enumerate(SHOT_TYPES)])
        pol = pp / pp.sum() if pp.sum() > 1e-9 else pol
        freq = self.b["landing"]["zone_freq"]
        sigma = LV.interp(EXECUTION_SIGMA, acc_v)
        rng = np.random.default_rng(1)
        rows_shot, rows_cell, pts = [], [], []
        for s in SHOT_TYPES:
            if play[s] < 0.05:
                continue
            dn = self.dens[s] / self.dens[s].max()
            valid = np.where((dn > 0.06) & np.isin(self.cell_zone, list(VALID_ZONES[s])) & self.cell_safe)[0]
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
        bonus += np.where(depth == 2, LV.interp(LEVEL_REAR_BONUS, opp_v), 0)
        bonus += np.where((depth == 2) & (side == backhand), LV.interp(LEVEL_BACKHAND_BONUS, opp_v), 0)
        tx = self.cells[agg["cell"], 0]
        ty = self.cells[agg["cell"], 1]
        dist_b = np.hypot(tx - b_xy[0], ty - b_xy[1])
        # slower opponents (reach physics scaled by level) struggle more with targets far from them
        bonus += LV.interp(LV.FAR_TARGET_BONUS, opp_v) * np.clip((dist_b - 1.5) / 2.5, 0, 1)
        if stance:
            r = readiness_score(stance)
            bonus += np.clip(0.3 * (0.55 - r) * np.clip(dist_b / 3, 0, 1), -0.35, 0.35)
        agg["bonus"] = bonus
        agg["p_final"] = _sigmoid(_logit(agg["p_adj"]) + bonus)
        out = {"agg": agg, "policy": {s: float(p) for s, p in zip(SHOT_TYPES, pol)}, "play": play, "value": v0,
               "S": S, "you_level": acc_v, "opp_level": opp_v, "sigma": sigma}
        self._cache[key] = out
        while len(self._cache) > 64:
            self._cache.popitem(last=False)
        return out

    # ------------------------------------------------------------------ returns & recovery
    def reply(self, S, shot, target, opp_level=None):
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
        nr = float(Pt[classes.index("no_return")])
        if opp_level is not None:
            nr = LV.adjust_no_return(nr, LV.level_value(opp_level, 2.0))
        return {
            "no_return": nr,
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
             ball_round=6, target=None, shot=None, cam=None, shuttle_px=None, evidence_note=None,
             you_level=None, opp_level=None) -> dict:
        """`accuracy` / `you_level`: your level; `level_override` / `opp_level`: the opponent's. Levels are a name
        (beginner .. professional) or a continuous value 0..3 (the UI's sliders); the numbers win over the names.
        Without an opponent level, the level estimated from their stance (the expected value of the skill
        model's probabilities) is used."""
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
        est_lv = 2.0 if skill.get("evidence") == "no evidence" else LV.expected_level(skill["probabilities"])
        skill["expected_level"] = round(est_lv, 3)
        if opp_level is not None:
            opp_v, opp_src = LV.level_value(opp_level), "set"
        elif level_override in SKILL_LEVELS:
            opp_v, opp_src = LV.level_value(level_override), "set"
        else:
            opp_v, opp_src = est_lv, "estimated"
        you_v = LV.level_value(you_level if you_level is not None else accuracy, LV.DEFAULT_YOU)
        level = LV.nearest_name(opp_v)
        accuracy = you_v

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
        mover = Mover.for_level(you_v)
        it = intercept(np.asarray(traj), np.asarray(tt), a_xy, t_now, mover)
        land_xy = np.asarray(inc["landing"])
        p_land_in = 1.0 - inc["p_out"] - inc["p_net"]
        landing_in = bool(in_singles(land_xy, "near"))
        if inc["p_net"] > 0.6:
            verdict = {"kind": "net", "headline": "B's shot is going into the net", "detail": "Stay ready - no need to play it."}
        elif not landing_in and inc["p_out"] > (0.5 if inc.get("evidence") == "user" else LEAVE_P_OUT) \
                and (inc.get("evidence") == "user" or _descending_on_a(traj, tt, t_now)):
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
        grid = self.shot_grid(tuple(np.round(contact, 2)), b_xy, prev_shot, ball_round, you_v, opp_v, b_stance)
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
        rep = self.reply(S, chosen["shot"], chosen["target"], opp_v)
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
            "a_pos": a_xy, "b_pos": b_xy, "level": level,
            "skill": {**skill, "level_used": level, "level_value": round(opp_v, 3), "level_source": opp_src,
                      "level_label": LV.label(opp_v)},
            "levels": {"you": round(you_v, 3), "opponent": round(opp_v, 3), "opponent_estimate": round(est_lv, 3),
                       "opponent_source": opp_src, "you_label": LV.label(you_v), "opponent_label": LV.label(opp_v),
                       "execution_sigma_m": round(grid["sigma"], 3)},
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

    # ------------------------------------------------------------------ photo: whose turn is it?
    def shuttle_phase(self, vision: dict, inc: dict | None = None) -> dict:
        """Classify a photo before advising: 'incoming' (the shuttle is coming to A / on A's side),
        'opponent' (on B's side, at B's racket or low over B's half: B hasn't played yet) or
        'unclear' (no shuttle found). A single frame can't see direction, so anything on B's side
        means "wait for it", never a prediction about a shot B hasn't played."""
        from ..video.hits import racket_zone_distance

        sh = vision.get("shuttle") or {}
        px = sh.get("px")
        B = (vision.get("players") or {}).get("B")
        if px is None:
            # no shuttle found: if B's racket arm is up above the shoulder, B is mid-swing (about to play)
            kp = (B or {}).get("keypoints")
            if kp and len(kp) >= 11:
                h = max(1.0, B["bbox"][3] - B["bbox"][1])
                sh_y = min(k[1] for k in (kp[5], kp[6]) if k[2] > 0.3) if any(k[2] > 0.3 for k in (kp[5], kp[6])) else None
                up = [k for k in (kp[9], kp[10]) if k[2] > 0.3 and sh_y is not None and k[1] < sh_y - 0.08 * h]
                if up:
                    return {"phase": "opponent", "reason": "swinging"}
            return {"phase": "unclear", "reason": "no_shuttle"}
        if B is not None:
            if near_box(px, B["bbox"]):
                return {"phase": "opponent", "reason": "at_racket"}
            kp = B.get("keypoints")
            wrists = [k[:2] for k in (kp[9], kp[10]) if k[2] > 0.2] if kp else []
            d = min([racket_zone_distance(px, B["bbox"], w) for w in wrists] or [racket_zone_distance(px, B["bbox"], None)])
            if d <= 0.5:
                return {"phase": "opponent", "reason": "at_racket"}
        Hm = vision.get("homography")
        P = (vision.get("camera") or {}).get("P")
        if Hm is not None and P is not None:
            Hm = np.asarray(Hm, float)
            q = Hm @ np.array([px[0], px[1], 1.0])
            gy = q[1] / q[2]
            Pm = np.asarray(P, float)
            tape = []
            for x in (0.0, 6.1):
                v = Pm @ np.array([x, NET_Y, 1.55, 1.0])
                tape.append((v[0] / v[2], v[1] / v[2]))
            (u0, v0), (u1, v1) = tape
            f = np.clip((px[0] - u0) / (u1 - u0 + 1e-9), 0, 1)
            tape_y = v0 + f * (v1 - v0)
            # below the tape in the image AND on their half on the floor plane: low over their half -
            # unless the flight fit puts it over A's half (a high shuttle over A's half can project there)
            now_y = (inc or {}).get("shuttle_now", [0, NET_Y + 1])[1] if inc and inc.get("evidence") == "shuttle" else None
            if gy < NET_Y and px[1] > tape_y and (now_y is None or now_y < NET_Y):
                return {"phase": "opponent", "reason": "low_over_their_half"}
        if inc is not None and inc.get("evidence") == "shuttle" and inc.get("shuttle_now"):
            if inc["shuttle_now"][1] < NET_Y - 0.3:
                return {"phase": "opponent", "reason": "over_their_half"}
        return {"phase": "incoming", "reason": None}

    def _b_contact_z(self, vision, b_xy):
        """Height of the shuttle above B, from the camera ray (only meaningful when it is at B)."""
        px = (vision.get("shuttle") or {}).get("px")
        P = (vision.get("camera") or {}).get("P")
        if px is None or P is None:
            return None
        Pm = np.asarray(P, float)
        zs = np.linspace(0.1, 3.4, 67)
        X = np.column_stack([np.full_like(zs, b_xy[0]), np.full_like(zs, b_xy[1] + 0.4), zs, np.ones_like(zs)])
        uv = X @ Pm.T
        uv = uv[:, :2] / uv[:, 2:3]
        return float(zs[int(np.argmin(np.hypot(uv[:, 0] - px[0], uv[:, 1] - px[1])))])

    def wait_advice(self, a_xy, b_xy, contact_z=None, ball_round: int = 6) -> dict:
        """B is about to play: B's most likely shots from there (pro policy, renormalised over what is
        playable from B's contact height when known), where each tends to land on A's half, and where
        A should be ready (where pros stand when the opponent strikes from that position)."""
        pri = self.b_shot_prior(a_xy, b_xy)
        if contact_z is not None:
            dn = NET_Y - float(b_xy[1])
            pri = {t: v * max(0.05, playability(t, contact_z, dn)) for t, v in pri.items()}
        tot = sum(pri.values()) or 1.0
        pri = {t: v / tot for t, v in pri.items()}
        shots = []
        for t, p in sorted(pri.items(), key=lambda kv: -kv[1])[:3]:
            cells, w = self.aim_density[t]
            z = zone_index(cells[:, 0], cells[:, 1], "hitter")
            zs = np.bincount(z, weights=w, minlength=9)
            zi = int(np.argmax(zs))
            m = z == zi
            land = np.average(cells[m], axis=0, weights=w[m])
            sd = float(np.sqrt(np.average(((cells[m] - land) ** 2).sum(1), weights=w[m])))
            land = [float(np.clip(land[0], 0.8, 5.3)), float(np.clip(land[1], NET_Y + 0.4, 13.0))]
            shots.append({"shot": t, "label": SHOT_LABELS[t], "prob": round(float(p), 3), "zone": zi, "zone_name": zone_name(zi),
                          "landing": [round(land[0], 2), round(land[1], 2)], "spread_m": round(float(np.clip(sd, 0.5, 1.3)), 2)})
        bx, by = _rot(b_xy)
        rx, ry = self.adv.expected_opp_position((bx, by), "unknown", ball_round)
        ready = _rot((rx, ry))
        ready = [float(np.clip(ready[0], 0.9, 5.2)), float(np.clip(ready[1], NET_Y + 1.5, 12.6))]
        return {"their_shots": shots, "ready": [round(ready[0], 2), round(ready[1], 2)],
                "b_contact_z": None if contact_z is None else round(contact_z, 2)}

    def plan_from_vision(self, vision: dict, cam, level_override=None, accuracy="advanced", you_level=None, opp_level=None) -> dict:
        """Plan from the photo pipeline's output (players, shuttle pixel, calibrated camera).
        Checks first whose turn it is: only an incoming shuttle gets a shot recommendation."""
        A, B = vision["players"]["A"], vision["players"]["B"]
        px = vision["shuttle"]["px"] if vision.get("shuttle") else None
        at_b = px is not None and near_box(px, B["bbox"])
        plan = self.plan(A["court_xy"], B["court_xy"], b_stance=B["stance"], level_override=level_override,
                         accuracy=accuracy, you_level=you_level, opp_level=opp_level, cam=cam, shuttle_px=None if at_b else px,
                         evidence_note="at_b_racket" if at_b else None)
        ph = self.shuttle_phase(vision, plan["incoming"])
        plan["phase"] = ph
        if ph["phase"] != "incoming":
            z = self._b_contact_z(vision, plan["b_pos"]) if ph["reason"] == "at_racket" else None
            w = self.wait_advice(plan["a_pos"], plan["b_pos"], z)
            plan["wait"] = w
            top = w["their_shots"][0] if w["their_shots"] else None
            if ph["phase"] == "opponent":
                head = "They're about to play. Get ready in the middle and let it come to you."
            else:
                head = "We couldn't find the shuttle, so here's where to be ready."
            plan["verdict"] = {"kind": "wait", "headline": head,
                               "detail": (f"Most likely from there: {top['label'].lower()} to your {top['zone_name'].replace('-', ' ')} "
                                          f"({top['prob']:.0%}).") if top else ""}
        if (vision.get("doubles") or {}).get("detected"):
            plan["doubles_note"] = ("This looks like doubles. The shot advice is trained on singles, so treat it as a rough guide. "
                                    "\"You\" is the near-side player closest to the shuttle.")
        return plan

    def whatif(self, plan_state: dict, target, shot=None) -> dict:
        """Fast update for a dragged target: reuses the cached candidate grid."""
        t0 = time.time()
        contact = np.array(plan_state["contact"], float)
        b_xy = tuple(plan_state["b_pos"])
        grid = self.shot_grid(tuple(np.round(contact, 2)), b_xy, plan_state["prev_shot"], plan_state.get("ball_round", 6),
                              plan_state.get("accuracy", "advanced"), plan_state["level"], plan_state.get("b_stance"))
        o = self.whatif_option(grid, contact, target, shot)
        rep = self.reply(grid["S"], o["shot"], o["target"], grid["opp_level"])
        rec = self.recovery(grid["S"], o["shot"], o["target"], rep)
        return {"chosen": o, "reply": rep, "recovery": rec, "ms": round(1000 * (time.time() - t0), 1)}
