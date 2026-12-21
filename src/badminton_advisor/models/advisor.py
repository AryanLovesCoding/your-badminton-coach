"""The Advisor: turns a court state (+ optional stance of B) into tactical advice for player A.

Learned (ShuttleSet, held-out metrics in reports/metrics.json):
    rally win model, exchange outcome model, pro shot-choice policy, return type & zone models,
    pro receiver-position model.
Heuristic (documented, small, shown to the user as separate 'adjustments'):
    stance modifiers (B's readiness / lean) and skill-level modifiers (play to the back vs weaker
    players), and execution noise for A's accuracy level.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import (
    ATTACKING_SHOTS,
    MODELS_DIR,
    N_ZONES,
    NET_Y,
    RANDOM_SEED,
    SHOT_LABELS,
    SHOT_TYPES,
    SKILL_LEVELS,
)
from ..court import DEFAULT_OPP_BASE, X_MAX, X_MIN, zone_center, zone_index, zone_name, zone_rect
from ..features.stance import readiness_score
from ..features.state import SHOT_CATS, add_action, state_frame
from .skill import predict_skill

BUNDLE_FILE = MODELS_DIR / "advisor_bundle.joblib"

# execution spread (m, 1-sigma) of A's landing around the intended point
EXECUTION_SIGMA = {"professional": 0.22, "advanced": 0.38, "intermediate": 0.6, "beginner": 0.85}
# apex height (m) of the shuttle path for drawing; smash/kill are hit downward from ~2.8 m
SHOT_APEX = {"clear": 7.5, "lift": 6.5, "drop": 2.6, "drive": 1.9, "push": 1.7, "net_shot": 1.7,
             "smash": 0.0, "net_kill": 0.0}
CONTACT_HEIGHT = {"clear": 2.6, "smash": 2.9, "drop": 2.6, "drive": 1.5, "push": 1.2, "net_shot": 0.9,
                  "net_kill": 1.9, "lift": 0.6}
LEVEL_REAR_BONUS = {"beginner": 0.30, "intermediate": 0.18, "advanced": 0.06, "professional": 0.0}
LEVEL_BACKHAND_BONUS = {"beginner": 0.20, "intermediate": 0.12, "advanced": 0.05, "professional": 0.0}
MAX_STANCE_SHIFT = 0.35
# Coaching prior: zones a shot type is *aimed* at (indices: depth*3 + side; 0-2 front, 3-5 mid, 6-8 rear).
# ShuttleSet "landing" is where the receiver met the shuttle (or where it fell), so e.g. a smash
# that flew past B is recorded deep - an outcome, not an aim. Restricting aims avoids recommending
# such artefacts.
VALID_ZONES = {
    "net_shot": {0, 1, 2},
    "net_kill": {0, 2, 3, 4, 5},
    "push": {3, 5, 6, 8},
    "drive": {3, 4, 5, 6, 8},
    "drop": {0, 1, 2, 3, 5},
    "smash": {3, 4, 5},
    "clear": {6, 7, 8},
    "lift": {6, 7, 8},
}
# Pessimistic shrinkage for rarely-played (state, action) pairs: pseudo-counts
SUPPORT_SCALE = 150.0
SHRINK_K = 8.0


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


@dataclass
class AdviceRequest:
    a_pos: tuple[float, float] = (3.05, 10.4)
    b_pos: tuple[float, float] = DEFAULT_OPP_BASE
    b_stance: dict | None = None
    prev_shot: str = "unknown"
    ball_round: int = 6
    level_override: str | None = None
    a_accuracy: str = "advanced"
    extra: dict = field(default_factory=dict)


class Advisor:
    def __init__(self, bundle: dict):
        self.b = bundle
        self.rng = np.random.default_rng(RANDOM_SEED)

    @classmethod
    def load(cls, path: Path | str = BUNDLE_FILE) -> "Advisor":
        return cls(joblib.load(path))

    # ------------------------------------------------------------------ pieces
    def policy(self, S: pd.DataFrame) -> np.ndarray:
        m = self.b["policy"]
        return m["model"].predict_proba(S[m["features"]])[0]

    def expected_opp_position(self, a_pos, prev_shot, ball_round) -> tuple[float, float]:
        m = self.b["opp_pos"]
        X = pd.DataFrame({"hit_x": [a_pos[0]], "hit_y": [a_pos[1]], "prev_shot": [prev_shot], "ball_round": [ball_round]})
        X["prev_shot"] = X["prev_shot"].astype(pd.CategoricalDtype(SHOT_TYPES + ["serve", "unknown", "none"]))
        return float(m["models"]["opp_x"].predict(X)[0]), float(m["models"]["opp_y"].predict(X)[0])

    def _candidate_rows(self, S, a_accuracy, policy_p):
        samples = self.b["landing"]["samples"]
        freq = self.b["landing"]["zone_freq"]
        sigma = EXECUTION_SIGMA.get(a_accuracy, 0.38)
        rng = np.random.default_rng(RANDOM_SEED)
        top_types = set(np.array(SHOT_TYPES)[np.argsort(-policy_p)[:4]])
        cands, blocks = [], []
        for ti, shot in enumerate(SHOT_TYPES):
            if policy_p[ti] < 0.01 and shot not in top_types:
                continue
            for z in range(N_ZONES):
                key = f"{shot}|{z}"
                if key not in samples or z not in VALID_ZONES[shot] or freq[shot].get(z, 0) < 0.02:
                    continue
                pts = np.array(samples[key])
                pts = np.repeat(pts, 2, axis=0)
                pts = pts + rng.normal(0, sigma, pts.shape)
                cid = len(cands)
                cands.append({"shot": shot, "zone": z, "policy": float(policy_p[ti]), "zone_freq": float(freq[shot][z])})
                blk = pd.DataFrame({"cid": cid, "land_x": pts[:, 0], "land_y": pts[:, 1], "shot": shot})
                blocks.append(blk)
        rows = pd.concat(blocks, ignore_index=True)
        X = add_action(S.loc[np.zeros(len(rows), dtype=int)].reset_index(drop=True), rows["shot"].to_numpy(),
                       rows["land_x"].to_numpy(), rows["land_y"].to_numpy())
        return cands, rows, X

    def _returns(self, Xc: pd.DataFrame) -> dict:
        """Average return predictions over a candidate's landing samples."""
        r = self.b["returns"]
        Pt = r["type_model"].predict_proba(Xc[r["type_features"]]).mean(0)
        classes = r["type_classes"]
        joint = np.zeros((len(SHOT_TYPES), N_ZONES))
        Xz = Xc.copy()
        for i, t in enumerate(SHOT_TYPES):
            Xz["ret_shot"] = pd.Categorical([t] * len(Xz), dtype=SHOT_CATS)
            joint[i] = r["zone_model"].predict_proba(Xz[r["zone_features"]]).mean(0) * Pt[classes.index(t)]
        zone_marg = joint.sum(0)
        zone_marg = zone_marg / max(zone_marg.sum(), 1e-9)
        ti, zi = np.unravel_index(np.argmax(joint), joint.shape)
        return {
            "type_probs": {c: float(p) for c, p in zip(classes, Pt)},
            "zone_probs": zone_marg.round(4).tolist(),
            "zone_xy": r["zone_xy"],
            "most_likely": {
                "shot": SHOT_TYPES[ti], "label": SHOT_LABELS[SHOT_TYPES[ti]], "zone": int(zi),
                "zone_name": zone_name(int(zi)), "prob": float(joint[ti, zi]),
                "landing": zone_center(int(zi), "hitter"),
            },
            "no_return_prob": float(Pt[classes.index("no_return")]),
            "top_joint": sorted(
                [{"shot": SHOT_TYPES[i], "zone": int(z), "zone_name": zone_name(int(z)), "prob": float(joint[i, z])}
                 for i in range(len(SHOT_TYPES)) for z in range(N_ZONES)], key=lambda d: -d["prob"])[:5],
        }

    # ------------------------------------------------------------------ main entry
    def advise(self, req: AdviceRequest, n_alternatives: int = 8) -> dict:
        a_pos = (float(np.clip(req.a_pos[0], -0.5, 6.6)), float(np.clip(req.a_pos[1], NET_Y + 0.05, 14.5)))
        b_pos = (float(np.clip(req.b_pos[0], -0.5, 6.6)), float(np.clip(req.b_pos[1], -1.0, NET_Y - 0.05)))
        base = tuple(self.b.get("opp_base", DEFAULT_OPP_BASE))
        S = state_frame(a_pos[0], a_pos[1], b_pos[0], b_pos[1], req.prev_shot, req.ball_round, base)
        policy_p = self.policy(S)

        # --- skill level of B
        exp_b = self.expected_opp_position(a_pos, req.prev_shot, req.ball_round)
        resid = float(np.hypot(b_pos[0] - exp_b[0], b_pos[1] - exp_b[1]))
        d_base = float(S["opp_d_base"].iloc[0])
        skill = predict_skill(self.b["skill"], req.b_stance, resid, d_base)
        level = req.level_override if req.level_override in SKILL_LEVELS else skill["level"]

        # --- candidates
        cands, rows, X = self._candidate_rows(S, req.a_accuracy, policy_p)
        wm = self.b["win"]
        p_raw = wm["model"].predict_proba(X[wm["features"]])[:, 1]
        p_win = wm["calibrator"].predict(p_raw)
        om = self.b["outcome"]
        P_out = om["model"].predict_proba(X[om["features"]])
        rows = rows.assign(p=p_win, w=P_out[:, 0], l=P_out[:, 1])
        agg = rows.groupby("cid").agg(p=("p", "mean"), w=("w", "mean"), l=("l", "mean"),
                                      lx=("land_x", "mean"), ly=("land_y", "mean"))

        # pessimism: shrink rarely-played actions toward the value of the position
        sup = np.array([c["policy"] * c["zone_freq"] for c in cands])
        v0 = float(np.dot(sup, agg["p"].to_numpy()) / max(sup.sum(), 1e-9))
        n_eff = sup * SUPPORT_SCALE
        agg["p_model_raw"] = agg["p"]
        agg["p"] = (n_eff * agg["p"].to_numpy() + SHRINK_K * v0) / (n_eff + SHRINK_K)
        agg["support"] = n_eff

        readiness = readiness_score(req.b_stance) if req.b_stance else None
        lean = float(req.b_stance.get("lateral_lean", 0.0)) if req.b_stance else 0.0
        racket_side = req.b_stance.get("racket_side") if req.b_stance else None
        # B faces the camera: racket wrist on image-left => right-handed => backhand at A's right
        backhand_side = None if racket_side is None else ("right" if racket_side == "left" else "left")
        if backhand_side is None:
            backhand_side = "right"  # assume right-handed opponent

        out = []
        for cid, c in enumerate(cands):
            a = agg.loc[cid]
            zc = zone_center(c["zone"], "opponent")
            adj, reasons = 0.0, []
            dist_b = float(np.hypot(zc[0] - b_pos[0], zc[1] - b_pos[1]))
            if readiness is not None:
                s = 0.3 * (0.55 - readiness) * np.clip(dist_b / 3.0, 0, 1)
                if abs(s) > 0.01:
                    adj += s
                    reasons.append(("B looks unready - target far from B" if s > 0 else "B is in a ready stance") + f" ({s:+.2f})")
                if abs(lean) > 0.05:
                    side_gain = np.clip((b_pos[0] - zc[0]) / 2.0, -1, 1) * np.sign(lean)
                    s2 = 0.6 * min(abs(lean), 0.4) * side_gain
                    if abs(s2) > 0.01:
                        adj += s2
                        reasons.append(f"B's weight leans {'right' if lean > 0 else 'left'} (A's view) ({s2:+.2f})")
                adj = float(np.clip(adj, -MAX_STANCE_SHIFT, MAX_STANCE_SHIFT))
            depth = c["zone"] // 3
            if depth == 2 and LEVEL_REAR_BONUS[level] > 0:
                adj += LEVEL_REAR_BONUS[level]
                reasons.append(f"vs {level}: rear-court pressure (+{LEVEL_REAR_BONUS[level]:.2f})")
                side = ["left", "centre", "right"][c["zone"] % 3]
                if side == backhand_side and LEVEL_BACKHAND_BONUS[level] > 0:
                    adj += LEVEL_BACKHAND_BONUS[level]
                    reasons.append(f"vs {level}: rear backhand corner (+{LEVEL_BACKHAND_BONUS[level]:.2f})")
            p_adj = float(_sigmoid(_logit(a["p"]) + adj))
            out.append({
                **c,
                "label": SHOT_LABELS[c["shot"]],
                "zone_name": zone_name(c["zone"]),
                "target": [round(float(zc[0]), 3), round(float(zc[1]), 3)],
                "target_rect": list(zone_rect(c["zone"], "opponent")),
                "p_win_model": float(a["p"]),
                "p_win_unshrunk": float(a["p_model_raw"]),
                "support": round(float(a["support"]), 2),
                "p_win": p_adj,
                "adjustment_logit": round(adj, 3),
                "adjustments": reasons,
                "p_win_outright": float(a["w"]),
                "p_lose_exchange": float(a["l"]),
                "attacking": c["shot"] in ATTACKING_SHOTS,
            })
        out.sort(key=lambda d: -d["p_win"])

        # baseline value of the position: what a pro would typically play from here
        state_value = v0

        # best per shot type -> alternatives list (diverse)
        best_by_type = {}
        for o in out:
            best_by_type.setdefault(o["shot"], o)
        ranked_types = sorted(best_by_type.values(), key=lambda d: -d["p_win"])
        rec = ranked_types[0]
        alternatives = ranked_types[1:n_alternatives]

        # return predictions for the recommendation and the alternatives
        for o in [rec, *alternatives]:
            cid = cands.index(next(c for c in cands if c["shot"] == o["shot"] and c["zone"] == o["zone"]))
            o["return"] = self._returns(X[rows["cid"].to_numpy() == cid])
            o["trajectory"] = self.trajectory(a_pos, o["target"], o["shot"])
            o["zone_map"] = {int(c2["zone"]): round(c2["p_win"], 4) for c2 in out if c2["shot"] == o["shot"]}

        best_att = max((o for o in out if o["attacking"]), key=lambda d: d["p_win"], default=None)
        best_neu = max((o for o in out if not o["attacking"]), key=lambda d: d["p_win"], default=None)
        if best_att and (not best_neu or best_att["p_win"] >= best_neu["p_win"] + 0.005):
            decision = {"mode": "attack", "headline": "Continue the attack",
                        "detail": f"Best attacking option ({best_att['label']}, {best_att['zone_name']}) beats the best "
                                  f"neutral option by {100 * (best_att['p_win'] - (best_neu['p_win'] if best_neu else 0)):.1f} pts."}
        else:
            decision = {"mode": "reset", "headline": "Reset / neutralise",
                        "detail": f"A neutral shot ({best_neu['label']}, {best_neu['zone_name']}) keeps a better chance than forcing "
                                  f"the attack ({100 * (best_neu['p_win'] - (best_att['p_win'] if best_att else 0)):+.1f} pts)."}

        return {
            "state": {
                "a_pos": a_pos, "b_pos": b_pos, "prev_shot": req.prev_shot, "ball_round": req.ball_round,
                "b_expected_pos": [round(exp_b[0], 3), round(exp_b[1], 3)],
                "b_displacement_from_base": round(d_base, 3),
                "b_positional_residual": round(resid, 3),
                "b_readiness": None if readiness is None else round(readiness, 3),
                "open_corner": self.open_corner(b_pos),
                "description": self.describe_b(b_pos, base, readiness),
            },
            "policy": {s: float(p) for s, p in zip(SHOT_TYPES, policy_p)},
            "state_value": state_value,
            "recommendation": rec,
            "alternatives": alternatives,
            "decision": decision,
            "skill": {**skill, "level_used": level, "overridden": level != skill["level"]},
            "a_accuracy": req.a_accuracy,
            "n_candidates": len(out),
        }

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def open_corner(b_pos) -> dict:
        corners = {"front-left": (X_MIN, NET_Y - 0.6), "front-right": (X_MAX, NET_Y - 0.6),
                   "rear-left": (X_MIN, 0.4), "rear-right": (X_MAX, 0.4)}
        d = {k: float(np.hypot(v[0] - b_pos[0], v[1] - b_pos[1])) for k, v in corners.items()}
        k = max(d, key=d.get)
        return {"name": k, "distance_m": round(d[k], 2), "all": {kk: round(vv, 2) for kk, vv in d.items()}}

    @staticmethod
    def describe_b(b_pos, base, readiness) -> str:
        dx, dy = b_pos[0] - base[0], b_pos[1] - base[1]
        parts = []
        if abs(dy) > 0.4:
            parts.append(f"{abs(dy):.1f} m {'closer to the net' if dy > 0 else 'deeper'} than base")
        if abs(dx) > 0.4:
            parts.append(f"{abs(dx):.1f} m to the {'right' if dx > 0 else 'left'} (A's view)")
        s = "B is " + (" and ".join(parts) if parts else "on base")
        if readiness is not None:
            s += f"; stance readiness {readiness * 100:.0f}/100"
        return s

    @staticmethod
    def trajectory(a_pos, target, shot, n=24) -> list[list[float]]:
        """3-D polyline (x, y, z metres) from A's contact point to the target, for drawing."""
        x0, y0 = a_pos
        x1, y1 = target
        h0 = CONTACT_HEIGHT[shot]
        apex = SHOT_APEX[shot]
        t = np.linspace(0, 1, n)
        x = x0 + (x1 - x0) * t
        y = y0 + (y1 - y0) * t
        if apex <= 0:  # downward hit
            z = h0 * (1 - t) ** 1.15
        else:
            peak = max(apex, h0 + 0.2)
            # quadratic through (0,h0), (tp,peak), (1,0) with tp chosen so the curve is smooth
            tp = 0.5 if shot in ("clear", "lift") else 0.35
            z = np.where(t <= tp, h0 + (peak - h0) * (1 - ((t - tp) / tp) ** 2),
                         peak * (1 - ((t - tp) / (1 - tp)) ** 2))
        return np.round(np.column_stack([x, y, np.maximum(z, 0)]), 3).tolist()


def zone_of(x, y) -> int:
    return int(zone_index([x], [y], "opponent")[0])
