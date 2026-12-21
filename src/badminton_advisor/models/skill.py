"""Weakly-supervised skill-level model for player B.

There is no public dataset of labelled beginner / intermediate / advanced badminton frames, so
this model is *not* trained on real lower-level players. Instead:

1. Professional reference data (real):
   * stances: 2-D skeletons of pro players from broadcast video (CoachAI, 2018 All England final)
   * positioning: how far a pro receiver stands from where the ShuttleSet-trained position model
     expects them to be (opp_pos model residual, held-out matches).
2. Lower levels (synthetic): pro skeletons are *geometrically degraded* - legs straightened,
   stance narrowed, racket arm dropped, upper body pushed off balance - and pro positional
   residuals are inflated (slower recovery). Severity grows from advanced -> beginner, with
   overlapping ranges so classes are not trivially separable.
3. A LightGBM classifier is trained on those features; outputs a 4-level distribution and a
   0-100 "pro-likeness" score.

Treat outputs as a heuristic estimate. See README "Skill level" for how to replace step 2 with
real labelled clips.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..config import RANDOM_SEED, SKILL_LEVELS
from ..features.stance import J, STANCE_FEATURES, stance_matrix

POSITION_FEATURES = ["pos_residual", "opp_d_base"]
SKILL_FEATURES = STANCE_FEATURES + POSITION_FEATURES

# severity ranges per level (0 = untouched pro)
SEVERITY = {
    "professional": (0.0, 0.08),
    "advanced": (0.12, 0.42),
    "intermediate": (0.35, 0.72),
    "beginner": (0.62, 1.0),
}


def _rotate(v: np.ndarray, ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1)


def degrade_keypoints(kp: np.ndarray, sev: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply severity-scaled 'lower-level' posture changes to (N, 12, 2) keypoints."""
    kp = kp.copy().astype(float)
    n = len(kp)
    s = sev[:, None]
    leg = np.linalg.norm(kp[:, J["l_hip"]] - kp[:, J["l_ankle"]], axis=1)[:, None] + 1e-6

    # 1) straighten legs: knees move toward the hip-ankle line, hips rise to keep limb length
    for side in ("l", "r"):
        h, k, a = J[f"{side}_hip"], J[f"{side}_knee"], J[f"{side}_ankle"]
        thigh = np.linalg.norm(kp[:, h] - kp[:, k], axis=1)[:, None]
        shin = np.linalg.norm(kp[:, k] - kp[:, a], axis=1)[:, None]
        ha = kp[:, h] - kp[:, a]
        d = np.linalg.norm(ha, axis=1)[:, None] + 1e-6
        target_d = d * (1 - 0.85 * s) + (thigh + shin) * 0.97 * 0.85 * s
        new_hip = kp[:, a] + ha / d * target_d
        lift = new_hip - kp[:, h]
        ratio = shin / (thigh + shin)
        knee_on_line = kp[:, a] + (new_hip - kp[:, a]) * ratio
        kp[:, k] = (1 - s) * (kp[:, k] + lift * ratio) + s * knee_on_line
        kp[:, h] = new_hip
        # carry the upper body with the hips (half per leg)
        for jn in ("shoulder", "elbow", "wrist"):
            for sd in ("l", "r"):
                kp[:, J[f"{sd}_{jn}"]] += lift / 2

    # 2) narrow the base: ankles & knees pulled toward the feet midpoint (x only)
    mid = (kp[:, J["l_ankle"], 0] + kp[:, J["r_ankle"], 0]) / 2
    shrink = (0.65 * sev)[:, None]
    for jn, f in (("ankle", 1.0), ("knee", 0.6)):
        for sd in ("l", "r"):
            idx = J[f"{sd}_{jn}"]
            kp[:, idx, 0] -= (kp[:, idx, 0] - mid) * shrink[:, 0] * f

    # 3) drop the arms: rotate elbow & wrist of both arms toward hanging, around the shoulder
    for sd in ("l", "r"):
        sh, el, wr = J[f"{sd}_shoulder"], J[f"{sd}_elbow"], J[f"{sd}_wrist"]
        v_el = kp[:, el] - kp[:, sh]
        v_wr = kp[:, wr] - kp[:, sh]
        cur = np.arctan2(v_wr[:, 0], v_wr[:, 1])  # angle from straight-down (image y down)
        rot = -cur * np.clip(0.9 * sev, 0, 1)
        kp[:, el] = kp[:, sh] + _rotate(v_el, -rot)
        kp[:, wr] = kp[:, sh] + _rotate(v_wr, -rot)
        # and pull the wrist toward the body
        kp[:, wr, 0] -= (kp[:, wr, 0] - kp[:, sh, 0]) * 0.4 * sev

    # 4) balance: shift the upper body sideways (random direction) - off-balance / late
    shift = rng.normal(0, 1, n) * 0.18 * sev * leg[:, 0]
    for jn in ("shoulder", "elbow", "wrist"):
        for sd in ("l", "r"):
            kp[:, J[f"{sd}_{jn}"], 0] += shift
    # jitter (keypoint noise) at every level
    kp += rng.normal(0, 0.012, kp.shape) * leg[:, :, None]
    return kp


def degrade_position(resid: np.ndarray, d_base: np.ndarray, sev: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    extra = sev * rng.uniform(0.2, 1.4, len(sev))
    return resid * (1 + 0.8 * sev) + extra, d_base * (1 + 0.6 * sev) + extra * 0.7


def make_skill_dataset(pro_kp: np.ndarray, pro_resid: np.ndarray, pro_dbase: np.ndarray, n_per_level: int, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for li, level in enumerate(SKILL_LEVELS):
        lo, hi = SEVERITY[level]
        idx = rng.integers(0, len(pro_kp), n_per_level)
        pidx = rng.integers(0, len(pro_resid), n_per_level)
        sev = rng.uniform(lo, hi, n_per_level)
        kp = degrade_keypoints(pro_kp[idx], sev, rng)
        st = stance_matrix(kp)
        r, d = degrade_position(pro_resid[pidx], pro_dbase[pidx], sev, rng)
        rows.append(np.column_stack([st, r, d]))
        labels.append(np.full(n_per_level, li))
    X = pd.DataFrame(np.vstack(rows), columns=SKILL_FEATURES)
    return X, np.concatenate(labels)


def train_skill_models(train_kp, test_kp, resid_train, dbase_train, resid_test, dbase_test, n_per_level=6000):
    from sklearn.metrics import accuracy_score, confusion_matrix

    Xtr, ytr = make_skill_dataset(train_kp, resid_train, dbase_train, n_per_level, seed=RANDOM_SEED)
    Xte, yte = make_skill_dataset(test_kp, resid_test, dbase_test, n_per_level // 3, seed=RANDOM_SEED + 7)
    params = dict(objective="multiclass", n_estimators=150, learning_rate=0.08, num_leaves=31,
                  min_child_samples=50, random_state=RANDOM_SEED, verbose=-1)
    full = lgb.LGBMClassifier(**params).fit(Xtr[SKILL_FEATURES], ytr)
    pos = lgb.LGBMClassifier(**params).fit(Xtr[POSITION_FEATURES], ytr)
    stance_only = lgb.LGBMClassifier(**params).fit(Xtr[STANCE_FEATURES], ytr)

    P = full.predict_proba(Xte[SKILL_FEATURES])
    pred = P.argmax(1)
    # real, untouched held-out pro frames (other player / other matches): how are they rated?
    real = pd.DataFrame(
        np.column_stack([stance_matrix(test_kp), np.resize(resid_test, len(test_kp)), np.resize(dbase_test, len(test_kp))]),
        columns=SKILL_FEATURES,
    )
    real_pred = full.predict_proba(real[SKILL_FEATURES]).argmax(1)
    metrics = {
        "note": "Held-out set is SYNTHETIC (degraded pro data from a different player and different matches). "
                "Accuracy measures consistency with the degradation model, not accuracy on real amateurs.",
        "synthetic_test_accuracy_full": float(accuracy_score(yte, pred)),
        "synthetic_test_accuracy_position_only": float(accuracy_score(yte, pos.predict(Xte[POSITION_FEATURES]))),
        "synthetic_test_accuracy_stance_only": float(accuracy_score(yte, stance_only.predict(Xte[STANCE_FEATURES]))),
        "synthetic_test_within_one_level": float(np.mean(np.abs(pred - yte) <= 1)),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
        "real_heldout_pro_frames_rated": {lvl: float(np.mean(real_pred == i)) for i, lvl in enumerate(SKILL_LEVELS)},
        "n_real_heldout_pro_frames": int(len(real)),
    }
    return {"full": full, "position_only": pos, "stance_only": stance_only, "features": SKILL_FEATURES}, metrics


def predict_skill(bundle: dict, stance: dict | None, pos_residual: float | None, d_base: float | None) -> dict:
    """Return level probabilities + pro-likeness score (0-100) from whatever evidence is available."""
    has_pose = stance is not None and all(np.isfinite(stance.get(f, np.nan)) for f in STANCE_FEATURES)
    has_pos = pos_residual is not None and d_base is not None
    if has_pose and has_pos:
        x = pd.DataFrame([[stance[f] for f in STANCE_FEATURES] + [pos_residual, d_base]], columns=SKILL_FEATURES)
        P, used = bundle["full"].predict_proba(x)[0], "stance + positioning"
    elif has_pose:
        x = pd.DataFrame([[stance[f] for f in STANCE_FEATURES]], columns=STANCE_FEATURES)
        P, used = bundle["stance_only"].predict_proba(x)[0], "stance only"
    elif has_pos:
        x = pd.DataFrame([[pos_residual, d_base]], columns=POSITION_FEATURES)
        P, used = bundle["position_only"].predict_proba(x)[0], "positioning only"
    else:
        P, used = np.full(4, 0.25), "no evidence"
    score = float(np.dot(P, [0, 1, 2, 3]) / 3 * 100)
    level = SKILL_LEVELS[int(np.argmax(P))] if used != "no evidence" else "advanced"  # neutral default
    return {
        "level": level,
        "probabilities": {lvl: float(p) for lvl, p in zip(SKILL_LEVELS, P)},
        "pro_likeness": round(score, 1),
        "evidence": used,
    }
