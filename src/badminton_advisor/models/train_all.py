"""End-to-end training: ShuttleSet -> tactical models, pro skeletons -> skill model."""
from __future__ import annotations

import json
import time
import warnings

import joblib
import numpy as np

from ..config import MODELS_DIR, REPORTS_DIR
from ..court import DEFAULT_OPP_BASE
from ..data.shuttleset import load_strokes
from ..data.skeleton import load_pro_keypoints
from . import tabular as T
from .advisor import BUNDLE_FILE
from .skill import train_skill_models

warnings.filterwarnings("ignore", category=UserWarning)


def _strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def train_all(rebuild_data: bool = False, skill_n_per_level: int = 6000) -> dict:
    t0 = time.time()
    strokes = load_strokes(rebuild=rebuild_data)
    df, X = T.build_feature_table(strokes)
    split = T.match_split(df)
    print(f"[train] strokes={len(strokes)} action rows={len(df)} matches={strokes['match_id'].nunique()} "
          f"(train/valid/test rows {len(split.train)}/{len(split.valid)}/{len(split.test)}, "
          f"test matches={len(split.test_matches)})")

    win, m_win = T.train_win_model(df, X, split)
    print(f"[train] win model AUC={m_win['lightgbm_calibrated']['auc']:.3f}")
    outcome, m_out = T.train_outcome_model(df, X, split)
    print(f"[train] outcome model win-outright AUC={m_out['win_outright_auc']:.3f}")
    policy, m_pol = T.train_policy_model(df, X, split)
    returns, m_ret = T.train_return_models(df, X, split)
    print(f"[train] return type top1={m_ret['return_type']['lightgbm']['top1_acc']:.3f}")
    landing = T.landing_samples(df, split.train)
    opp_pos, m_opp = T.train_opp_position_model(strokes, split.test_matches)
    recovery, m_rec = T.train_recovery_model(strokes, split.test_matches)
    print(f"[train] recovery model median error {m_rec['median_error_m']:.2f} m "
          f"(baseline {m_rec['baseline_median_position_error_m']:.2f} m)")
    density = T.landing_density(df, split.train)

    # ---- skill model: pro positional residuals (held-out matches) + pro skeleton stances
    test_mask = strokes["match_id"].isin(split.test_matches) & (strokes["shot"] != "serve")
    d_test = strokes[test_mask]
    resid = np.asarray(opp_pos["test_residuals"])
    d_base = np.hypot(d_test["opp_x"] - DEFAULT_OPP_BASE[0], d_test["opp_y"] - DEFAULT_OPP_BASE[1]).to_numpy()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(resid))
    half = len(perm) // 2
    kps = load_pro_keypoints(stride=2)
    skill, m_skill = train_skill_models(
        kps["18ENG_bottom"], kps["18ENG_top"],
        resid[perm[:half]], d_base[perm[:half]], resid[perm[half:]], d_base[perm[half:]],
        n_per_level=skill_n_per_level,
    )
    print(f"[train] skill synthetic acc={m_skill['synthetic_test_accuracy_full']:.3f}")

    opp_base = (float(DEFAULT_OPP_BASE[0]), float(strokes["opp_y"].median()))
    bundle = {
        "version": 1,
        "win": _strip_private(win),
        "outcome": _strip_private(outcome),
        "policy": policy,
        "returns": returns,
        "landing": landing,
        "opp_pos": {"models": opp_pos["models"], "features": opp_pos["features"]},
        "skill": skill,
        "opp_base": opp_base,
        "recovery": recovery,
        "density": density,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, BUNDLE_FILE, compress=3)

    n_rallies = strokes["rally_uid"].nunique()
    metrics = {
        "data": {
            "source": "ShuttleSet (KDD'23) + ShuttleSet22 (IJCAI'23 CoachAI challenge), deduplicated",
            "matches": int(strokes["match_id"].nunique()),
            "rallies": int(n_rallies),
            "strokes": int(len(strokes)),
            "action_rows": int(len(df)),
            "test_matches": len(split.test_matches),
            "pro_skeleton_frames": {k: int(len(v)) for k, v in kps.items()},
            "opp_base_m": opp_base,
        },
        "win_model": m_win,
        "exchange_outcome_model": _strip_private(m_out),
        "policy_model": m_pol,
        "return_models": m_ret,
        "opp_position_model": m_opp,
        "recovery_model": m_rec,
        "skill_model": m_skill,
        "train_seconds": round(time.time() - t0, 1),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # predictions kept for the evaluation plots
    joblib.dump({"win": win["_preds"], "outcome": {"P": outcome["_P"], "y": outcome["_y"]}},
                MODELS_DIR / "test_predictions.joblib", compress=3)
    print(f"[train] saved {BUNDLE_FILE} ({BUNDLE_FILE.stat().st_size / 1e6:.1f} MB) in {metrics['train_seconds']} s")
    return metrics
