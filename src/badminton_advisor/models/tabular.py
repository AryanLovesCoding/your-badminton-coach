"""Training of the tactical models on ShuttleSet strokes.

Models (all LightGBM, trained with a match-level split so no rally/match leaks into test):
  * win     : P(hitter wins the rally | state, shot type, landing point)  + isotonic calibration
  * policy  : P(shot type | state)            - what pros play from here (feasibility prior)
  * ret_type: P(B's next shot or no-return | state, A's shot, landing)
  * ret_zone: P(zone of B's return on A's half | state, A's shot, landing, B's shot type)
  * opp_pos : E[B's position | A's position, context] - used by the skill model (positional residual)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from ..config import N_ZONES, RANDOM_SEED, RETURN_CLASSES, SHOT_TYPES
from ..court import in_singles_court
from ..features.state import ACTION_FEATURES, STATE_FEATURES, strokes_to_features

LGB_BASE = dict(
    learning_rate=0.06,
    num_leaves=31,
    min_child_samples=80,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=2000,
    random_state=RANDOM_SEED,
    verbose=-1,
)
RET_CATS = pd.CategoricalDtype(RETURN_CLASSES)


@dataclass
class Split:
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    test_matches: list = field(default_factory=list)


def match_split(df: pd.DataFrame, test_size=0.2, valid_size=0.15, seed=RANDOM_SEED) -> Split:
    groups = df["match_id"].to_numpy()
    idx = np.arange(len(df))
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trv, te = next(gss.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=valid_size, random_state=seed + 1)
    tr, va = next(gss2.split(trv, groups=groups[trv]))
    return Split(trv[tr], trv[va], te, sorted(set(groups[te].tolist())))


def training_table(strokes: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for the action models: a recommendable shot with a recorded landing."""
    df = strokes[strokes["shot"].isin(SHOT_TYPES) & strokes["land_x"].notna()].copy()
    return df.reset_index(drop=True)


def _fit_lgb(model, Xtr, ytr, Xva, yva):
    warnings.filterwarnings("ignore", message=".*eval_set.*")
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def ece(y, p, bins=10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def binary_metrics(y, p) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": ece(np.asarray(y), np.asarray(p)),
    }


def multiclass_metrics(y, P, classes) -> dict:
    y = np.asarray(y)
    yi = np.array([list(classes).index(v) for v in y])
    P = np.clip(P, 1e-6, 1)
    P = P / P.sum(1, keepdims=True)
    top = np.argsort(-P, axis=1)
    return {
        "log_loss": float(log_loss(yi, P, labels=list(range(len(classes))))),
        "top1_acc": float(accuracy_score(yi, top[:, 0])),
        "top3_acc": float(np.mean([yi[i] in top[i, :3] for i in range(len(yi))])),
    }


def _table_probs(train_keys, train_y, test_keys, classes, alpha=1.0) -> np.ndarray:
    """Empirical conditional distribution P(y | key) with Laplace smoothing (baseline)."""
    ct = pd.crosstab(pd.Series(train_keys, name="k"), pd.Series(train_y, name="y"))
    ct = ct.reindex(columns=classes, fill_value=0) + alpha
    prior = ct.sum(0) / ct.sum().sum()
    probs = ct.div(ct.sum(1), axis=0)
    out = np.array([probs.loc[k].to_numpy() if k in probs.index else prior.to_numpy() for k in test_keys])
    return out


# ============================================================================ win model
def train_win_model(df: pd.DataFrame, X: pd.DataFrame, split: Split) -> tuple[dict, dict]:
    feats = STATE_FEATURES + ACTION_FEATURES
    y = df["hitter_wins"].to_numpy()
    tr, va, te = split.train, split.valid, split.test

    clf = lgb.LGBMClassifier(objective="binary", **LGB_BASE)
    _fit_lgb(clf, X.iloc[tr][feats], y[tr], X.iloc[va][feats], y[va])
    raw_va = clf.predict_proba(X.iloc[va][feats])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(raw_va, y[va])
    raw_te = clf.predict_proba(X.iloc[te][feats])[:, 1]
    p_te = iso.predict(raw_te)

    # ---- baselines
    base_rate = np.full(len(te), y[tr].mean())
    st_clf = lgb.LGBMClassifier(objective="binary", **LGB_BASE)
    _fit_lgb(st_clf, X.iloc[tr][STATE_FEATURES], y[tr], X.iloc[va][STATE_FEATURES], y[va])
    p_state = st_clf.predict_proba(X.iloc[te][STATE_FEATURES])[:, 1]
    lr_cols = [c for c in STATE_FEATURES if c != "prev_shot"]
    Xlr = pd.get_dummies(X[lr_cols + ["prev_shot", "shot"]], columns=["prev_shot", "shot"], dtype=float)
    mu, sd = Xlr.iloc[tr].mean(), Xlr.iloc[tr].std().replace(0, 1)
    lr = LogisticRegression(max_iter=2000).fit(((Xlr - mu) / sd).iloc[tr], y[tr])
    p_lr = lr.predict_proba(((Xlr - mu) / sd).iloc[te])[:, 1]

    non_terminal = ~df["is_last"].to_numpy()[te]
    metrics = {
        "n_train": int(len(tr)), "n_valid": int(len(va)), "n_test": int(len(te)),
        "lightgbm_calibrated": binary_metrics(y[te], p_te),
        "lightgbm_uncalibrated": binary_metrics(y[te], raw_te),
        "baseline_base_rate": binary_metrics(y[te], base_rate),
        "baseline_logreg_state_shot_type": binary_metrics(y[te], p_lr),
        "baseline_lightgbm_state_only": binary_metrics(y[te], p_state),
        "lightgbm_calibrated_non_terminal_strokes": binary_metrics(y[te][non_terminal], p_te[non_terminal]),
        "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
        "feature_importance_gain": dict(zip(feats, clf.booster_.feature_importance("gain").round(1).tolist())),
    }
    preds = {"y": y[te], "p": p_te, "p_raw": raw_te, "p_state": p_state, "p_lr": p_lr}
    return {"model": clf, "calibrator": iso, "features": feats, "_preds": preds}, metrics


# ============================================================================ exchange outcome model
OUTCOME_CLASSES = ["win", "lose", "continue"]


def exchange_outcome(df: pd.DataFrame, horizon: int = 2) -> np.ndarray:
    """Outcome of the next `horizon` strokes (A's shot + B's reply): A wins / A loses / rally continues."""
    to_end = (df["rally_len"] - df["ball_round"]).to_numpy()
    resolved = to_end < horizon
    won = df["hitter_wins"].to_numpy() == 1
    return np.where(resolved, np.where(won, "win", "lose"), "continue")


def train_outcome_model(df, X, split):
    feats = STATE_FEATURES + ACTION_FEATURES
    yl = exchange_outcome(df)
    y = np.array([OUTCOME_CLASSES.index(v) for v in yl])
    tr, va, te = split.train, split.valid, split.test
    clf = lgb.LGBMClassifier(objective="multiclass", **LGB_BASE)
    _fit_lgb(clf, X.iloc[tr][feats], y[tr], X.iloc[va][feats], y[va])
    P = clf.predict_proba(X.iloc[te][feats])
    marg = np.tile(np.bincount(y[tr], minlength=3) / len(tr), (len(te), 1))
    shotkey = df["shot"].to_numpy()
    win_te = (y[te] == 0).astype(int)
    metrics = {
        "class_rates_test": {c: float(np.mean(yl[te] == c)) for c in OUTCOME_CLASSES},
        "lightgbm": multiclass_metrics(yl[te], P, OUTCOME_CLASSES),
        "baseline_marginal": multiclass_metrics(yl[te], marg, OUTCOME_CLASSES),
        "baseline_given_A_shot_type": multiclass_metrics(
            yl[te], _table_probs(shotkey[tr], yl[tr], shotkey[te], OUTCOME_CLASSES), OUTCOME_CLASSES),
        "win_outright_auc": float(roc_auc_score(win_te, P[:, 0])),
        "lose_exchange_auc": float(roc_auc_score((y[te] == 1).astype(int), P[:, 1])),
    }
    return {"model": clf, "features": feats, "classes": OUTCOME_CLASSES, "_P": P, "_y": y[te]}, metrics


# ============================================================================ policy model
def train_policy_model(df, X, split):
    y = df["shot"].astype(pd.CategoricalDtype(SHOT_TYPES)).cat.codes.to_numpy()
    tr, va, te = split.train, split.valid, split.test
    clf = lgb.LGBMClassifier(objective="multiclass", **LGB_BASE)
    _fit_lgb(clf, X.iloc[tr][STATE_FEATURES], y[tr], X.iloc[va][STATE_FEATURES], y[va])
    P = clf.predict_proba(X.iloc[te][STATE_FEATURES])
    ytrue = np.array(SHOT_TYPES)[y[te]]
    marg = np.tile(np.bincount(y[tr], minlength=len(SHOT_TYPES)) / len(tr), (len(te), 1))
    prevkey = df["prev_shot"].to_numpy()
    metrics = {
        "lightgbm": multiclass_metrics(ytrue, P, SHOT_TYPES),
        "baseline_marginal": multiclass_metrics(ytrue, marg, SHOT_TYPES),
        "baseline_given_prev_shot": multiclass_metrics(
            ytrue, _table_probs(prevkey[tr], df["shot"].to_numpy()[tr], prevkey[te], SHOT_TYPES), SHOT_TYPES),
    }
    return {"model": clf, "features": STATE_FEATURES, "classes": SHOT_TYPES}, metrics


# ============================================================================ return models
def train_return_models(df, X, split):
    tr, va, te = split.train, split.valid, split.test
    feats = STATE_FEATURES + ACTION_FEATURES
    yt = df["next_shot"].where(df["next_shot"].isin(RETURN_CLASSES), "no_return")
    ycode = yt.astype(RET_CATS).cat.codes.to_numpy()
    clf_t = lgb.LGBMClassifier(objective="multiclass", **LGB_BASE)
    _fit_lgb(clf_t, X.iloc[tr][feats], ycode[tr], X.iloc[va][feats], ycode[va])
    Pt = clf_t.predict_proba(X.iloc[te][feats])
    ytrue = yt.to_numpy()[te]
    marg = np.tile(np.bincount(ycode[tr], minlength=len(RETURN_CLASSES)) / len(tr), (len(te), 1))
    shotkey = df["shot"].to_numpy()
    m_type = {
        "lightgbm": multiclass_metrics(ytrue, Pt, RETURN_CLASSES),
        "baseline_marginal": multiclass_metrics(ytrue, marg, RETURN_CLASSES),
        "baseline_given_A_shot_type": multiclass_metrics(
            ytrue, _table_probs(shotkey[tr], yt.to_numpy()[tr], shotkey[te], RETURN_CLASSES), RETURN_CLASSES),
    }

    # zone model: only strokes that were returned with a recorded landing
    has = (df["next_zone"].to_numpy() >= 0) & df["next_shot"].isin(SHOT_TYPES).to_numpy()
    Xz = X.copy()
    Xz["ret_shot"] = df["next_shot"].where(df["next_shot"].isin(SHOT_TYPES)).astype(pd.CategoricalDtype(SHOT_TYPES))
    zfeats = feats + ["ret_shot"]
    yz = df["next_zone"].to_numpy()
    trz, vaz, tez = (np.intersect1d(s, np.where(has)[0]) for s in (tr, va, te))
    clf_z = lgb.LGBMClassifier(objective="multiclass", **LGB_BASE)
    _fit_lgb(clf_z, Xz.iloc[trz][zfeats], yz[trz], Xz.iloc[vaz][zfeats], yz[vaz])
    Pz = clf_z.predict_proba(Xz.iloc[tez][zfeats])
    zones = list(range(N_ZONES))
    retkey = df["next_shot"].to_numpy()
    m_zone = {
        "lightgbm": multiclass_metrics(yz[tez], Pz, zones),
        "baseline_marginal": multiclass_metrics(
            yz[tez], np.tile(np.bincount(yz[trz], minlength=N_ZONES) / len(trz), (len(tez), 1)), zones),
        "baseline_given_return_type": multiclass_metrics(
            yz[tez], _table_probs(retkey[trz], yz[trz], retkey[tez], zones), zones),
    }
    # mean landing position of returns in each zone (for drawing heatmaps)
    zone_xy = (
        df.iloc[trz].groupby("next_zone")[["next_land_x", "next_land_y"]].median().reindex(zones).to_numpy().tolist()
    )
    bundle = {
        "type_model": clf_t, "type_features": feats, "type_classes": RETURN_CLASSES,
        "zone_model": clf_z, "zone_features": zfeats, "zone_xy": zone_xy,
    }
    return bundle, {"return_type": m_type, "return_zone": m_zone}


# ============================================================================ landing samples
def landing_samples(df: pd.DataFrame, idx: np.ndarray, per_cell: int = 24, seed=RANDOM_SEED) -> dict:
    """Representative in-court landing points for every (shot type, zone) + zone frequencies.

    The advisor averages the win model over these points (Monte-Carlo over execution spread).
    """
    rng = np.random.default_rng(seed)
    d = df.iloc[idx]
    d = d[in_singles_court(d["land_x"], d["land_y"]) & (d["land_y"] < 6.7)]
    samples, freq = {}, {}
    for shot in SHOT_TYPES:
        ds = d[d["shot"] == shot]
        counts = ds["land_zone"].value_counts()
        freq[shot] = {int(z): float(counts.get(z, 0) / max(len(ds), 1)) for z in range(N_ZONES)}
        for z in range(N_ZONES):
            dz = ds[ds["land_zone"] == z]
            if len(dz) == 0:
                continue
            take = dz.iloc[rng.choice(len(dz), size=min(per_cell, len(dz)), replace=False)]
            samples[f"{shot}|{z}"] = take[["land_x", "land_y"]].to_numpy().round(3).tolist()
    return {"samples": samples, "zone_freq": freq}


# ============================================================================ opponent position model
def train_opp_position_model(strokes: pd.DataFrame, split_matches_test: list) -> tuple[dict, dict]:
    """E[B's position | A's position, B's previous shot, rally length] - pro positioning prior."""
    d = strokes[strokes["shot"] != "serve"].reset_index(drop=True)
    feats = ["hit_x", "hit_y", "prev_shot", "ball_round"]
    X = d[feats].copy()
    X["prev_shot"] = X["prev_shot"].astype(pd.CategoricalDtype(SHOT_TYPES + ["serve", "unknown", "none"]))
    test = d["match_id"].isin(split_matches_test).to_numpy()
    models, resid = {}, {}
    params = dict(LGB_BASE, n_estimators=400)
    for t in ("opp_x", "opp_y"):
        m = lgb.LGBMRegressor(**params).fit(X[~test], d.loc[~test, t])
        models[t] = m
        resid[t] = d.loc[test, t].to_numpy() - m.predict(X[test])
    r = np.hypot(resid["opp_x"], resid["opp_y"])
    naive = np.hypot(d.loc[test, "opp_x"] - d.loc[~test, "opp_x"].mean(), d.loc[test, "opp_y"] - d.loc[~test, "opp_y"].mean())
    metrics = {
        "median_abs_error_m": float(np.median(r)),
        "baseline_mean_position_median_error_m": float(np.median(naive)),
        "residual_quantiles_m": {q: float(np.quantile(r, q)) for q in (0.5, 0.75, 0.9, 0.95)},
    }
    return {"models": models, "features": feats, "test_residuals": r.round(4).tolist()}, metrics


def build_feature_table(strokes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = training_table(strokes)
    return df, strokes_to_features(df)


# ============================================================================ recovery model
def recovery_table(strokes: pd.DataFrame) -> pd.DataFrame:
    """Where pros stand when the opponent hits the reply = their recovery position after a shot.

    Row i: A hits (hitter frame). Row i+1: B hits; its `opp_*` is A's position at that moment,
    expressed in B's hitter frame -> rotate 180 deg back into A's frame.
    """
    s = strokes.sort_values(["rally_uid", "ball_round"]).reset_index(drop=True)
    nxt = s.groupby("rally_uid")[["opp_x", "opp_y", "ball_round"]].shift(-1)
    ok = nxt["opp_x"].notna() & (nxt["ball_round"] == s["ball_round"] + 1) & s["shot"].isin(SHOT_TYPES) & s["land_x"].notna()
    d = s[ok].copy()
    from ..court import rotate_180

    d["rec_x"], d["rec_y"] = rotate_180(nxt.loc[ok, "opp_x"].to_numpy(), nxt.loc[ok, "opp_y"].to_numpy())
    d = d[(d["rec_y"] > 6.7) & (d["rec_y"] < 14.5)]
    return d.reset_index(drop=True)


def train_recovery_model(strokes: pd.DataFrame, test_matches: list) -> tuple[dict, dict]:
    d = recovery_table(strokes)
    X = strokes_to_features(d)
    feats = STATE_FEATURES + ACTION_FEATURES
    test = d["match_id"].isin(test_matches).to_numpy()
    params = dict(LGB_BASE, n_estimators=500)
    models, pred = {}, {}
    for t in ("rec_x", "rec_y"):
        m = lgb.LGBMRegressor(**params).fit(X[~test][feats], d.loc[~test, t])
        models[t] = m
        pred[t] = m.predict(X[test][feats])
    err = np.hypot(pred["rec_x"] - d.loc[test, "rec_x"], pred["rec_y"] - d.loc[test, "rec_y"])
    med = d.loc[~test, ["rec_x", "rec_y"]].median()
    base = np.hypot(med["rec_x"] - d.loc[test, "rec_x"], med["rec_y"] - d.loc[test, "rec_y"])
    metrics = {"n_train": int((~test).sum()), "n_test": int(test.sum()),
               "median_error_m": float(np.median(err)), "baseline_median_position_error_m": float(np.median(base)),
               "median_recovery_position": [float(med["rec_x"]), float(med["rec_y"])]}
    return {"models": models, "features": feats}, metrics


# ============================================================================ continuous landing density
GRID_X = np.round(np.arange(0.46 + 0.1625, 5.64, 0.325), 4)       # 16 columns across the singles court
GRID_Y = np.round(np.arange(0.1675, 6.7, 0.335), 4)               # 20 rows on B's half


def landing_density(df: pd.DataFrame, idx: np.ndarray, sigma: float = 0.35) -> dict:
    """Smoothed P(landing cell | shot type) on the target grid (pro landings, training split)."""
    d = df.iloc[idx]
    gx, gy = np.meshgrid(GRID_X, GRID_Y)
    out = {}
    for shot in SHOT_TYPES:
        pts = d.loc[(d["shot"] == shot) & d["land_x"].notna(), ["land_x", "land_y"]].to_numpy()
        pts = pts[(pts[:, 1] < 6.7) & (pts[:, 1] > -0.3)]
        dens = np.zeros_like(gx)
        for k in range(0, len(pts), 4000):
            p = pts[k:k + 4000]
            dens += np.exp(-((gx[..., None] - p[:, 0]) ** 2 + (gy[..., None] - p[:, 1]) ** 2) / (2 * sigma ** 2)).sum(-1)
        out[shot] = (dens / dens.sum()).round(6).tolist()
    return {"x": GRID_X.tolist(), "y": GRID_Y.tolist(), "density": out}
