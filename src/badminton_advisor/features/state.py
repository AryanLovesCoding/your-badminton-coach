"""Tabular state / action features shared by training and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CONTEXT_TYPES, NET_Y, SHOT_TYPES
from ..court import DEFAULT_OPP_BASE, X_MAX, X_MIN

STATE_FEATURES = [
    "hit_x", "hit_y", "opp_x", "opp_y",
    "hit_dist_net", "opp_dist_net",
    "opp_dx_base", "opp_dy_base", "opp_d_base",
    "opp_left_gap", "opp_right_gap",
    "players_dx",
    "ball_round",
    "prev_shot",
]
ACTION_FEATURES = ["shot", "land_x", "land_y", "land_dx_opp", "land_dy_opp", "land_d_opp", "land_line_margin"]
CATEGORICAL = ["prev_shot", "shot", "ret_shot"]

PREV_CATS = pd.CategoricalDtype(CONTEXT_TYPES)
SHOT_CATS = pd.CategoricalDtype(SHOT_TYPES)


def state_frame(
    hit_x, hit_y, opp_x, opp_y, prev_shot="unknown", ball_round=6, base=DEFAULT_OPP_BASE
) -> pd.DataFrame:
    """Vectorised state features (all inputs broadcastable arrays / scalars, hitter frame)."""
    hit_x, hit_y, opp_x, opp_y = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (hit_x, hit_y, opp_x, opp_y))
    n = max(len(hit_x), len(opp_x))
    bx, by = base
    df = pd.DataFrame({
        "hit_x": np.broadcast_to(hit_x, n),
        "hit_y": np.broadcast_to(hit_y, n),
        "opp_x": np.broadcast_to(opp_x, n),
        "opp_y": np.broadcast_to(opp_y, n),
    })
    df["hit_dist_net"] = df["hit_y"] - NET_Y
    df["opp_dist_net"] = NET_Y - df["opp_y"]
    df["opp_dx_base"] = df["opp_x"] - bx
    df["opp_dy_base"] = df["opp_y"] - by
    df["opp_d_base"] = np.hypot(df["opp_dx_base"], df["opp_dy_base"])
    df["opp_left_gap"] = df["opp_x"] - X_MIN
    df["opp_right_gap"] = X_MAX - df["opp_x"]
    df["players_dx"] = df["opp_x"] - df["hit_x"]
    df["ball_round"] = np.clip(np.broadcast_to(np.asarray(ball_round, dtype=float), n), 1, 40)
    prev = np.broadcast_to(np.asarray(prev_shot, dtype=object), n)
    df["prev_shot"] = pd.Series(prev).where(pd.Series(prev).isin(CONTEXT_TYPES), "unknown").astype(PREV_CATS)
    return df


def add_action(df: pd.DataFrame, shot, land_x, land_y) -> pd.DataFrame:
    """Append action features (A's shot type and target landing point) to a state frame."""
    out = df.copy()
    n = len(out)
    out["shot"] = pd.Series(np.broadcast_to(np.asarray(shot, dtype=object), n)).astype(SHOT_CATS).to_numpy()
    out["shot"] = out["shot"].astype(SHOT_CATS)
    out["land_x"] = np.broadcast_to(np.asarray(land_x, dtype=float), n)
    out["land_y"] = np.broadcast_to(np.asarray(land_y, dtype=float), n)
    out["land_dx_opp"] = out["land_x"] - out["opp_x"]
    out["land_dy_opp"] = out["land_y"] - out["opp_y"]
    out["land_d_opp"] = np.hypot(out["land_dx_opp"], out["land_dy_opp"])
    # distance to the nearest singles boundary (negative = out). Captures error risk.
    out["land_line_margin"] = np.minimum.reduce([
        out["land_x"] - X_MIN, X_MAX - out["land_x"], out["land_y"], NET_Y - out["land_y"],
    ])
    return out


def strokes_to_features(strokes: pd.DataFrame, base=DEFAULT_OPP_BASE) -> pd.DataFrame:
    s = state_frame(
        strokes["hit_x"], strokes["hit_y"], strokes["opp_x"], strokes["opp_y"],
        strokes["prev_shot"].to_numpy(), strokes["ball_round"].to_numpy(), base,
    )
    return add_action(s, strokes["shot"].to_numpy(), strokes["land_x"].to_numpy(), strokes["land_y"].to_numpy())
