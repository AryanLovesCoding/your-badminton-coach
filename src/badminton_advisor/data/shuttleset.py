"""Load ShuttleSet + ShuttleSet22 and convert them to a clean stroke table in court metres.

Raw CSVs store player/landing locations in *camera pixels*. Each match has a homography H in
homography.csv that maps pixels -> a "world" plane in which the doubles court spans
x in [25, 325] and y in [150, 810] (we verified this by projecting the four annotated court
corners). We map world -> metres using the projected corners of each match, then rotate every
stroke into the *hitter frame* (hitter on the near half, y > 6.7 m; opponent at y < 6.7 m).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import (
    COURT_LENGTH,
    COURT_WIDTH,
    EN_TO_GROUP,
    NET_Y,
    NO_RETURN,
    PROCESSED_DIR,
    RAW_TYPE_TO_EN,
)
from ..court import rotate_180, zone_index
from .download import shuttleset_dirs

STROKES_FILE = PROCESSED_DIR / "strokes.csv.gz"


def _match_geometry(row: pd.Series) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    H = np.array(json.loads(row["homography_matrix"]), dtype=float)
    xs, ys = [], []
    for c in ("upleft", "upright", "downleft", "downright"):
        v = H @ np.array([row[f"{c}_x"], row[f"{c}_y"], 1.0])
        xs.append(v[0] / v[2])
        ys.append(v[1] / v[2])
    xs, ys = np.array(xs), np.array(ys)
    # left/right and top/bottom = the two smallest / two largest projected values
    xl, xr = np.sort(xs)[:2].mean(), np.sort(xs)[2:].mean()
    yt, yb = np.sort(ys)[:2].mean(), np.sort(ys)[2:].mean()
    return H, (xl, xr, yt, yb)


def pixels_to_metres(px, py, H: np.ndarray, bounds) -> tuple[np.ndarray, np.ndarray]:
    """Camera pixel -> court metres (x across, y from the TOP/far baseline of the video)."""
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    pts = np.stack([px, py, np.ones_like(px)])
    w = H @ pts
    wx, wy = w[0] / w[2], w[1] / w[2]
    xl, xr, yt, yb = bounds
    return (wx - xl) / (xr - xl) * COURT_WIDTH, (wy - yt) / (yb - yt) * COURT_LENGTH


def _read_matches(repo_dir: Path | None = None) -> list[tuple[str, Path, pd.Series, pd.Series]]:
    dirs = shuttleset_dirs() if repo_dir is None else shuttleset_dirs(repo_dir)
    seen: set[str] = set()
    out = []
    for tag, d in zip(["ShuttleSet", "ShuttleSet22"], dirs):
        matches = pd.read_csv(d / "match.csv")
        homs = pd.read_csv(d / "homography.csv").set_index("video")
        for _, m in matches.iterrows():
            video = str(m["video"]).strip()
            if video in seen:  # 8 matches appear in both releases - keep the first copy
                continue
            folder = d / m["video"]
            if not folder.exists() or m["video"] not in homs.index:
                continue
            seen.add(video)
            out.append((tag, folder, m, homs.loc[m["video"]]))
    return out


def build_strokes(repo_dir: Path | None = None) -> pd.DataFrame:
    frames = []
    for match_idx, (tag, folder, m, hom) in enumerate(_read_matches(repo_dir)):
        H, bounds = _match_geometry(hom)
        for set_file in sorted(folder.glob("set*.csv")):
            df = pd.read_csv(set_file)
            if df.empty:
                continue
            df = df.copy()
            df["dataset"] = tag
            df["match_id"] = match_idx
            df["match"] = str(m["video"]).strip()
            df["set_no"] = int(set_file.stem.replace("set", "").split("-")[0] or 0)
            df["winner_name"] = m["winner"]
            df["loser_name"] = m["loser"]
            for col_px, col_py, name in [
                ("player_location_x", "player_location_y", "hit"),
                ("opponent_location_x", "opponent_location_y", "opp"),
                ("landing_x", "landing_y", "land"),
            ]:
                mx, my = pixels_to_metres(df[col_px], df[col_py], H, bounds)
                df[f"{name}_wx"], df[f"{name}_wy"] = mx, my
            frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    return _clean(raw)


def _clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["rally_uid"] = (
        df["match_id"].astype(str) + "_" + df["set_no"].astype(str) + "_" + df["rally"].astype(str)
    )
    df["ball_round"] = pd.to_numeric(df["ball_round"], errors="coerce")
    df = df.sort_values(["match_id", "set_no", "rally", "ball_round"]).reset_index(drop=True)

    df["type_en"] = df["type"].map(RAW_TYPE_TO_EN).fillna("unknown")
    df["shot"] = df["type_en"].map(EN_TO_GROUP).fillna("unknown")

    # rally winner = the getpoint_player recorded on the last stroke of the rally
    winners = df.dropna(subset=["getpoint_player"]).groupby("rally_uid")["getpoint_player"].last()
    df["rally_winner"] = df["rally_uid"].map(winners)
    df = df[df["rally_winner"].isin(["A", "B"])].copy()
    df["hitter_wins"] = (df["player"] == df["rally_winner"]).astype(int)

    g = df.groupby("rally_uid", sort=False)
    df["prev_shot"] = g["shot"].shift(1).fillna("none")
    df["prev2_shot"] = g["shot"].shift(2).fillna("none")
    df["next_shot"] = g["shot"].shift(-1)
    df["is_last"] = df["next_shot"].isna()
    df["next_shot"] = df["next_shot"].fillna(NO_RETURN)
    df["next_land_wx"] = g["land_wx"].shift(-1)
    df["next_land_wy"] = g["land_wy"].shift(-1)
    df["rally_len"] = g["ball_round"].transform("max")

    # --- hitter frame: put the hitter on the near half (y > NET_Y)
    flip = (df["hit_wy"] < NET_Y).to_numpy()
    df["flipped"] = flip
    for name in ["hit", "opp", "land", "next_land"]:
        x = df[f"{name}_wx"].to_numpy(dtype=float)
        y = df[f"{name}_wy"].to_numpy(dtype=float)
        rx, ry = rotate_180(x, y)
        df[f"{name}_x"] = np.where(flip, rx, x)
        df[f"{name}_y"] = np.where(flip, ry, y)

    # sanity filters: locations must be present and roughly on court
    loc_cols = ["hit_x", "hit_y", "opp_x", "opp_y"]
    df = df.dropna(subset=loc_cols)
    ok = (
        df["hit_x"].between(-1.5, COURT_WIDTH + 1.5)
        & df["hit_y"].between(NET_Y - 0.5, COURT_LENGTH + 2.0)
        & df["opp_x"].between(-1.5, COURT_WIDTH + 1.5)
        & df["opp_y"].between(-2.0, NET_Y + 0.5)
    )
    df = df[ok].copy()

    df["land_zone"] = np.where(df["land_x"].notna(), zone_index(df["land_x"].fillna(0), df["land_y"].fillna(0), "opponent"), -1)
    has_next = df["next_land_x"].notna() & (~df["is_last"])
    df["next_zone"] = np.where(
        has_next,
        zone_index(df["next_land_x"].fillna(0), df["next_land_y"].fillna(0), "hitter"),
        -1,
    )
    keep = [
        "dataset", "match_id", "match", "set_no", "rally", "rally_uid", "ball_round", "rally_len",
        "player", "type_en", "shot", "prev_shot", "prev2_shot", "next_shot", "is_last",
        "hit_x", "hit_y", "opp_x", "opp_y", "land_x", "land_y", "land_zone",
        "next_land_x", "next_land_y", "next_zone", "flipped",
        "rally_winner", "hitter_wins", "lose_reason", "getpoint_player",
        "aroundhead", "backhand", "roundscore_A", "roundscore_B",
    ]
    return df[keep].reset_index(drop=True)


def load_strokes(rebuild: bool = False) -> pd.DataFrame:
    if STROKES_FILE.exists() and not rebuild:
        return pd.read_csv(STROKES_FILE)
    df = build_strokes()
    STROKES_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(STROKES_FILE, index=False, compression="gzip")
    return df
