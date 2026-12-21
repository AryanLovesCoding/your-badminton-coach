"""Project-wide constants: paths, court geometry, shot taxonomy."""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ASSETS_DIR = ROOT_DIR / "assets"
WEIGHTS_DIR = ROOT_DIR / "weights"  # runtime-downloaded vision weights (git-ignored)

# --------------------------------------------------------------------------- court (metres)
# Standard frame used everywhere ("hitter frame"):
#   x: 0 -> 6.1 m, left -> right as seen by the hitter (player A, near side of a broadcast view)
#   y: 0 -> 13.4 m, from the OPPONENT's baseline (far) to the HITTER's baseline (near)
#   The net is at y = 6.7. Player B (opponent) lives in y < 6.7, player A in y > 6.7.
COURT_LENGTH = 13.40
COURT_WIDTH = 6.10  # doubles
SINGLES_WIDTH = 5.18
SINGLES_MARGIN = (COURT_WIDTH - SINGLES_WIDTH) / 2  # 0.46
NET_Y = COURT_LENGTH / 2  # 6.7
SHORT_SERVICE_FROM_NET = 1.98
DOUBLES_LONG_SERVICE_FROM_BASE = 0.76

# --------------------------------------------------------------------------- shot taxonomy
# ShuttleSet uses 18 Chinese labels (+ "unknown"). We group them into 8 tactical families
# (+ serves, which are only used as context, never recommended).
RAW_TYPE_TO_EN = {
    "放小球": "net shot",
    "擋小球": "return net",
    "殺球": "smash",
    "點扣": "wrist smash",
    "挑球": "lob",
    "防守回挑": "defensive return lob",
    "長球": "clear",
    "平球": "drive",
    "小平球": "driven flight",
    "後場抽平球": "back-court drive",
    "切球": "drop",
    "過渡切球": "passive drop",
    "過度切球": "passive drop",  # spelling variant present in the CSVs
    "推球": "push",
    "撲球": "rush",
    "防守回抽": "defensive return drive",
    "勾球": "cross-court net shot",
    "發短球": "short service",
    "發長球": "long service",
    "未知球種": "unknown",
}

EN_TO_GROUP = {
    "net shot": "net_shot",
    "return net": "net_shot",
    "cross-court net shot": "net_shot",
    "smash": "smash",
    "wrist smash": "smash",
    "lob": "lift",
    "defensive return lob": "lift",
    "clear": "clear",
    "drive": "drive",
    "driven flight": "drive",
    "back-court drive": "drive",
    "defensive return drive": "drive",
    "drop": "drop",
    "passive drop": "drop",
    "push": "push",
    "rush": "net_kill",
    "short service": "serve",
    "long service": "serve",
    "unknown": "unknown",
}

# Shots the advisor can recommend (order matters: it is the model's class order).
SHOT_TYPES = ["net_shot", "net_kill", "push", "drive", "drop", "smash", "clear", "lift"]
SHOT_LABELS = {
    "net_shot": "Net shot",
    "net_kill": "Net kill (rush)",
    "push": "Push",
    "drive": "Drive",
    "drop": "Drop",
    "smash": "Smash",
    "clear": "Clear",
    "lift": "Lift / lob",
}
# Shots that keep the initiative vs. shots that buy time / neutralise.
ATTACKING_SHOTS = {"smash", "net_kill", "push", "drop", "drive"}
NEUTRAL_SHOTS = {"clear", "lift", "net_shot"}

# Context ("previous shot") vocabulary = recommendable shots + serve + none/unknown
CONTEXT_TYPES = SHOT_TYPES + ["serve", "unknown", "none"]

# Return classes: what B does next (or the rally ends on A's shot)
NO_RETURN = "no_return"
RETURN_CLASSES = SHOT_TYPES + [NO_RETURN]

# --------------------------------------------------------------------------- zones
# 3 x 3 grid on each half (singles court). Depth rows are counted from the net outwards.
ZONE_DEPTH = ["front", "mid", "rear"]
ZONE_SIDE = ["left", "centre", "right"]  # from the HITTER's (A's) point of view
# depth boundaries measured as distance from the net (m)
DEPTH_EDGES = [0.0, 2.2, 4.5, NET_Y]
N_ZONES = 9

SKILL_LEVELS = ["beginner", "intermediate", "advanced", "professional"]

RANDOM_SEED = 42
