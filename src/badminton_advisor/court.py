"""Court geometry helpers in the standard hitter frame (see config.py)."""
from __future__ import annotations

import numpy as np

from .config import (
    COURT_LENGTH,
    COURT_WIDTH,
    DEPTH_EDGES,
    NET_Y,
    SINGLES_MARGIN,
    ZONE_DEPTH,
    ZONE_SIDE,
)

X_MIN = SINGLES_MARGIN
X_MAX = COURT_WIDTH - SINGLES_MARGIN
SIDE_EDGES = np.linspace(X_MIN, X_MAX, 4)

# Typical "base" (recovery) position of the receiving player at the moment the hitter strikes:
# court centre line and the median receiver depth in ShuttleSet (2.92 m from the baseline).
DEFAULT_OPP_BASE = (COURT_WIDTH / 2, 2.92)


def rotate_180(x, y):
    """Map coordinates to the other end of the court (used to put every hitter on the near side)."""
    return COURT_WIDTH - np.asarray(x, dtype=float), COURT_LENGTH - np.asarray(y, dtype=float)


def zone_index(x, y, half: str = "opponent") -> np.ndarray:
    """Return 0..8 zone index (depth * 3 + side) for points on the given half.

    half="opponent" -> y < NET_Y (B's half, where A's shots land)
    half="hitter"   -> y > NET_Y (A's half, where B's returns land)
    Points outside the singles court are clipped to the nearest zone.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dist = NET_Y - y if half == "opponent" else y - NET_Y
    d = np.clip(np.digitize(dist, DEPTH_EDGES[1:-1]), 0, 2)
    s = np.clip(np.digitize(x, SIDE_EDGES[1:-1]), 0, 2)
    return (d * 3 + s).astype(int)


def zone_name(z: int) -> str:
    return f"{ZONE_DEPTH[z // 3]}-{ZONE_SIDE[z % 3]}"


def zone_rect(z: int, half: str = "opponent") -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) rectangle of zone z in court metres."""
    d, s = divmod(int(z), 3)
    x0, x1 = SIDE_EDGES[s], SIDE_EDGES[s + 1]
    a, b = DEPTH_EDGES[d], DEPTH_EDGES[d + 1]
    if half == "opponent":
        y0, y1 = NET_Y - b, NET_Y - a
    else:
        y0, y1 = NET_Y + a, NET_Y + b
    return float(x0), float(y0), float(x1), float(y1)


def zone_center(z: int, half: str = "opponent") -> tuple[float, float]:
    x0, y0, x1, y1 = zone_rect(z, half)
    return (x0 + x1) / 2, (y0 + y1) / 2


def in_singles_court(x, y) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (x >= X_MIN) & (x <= X_MAX) & (y >= 0) & (y <= COURT_LENGTH)


def court_lines() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Line segments (metres) of a badminton court, for drawing / synthetic rendering."""
    W, L = COURT_WIDTH, COURT_LENGTH
    m = SINGLES_MARGIN
    ss = 1.98
    lsd = 0.76
    lines = [
        ((0, 0), (W, 0)), ((0, L), (W, L)),           # baselines
        ((0, 0), (0, L)), ((W, 0), (W, L)),           # doubles sidelines
        ((m, 0), (m, L)), ((W - m, 0), (W - m, L)),   # singles sidelines
        ((0, NET_Y - ss), (W, NET_Y - ss)), ((0, NET_Y + ss), (W, NET_Y + ss)),  # short service
        ((0, lsd), (W, lsd)), ((0, L - lsd), (W, L - lsd)),  # doubles long service
        ((W / 2, 0), (W / 2, NET_Y - ss)), ((W / 2, NET_Y + ss), (W / 2, L)),  # centre lines
    ]
    return lines
