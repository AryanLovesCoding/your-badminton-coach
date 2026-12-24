"""Can player A get to the shuttle? Time-optimal movement with reaction delay and racket reach.

Parameters (elite singles players; deliberately round numbers):
* reaction delay 0.25 s after the opponent's contact - simple visual reaction is ~0.18-0.22 s and
  badminton players need a little extra to read the stroke (anticipation studies, e.g. Abernethy
  & Russell 1987, report anticipatory cues ~0.1-0.2 s before contact for experts, so 0.25 s is
  conservative for pros and generous for club players - scaled by level below).
* acceleration 6 m/s^2 and top speed 4.2 m/s: court-movement analyses of elite players report peak
  speeds of ~3-5 m/s over the 2-4 m distances of a singles court.
* reach: 1.5 m horizontally from the body centre at contact (shoulder offset + arm + 0.67 m racket,
  with a lunge), 
  contact heights 0.08 m (lift off the floor) to 3.2 m (jump smash).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEVEL_SCALE = {"professional": 1.0, "advanced": 0.88, "intermediate": 0.75, "beginner": 0.62}


@dataclass(frozen=True)
class Mover:
    reaction: float = 0.25
    accel: float = 6.0
    vmax: float = 4.2
    reach: float = 1.5
    z_min: float = 0.08
    z_max: float = 3.2

    @classmethod
    def for_level(cls, level="professional") -> "Mover":
        """A named level or a continuous one (0 = beginner .. 3 = professional, interpolated)."""
        if isinstance(level, str):
            s = LEVEL_SCALE.get(level, 1.0)
        else:
            v = float(np.clip(level, 0.0, 3.0))
            s = float(np.interp(v, [0, 1, 2, 3], [LEVEL_SCALE[k] for k in ("beginner", "intermediate", "advanced", "professional")]))
        return cls(reaction=0.25 / s, accel=6.0 * s, vmax=4.2 * s, reach=1.5 - 0.2 * (1 - s), z_max=2.6 + 0.6 * s)


def time_to_cover(d, accel: float, vmax: float):
    d = np.maximum(np.asarray(d, float), 0)
    d_acc = vmax ** 2 / (2 * accel)
    return np.where(d <= d_acc, np.sqrt(2 * d / accel), vmax / accel + (d - d_acc) / vmax)


def intercept(traj: np.ndarray, t: np.ndarray, a_xy, t_now: float, mover: Mover = Mover()) -> dict:
    """Best interception point along one trajectory (positions (S,3), times (S,))."""
    a = np.asarray(a_xy, float)
    future = t >= t_now
    z = traj[:, 2]
    dist = np.hypot(traj[:, 0] - a[0], traj[:, 1] - a[1])
    move = np.maximum(dist - mover.reach, 0)
    react_left = max(0.0, mover.reaction - t_now)
    need = react_left + time_to_cover(move, mover.accel, mover.vmax)
    avail = t - t_now
    margin = avail - need
    hittable = future & (z >= mover.z_min) & (z <= mover.z_max) & (traj[:, 1] > 6.7 + 0.05)
    ok = hittable & (margin >= 0)
    best_margin = float(margin[hittable].max()) if hittable.any() else -9.0
    if not ok.any():
        # closest miss: the hittable point with the largest (least negative) margin
        cand = np.where(hittable)[0]
        if len(cand) == 0:
            return {"reachable": False, "margin": -9.0, "best_margin": -9.0, "index": None}
        j = cand[np.argmax(margin[cand])]
        return {"reachable": False, "margin": float(margin[j]), "best_margin": best_margin, "index": int(j), "point": traj[j].tolist(),
                "t": float(t[j]), "move_m": float(move[j])}
    # prefer a high contact (attacking) with some time to spare (>= 0.1 s when possible: a split
    # second to set up the stroke), and earlier rather than later
    comfy = ok & (margin >= 0.1)
    if comfy.any():
        ok = comfy
    score = np.where(ok, np.minimum(z, 2.9) + 1.2 * np.minimum(margin, 0.35) - 0.15 * avail, -np.inf)
    j = int(np.argmax(score))
    # stand-in body position: move only as far as needed toward the contact point
    contact = traj[j]
    d = dist[j]
    body = a + (contact[:2] - a) * (max(d - mover.reach * 0.8, 0) / max(d, 1e-9))
    return {"reachable": True, "margin": float(margin[j]), "best_margin": best_margin, "index": j, "point": contact.tolist(), "t": float(t[j]),
            "move_m": float(move[j]), "body_xy": body.tolist()}


def p_reach_from_margin(margin):
    """Soft reachability: execution & estimation noise of ~0.08 s on the time margin."""
    return 1.0 / (1.0 + np.exp(-np.asarray(margin) / 0.08))
