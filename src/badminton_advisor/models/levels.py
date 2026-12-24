"""Continuous skill levels: 0 = beginner, 1 = intermediate, 2 = advanced, 3 = professional.

The sliders in the UI are continuous, so every level-dependent number is interpolated linearly between
the four named levels. The tables themselves are heuristics (documented in the README, "Skill levels"):

* YOUR level      -> execution noise (how far your shots land from where you aim), your movement and
                     reach (physics/reach.py), and how playable the demanding shots are for you
                     (a beginner isn't advised a jump smash or a tight net kill as readily).
* OPPONENT level  -> the rear-court / backhand-corner bonuses (weaker players struggle at the back),
                     a bonus for targets far from them (scaled by their movement physics), and how
                     often they fail to return the shot at all.
"""
from __future__ import annotations

import numpy as np

from ..config import SKILL_LEVELS

LEVEL_MIN, LEVEL_MAX = 0.0, 3.0
DEFAULT_YOU = 2.0           # "advanced": the default of the old accuracy selector
NAMES = {0: "Beginner", 1: "Intermediate", 2: "Advanced", 3: "Professional"}


def level_value(x, default: float = DEFAULT_YOU) -> float:
    """'advanced' -> 2.0, 2.4 -> 2.4, None -> default. Raises ValueError for anything else."""
    if x is None:
        return float(default)
    if isinstance(x, str):
        s = x.strip().lower()
        if s in SKILL_LEVELS:
            return float(SKILL_LEVELS.index(s))
        try:
            x = float(s)
        except ValueError:
            raise ValueError(f"level must be one of {SKILL_LEVELS} or a number from 0 to 3") from None
    v = float(x)
    if not np.isfinite(v) or v < LEVEL_MIN - 1e-9 or v > LEVEL_MAX + 1e-9:
        raise ValueError("level must be a number from 0 (beginner) to 3 (professional)")
    return float(np.clip(v, LEVEL_MIN, LEVEL_MAX))


def interp(table: dict, v: float) -> float:
    """Linear interpolation of a {level name: value} table at a continuous level."""
    ys = [float(table[l]) for l in SKILL_LEVELS]
    return float(np.interp(float(v), [0, 1, 2, 3], ys))


def nearest_name(v: float) -> str:
    return SKILL_LEVELS[int(np.clip(round(float(v)), 0, 3))]


def label(v: float) -> str:
    """'Advanced', 'Between intermediate and advanced', ..."""
    v = float(v)
    r = round(v)
    if abs(v - r) < 0.17:
        return NAMES[int(r)]
    lo = int(np.floor(v))
    return f"Between {NAMES[lo].lower()} and {NAMES[lo + 1].lower()}"


def key(v: float) -> float:
    """Cache key: levels closer than 0.05 share a candidate grid."""
    return round(round(float(v) * 20) / 20, 2)


def expected_level(probabilities: dict) -> float:
    """Expected level (0..3) from the skill model's probabilities."""
    p = np.array([float(probabilities.get(l, 0.0)) for l in SKILL_LEVELS])
    if p.sum() <= 0:
        return 2.0
    return float(np.dot(p / p.sum(), np.arange(4)))


# ------------------------------------------------------------------ your level: what you can play
# how playable the demanding strokes are for you (1 = as for a pro). Multiplies the physical playability.
SKILL_PLAY = {
    "smash_jump": {"beginner": 0.25, "intermediate": 0.55, "advanced": 0.85, "professional": 1.0},
    "smash": {"beginner": 0.6, "intermediate": 0.8, "advanced": 0.95, "professional": 1.0},
    "net_kill": {"beginner": 0.45, "intermediate": 0.7, "advanced": 0.92, "professional": 1.0},
    "net_shot": {"beginner": 0.7, "intermediate": 0.85, "advanced": 0.97, "professional": 1.0},
    "drop": {"beginner": 0.75, "intermediate": 0.88, "advanced": 0.97, "professional": 1.0},
    "drive": {"beginner": 0.8, "intermediate": 0.9, "advanced": 0.98, "professional": 1.0},
}


def skill_playability(shot: str, z: float, v: float) -> float:
    """Extra playability factor (0..1] of a stroke for a player of level v, from a contact at height z."""
    if shot == "smash":
        jump = float(np.clip((z - 2.55) / 0.35, 0, 1))        # contacts above ~2.6 m need a jump
        return (1 - jump) * interp(SKILL_PLAY["smash"], v) + jump * interp(SKILL_PLAY["smash_jump"], v)
    if shot in SKILL_PLAY:
        return interp(SKILL_PLAY[shot], v)
    return 1.0


# ------------------------------------------------------------------ the opponent's level
NO_RETURN_BOOST = {"beginner": 0.35, "intermediate": 0.2, "advanced": 0.07, "professional": 0.0}
FAR_TARGET_BONUS = {"beginner": 0.28, "intermediate": 0.17, "advanced": 0.06, "professional": 0.0}


def adjust_no_return(p: float, opp_v: float) -> float:
    """Weaker opponents fail to return more often: move part of the way toward 'no return'."""
    return float(p + (1 - p) * 0.5 * interp(NO_RETURN_BOOST, opp_v))
