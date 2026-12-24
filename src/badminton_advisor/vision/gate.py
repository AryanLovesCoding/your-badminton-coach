"""Is this image a live badminton rally? A transparent rule-based gate.

Signals (each reported back to the user):
* court_fit   - fraction of the 12 projected court-model lines that land on white line pixels
                after automatic calibration (court_detect). Real broadcast frames score >0.75;
                random photos almost never produce a plausible fit at all.
* mat         - share of the image covered by a uniformly coloured playing mat (any colour: the mat
                colour is estimated from the image).
* players     - people (YOLO) whose feet stand inside / just around the fitted court polygon,
                at least one on each side of the net.
(A zero-shot CLIP check was planned but HuggingFace weights are not reachable from the build
sandbox; the gate is therefore purely geometric and documented as such.)
"""
from __future__ import annotations

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y

MIN_COURT_FIT = 0.6
MIN_MAT = 0.06


def evaluate_gate(court: dict, players_court_xy: list) -> dict:
    reasons, checks = [], {}
    fit = float(court.get("score") or 0.0)
    has_court = court.get("corners") is not None and fit >= MIN_COURT_FIT
    checks["court_fit"] = {"value": round(fit, 3), "pass": has_court, "threshold": MIN_COURT_FIT}
    mat = float(court.get("mat_fraction") or 0.0)
    checks["court_colour"] = {"value": round(mat, 3), "pass": mat >= MIN_MAT, "threshold": MIN_MAT}
    near = far = 0
    for xy in players_court_xy:
        if xy is None:
            continue
        x, y = xy
        if -1.2 <= x <= COURT_WIDTH + 1.2 and -1.5 <= y <= COURT_LENGTH + 1.5:
            if y > NET_Y:
                near += 1
            else:
                far += 1
    checks["players_on_court"] = {"near": near, "far": far, "pass": near >= 1 and far >= 1}
    if not has_court:
        reasons.append("no badminton court lines could be fitted")
    if mat < MIN_MAT:
        reasons.append("no court-coloured playing surface")
    if has_court and not (near >= 1 and far >= 1):
        reasons.append(f"need a player on each side of the net (found {near} near, {far} far)")
    ok = has_court and mat >= MIN_MAT and near >= 1 and far >= 1
    return {
        "is_rally": ok,
        "message": "Live badminton rally detected" if ok else "This doesn't look like a live badminton rally",
        "reasons": reasons,
        "checks": checks,
    }
