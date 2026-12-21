"""Stance / body-posture features from 2-D keypoints.

All features are scale-invariant (normalised by leg or torso length) so they can be compared
between broadcast skeletons (OpenPose, ~140 px tall players) and YOLO-pose detections on any
image size. We use a common 12-joint subset shared by COCO-17 and OpenPose-MPI.
"""
from __future__ import annotations

import numpy as np

JOINTS = [
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
]
J = {name: i for i, name in enumerate(JOINTS)}

# index maps from common pose formats into JOINTS order
COCO17_TO_JOINTS = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
MPI15_TO_JOINTS = [5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10]  # MPI: 2 RSh,3 REl,4 RWr,5 LSh,...

STANCE_FEATURES = [
    "knee_angle",        # mean knee angle (deg); 180 = straight legs
    "min_knee_angle",    # most-bent knee (deg)
    "stance_width",      # horizontal ankle distance / leg length
    "crouch",            # vertical hip->ankle distance / leg length (lower = deeper crouch)
    "torso_lean",        # |torso angle from vertical| (deg)
    "lateral_lean",      # signed horizontal offset of shoulders vs feet / leg length (+ = image right)
    "racket_height",     # racket-hand wrist height above shoulder line / torso length
    "arm_spread",        # horizontal wrist distance / torso length (arms out & ready)
]


def _angle(a, b, c) -> float:
    """Angle ABC in degrees."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def stance_features(kp: np.ndarray) -> dict[str, float]:
    """Compute stance features from a (12, 2) array in image coordinates (y grows downwards).

    Returns a dict with STANCE_FEATURES plus 'racket_side' ('left'/'right' in IMAGE coordinates).
    """
    kp = np.asarray(kp, dtype=float)
    p = {name: kp[i] for name, i in J.items()}
    hip = (p["l_hip"] + p["r_hip"]) / 2
    sh = (p["l_shoulder"] + p["r_shoulder"]) / 2
    ank = (p["l_ankle"] + p["r_ankle"]) / 2

    leg_l = np.linalg.norm(p["l_hip"] - p["l_knee"]) + np.linalg.norm(p["l_knee"] - p["l_ankle"])
    leg_r = np.linalg.norm(p["r_hip"] - p["r_knee"]) + np.linalg.norm(p["r_knee"] - p["r_ankle"])
    leg = max((leg_l + leg_r) / 2, 1e-6)
    torso = max(np.linalg.norm(sh - hip), 1e-6)

    ka_l = _angle(p["l_hip"], p["l_knee"], p["l_ankle"])
    ka_r = _angle(p["r_hip"], p["r_knee"], p["r_ankle"])
    kas = [a for a in (ka_l, ka_r) if np.isfinite(a)] or [180.0]

    # torso angle from vertical (image y is down, so "up" is -y)
    t = sh - hip
    torso_lean = float(np.degrees(np.arctan2(abs(t[0]), max(-t[1], 1e-6))))

    # racket arm: the wrist raised higher relative to its shoulder (ties -> further from body)
    def arm_score(side: str) -> float:
        w, s = p[f"{side}_wrist"], p[f"{side}_shoulder"]
        return (s[1] - w[1]) + 0.3 * abs(w[0] - s[0])

    side = "l" if arm_score("l") >= arm_score("r") else "r"
    wrist = p[f"{side}_wrist"]
    racket_side_img = "left" if wrist[0] < sh[0] else "right"

    return {
        "knee_angle": float(np.mean(kas)),
        "min_knee_angle": float(np.min(kas)),
        "stance_width": float(abs(p["l_ankle"][0] - p["r_ankle"][0]) / leg),
        "crouch": float((ank[1] - hip[1]) / leg),
        "torso_lean": torso_lean,
        "lateral_lean": float((sh[0] - ank[0]) / leg),
        "racket_height": float((sh[1] - wrist[1]) / torso),
        "arm_spread": float(abs(p["l_wrist"][0] - p["r_wrist"][0]) / torso),
        "racket_side": racket_side_img,
    }


def stance_matrix(kps: np.ndarray) -> np.ndarray:
    """Vectorised stance features for (N, 12, 2) keypoints -> (N, len(STANCE_FEATURES))."""
    rows = [stance_features(k) for k in kps]
    return np.array([[r[f] for f in STANCE_FEATURES] for r in rows], dtype=float)


def readiness_score(f: dict[str, float]) -> float:
    """0..1 heuristic 'ready position' score (bent knees, wide base, racket up, balanced).

    Used for explanations and as a mild modifier of the advice; NOT learned from data.
    """
    knee = np.clip((175 - f["knee_angle"]) / 35, 0, 1)          # 140 deg or less -> fully bent
    width = np.clip((f["stance_width"] - 0.15) / 0.45, 0, 1)    # feet ~ shoulder width or wider
    racket = np.clip((f["racket_height"] + 0.6) / 0.9, 0, 1)    # wrist around chest height or higher
    balance = 1 - np.clip(abs(f["lateral_lean"]) / 0.35, 0, 1)  # centred over the feet
    return float(0.35 * knee + 0.25 * width + 0.2 * racket + 0.2 * balance)
