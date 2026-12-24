"""Rendered stick poses (COCO-17 keypoints) of a seated line judge, for the signal classifier tests."""
from __future__ import annotations

import numpy as np


def _arm(shoulder, ang_from_up_deg, side_sign, upper=0.30, fore=0.28, elbow_bend=0.0):
    """Shoulder -> elbow -> wrist in a person frame (x right of the image, y up). side_sign -1 = image left."""
    a = np.radians(ang_from_up_deg)
    d = np.array([side_sign * np.sin(a), np.cos(a)])
    e = shoulder + upper * d
    b = np.radians(elbow_bend) * -side_sign
    rot = np.array([[np.cos(b), -np.sin(b)], [np.sin(b), np.cos(b)]])
    w = e + fore * (rot @ d)
    return e, w


def judge_pose(signal: str, scale=60.0, centre=(400.0, 300.0), tilt_deg=0.0, noise=0.0, seed=0,
               facing="camera") -> np.ndarray:
    """(17, 3) keypoints in image px. signal: 'out' | 'in' | 'unsighted' | 'rest' | 'clap' | 'one_arm_out'.
    facing='camera': the person's right is on the image left; 'away': on the image right."""
    rng = np.random.default_rng(seed)
    s = 1 if facing == "away" else -1           # image direction of the person's right side
    K = np.zeros((17, 2))
    hip_c = np.array([0.0, 0.0])
    sh_c = np.array([0.0, 0.5])
    half = 0.2
    R_sh, L_sh = sh_c + [s * half, 0], sh_c - [s * half, 0]
    K[5], K[6] = L_sh, R_sh
    K[11], K[12] = hip_c - [s * 0.15, 0], hip_c + [s * 0.15, 0]
    K[0] = sh_c + [0, 0.22]
    K[1], K[2] = K[0] + [-s * 0.04, 0.03], K[0] + [s * 0.04, 0.03]
    K[3], K[4] = K[0] + [-s * 0.09, 0.0], K[0] + [s * 0.09, 0.0]
    # seated: knees forward (in 2-D roughly level with the hips, a little out), ankles below the knees
    K[13], K[14] = K[11] + [-s * 0.05, -0.05], K[12] + [s * 0.05, -0.05]
    K[15], K[16] = K[13] + [0, -0.42], K[14] + [0, -0.42]
    if signal == "out":
        (K[7], K[9]), (K[8], K[10]) = _arm(L_sh, 90, -s), _arm(R_sh, 90, s)
    elif signal == "one_arm_out":
        (K[7], K[9]), (K[8], K[10]) = _arm(L_sh, 90, -s), _arm(R_sh, 168, s, elbow_bend=60)
    elif signal == "in":
        (K[7], K[9]) = _arm(L_sh, 172, -s, elbow_bend=70)
        (K[8], K[10]) = _arm(R_sh, 152, s)
    elif signal == "unsighted":
        for i_el, i_wr, sh, sg in ((7, 9, L_sh, -s), (8, 10, R_sh, s)):
            K[i_el] = sh + [sg * 0.14, -0.22]
            K[i_wr] = K[1 if i_wr == 9 else 2] + [sg * 0.02, -0.02]
    elif signal == "clap":
        for i_el, i_wr, sh, sg in ((7, 9, L_sh, -s), (8, 10, R_sh, s)):
            K[i_el] = sh + [sg * 0.12, -0.26]
            K[i_wr] = sh_c + [sg * 0.02, -0.18]
    else:   # rest: hands on the thighs, elbows bent
        for i_el, i_wr, sh, sg in ((7, 9, L_sh, -s), (8, 10, R_sh, s)):
            K[i_el] = sh + [sg * 0.05, -0.28]
            K[i_wr] = K[11 if i_wr == 9 else 12] + [-sg * 0.0, 0.02] + [sg * 0.08, -0.04]
    t = np.radians(tilt_deg)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    P = (K @ rot.T) * scale
    P[:, 1] *= -1                                   # image y points down
    P += np.asarray(centre)
    P += rng.normal(0, noise * scale, P.shape)
    return np.column_stack([P, np.full(17, 0.9)])
