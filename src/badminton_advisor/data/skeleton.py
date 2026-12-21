"""Professional player skeletons (OpenPose, broadcast view) from CoachAI-Projects.

Two 2018 women's singles finals (All England 18ENG, Indonesia Open 18IND), per-frame 2-D poses
of the top (far-side) and bottom (near-side) players. We use them as the reference
distribution of *professional* stances for the skill-level model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.stance import MPI15_TO_JOINTS
from .download import skeleton_files


def _load_one(path, n_joints: int) -> np.ndarray:
    df = pd.read_csv(path, on_bad_lines="skip")
    cols = [c for j in range(1, n_joints + 1) for c in (f"x{j}", f"y{j}")]
    if not set(cols).issubset(df.columns):
        return np.zeros((0, 12, 2))
    arr = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    arr = arr.reshape(-1, n_joints, 2)
    # pad 14-joint files to the 15-joint MPI layout (chest missing - unused)
    if n_joints == 14:
        arr = np.concatenate([arr, np.zeros((len(arr), 1, 2))], axis=1)
    sub = arr[:, MPI15_TO_JOINTS, :]
    ok = np.isfinite(sub).all(axis=(1, 2)) & (sub > 0).all(axis=(1, 2))
    return sub[ok]


def load_pro_keypoints(stride: int = 1, sources: tuple[str, ...] = ("18ENG_top", "18ENG_bottom")) -> dict[str, np.ndarray]:
    """Return {source_name: (N, 12, 2) keypoints in image pixels}.

    By default only the 2018 All England final is used: the 18IND skeletons are heavily
    quantised (many zero-width stances), which would distort the reference distribution.
    """
    files = skeleton_files()
    out = {}
    for name, path in files.items():
        if name not in sources or not path.exists():
            continue
        n = 15 if name.startswith("18ENG") else 14
        kp = _load_one(path, n)[::stride]
        # drop degenerate skeletons (collapsed limbs / implausible proportions)
        leg = np.linalg.norm(kp[:, 6] - kp[:, 10], axis=1)
        torso = np.linalg.norm((kp[:, 0] + kp[:, 1]) / 2 - (kp[:, 6] + kp[:, 7]) / 2, axis=1)
        good = (leg > 15) & (torso > 10) & (leg / np.maximum(torso, 1e-6) < 4) & (leg / np.maximum(torso, 1e-6) > 0.8)
        out[name] = kp[good]
    return out
