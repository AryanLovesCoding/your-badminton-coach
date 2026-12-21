"""Render the bundled synthetic demo frames (broadcast view, shuttle mid-air, known ground truth)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from badminton_advisor.config import ASSETS_DIR  # noqa: E402
from badminton_advisor.physics.flight import solve_to_target  # noqa: E402
from badminton_advisor.vision.synthetic import PlayerSpec, render_frame  # noqa: E402

A_KIT = dict(shirt=(170, 90, 30), shorts=(25, 25, 25))
B_KIT = dict(shirt=(40, 40, 200), shorts=(240, 240, 240))

SCENES = {
    # B (far) has just played a clear to A's backhand corner; the shuttle is near its apex
    "sample_frame": dict(a=PlayerSpec(x=3.3, y=10.6, facing=-1, knee_bend=0.5, racket_up=0.8, **A_KIT),
                         b=PlayerSpec(x=3.6, y=2.2, facing=1, knee_bend=0.3, stance_width=0.4, racket_up=0.9, **B_KIT),
                         shot="clear", landing=(1.3, 12.7), t=0.55),
    # B dropped from the rear court; A at mid-court must rush forward
    "sample_frame_2": dict(a=PlayerSpec(x=2.8, y=10.2, facing=-1, knee_bend=0.7, stance_width=0.7, racket_up=0.6, **A_KIT),
                           b=PlayerSpec(x=2.0, y=1.4, facing=1, knee_bend=0.4, racket_up=1.0, **B_KIT),
                           shot="drop", landing=(4.2, 8.3), t=0.45),
    # B smashed down the line from mid-court; A defends
    "sample_frame_3": dict(a=PlayerSpec(x=3.4, y=10.8, facing=-1, knee_bend=0.9, stance_width=0.8, racket_up=0.3, **A_KIT),
                           b=PlayerSpec(x=4.3, y=3.6, facing=1, knee_bend=0.2, stance_width=0.35, racket_up=1.0, lean=0.1, **B_KIT),
                           shot="smash", landing=(4.8, 11.4), t=0.12),
}

if __name__ == "__main__":
    ASSETS_DIR.mkdir(exist_ok=True)
    for name, sc in SCENES.items():
        b = sc["b"]
        traj, t, land, lt = solve_to_target((b.x, b.y), sc["landing"], sc["shot"])
        k = int(round(sc["t"] / (t[1] - t[0])))
        xyz = traj[k]
        direction = traj[k + 1] - traj[k]
        img, gt = render_frame(sc["a"], b, seed=7, shuttle=(xyz, direction))
        gt.update({"incoming_shot": sc["shot"], "landing": list(map(float, land)), "t_since_hit": sc["t"],
                   "time_to_land": float(lt - sc["t"])})
        cv2.imwrite(str(ASSETS_DIR / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (ASSETS_DIR / f"{name}_gt.json").write_text(json.dumps(gt, indent=1))
        print(f"wrote assets/{name}.jpg  shuttle at {np.round(xyz, 2)} -> lands {np.round(land, 2)}")
