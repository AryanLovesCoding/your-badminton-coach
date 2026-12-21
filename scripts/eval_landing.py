"""How well can one frame predict where the shuttle lands? Monte-Carlo test with known ground truth.

Random incoming shots are simulated with the flight model, observed through the broadcast camera
at a random moment (with 2 px detection noise), and the landing is re-inferred from that single
pixel. Reports landing error, ellipse coverage and shot-type accuracy -> reports/landing_eval.json.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from badminton_advisor.config import REPORTS_DIR  # noqa: E402
from badminton_advisor.models.advisor import Advisor  # noqa: E402
from badminton_advisor.models.planner import Planner  # noqa: E402
from badminton_advisor.physics.flight import infer_incoming, solve_to_target  # noqa: E402
from badminton_advisor.vision.camera import CourtCamera, PinholeCamera, homography_from_corners  # noqa: E402

TYPES = {"clear": ((0.6, 2.5), (11.0, 13.0)), "drop": ((0.6, 3.0), (7.2, 9.0)), "smash": ((0.6, 4.5), (9.0, 12.0)),
         "lift": ((4.6, 5.9), (11.0, 13.0)), "drive": ((2.0, 4.5), (9.0, 12.0)), "net_shot": ((5.0, 6.0), (7.0, 8.0))}


def main(n=48, seed=3):
    rng = np.random.default_rng(seed)
    planner = Planner(Advisor.load())
    cam = PinholeCamera()
    cc = CourtCamera(np.linalg.inv(homography_from_corners(cam.court_corners_px())), cam.w, cam.h)
    rows = []
    for i in range(n):
        shot = list(TYPES)[i % len(TYPES)]
        (by0, by1), (ly0, ly1) = TYPES[shot]
        b = (rng.uniform(1.2, 4.9), rng.uniform(by0, by1))
        land = (rng.uniform(0.8, 5.3), rng.uniform(ly0, ly1))
        a = (rng.uniform(1.5, 4.5), rng.uniform(9.5, 11.5))
        traj, t, lxy, lt = solve_to_target(b, land, shot)
        k = int(rng.uniform(0.15, 0.75) * (len(traj) - 1))
        px = cc.project(traj[k:k + 1])[0] + rng.normal(0, 2.0, 2)
        prior = planner.b_shot_prior(a, b)
        est = infer_incoming(cc, px, b, prior, aim_density=planner.aim_density)
        err = float(np.hypot(*(est.landing_mean - lxy)))
        d = est.landing_mean - lxy
        cov = est.landing_cov + np.eye(2) * 1e-4
        maha = float(np.sqrt(d @ np.linalg.solve(cov, d)))
        top = max(est.type_probs, key=est.type_probs.get)
        rows.append({"shot": shot, "err_m": err, "maha": maha, "type_ok": top == shot,
                     "t_err_s": abs(est.t_now - t[k])})
    err = np.array([r["err_m"] for r in rows])
    out = {
        "n": n,
        "median_landing_error_m": float(np.median(err)),
        "p75_landing_error_m": float(np.quantile(err, 0.75)),
        "within_1m": float(np.mean(err < 1.0)),
        "within_2sigma_ellipse": float(np.mean([r["maha"] < 2 for r in rows])),
        "shot_type_top1": float(np.mean([r["type_ok"] for r in rows])),
        "median_time_since_hit_error_s": float(np.median([r["t_err_s"] for r in rows])),
        "by_type_median_error_m": {s: float(np.median([r["err_m"] for r in rows if r["shot"] == s])) for s in TYPES},
    }
    print(json.dumps(out, indent=2))
    (REPORTS_DIR / "landing_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
