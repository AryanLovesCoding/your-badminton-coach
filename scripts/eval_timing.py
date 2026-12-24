"""Hit-timing accuracy on the real labelled TrackNetV3 test clips -> reports/timing_eval.json.

    python scripts/eval_timing.py                 # fast preset, all 10 held-out clips
    python scripts/eval_timing.py --preset detailed
    python scripts/eval_timing.py --reuse         # re-score saved tracks (after a coach-side change)

Ground truth: sharp corners of the hand-labelled shuttle trajectory (30 fps labels) that happen at a
YOLO-detected player's racket zone, each refined to the frame where the direction change is largest
(scripts/eval_video.py `label_hits`, then a +-3 frame refinement). Predicted hits come from the same
code path as the app (vision stage in a torch-only child process, then `coach.analyse_singles_rally`).
Reports the signed offset predicted - true for every matched hit (|offset| <= 0.5 s): median, 90th
percentile of |offset| and the bias (median signed offset; negative = early, positive = late).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT_JSON = ROOT / "reports" / "timing_eval.json"
WORK = Path(os.environ.get("BSA_EVAL_DIR", "/tmp/rally-read-eval")) / "timing"
MATCH_TOL = 0.5


def _vision(video, out_dir, preset):
    from badminton_advisor.app.video_worker import vision_entry

    vision_entry(video, out_dir, preset, os.getppid(), None)


def run_vision(video: Path, out_dir: Path, preset: str, reuse: bool) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tp = out_dir / "tracks.pkl"
    if not (reuse and tp.exists()):
        tp.unlink(missing_ok=True)
        p = mp.get_context("spawn").Process(target=_vision, args=(str(video), str(out_dir), preset))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError((out_dir / "error.json").read_text())
    return pickle.loads(tp.read_bytes())


def label_track(lab, n=None):
    n = n or int(lab["Frame"].max()) + 1
    P = np.full((n, 2), np.nan)
    vis = lab[lab["Ball"] == 1]
    P[vis["Frame"].to_numpy()] = np.column_stack([vis["x"] * 1280, vis["y"] * 720])
    return P


def refine_gt(P, f, w=3, search=3):
    """Frame of the largest direction change near f (labels are per frame, 30 fps)."""
    best, bf = -1.0, f
    for g in range(f - search, f + search + 1):
        if g - w < 0 or g + w >= len(P):
            continue
        u, v = P[g] - P[g - w], P[g + w] - P[g]
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
            continue
        su, sv = np.hypot(*u), np.hypot(*v)
        if su < 1e-6 or sv < 1e-6:
            continue
        ang = np.degrees(np.arccos(np.clip(np.dot(u, v) / (su * sv), -1, 1)))
        # a speed jump also marks a hit (smash from a slow incoming shuttle)
        score = ang + 30.0 * abs(np.log(max(sv, 1) / max(su, 1)))
        if score > best:
            best, bf = score, g
    return bf


def gt_hits(lab, tracks, fps=30.0):
    from eval_video import label_hits

    from badminton_advisor.video.hits import racket_zone_distance

    P = label_track(lab)
    out = []
    for t in label_hits(lab, fps):
        f = refine_gt(P, int(round(t * fps)))
        px = P[f] if np.all(np.isfinite(P[f])) else None
        if px is None:
            continue
        ok = False
        for ra in tracks["rallies"]:
            tt = ra["times"]
            if tt[0] - 0.2 <= f / fps <= tt[-1] + 0.2:
                i = int(np.argmin(np.abs(tt - f / fps)))
                ok = any(racket_zone_distance(px, p["bbox"][i], p["wrist"][i]) <= 0.5 for p in ra["players"])
        if ok:
            out.append(f / fps)
    return out


def predicted_hits(tracks) -> list[float]:
    from badminton_advisor.video.coach import analyse_singles_rally

    out = []
    for r in tracks["rallies"]:
        try:
            ra = analyse_singles_rally(r, None)
        except Exception as e:  # noqa: BLE001
            print("rally failed", e)
            continue
        out += [s["t"] for s in ra["shots"]]
    return out


def match(pred, gt, tol=MATCH_TOL):
    pairs = sorted(((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(p - g) <= tol))
    up, ug, out = set(), set(), []
    for _, i, j in pairs:
        if i in up or j in ug:
            continue
        up.add(i)
        ug.add(j)
        out.append((i, j))
    return out


def summarise(offsets, n_pred, n_gt):
    o = np.asarray(offsets, float)
    if len(o) == 0:
        return {"n_matched": 0}
    a = np.abs(o)
    return {"n_matched": int(len(o)), "n_pred": n_pred, "n_gt": n_gt,
            "median_abs_s": round(float(np.median(a)), 3), "p90_abs_s": round(float(np.percentile(a, 90)), 3),
            "bias_median_s": round(float(np.median(o)), 3), "bias_mean_s": round(float(np.mean(o)), 3),
            "within_0.1s": round(float(np.mean(a <= 0.1)), 3), "within_0.2s": round(float(np.mean(a <= 0.2)), 3),
            "recall_0.2s": round(float(np.sum(a <= 0.2)) / max(1, n_gt), 3),
            "precision_0.2s": round(float(np.sum(a <= 0.2)) / max(1, n_pred), 3)}


def main():
    from badminton_advisor.data.tracknet import clips

    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--reuse", action="store_true", help="re-score saved tracks.pkl files")
    ap.add_argument("--label", default="after", help="key under which to store the result")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    offs, n_pred, n_gt, per = [], 0, 0, []
    t0 = time.time()
    for v, lab in clips(a.split):
        tr = run_vision(v, WORK / a.preset / v.stem, a.preset, a.reuse)
        gt = gt_hits(lab, tr)
        pred = predicted_hits(tr)
        m = match(pred, gt)
        o = [pred[i] - gt[j] for i, j in m]
        offs += o
        n_pred += len(pred)
        n_gt += len(gt)
        per.append({"clip": v.name, "gt": len(gt), "pred": len(pred), "matched": len(m),
                    "median_signed_s": round(float(np.median(o)), 3) if o else None})
        print(v.name, per[-1])
    res = summarise(offs, n_pred, n_gt)
    res.update(per_clip=per, preset=a.preset, split=a.split, seconds=round(time.time() - t0, 1),
               offsets_s=[round(x, 3) for x in offs])
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_clip", "offsets_s")}, indent=1))
    allr = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    allr.setdefault(a.preset, {})[a.label] = res
    allr["gt"] = ("label corners (direction change > 60 deg or a 3x speed jump in the 30 fps hand labels) at a "
                  "YOLO-detected racket zone, refined to the frame of largest direction change")
    OUT_JSON.write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main()
