"""End-to-end check of the photo pipeline on REAL broadcast frames and on non-badminton images.

    python scripts/eval_real_frames.py [--negatives DIR] [--overlays]

Real frames: data/real_frames/*.jpg (export with scripts/fetch_real_frames.py); each has a JSON
with the labelled shuttle pixel. Negatives: any folder of non-badminton images (the script also
generates some from scikit-image's sample photos).
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from badminton_advisor.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402
from badminton_advisor.court import court_lines  # noqa: E402
from badminton_advisor.data.tracknet import REAL_FRAMES_DIR  # noqa: E402
from badminton_advisor.models.advisor import Advisor  # noqa: E402
from badminton_advisor.models.planner import Planner  # noqa: E402
from badminton_advisor.vision.camera import apply_h  # noqa: E402
from badminton_advisor.app.vision_worker import run_vision as analyze_image  # noqa: E402


def negatives(extra: Path | None) -> list[tuple[str, np.ndarray]]:
    out = []
    try:
        import skimage.data as d

        for n in ["astronaut", "coffee", "chelsea", "rocket", "camera", "hubble_deep_field", "immunohistochemistry", "retina", "cat"]:
            im = getattr(d, n)()
            im = im if im.ndim == 3 else np.stack([im] * 3, -1)
            out.append((f"skimage:{n}", cv2.cvtColor(im[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR)))
    except Exception as e:  # noqa: BLE001
        print("skimage samples unavailable:", e)
    im = np.full((720, 1280, 3), 255, np.uint8)
    for i in range(18):
        cv2.putText(im, f"Lorem ipsum dolor sit amet, consectetur adipiscing elit {i}", (40, 40 + i * 38), 0, 1, (20, 20, 20), 2)
    out.append(("generated:text_screenshot", im))
    g = np.zeros((720, 1280, 3), np.uint8)
    g[:] = (40, 150, 60)
    out.append(("generated:plain_green", g))
    # the mat colour is estimated from the image now, so also try other plain colours and an empty court
    for name, bgr in (("plain_red", (40, 40, 200)), ("plain_blue", (190, 90, 30))):
        g = np.zeros((720, 1280, 3), np.uint8)
        g[:] = bgr
        out.append((f"generated:{name}", g))
    try:
        from badminton_advisor.vision.synthetic import PlayerSpec, render_frame

        off = PlayerSpec(x=3.0, y=-40.0)
        empty, _ = render_frame(off, PlayerSpec(x=4.0, y=-45.0), seed=3)
        out.append(("generated:empty_court", empty))
        hsv = cv2.cvtColor(empty, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(int) + 120) % 180
        out.append(("generated:empty_court_orange", cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)))
    except Exception as e:  # noqa: BLE001
        print("empty court render failed:", e)
    if extra and extra.exists():
        out += [(f"file:{p.name}", cv2.imread(str(p))) for p in sorted(extra.glob("*.jpg"))]
    return out


def overlay(img, v, plan, path):
    vis = img.copy()
    if v["homography"]:
        Hinv = np.linalg.inv(np.array(v["homography"]))
        for a, b in court_lines():
            q = apply_h(Hinv, [a, b]).astype(int)
            cv2.line(vis, tuple(q[0]), tuple(q[1]), (0, 255, 255), 2)
    for n, col in (("A", (255, 180, 60)), ("B", (80, 80, 255))):
        p = v["players"].get(n)
        if p:
            x1, y1, x2, y2 = map(int, p["bbox"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, n, (x1, y1 - 6), 0, 0.9, col, 2)
    s = v.get("shuttle") or {}
    if s.get("px"):
        cv2.circle(vis, tuple(map(int, s["px"])), 12, (0, 255, 0), 2)
    msg = v["gate"]["message"] if not plan else plan["verdict"]["headline"]
    cv2.putText(vis, msg[:70], (20, 700), 0, 0.9, (255, 255, 255), 3)
    cv2.imwrite(str(path), vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--negatives", type=Path, default=None)
    ap.add_argument("--overlays", action="store_true")
    a = ap.parse_args()
    planner = Planner(Advisor.load())
    odir = FIGURES_DIR / "real_overlays"
    if a.overlays:
        odir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(REAL_FRAMES_DIR.glob("*.jpg")):
        img = cv2.imread(str(p))
        lab = json.loads(p.with_suffix(".json").read_text())
        t0 = time.time()
        v = analyze_image(img)
        cam = v.pop("_cam")
        plan = None
        if v["gate"]["is_rally"]:
            plan = planner.plan_from_vision(v, cam)
        dt = time.time() - t0
        sp = (v.get("shuttle") or {}).get("px")
        err = None if sp is None else float(np.hypot(sp[0] - lab["shuttle_px"][0], sp[1] - lab["shuttle_px"][1]))
        rows.append({"frame": p.name, "accepted": v["gate"]["is_rally"], "court_fit": v["court_fit"],
                     "players": v["gate"]["checks"]["players_on_court"], "shuttle_err_px": err,
                     "shuttle_method": (v.get("shuttle") or {}).get("method"),
                     "verdict": plan["verdict"]["headline"] if plan else v["gate"]["reasons"],
                     "incoming": plan["incoming"]["type"] if plan else None,
                     "evidence": plan["incoming"]["evidence"] if plan else None,
                     "recommended": plan["recommendation"]["shot"] if plan else None, "seconds": round(dt, 2)})
        if a.overlays:
            overlay(img, v, plan, odir / p.name)
        print(rows[-1]["frame"], rows[-1]["accepted"], err and round(err, 1), rows[-1]["verdict"], f"{dt:.1f}s")
    neg = []
    for name, img in negatives(a.negatives):
        v = analyze_image(img)
        v.pop("_cam")
        neg.append({"image": name, "accepted": v["gate"]["is_rally"], "reasons": v["gate"]["reasons"]})
        print(name, "ACCEPTED" if v["gate"]["is_rally"] else "rejected", v["gate"]["reasons"])
    n = len(rows)
    errs = [r["shuttle_err_px"] for r in rows if r["shuttle_err_px"] is not None]
    summary = {
        "real_frames": n,
        "accepted_as_rally": sum(r["accepted"] for r in rows),
        "shuttle_found": len(errs),
        "shuttle_within_10px": sum(e <= 10 for e in errs),
        "shuttle_within_25px": sum(e <= 25 for e in errs),
        "verdicts": {k: sum(1 for r in rows if isinstance(r["verdict"], str) and r["verdict"].startswith(k))
                     for k in ("Hit", "Let it go", "You can't reach", "B's shot")},
        "recommended_shot_counts": {s: sum(1 for r in rows if r.get("recommended") == s) for s in
                                    sorted({r.get("recommended") for r in rows if r.get("recommended")})},
        "median_seconds": float(np.median([r["seconds"] for r in rows])) if rows else None,
        "negatives": len(neg),
        "negatives_rejected": sum(not r["accepted"] for r in neg),
    }
    print(json.dumps(summary, indent=2))
    (REPORTS_DIR / "real_frames_eval.json").write_text(json.dumps({"summary": summary, "frames": rows, "negatives": neg}, indent=2))


if __name__ == "__main__":
    main()
