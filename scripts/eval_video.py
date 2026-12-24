"""Evaluate the video pipeline -> reports/video_eval.json (+ a markdown table on stdout).

    python scripts/eval_video.py shuttle      # shuttle tracking on the 10 held-out labelled TrackNetV3 clips
    python scripts/eval_video.py hits         # hit detection on the held-out clips (label-derived hits)
    python scripts/eval_video.py synthetic    # rendered phone / broadcast / doubles footage (exact ground truth)
    python scripts/eval_video.py match        # the stitched broadcast match (segmentation, scoreboard winners, speed)
    python scripts/eval_video.py long         # timing of the 60-minute loop
    python scripts/eval_video.py all

Each pipeline run uses the same two isolated processes as the web app (torch-only vision, then
LightGBM-only coach), so the numbers include the real overheads.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT_JSON = ROOT / "reports" / "video_eval.json"
TV = ROOT / "test_videos"
WORK = Path(os.environ.get("BSA_EVAL_DIR", "/tmp/rally-read-eval"))
TOL_HIT = 3 / 30.0


def run_pipeline(video: Path, out_dir: Path, preset="fast") -> dict:
    from badminton_advisor.app.video_worker import coach_entry, vision_entry

    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    coach_only = os.environ.get("BSA_EVAL_COACH_ONLY") == "1" and (out_dir / "tracks.pkl").exists()
    for f in ("error.json", "report.json") + (() if coach_only else ("tracks.pkl",)):
        (out_dir / f).unlink(missing_ok=True)
    t0 = time.time()
    if not coach_only:   # BSA_EVAL_COACH_ONLY=1 re-scores saved tracks (for coach-side changes; timings invalid)
        p = ctx.Process(target=vision_entry, args=(str(video), str(out_dir), preset, os.getpid(), None))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError((out_dir / "error.json").read_text())
    t1 = time.time()
    p = ctx.Process(target=coach_entry, args=(str(out_dir), os.getpid()))
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError((out_dir / "error.json").read_text())
    rep = json.loads((out_dir / "report.json").read_text())
    rep["_wall"] = {"vision_s": t1 - t0, "coach_s": time.time() - t1, "total_s": time.time() - t0}
    return rep


def match_events(pred, gt, tol):
    """Greedy one-to-one matching of event times. Returns list of (i_pred, j_gt)."""
    pairs = sorted(((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(p - g) <= tol))
    up, ug, out = set(), set(), []
    for _, i, j in pairs:
        if i in up or j in ug:
            continue
        up.add(i)
        ug.add(j)
        out.append((i, j))
    return out


def prf(n_match, n_pred, n_gt):
    p = n_match / n_pred if n_pred else 0.0
    r = n_match / n_gt if n_gt else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "n_pred": n_pred, "n_gt": n_gt}


def boundary_f1(pred_r, gt_r, tol=1.0):
    pb = [t for r in pred_r for t in (r["t0"], r["t1"])]
    gb = [t for r in gt_r for t in (r["t0"], r["t1"])]
    m = match_events(pb, gb, tol)
    return prf(len(m), len(pb), len(gb))


def label_hits(lab, fps=30.0):
    """Hits from the ground-truth shuttle labels: sharp changes of the labelled image trajectory
    (direction change > 60 deg over +-5 frames, or a >3x speed jump), non-max suppressed within 10 frames."""
    n = int(lab["Frame"].max()) + 1
    P = np.full((n, 2), np.nan)
    vis = lab[lab["Ball"] == 1]
    P[vis["Frame"].to_numpy()] = np.column_stack([vis["x"] * 1280, vis["y"] * 720])
    ok = np.isfinite(P[:, 0])
    idx = np.arange(n)
    for d in (0, 1):
        P[~ok, d] = np.interp(idx[~ok], idx[ok], P[ok, d]) if ok.sum() > 2 else np.nan
    # do not bridge long gaps
    gap = np.zeros(n, bool)
    run = 0
    for i in range(n):
        run = run + 1 if not ok[i] else 0
        gap[i] = run > 4
    P[gap] = np.nan
    cand = []
    for f in range(5, n - 5):
        u, v = P[f] - P[f - 5], P[f + 5] - P[f]
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
            continue
        su, sv = np.hypot(*u), np.hypot(*v)
        if min(su, sv) < 8 and not (sv > 25 and su < 8):
            continue
        ang = np.degrees(np.arccos(np.clip(np.dot(u, v) / max(1e-6, su * sv), -1, 1)))
        score = ang if ang > 60 else (60 if (sv > 3 * max(su, 1) and sv > 25) else 0)
        if score > 0:
            cand.append((f, score))
    hits = []
    for f, s in sorted(cand, key=lambda c: -c[1]):
        if all(abs(f - h) > 10 for h in hits):
            hits.append(f)
    return sorted(h / fps for h in hits)


# ------------------------------------------------------------------ stages
def eval_shuttle(fps_list=(8.0, 10.0, 15.0)):
    from badminton_advisor.data.tracknet import clips
    from badminton_advisor.video.io import probe, read_range
    from badminton_advisor.video.shuttle_track import ShuttleFrameDetector, clean_track, gray_half, viterbi_track
    from badminton_advisor.vision.court_detect import detect_court

    out = {}
    for fps in fps_list:
        tp = fn = fp = 0
        t_det = 0.0
        n = 0
        for v, lab in clips("test"):
            info = probe(v)
            F = list(read_range(info, 0, info.duration, fps))
            times = np.array([t for t, _ in F])
            frames = [f for _, f in F]
            court = detect_court(frames[0])
            det = ShuttleFrameDetector(frames[0].shape[1])
            det.set_roi(court["corners"], frames[0].shape)
            G = [gray_half(f) for f in frames]
            cands = [[]]
            last = []
            t0 = time.time()
            for i in range(1, len(frames) - 1):
                pred = None
                if len(last) >= 2 and last[-1][0] == i - 1:
                    (i1, x1, y1), (i0, x0, y0) = last[-1], last[-2]
                    pred = (x1 + (x1 - x0) / (i1 - i0), y1 + (y1 - y0) / (i1 - i0))
                c = det.detect(frames[i], G[i - 1], G[i], G[i + 1], pred)
                cands.append(c)
                if c:
                    last.append((i, c[0][0], c[0][1]))
            cands.append([])
            t_det += time.time() - t0
            n += len(frames) - 2
            diag = float(np.hypot(*frames[0].shape[:2]))
            xy, obs, _ = clean_track(times, viterbi_track(times, cands, diag), diag)
            for i, t in enumerate(times):
                fi = int(round(t * 30))
                if fi >= len(lab):
                    continue
                r = lab.iloc[fi]
                gt = (r.x * 1280, r.y * 720) if r.Ball == 1 else None
                p = xy[i] if obs[i] else None
                if gt is not None:
                    if p is not None and np.hypot(p[0] - gt[0], p[1] - gt[1]) <= 10:
                        tp += 1
                    else:
                        fn += 1
                        if p is not None:
                            fp += 1
                elif p is not None:
                    fp += 1
        out[f"{fps:g}fps"] = {"recall": round(tp / (tp + fn), 3), "precision": round(tp / max(1, tp + fp), 3),
                              "ms_per_frame": round(1000 * t_det / n, 1), "frames": n, "tolerance_px": 10}
        print("shuttle", fps, out[f"{fps:g}fps"])
    return out


def eval_hits(preset="fast"):
    from badminton_advisor.data.tracknet import clips

    allp, allg, nm, side_ok = 0, 0, 0, 0
    nm6 = 0
    per = []
    import pickle

    from badminton_advisor.video.hits import racket_zone_distance

    dropped = 0
    for v, lab in clips("test"):
        cand = label_hits(lab)
        rep = run_pipeline(v, WORK / "hits" / v.stem, preset)
        # keep label corners that happen at a player's racket (the apex of a clear is also a sharp
        # corner in the image); player boxes come from the pipeline's YOLO tracks
        tr = pickle.loads((WORK / "hits" / v.stem / "tracks.pkl").read_bytes())
        gt = []
        for t in cand:
            fi = int(round(t * 30))
            r = lab.iloc[min(fi, len(lab) - 1)]
            px = (r.x * 1280, r.y * 720)
            ok = None
            for ra in tr["rallies"]:
                tt = ra["times"]
                if tt[0] - 0.2 <= t <= tt[-1] + 0.2:
                    i = int(np.argmin(np.abs(tt - t)))
                    ok = any(racket_zone_distance(px, p["bbox"][i], p["wrist"][i]) <= 0.5 for p in ra["players"])
            if ok:
                gt.append(t)
            else:
                dropped += 1
        pred = [s["t"] for r in rep["rallies"] for s in r["shots"]]
        m = match_events(pred, gt, TOL_HIT)
        m6 = match_events(pred, gt, 2 * TOL_HIT)
        allp += len(pred)
        allg += len(gt)
        nm += len(m)
        nm6 += len(m6)
        per.append({"clip": v.name, "gt": len(gt), "pred": len(pred), "matched_3f": len(m), "matched_6f": len(m6)})
        print("hits", v.name, len(gt), len(pred), len(m), len(m6))
    return {"tolerance_3_frames": prf(nm, allp, allg), "tolerance_6_frames": prf(nm6, allp, allg), "per_clip": per,
            "label_corners_dropped": dropped,
            "gt": "semi-automatic: sharp corners of the hand-labelled TrackNetV3 shuttle trajectory that occur at a "
                  "YOLO-detected player's racket zone (corners at the apex of high shots are dropped)"}


def eval_synthetic(preset="fast"):
    res = {}
    for name in ("synthetic_phone_match", "synthetic_broadcast_match", "synthetic_doubles"):
        vid = TV / f"{name}.mp4"
        if not vid.exists():
            print("missing", vid)
            continue
        gt = json.loads(vid.with_suffix(".json").read_text())
        rep = run_pipeline(vid, WORK / (name if preset == "fast" else f"{name}_{preset}"), preset)
        R = rep["rallies"]
        seg = boundary_f1(R, gt["rallies"])
        seg2 = boundary_f1(R, gt["rallies"], 2.0)
        # pair rallies by overlap
        pairs = []
        for g in gt["rallies"]:
            best = max(R, key=lambda r: min(r["t1"], g["t1"]) - max(r["t0"], g["t0"]), default=None)
            if best is not None and min(best["t1"], g["t1"]) - max(best["t0"], g["t0"]) > 0:
                pairs.append((g, best))
        hp = hg = hm = side = typ = typ_n = 0
        win_ok = win_n = unclear = 0
        conf = {}
        for g, r in pairs:
            gh = [h["t"] for h in g["hits"]]
            ph = [s["t"] for s in r["shots"]]
            m = match_events(ph, gh, TOL_HIT)
            hp += len(ph)
            hg += len(gh)
            hm += len(m)
            for i, j in m:
                side += r["shots"][i]["side"] == g["hits"][j]["side"]
                if g["hits"][j]["type"] != "serve" and r["shots"][i].get("stroke") not in (None, "unknown"):
                    typ_n += 1
                    ok = r["shots"][i]["stroke"] == g["hits"][j]["type"]
                    typ += ok
                    key = f"{g['hits'][j]['type']}->{r['shots'][i]['stroke']}"
                    conf[key] = conf.get(key, 0) + 1
            w = r["outcome"].get("winner")
            if w is None:
                unclear += 1
            else:
                win_n += 1
                win_ok += w == g["winner"]
        hm6 = sum(len(match_events([s["t"] for s in r["shots"]], [h["t"] for h in g["hits"]], 2 * TOL_HIT)) for g, r in pairs)
        res[name] = {
            "rallies_gt": len(gt["rallies"]), "rallies_found": len(R), "boundary_f1_1s": seg, "boundary_f1_2s": seg2,
            "video_type": rep["video_type"]["kind"], "mode": rep["mode"],
            "hits_3_frames": prf(hm, hp, hg), "hits_6_frames": prf(hm6, hp, hg),
            "hitter_side_accuracy": round(side / hm, 3) if hm else None,
            "stroke_accuracy": round(typ / typ_n, 3) if typ_n else None, "stroke_n": typ_n,
            "stroke_confusions": dict(sorted(conf.items(), key=lambda kv: -kv[1])[:12]),
            "winner_accuracy_called": round(win_ok / win_n, 3) if win_n else None, "winner_called": win_n, "winner_unclear": unclear,
            "seconds": round(rep["_wall"]["total_s"], 1), "video_s": gt["duration"],
        }
        print(name, json.dumps(res[name], indent=1))
    return res


def eval_match(preset="fast", name="broadcast_match"):
    vid = TV / f"{name}.mp4"
    gt = json.loads(vid.with_suffix(".json").read_text())
    rep = run_pipeline(vid, WORK / f"{name}_{preset}", preset)
    R = rep["rallies"]
    seg = boundary_f1(R, gt["rallies"])
    seg2 = boundary_f1(R, gt["rallies"], 2.0)
    win_ok = win_n = 0
    row_ok = row_n = 0
    src = {}
    for g in gt["rallies"]:
        best = max(R, key=lambda r: min(r["t1"], g["t1"]) - max(r["t0"], g["t0"]), default=None)
        if best is None or min(best["t1"], g["t1"]) - max(best["t0"], g["t0"]) <= 0:
            continue
        w = best["outcome"].get("winner")
        s = best["outcome"].get("source", "physics")
        src[s] = src.get(s, 0) + 1
        if w is not None and s == "scoreboard":
            win_n += 1
            win_ok += w == g["winner"]
        # which scoreboard row scored (independent of the row -> near/far mapping)
        if "score_after" in g and (best.get("score") or {}).get("winner_row") is not None:
            true_row = int(np.argmax(np.array(g["score_after"]) - np.array(g["score_before"])))
            row_n += 1
            row_ok += best["score"]["winner_row"] == true_row
    tm = rep["timings"]
    vid_s = rep["video"]["duration"]
    out = {
        "video_min": round(vid_s / 60, 2), "rallies_gt": len(gt["rallies"]), "rallies_found": len(R), "boundary_f1_1s": seg, "boundary_f1_2s": seg2,
        "rally_recall_overlap": round(sum(1 for g in gt["rallies"] if any(min(r["t1"], g["t1"]) - max(r["t0"], g["t0"]) > 0 for r in R)) / len(gt["rallies"]), 3),
        "video_type": rep["video_type"]["kind"],
        "scoreboard_winner_accuracy": round(win_ok / win_n, 3) if win_n else None, "scoreboard_winner_n": win_n,
        "scoreboard_row_accuracy": round(row_ok / row_n, 3) if row_n else None, "scoreboard_row_n": row_n,
        "winner_sources": src,
        "timings": {k: round(v, 2) if isinstance(v, float) else v for k, v in tm.items()},
        "wall_s": round(rep["_wall"]["total_s"], 1),
        "x_realtime": round(vid_s / rep["_wall"]["total_s"], 2),
        "extrapolated_60min_s": round(rep["_wall"]["total_s"] * 3600 / vid_s, 0),
        "scan_fps": round(tm["scan_frames"] / max(1e-6, tm["scan_s"]), 1),
        "track_fps": round(tm["track_frames"] / max(1e-6, tm["track_s"]), 1),
        "preset": preset, "cpu_count": os.cpu_count(),
    }
    print(name, json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["shuttle", "hits", "synthetic", "match", "long", "all"])
    ap.add_argument("--preset", default="fast")
    a = ap.parse_args()
    res = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    if a.what in ("shuttle", "all"):
        res["shuttle_tracking"] = eval_shuttle()
    if a.what in ("hits", "all"):
        res["hits_real"] = eval_hits(a.preset)
    if a.what in ("synthetic", "all"):
        res["synthetic" if a.preset == "fast" else f"synthetic_{a.preset}"] = eval_synthetic(a.preset)
    if a.what in ("match", "all"):
        res.setdefault("broadcast_match", {})[a.preset] = eval_match(a.preset)
    if a.what in ("long", "all"):
        res.setdefault("long_match", {})[a.preset] = eval_match(a.preset, "broadcast_match_60min")
    res["generated"] = time.strftime("%Y-%m-%d %H:%M")
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
