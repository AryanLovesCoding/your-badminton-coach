"""Video vision stage: runs ONLY in the torch-only worker process (YOLO pose + ShuttleNet).

    video -> pass 1 (scan, segments, rally candidates) -> pass 2 per rally (court fit per segment,
    shuttle candidates + track, players at a lower rate, scoreboard readings) -> tracks.pkl

Never import lightgbm / the planner here (macOS OpenMP clash). The output is plain numpy/python
data consumed by video/coach.py in a LightGBM-only process.
"""
from __future__ import annotations

import logging
import os
import pickle
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .geometry import CourtGeom
from .io import VideoError, probe, read_range, scan_frames, work_scale
from .players import PlayerTracker, resample_track, select_people
from .score_ocr import read_scoreboard, vote
from .segment import SCAN_WIDTH, Scanner, classify_video, gameplay_segments, rally_candidates
from .shuttle_track import ShuttleFrameDetector, clean_track, gray_half, viterbi_track

log = logging.getLogger(__name__)

PRESETS = {
    # measured on a 2-core laptop CPU; see README "Video analysis > Speed"
    "fast": {"scan_fps": 2.0, "shuttle_fps": 8.0, "pose_every": 4, "pose_imgsz": 480},
    "detailed": {"scan_fps": 3.0, "shuttle_fps": 15.0, "pose_every": 3, "pose_imgsz": 640},
}
PAD_BEFORE = 1.3   # the serve is quiet (players stand still), so pass 1 tends to start late
PAD_AFTER = 0.8
CUT_DIFF = 18.0    # mean |difference| (0..255) of consecutive 96x54 grey frames at a camera cut (replay, close-up)


class Progress:
    """Writes progress via a callback: stage key, fraction 0..1 of the whole job, message."""

    STAGES = {"probe": "Checking the video", "scan": "Finding the rallies…", "track": "Tracking the shuttle…",
              "players": "Following the players…", "lines": "Calling the lines…", "coach": "Writing the coach's notes…"}

    def __init__(self, cb=None):
        self.cb = cb
        self.t0 = time.time()

    def __call__(self, stage, frac, extra=None):
        if self.cb:
            self.cb({"stage": stage, "label": self.STAGES.get(stage, stage), "progress": float(min(1, max(0, frac))),
                     "elapsed": time.time() - self.t0, **(extra or {})})


def _court_for_segment(info, seg, scale, templates, scan_size):
    """Full-resolution court fit for a gameplay segment (once per segment; the camera is static).
    Tries a few frames; falls back to the scan template scaled up."""
    from ..vision.court_detect import detect_court

    w = int(round(info.width * scale))
    best = None
    t_try = np.linspace(seg["t0"] + 0.3, min(seg["t1"] - 0.1, seg["t0"] + 6.0), 3)
    for t in t_try:
        for _, f in read_range(info, float(t), float(t) + 0.2, 5.0, w):
            r = detect_court(f)
            if r["corners"] is not None and (best is None or r["score"] > best[1]):
                best = (np.asarray(r["corners"]), r["score"], f.shape)
            break
        if best is not None and best[1] > 0.85:
            break
    if best is None and seg["template"] >= 0:
        tp = templates[seg["template"]]
        k = w / float(scan_size[0])
        h = int(round(info.height * scale))
        return CourtGeom(tp.corners_small * k, w, h), tp.score
    if best is None:
        return None, 0.0
    from .advice import normalise_corners

    return CourtGeom(normalise_corners(best[0]), best[2][1], best[2][0]), best[1]


VERIFY_MIN = 0.6     # share of the projected court lines on white pixels in a frame of the rally itself


def _verify_geom(info, geom, t: float) -> float:
    """How well a court fit matches the frame at time t (share of projected court lines on white)."""
    from ..vision.camera import COURT_CORNERS_M
    from ..vision.court_detect import _Scorer, white_line_mask

    for _, f in read_range(info, t, t + 0.2, 5.0, geom.w):
        H, _ = cv2.findHomography(COURT_CORNERS_M, geom.corners)
        if H is None:
            return 0.0
        return float(_Scorer(white_line_mask(f, None), None).score(H))
    return 0.0


def _yolo(det, img, x0, y0, imgsz):
    res = det.model(img, verbose=False, conf=0.1, imgsz=imgsz)[0]  # low threshold: the court filter removes the rest
    out = []
    if res.boxes is None:
        return out
    boxes = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()
    kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
    for i in range(len(boxes)):
        b = boxes[i] + [x0, y0, x0, y0]
        kp = None
        if kps is not None:
            kp = kps[i].copy()
            kp[:, 0] += x0
            kp[:, 1] += y0
        out.append((b.tolist(), float(scores[i]), kp))
    return out


def _far_crop(geom, frame):
    """Box around the far half of the court up to head/racket height (far players are small)."""
    from ..config import COURT_WIDTH, NET_Y

    pts = [[x, y, z] for x in (0.0, COURT_WIDTH) for y in (-0.8, NET_Y) for z in (0.0, 2.5)]
    uv = geom.project3d(np.array(pts))
    h, w = frame.shape[:2]
    x0, x1 = uv[:, 0].min(), uv[:, 0].max()
    y0, y1 = uv[:, 1].min(), uv[:, 1].max()
    mx, my = 0.12 * (x1 - x0), 0.1 * (y1 - y0)
    return int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(w, x1 + mx)), int(min(h, y1 + my))


def _pose(det, frame, geom, imgsz):
    """YOLO pose on the court region crop (players only live there). Returns [(bbox, score, kp)].
    If nobody is found on the far half, a second pass on an enlarged crop of the far half finds the
    (small) far player - this matters for phone footage from behind the baseline."""
    from ..config import NET_Y

    h, w = frame.shape[:2]
    c = geom.corners
    span = c[:, 1].max() - c[:, 1].min()
    x0 = int(max(0, c[:, 0].min() - 0.18 * (c[:, 0].max() - c[:, 0].min())))
    x1 = int(min(w, c[:, 0].max() + 0.18 * (c[:, 0].max() - c[:, 0].min())))
    y0 = int(max(0, c[:, 1].min() - 0.55 * span))
    y1 = int(min(h, c[:, 1].max() + 0.08 * span))
    crop = frame[y0:y1, x0:x1]
    if det.backend != "yolo-pose" or crop.size == 0:
        return [(p.bbox, p.score, p.keypoints) for p in det.detect(frame)]
    out = _yolo(det, crop, x0, y0, imgsz)

    def far_found(people):
        for b, _, _ in people:
            cx, cy = geom.to_court([[(b[0] + b[2]) / 2, b[3]]])[0]
            if -0.5 <= cx <= 6.6 and -1.0 <= cy < NET_Y:
                return True
        return False

    if not far_found(out):
        fx0, fy0, fx1, fy1 = _far_crop(geom, frame)
        if fx1 - fx0 > 32 and fy1 - fy0 > 32:
            extra = _yolo(det, frame[fy0:fy1, fx0:fx1], fx0, fy0, 480)
            # keep only people from the far half, avoiding duplicates of near-side detections
            for e in extra:
                if far_found([e]):
                    out.append(e)
    return out


def _read_scores(frames):
    rs = [read_scoreboard(f) for f in frames if f is not None]
    v = vote(rs)
    if v is None:
        return None
    games = [r["game"] for r in rs if r and r["scores"] == v]
    return {"scores": list(v), "game": int(np.bincount(games).argmax()) if games else 1}


# where line judges sit: behind each baseline in line with a sideline, and beside the court in line with a
# baseline (court metres: x range, y range). Broadcast courts put them 1.5-7 m off the court.
JUDGE_SEATS = [((-1.2, 2.1), (-7.8, -1.2)), ((4.0, 7.3), (-7.8, -1.2)),        # behind the far baseline
               ((-1.2, 2.1), (14.6, 21.0)), ((4.0, 7.3), (14.6, 21.0)),        # behind the near baseline
               ((-6.5, -1.2), (-1.6, 1.6)), ((7.3, 12.6), (-1.6, 1.6)),        # beside, in line with the far baseline
               ((-6.5, -1.2), (11.8, 15.0)), ((7.3, 12.6), (11.8, 15.0))]      # beside, in line with the near baseline
OFFICIALS_FPS = 4.0
OFFICIALS_AFTER = 3.0   # s after the landing: line judges signal at once and hold it for a second or two


def judge_crops(geom, frame):
    """Square crops of the image around the line-judge seats that are (mostly) inside the frame."""
    h, w = frame.shape[:2]
    out = []
    for (xa, xb), (ya, yb) in JUDGE_SEATS:
        P = np.array([[x, y, z] for x in (xa, xb) for y in (ya, yb) for z in (0.0, 1.7)])
        uv = geom.project3d(P)
        if not np.all(np.isfinite(uv)):
            continue
        x0, y0 = uv.min(0)
        x1, y1 = uv.max(0)
        side = float(np.clip(max(x1 - x0, y1 - y0), 64, 0.6 * w))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bx0, by0 = int(cx - side / 2), int(cy - side / 2)
        ix0, iy0, ix1, iy1 = max(0, bx0), max(0, by0), min(w, bx0 + int(side)), min(h, by0 + int(side))
        if ix1 - ix0 < 32 or iy1 - iy0 < 32 or (ix1 - ix0) * (iy1 - iy0) < 0.35 * side * side:
            continue
        out.append((ix0, iy0, ix1, iy1))
    return out


def _people_in_crops(det, frame, boxes, imgsz=320):
    """YOLO pose on a batch of crops -> [(bbox, score, kp)] in frame pixels (duplicates across crops merged)."""
    if det.backend != "yolo-pose" or not boxes:
        return []
    crops = [frame[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]
    res = det.model(crops, verbose=False, conf=0.2, imgsz=imgsz)
    out = []
    for rr, (x0, y0, _, _) in zip(res, boxes):
        if rr.boxes is None or rr.keypoints is None:
            continue
        for b, s, kp in zip(rr.boxes.xyxy.cpu().numpy(), rr.boxes.conf.cpu().numpy(), rr.keypoints.data.cpu().numpy()):
            b = b + [x0, y0, x0, y0]
            kp = kp.copy()
            kp[:, 0] += x0
            kp[:, 1] += y0
            dup = False
            for k, (b2, s2, _) in enumerate(out):
                ix = max(0, min(b[2], b2[2]) - max(b[0], b2[0])) * max(0, min(b[3], b2[3]) - max(b[1], b2[1]))
                if ix > 0.5 * min((b[2] - b[0]) * (b[3] - b[1]), (b2[2] - b2[0]) * (b2[3] - b2[1])):
                    dup = True
                    if s > s2:
                        out[k] = (b.tolist(), float(s), kp.astype(np.float32))
                    break
            if not dup:
                out.append((b.tolist(), float(s), kp.astype(np.float32)))
    return out


def _small(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def officials_frames(info, geom, det, t_land: float, t_stop: float, cut_at: float | None = None) -> dict:
    """People around the line-judge seats in a few frames before the landing (their resting pose) and from
    the landing until OFFICIALS_AFTER s later, stopping at a camera cut (frame very different from the
    landing frame) or at t_stop (the next rally). When the broadcast cuts away right at the landing
    (`cut_at`), the last few frames before the cut are read at a higher rate: that is when the judges
    signal. -> {'pre': [(t, people)], 'post': [...], 'cut_at'}."""
    out = {"pre": [], "post": [], "cut_at": None, "t_land": round(float(t_land), 3)}
    if det.backend != "yolo-pose":
        return out
    ref = None
    for t, f in read_range(info, max(0.0, t_land - 1.4), t_land - 0.5, 2.0, geom.w):
        out["pre"].append((round(float(t), 3), _people_in_crops(det, f, judge_crops(geom, f))))
    if cut_at is not None and cut_at - t_land < 0.8:
        for t, f in read_range(info, max(0.0, cut_at - 0.3), cut_at - 0.005, 12.0, geom.w):
            out["post"].append((round(float(t), 3), _people_in_crops(det, f, judge_crops(geom, f))))
        out["cut_at"] = round(float(cut_at), 3)
        return out
    for t, f in read_range(info, max(0.0, t_land - 0.15), min(t_stop, t_land + OFFICIALS_AFTER), OFFICIALS_FPS, geom.w):
        s = _small(f)
        if ref is None:
            ref = s
        elif float(np.mean(np.abs(s - ref))) > 28.0:     # cut to a replay / close-up / another camera
            out["cut_at"] = round(float(t), 3)
            break
        out["post"].append((round(float(t), 3), _people_in_crops(det, f, judge_crops(geom, f))))
    return out


def track_rally(info, t0, t1, geom, det, sdet, preset, prog_cb=None):
    """Pass 2 for one rally window. Returns a dict of per-sample arrays."""
    p = PRESETS[preset]
    w = geom.w
    times, cands, frames_g = [], [], deque(maxlen=3)
    buf = deque(maxlen=3)   # (t, frame) for the 1-frame look-ahead
    tracker = PlayerTracker()
    last = []
    score_frames = []
    k = 0
    n_exp = max(1, int((t1 - t0) * p["shuttle_fps"]))

    def process(i_t, frame, g_prev, g_now, g_next):
        nonlocal last
        pred = None
        if len(last) >= 2 and last[-1][0] == len(times) - 1:
            (i1, x1, y1), (i0, x0, y0) = last[-1], last[-2]
            pred = (x1 + (x1 - x0) / max(1, i1 - i0), y1 + (y1 - y0) / max(1, i1 - i0))
        c = sdet.detect(frame, g_prev, g_now, g_next, pred)
        times.append(i_t)
        cands.append(c)
        if c:
            last.append((len(times) - 1, c[0][0], c[0][1]))

    frame_t, frame_diff, prev_small = [], [], None
    for t, frame in read_range(info, t0, t1, p["shuttle_fps"], w):
        g = gray_half(frame)
        sm = _small(frame)
        frame_t.append(float(t))
        frame_diff.append(0.0 if prev_small is None else float(np.mean(np.abs(sm - prev_small))))
        prev_small = sm
        buf.append((t, frame, g))
        if k % p["pose_every"] == 0:
            tracker.update(t, select_people(_pose(det, frame, geom, p["pose_imgsz"]), geom, frame))
        if len(score_frames) < 3 and k % 3 == 0:
            score_frames.append(frame[: int(0.26 * frame.shape[0])].copy())
        if len(buf) == 3:
            (tp, fp, gp), (tn, fn, gn), (tx, fx, gx) = buf
            process(tn, fn, gp, gn, gx)
        k += 1
        if prog_cb and k % 10 == 0:
            prog_cb(min(1.0, k / n_exp))
    times = np.array(times, float)
    if len(times) < 5:
        return None
    end_frames = []
    for _, f in read_range(info, max(t0, t1 - 0.6), t1 + 1.6, 2.0, w):
        end_frames.append(f[: int(0.26 * f.shape[0])].copy())
    diag = geom.diag
    tr = viterbi_track(times, cands, diag)
    xy, obs, filled = clean_track(times, tr, diag)
    keep = tracker.finalize(times[0], times[-1])
    players = [resample_track(tk, times) for tk in keep]
    # a few keypoint sets of the main player on each side (the coach estimates the opponent's level from them)
    kp_samples = {}
    for side in ("near", "far"):
        cand = [tk for tk in keep if tk["side"] == side]
        if cand:
            tk = max(cand, key=lambda q: len(q["t"]))
            kps = [k for k in tk.get("kp", []) if k is not None]
            if kps:
                idx = np.unique(np.linspace(0, len(kps) - 1, min(8, len(kps))).round().astype(int))
                kp_samples[side] = [np.asarray(kps[i], np.float32) for i in idx]
    nn, nf = tracker.n_players()
    return {
        "times": times, "raw": tr, "xy": xy, "obs": obs, "filled": filled,
        "cand_counts": np.array([len(c) for c in cands]),
        "players": players, "player_samples": [{"id": tk["id"], "side": tk["side"], "t": np.array(tk["t"]),
                                                "xy": np.array(tk["xy"]), "bbox": np.array(tk["bbox"])} for tk in keep],
        "n_players": [nn, nf], "score_start": _read_scores(score_frames), "score_end": _read_scores(end_frames),
        "kp_samples": kp_samples,
        "frame_t": np.array(frame_t), "frame_diff": np.array(frame_diff, np.float32),
    }


def refine_bounds(r, diag: float, min_obs: int = 4):
    """Rally = from the first to the last sustained shuttle activity in the window; a shuttle lying
    still on the floor at the end is not activity (the rally ended when it came to rest)."""
    t, obs, xy = r["times"], r["obs"], r["xy"]
    idx = np.where(obs)[0]
    if len(idx) < min_obs:
        return None
    # sustained = at least 3 observations within 1 s
    good = [i for i in idx if np.sum(np.abs(t[idx] - t[i]) <= 0.6) >= 3]
    if len(good) < 2:
        return None
    last = good[-1]
    k = last
    for j in idx[::-1]:
        if j > last:
            continue
        if np.hypot(*(xy[j] - xy[last])) < 0.008 * diag:
            k = j
        else:
            break
    t_end = float(t[k]) + 0.3 if t[last] - t[k] >= 0.3 else float(t[last]) + 0.25
    return float(t[good[0]]) - 0.15, t_end


def run(video_path: str, out_dir: str, preset: str = "fast", progress_cb=None, kind_override: str | None = None) -> dict:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
    from ..vision.pose import get_detector

    prog = Progress(progress_cb)
    out = Path(out_dir)
    t_start = time.time()
    timings = {}
    prog("probe", 0.0)
    info = probe(video_path)
    if info.duration < 1.0:
        raise VideoError("That video is shorter than a second. Upload a rally or a match.")
    p = PRESETS[preset]
    det = get_detector()

    # ---------------- pass 1
    scale = work_scale(info)
    scan = Scanner()
    t1s = time.time()
    n_scan = 0
    for t, f in scan_frames(info, p["scan_fps"], SCAN_WIDTH):
        scan.add(t, f)
        n_scan += 1
        if n_scan % 20 == 0:
            prog("scan", 0.12 * t / info.duration, {"eta": None})
    scan_size = (SCAN_WIDTH, int(round(info.height * SCAN_WIDTH / info.width / 2)) * 2)
    sres = scan.result(scan_size)
    timings["scan_s"] = time.time() - t1s
    timings["scan_frames"] = n_scan
    segs = gameplay_segments(sres)
    if not segs:
        raise VideoError("We couldn't find a badminton court in this video. Your Badminton Coach needs a fixed camera that "
                         "shows the whole court (a TV broadcast angle, or a phone on a tripod behind the baseline).")
    cands = rally_candidates(sres, segs)
    if not cands:  # e.g. one short clip of continuous play
        cands = [(s["t0"], s["t1"], k) for k, s in enumerate(segs)]
    total_dur = sum(min(segs[k]["t1"], b + PAD_AFTER) - max(segs[k]["t0"], a - PAD_BEFORE) for a, b, k in cands)
    prog("scan", 0.12, {"n_candidates": len(cands)})

    # ---------------- pass 2
    geoms = {}
    rallies = []
    done_dur = 0.0
    t2s = time.time()
    n_frames2 = 0
    sdet = None
    for ci, (a, b, k) in enumerate(cands):
        seg = segs[k]
        # one court fit per camera position (template): broadcasts cut away between points and
        # come back to the same camera, so segments share their fit. The camera is taken from the
        # scan frames INSIDE this rally (a gameplay segment can span a hard cut between two cameras,
        # e.g. in a stitched compilation), falling back to the segment's template.
        st = np.asarray(sres.times)
        tid = np.asarray(sres.template_id)[(st >= a) & (st <= b)]
        tid = tid[tid >= 0]
        rally_tpl = int(np.bincount(tid).argmax()) if len(tid) else seg["template"]
        key = rally_tpl if rally_tpl >= 0 else f"seg{k}"
        if key not in geoms:
            win = seg if rally_tpl == seg["template"] else {"t0": max(seg["t0"], a), "t1": min(seg["t1"], b), "template": rally_tpl}
            geoms[key] = _court_for_segment(info, win, scale, sres.templates, scan_size)
        geom, fit = geoms[key]
        # the cached camera must match THIS rally: courts in different venues look alike, so a template
        # can be matched to the wrong clip (a stitched compilation, a tournament with several courts).
        # Check the fit against a frame from the middle of the rally and refit on this rally if needed.
        if geom is not None:
            ok_fit = _verify_geom(info, geom, 0.5 * (a + b))
            if ok_fit < VERIFY_MIN:
                g2, f2 = _court_for_segment(info, {"t0": a, "t1": b, "template": -1}, scale, sres.templates, scan_size)
                ok2 = _verify_geom(info, g2, 0.5 * (a + b)) if g2 is not None else 0.0
                if g2 is not None and ok2 > ok_fit:
                    key = f"rally{ci}"
                    geoms[key] = (g2, f2)
                    geom, fit, ok_fit = g2, f2, ok2
            fit = min(float(fit), float(ok_fit) + 0.25)   # a fit that doesn't match this rally's frame isn't drawn
        wa, wb = max(seg["t0"], a - PAD_BEFORE), min(seg["t1"], b + PAD_AFTER)
        if geom is None:
            done_dur += wb - wa
            continue
        if sdet is None or sdet.work_wh != (geom.w, geom.h):
            sdet = ShuttleFrameDetector(geom.w, work_height=geom.h)
        sdet.set_roi(geom.corners, (geom.h, geom.w))
        base = 0.12 + 0.86 * done_dur / max(1e-6, total_dur)

        def cb(fr, base=base, span=(wb - wa)):
            el = time.time() - t2s
            frac_done = (done_dur + fr * span) / max(1e-6, total_dur)
            eta = el / frac_done * (1 - frac_done) if frac_done > 0.03 else None
            prog("track", base + 0.86 * fr * span / max(1e-6, total_dur),
                 {"eta": eta, "rally": len(rallies) + 1, "n_candidates": len(cands)})

        r = track_rally(info, wa, wb, geom, det, sdet, preset, cb)
        done_dur += wb - wa
        if r is None:
            continue
        n_frames2 += len(r["times"])
        bounds = refine_bounds(r, geom.diag)
        if bounds is None:
            continue
        r["t0"], r["t1"] = max(wa, bounds[0]), min(wb, bounds[1])
        # a broadcast cuts to a replay or a close-up once the point is over: the rally ends at the first cut
        # (otherwise the zoomed replay's shuttle would be tracked as more of the rally, in the wrong camera)
        cuts = [float(t) for t, d in zip(r["frame_t"], r["frame_diff"]) if d > CUT_DIFF and r["t0"] + 0.8 < t < r["t1"] + 0.3]
        r["cut_at"] = None
        if cuts:
            r["cut_at"] = round(cuts[0], 3)
            r["t1"] = min(r["t1"], cuts[0] - 0.06)
        if r["t1"] - r["t0"] < 1.2:
            continue
        r["segment"] = k
        # the officials: line judges' signals around the landing (the coach stage reads them)
        try:
            t_next = cands[ci + 1][0] - 0.3 if ci + 1 < len(cands) else info.duration
            t_land = max(r["t0"], r["t1"] - 0.3)
            r["officials_raw"] = officials_frames(info, geom, det, t_land, max(t_land + 0.3, min(t_next, segs[k]["t1"] + 0.5)),
                                                  cut_at=r.get("cut_at"))
        except Exception as e:  # noqa: BLE001 - never lose the rally over the officials
            log.warning("officials failed: %s", e)
            r["officials_raw"] = None
        r["geom"] = geom.to_dict()
        r["court_fit"] = float(fit)
        rallies.append(r)
    timings["track_s"] = time.time() - t2s
    timings["track_frames"] = n_frames2
    prog("lines", 0.985)
    vtype = classify_video([(r["t0"], r["t1"]) for r in rallies], info.duration)
    if kind_override in ("rally", "match"):
        vtype["kind_detected"] = vtype["kind"]
        vtype["kind"] = kind_override
        vtype["overridden"] = True
    result = {
        "version": 2, "preset": preset, "video": info.to_dict(), "scale": scale,
        "segments": [{k2: v for k2, v in s.items() if k2 in ("t0", "t1", "template")} for s in segs],
        "candidates": [list(c) for c in cands],
        "scan": {"times": sres.times, "view": sres.view, "activity": sres.activity},
        "rallies": rallies, "video_type": vtype,
        "timings": {**timings, "vision_total_s": time.time() - t_start},
    }
    with open(out / "tracks.pkl", "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
    return {"rallies": len(rallies), "timings": result["timings"], "video_type": vtype}
