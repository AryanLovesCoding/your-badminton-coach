"""Player tracking across sampled frames (pure numpy; YOLO is called by the vision stage).

People come from YOLO pose at a low rate (2.5-5 fps). Feet are mapped to court metres with the
segment's homography; people outside the court (umpires, line judges, coaches, crowd) are dropped.
Tracks are kept per side of the net (a player never crosses the net during play), matched by court
distance with a speed gate and a kit-colour tie-breaker, then interpolated onto the shuttle timeline.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y

SIDE_MARGIN_X = 0.9
SIDE_MARGIN_Y = 1.6
MAX_SPEED = 6.5         # m/s gate for matching
WRISTS = (9, 10)


def feet_px(bbox, kp):
    if kp is not None:
        ank = kp[[15, 16]]
        good = ank[ank[:, 2] > 0.3]
        if len(good):
            bh = bbox[3] - bbox[1]
            return float(good[:, 0].mean()), float(good[:, 1].max() + 0.045 * bh)
    return (bbox[0] + bbox[2]) / 2.0, float(bbox[3])


def kit_colour(img, bbox):
    """Mean HSV of the torso (upper-middle of the box): a cheap identity cue."""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    xa, xb = max(0, x1 + bw // 4), min(w, x2 - bw // 4)
    ya, yb = max(0, y1 + bh // 5), min(h, y1 + bh // 2)
    if xb <= xa or yb <= ya:
        return np.zeros(3)
    hsv = cv2.cvtColor(img[ya:yb, xa:xb], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    return hsv.mean(0)


def select_people(people, geom, img=None):
    """people: [(bbox, score, kp)] in work px -> on-court dicts with court_xy and side."""
    out = []
    for bbox, score, kp in people:
        fx, fy = feet_px(bbox, kp)
        cx, cy = geom.to_court([[fx, fy]])[0]
        if not (-SIDE_MARGIN_X <= cx <= COURT_WIDTH + SIDE_MARGIN_X and -SIDE_MARGIN_Y <= cy <= COURT_LENGTH + SIDE_MARGIN_Y):
            continue
        inside = (-0.25 <= cx <= COURT_WIDTH + 0.25) and (-0.4 <= cy <= COURT_LENGTH + 0.4)
        out.append({"bbox": [float(v) for v in bbox], "score": float(score), "kp": None if kp is None else np.asarray(kp, float),
                    "feet_px": (fx, fy), "xy": (float(cx), float(cy)), "side": "near" if cy > NET_Y else "far",
                    "inside": inside, "kit": None if img is None else kit_colour(img, bbox)})
    # per side keep at most 2, inside-the-lines people first then confidence
    res = []
    for side in ("near", "far"):
        s = sorted([p for p in out if p["side"] == side], key=lambda p: (p["inside"], p["score"]), reverse=True)
        res += s[:2]
    return res


class PlayerTracker:
    def __init__(self):
        self.tracks: list[dict] = []
        self.counts = []   # (t, n_near_inside, n_far_inside)

    def update(self, t: float, dets: list[dict]):
        self.counts.append((t, sum(1 for d in dets if d["side"] == "near" and d["inside"]),
                            sum(1 for d in dets if d["side"] == "far" and d["inside"])))
        for side in ("near", "far"):
            ds = [d for d in dets if d["side"] == side]
            tr = [k for k, tk in enumerate(self.tracks) if tk["side"] == side]
            used_t, used_d = set(), set()
            pairs = []
            for k in tr:
                tk = self.tracks[k]
                lt, lxy = tk["t"][-1], tk["xy"][-1]
                gate = 0.8 + MAX_SPEED * max(0.0, t - lt)
                for j, d in enumerate(ds):
                    dist = float(np.hypot(d["xy"][0] - lxy[0], d["xy"][1] - lxy[1]))
                    if dist <= gate:
                        cpen = 0.0
                        if d["kit"] is not None and tk["kit"] is not None:
                            cpen = 0.004 * float(np.abs(d["kit"] - tk["kit"]).sum())
                        pairs.append((dist + cpen, k, j))
            for _, k, j in sorted(pairs):
                if k in used_t or j in used_d:
                    continue
                used_t.add(k)
                used_d.add(j)
                self._append(self.tracks[k], t, ds[j])
            for j, d in enumerate(ds):
                if j not in used_d and d["inside"]:
                    nt = {"id": len(self.tracks), "side": side, "t": [], "xy": [], "bbox": [], "kp": [], "kit": d["kit"]}
                    self._append(nt, t, d)
                    self.tracks.append(nt)

    @staticmethod
    def _append(tk, t, d):
        tk["t"].append(t)
        tk["xy"].append(d["xy"])
        tk["bbox"].append(d["bbox"])
        tk["kp"].append(None if d["kp"] is None else d["kp"][:, :3].round(1))
        if d["kit"] is not None:
            tk["kit"] = d["kit"] if tk["kit"] is None else 0.9 * tk["kit"] + 0.1 * d["kit"]

    def finalize(self, t0: float, t1: float, min_cover: float = 0.25):
        """Keep the main tracks: per side the longest (and a second one if it covers enough)."""
        dur = max(1e-3, t1 - t0)
        keep = []
        for side in ("near", "far"):
            s = sorted([tk for tk in self.tracks if tk["side"] == side], key=lambda tk: -len(tk["t"]))
            for tk in s[:2]:
                if len(tk["t"]) >= 2 and (tk["t"][-1] - tk["t"][0]) / dur >= min_cover:
                    keep.append(tk)
        return keep

    def n_players(self):
        """Median number of people inside the court per side."""
        if not self.counts:
            return 0, 0
        c = np.array(self.counts)
        return int(np.round(np.median(c[:, 1]))), int(np.round(np.median(c[:, 2])))


def resample_track(tk: dict, times: np.ndarray) -> dict:
    """Interpolate a track onto `times` (court xy, bbox, wrist px; NaN outside its span)."""
    tt = np.asarray(tk["t"], float)
    xy = np.asarray(tk["xy"], float)
    bb = np.asarray(tk["bbox"], float)
    out_xy = np.full((len(times), 2), np.nan)
    out_bb = np.full((len(times), 4), np.nan)
    out_wr = np.full((len(times), 2), np.nan)
    m = (times >= tt[0] - 0.4) & (times <= tt[-1] + 0.4)
    if len(tt) == 1:
        out_xy[m] = xy[0]
        out_bb[m] = bb[0]
    else:
        for d in range(2):
            out_xy[m, d] = np.interp(times[m], tt, xy[:, d])
        for d in range(4):
            out_bb[m, d] = np.interp(times[m], tt, bb[:, d])
    # racket-wrist: the higher of the two confident wrists
    wt, wxy = [], []
    for t, kp in zip(tt, tk["kp"]):
        if kp is None:
            continue
        w = kp[list(WRISTS)]
        w = w[w[:, 2] > 0.3]
        if len(w):
            j = int(np.argmin(w[:, 1]))
            wt.append(t)
            wxy.append(w[j, :2])
    if len(wt) >= 2:
        wt, wxy = np.array(wt), np.array(wxy)
        for d in range(2):
            out_wr[m, d] = np.interp(times[m], wt, wxy[:, d])
    return {"id": tk["id"], "side": tk["side"], "xy": out_xy, "bbox": out_bb, "wrist": out_wr}
