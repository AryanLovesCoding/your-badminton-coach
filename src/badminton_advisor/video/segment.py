"""Pass 1: which parts of the video show live play, and where are the rallies?

Per sampled frame (~3 fps, 320 px wide) we compute two cheap signals:
* view score  - is this the playing camera? The court mat colour fraction, times the similarity
  of the white-line mask to a cached court template (built from a full court fit on a reference
  frame; a new template is added when the camera moves to a new fixed position). Replays,
  close-ups, crowd shots and breaks score low.
* activity    - player/shuttle motion inside the court region: fraction of pixels that changed
  between consecutive samples. Rallies have fast-moving players; between points they walk or stand.
A two-state HMM smooths the view score into gameplay segments; inside them, hysteresis on the
normalised activity gives rally candidates. Pass 2 later refines each rally's start/end from the
shuttle track. Pure numpy/OpenCV.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..vision.court_detect import court_mat_mask, detect_court, white_line_mask

SCAN_WIDTH = 320
ACT_QUIET = 0.018   # fraction of court-region pixels changing between samples: players standing
ACT_BUSY = 0.05     # ... and players moving at rally pace


def _line_template(img_small, corners_small):
    """Dilated court-line mask at scan size, drawn from the fitted corners (clean, no clutter)."""
    from ..court import court_lines
    from .geometry import court_to_image_h

    h, w = img_small.shape[:2]
    H = court_to_image_h(corners_small)
    m = np.zeros((h, w), np.uint8)
    for (x0, y0), (x1, y1) in court_lines():
        p = np.array([[x0, y0, 1.0], [x1, y1, 1.0]]) @ H.T
        p = p[:, :2] / p[:, 2:3]
        cv2.line(m, tuple(np.int32(p[0])), tuple(np.int32(p[1])), 1, 1)
    return cv2.dilate(m, np.ones((3, 3), np.uint8))


@dataclass
class Template:
    corners_small: np.ndarray      # court corners at scan resolution
    lines: np.ndarray              # dilated line mask
    roi: np.ndarray                # court polygon (+ space above for players) mask
    t_ref: float
    score: float


@dataclass
class ScanResult:
    times: np.ndarray
    view: np.ndarray               # 0..1 per sample
    activity: np.ndarray           # raw motion fraction per sample
    template_id: np.ndarray        # which template matched (-1 none)
    templates: list = field(default_factory=list)
    scan_size: tuple = (0, 0)


def _roi_mask(corners, shape):
    h, w = shape[:2]
    c = np.asarray(corners, float)
    top = c[:, 1].min()
    span = c[:, 1].max() - top
    up = c.copy()
    up[0, 1] -= 0.45 * span   # far players stand above the far baseline in the image
    up[1, 1] -= 0.45 * span
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, np.int32(up), 1)
    return m


class Scanner:
    """Incremental pass-1 frame classifier (call `add(t, frame_small)` for each sampled frame)."""

    def __init__(self, fit_cooldown_s: float = 6.0, max_templates: int = 6, max_fits: int = 40):
        self.templates: list[Template] = []
        self.times, self.view, self.act, self.tid = [], [], [], []
        self._prev_gray = None
        self._last_fit = -1e9
        self.cooldown = fit_cooldown_s
        self.max_templates = max_templates
        self.max_fits = max_fits
        self.n_fits = 0
        self._fails = 0

    def _try_fit(self, t, img):
        self._last_fit = t
        self.n_fits += 1
        big = cv2.resize(img, (640, int(round(img.shape[0] * 640 / img.shape[1]))), interpolation=cv2.INTER_LINEAR)
        r = detect_court(big)
        if r["corners"] is None or r["score"] < 0.6:
            self._fails += 1
            # back off: replays and close-ups of the mat keep failing; don't pay ~0.5 s every few seconds
            self.cooldown = min(90.0, self.cooldown * 1.6)
            return None
        self._fails = 0
        cs = np.asarray(r["corners"]) * (img.shape[1] / 640.0)
        tpl = Template(cs, _line_template(img, cs), _roi_mask(cs, img.shape), t, float(r["score"]))
        self.templates.append(tpl)
        return len(self.templates) - 1

    def add(self, t: float, img: np.ndarray):
        mat = court_mat_mask(img)
        mat_frac = 0.0 if mat is None else float(mat.mean())
        best, best_id = 0.0, -1
        if mat_frac > 0.04:
            white = white_line_mask(img, mat)
            for i, tp in enumerate(self.templates):
                n = tp.lines.sum()
                if n == 0:
                    continue
                s = float((white.astype(bool) & cv2.dilate(tp.lines, np.ones((3, 3), np.uint8)).astype(bool)).sum()) / \
                    float((tp.lines > 0).sum() / 3.0)  # template is 3 px wide; white lines ~1 px at this size
                s = min(1.0, s)
                if s > best:
                    best, best_id = s, i
            if (best < 0.45 and t - self._last_fit >= self.cooldown and len(self.templates) < self.max_templates
                    and self.n_fits < self.max_fits and mat_frac > 0.08 and (not self.templates or white.mean() > 0.004)):
                k = self._try_fit(t, img)
                if k is not None:
                    best, best_id = 1.0, k
        view = min(1.0, best) * min(1.0, mat_frac / 0.08) if best_id >= 0 else 0.0
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        act = 0.0
        if self._prev_gray is not None and best_id >= 0:
            roi = self.templates[best_id].roi
            d = cv2.absdiff(g, self._prev_gray) > 22
            act = float(d[roi > 0].mean()) if roi.any() else 0.0
        self._prev_gray = g
        self.times.append(t)
        self.view.append(view)
        self.act.append(act)
        self.tid.append(best_id)

    def result(self, scan_size) -> ScanResult:
        return ScanResult(np.array(self.times), np.array(self.view), np.array(self.act), np.array(self.tid),
                          self.templates, scan_size)


# --------------------------------------------------------------------------- smoothing
def hmm_smooth(score: np.ndarray, p_stay: float = 0.97, lo: float = 0.25, hi: float = 0.6) -> np.ndarray:
    """2-state (off / on) Viterbi with soft emissions from a 0..1 score."""
    n = len(score)
    if n == 0:
        return np.zeros(0, bool)
    s = np.clip((score - lo) / (hi - lo), 0.02, 0.98)
    e_on, e_off = np.log(s), np.log(1 - s)
    ls, lc = np.log(p_stay), np.log(1 - p_stay)
    V = np.zeros((n, 2))
    B = np.zeros((n, 2), int)
    V[0] = [e_off[0], e_on[0]]
    for t in range(1, n):
        for j, e in ((0, e_off[t]), (1, e_on[t])):
            c = [V[t - 1, 0] + (ls if j == 0 else lc), V[t - 1, 1] + (ls if j == 1 else lc)]
            B[t, j] = int(np.argmax(c))
            V[t, j] = max(c) + e
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(V[-1]))
    for t in range(n - 1, 0, -1):
        path[t - 1] = B[t, path[t]]
    return path.astype(bool)


def runs(mask: np.ndarray):
    """[(i0, i1_exclusive)] of True runs."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def gameplay_segments(scan: ScanResult, min_len_s: float = 2.0):
    on = hmm_smooth(scan.view)
    segs = []
    for i0, i1 in runs(on):
        t0, t1 = scan.times[i0], scan.times[min(i1, len(scan.times) - 1)] if i1 < len(scan.times) else scan.times[-1] + 1e-3
        if t1 - t0 < min_len_s:
            continue
        tids = scan.template_id[i0:i1]
        tids = tids[tids >= 0]
        tid = int(np.bincount(tids).argmax()) if len(tids) else -1
        segs.append({"t0": float(t0), "t1": float(t1), "i0": i0, "i1": i1, "template": tid})
    return segs


def rally_candidates(scan: ScanResult, segs, min_rally_s: float = 2.5, merge_gap_s: float = 1.6):
    """Hysteresis on activity inside each gameplay segment -> [(t0, t1, segment_index)].

    Activity is normalised per camera template: 'quiet' = 25th percentile over its gameplay samples,
    'busy' = 85th. A sample is active above quiet + 0.45 (busy - quiet). If a segment is short and
    uniformly busy (broadcast cuts away between points), the whole segment is a rally.
    """
    out = []
    act = scan.activity
    for k, s in enumerate(segs):
        i0, i1 = s["i0"], s["i1"]
        same = [j for j, q in enumerate(segs) if q["template"] == s["template"]]
        pool = np.concatenate([act[segs[j]["i0"]:segs[j]["i1"]] for j in same])
        # per-camera normalisation, anchored to absolute levels so that a clip that is busy from
        # start to end (a single long rally) is not split at its quieter moments
        q_lo = min(float(np.percentile(pool, 25)), ACT_QUIET)
        q_hi = max(float(np.percentile(pool, 85)), ACT_BUSY)
        a = act[i0:i1]
        if q_hi - q_lo < 1e-4:
            continue
        a_s = np.convolve(a, np.ones(3) / 3, mode="same")
        hi_t = q_lo + 0.45 * (q_hi - q_lo)
        lo_t = q_lo + 0.25 * (q_hi - q_lo)
        on = np.zeros(len(a), bool)
        state = False
        for i, v in enumerate(a_s):
            state = v > (lo_t if state else hi_t)
            on[i] = state
        times = scan.times[i0:i1]
        cand = []
        for r0, r1 in runs(on):
            t0 = times[r0]
            t1 = times[r1 - 1] + (times[1] - times[0] if len(times) > 1 else 0.33)
            if cand and t0 - cand[-1][1] < merge_gap_s:
                cand[-1] = (cand[-1][0], t1)
            else:
                cand.append((t0, t1))
        for t0, t1 in cand:
            if t1 - t0 >= min_rally_s:
                out.append((float(max(s["t0"], t0)), float(min(s["t1"], t1)), k))
    return out


def classify_video(rallies, duration: float) -> dict:
    """'rally' if there is one rally (or a short clip with a single rally segment), else 'match'."""
    n = len(rallies)
    if n <= 1 or (duration < 90 and n <= 1):
        kind = "rally"
    else:
        kind = "match"
    reason = (f"{n} rally found" if n == 1 else f"{n} rallies found") + f" in {duration / 60:.1f} min of video"
    return {"kind": kind, "n_rallies": n, "reason": reason}
