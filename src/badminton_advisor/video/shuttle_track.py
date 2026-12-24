"""Shuttle tracking in video: motion candidates -> ShuttleNet crop verification -> trajectory tracker.

Why not ShuttleNet on every full frame? On a 2-core CPU one 1280x720 pass costs ~0.45 s, and at
half resolution its recall halves (the shuttle shrinks to 2-4 px). Video gives us motion for free:
a shuttle in flight is a small bright blob that is brighter than the same pixels in the previous
AND the next sampled frame. So per frame:
  1. 3-frame signed difference at half resolution -> small bright moving blobs (cheap, ~3 ms);
  2. ShuttleNet on 64x64 crops (at its 1280-px training scale) around the best K blobs plus a
     128x128 window around the tracker's prediction (~15-25 ms in total);
  3. offline, a Viterbi tracker picks one candidate (or "missing") per frame under a constant-
     acceleration motion model, then short gaps are filled with local parabola fits.
`detect_frame` needs torch (it is only called inside the torch-only vision worker); the tracker
functions are pure numpy.
"""
from __future__ import annotations

import cv2
import numpy as np

NET_SCALE_W = 1280.0
CROP = 64
WIN = 128
TOP_K = 5
MIN_PROB = 0.3


def _crop(img, cx, cy, size):
    h, w = img.shape[:2]
    x0 = int(round(cx - size / 2))
    y0 = int(round(cy - size / 2))
    x0 = min(max(0, x0), max(0, w - size))
    y0 = min(max(0, y0), max(0, h - size))
    c = img[y0:y0 + size, x0:x0 + size]
    if c.shape[0] != size or c.shape[1] != size:
        c = cv2.copyMakeBorder(c, 0, size - c.shape[0], 0, size - c.shape[1], cv2.BORDER_REFLECT)
    return c, x0, y0


def motion_candidates(g_prev, g_now, g_next, k: int = TOP_K, roi=None):
    """Small blobs brighter than the same pixels in the previous and next frame.
    Gray images are at half the work resolution. Returns [(x, y, strength)] in half-res px."""
    a = cv2.subtract(g_now, g_prev)
    b = cv2.subtract(g_now, g_next)
    pos = cv2.min(a, b)
    m = (pos > 14).astype(np.uint8)
    if roi is not None:
        m &= roi
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 1 or area > 90 or max(w, h) > 16:
            continue
        out.append((float(cent[i][0]), float(cent[i][1]), float(area)))
    if not out:
        return []
    # strength = peak positive difference inside the blob
    res = []
    for cx, cy, area in out:
        xi, yi = int(cx), int(cy)
        v = float(pos[max(0, yi - 2): yi + 3, max(0, xi - 2): xi + 3].max())
        br = float(g_now[max(0, yi - 1): yi + 2, max(0, xi - 1): xi + 2].max())
        # shuttles are small, bright and white: favour compact bright blobs over limb fragments
        res.append((cx, cy, v * (0.5 + br / 255.0) / (1.0 + area / 40.0)))
    res.sort(key=lambda c: -c[2])
    return res[:k]


class CropShuttleNet:
    """Runs ShuttleNet on small crops (batched). torch is imported lazily."""

    def __init__(self):
        import torch

        from ..vision.shuttle import get_shuttle_detector, to_tensor

        self.torch = torch
        self.to_tensor = to_tensor
        self.net = get_shuttle_detector().net  # None if weights missing -> motion-only

    def score_crops(self, img_net, centres, size):
        """img_net: frame at the net scale. Returns [(x, y, prob)] in net-scale px, one per centre."""
        if self.net is None or not centres:
            return [(cx, cy, 0.5) for cx, cy in centres]
        crops, offs = [], []
        for cx, cy in centres:
            c, x0, y0 = _crop(img_net, cx, cy, size)
            crops.append(self.to_tensor(c))
            offs.append((x0, y0))
        with self.torch.no_grad():
            logit = self.net(self.torch.stack(crops))[:, 0].numpy()
        prob = 1 / (1 + np.exp(-logit))
        out = []
        m = size // 8  # ignore the crop border (reflection artefacts) - in heat-map px (stride 2)
        for p, (x0, y0) in zip(prob, offs):
            q = p[m // 2: -m // 2 or None, m // 2: -m // 2 or None]
            idx = np.unravel_index(np.argmax(q), q.shape)
            out.append((x0 + (idx[1] + m // 2) * 2 + 1.0, y0 + (idx[0] + m // 2) * 2 + 1.0, float(q[idx])))
        return out


class ShuttleFrameDetector:
    """Per-frame candidate detector with a one-frame look-ahead (needs the next frame's motion)."""

    def __init__(self, work_width: int, roi_poly=None, work_height: int | None = None):
        self.net = CropShuttleNet()
        self.s = NET_SCALE_W / float(work_width)   # work px -> net px
        self.roi = None
        self.roi_poly = None if roi_poly is None else np.asarray(roi_poly, float)
        self.work_wh = (work_width, work_height)

    def set_roi(self, court_corners, shape):
        """Region where a shuttle can be: around and above the court (half-res mask)."""
        h, w = shape[:2]
        if court_corners is None:
            self.roi = None
            return
        c = np.asarray(court_corners, float) / 2.0
        x0, x1 = c[:, 0].min(), c[:, 0].max()
        top, bot = c[:, 1].min(), c[:, 1].max()
        span = bot - top
        dx = 0.28 * (x1 - x0)
        poly = np.array([[x0 - dx, top - 1.4 * span], [x1 + dx, top - 1.4 * span], [x1 + dx, bot + 0.06 * span],
                         [x0 - dx, bot + 0.06 * span]], np.int32)
        m = np.zeros((h // 2, w // 2), np.uint8)
        cv2.fillConvexPoly(m, poly, 1)
        self.roi = m

    def detect(self, frame, g_prev, g_now, g_next, predict_xy=None):
        """frame: BGR at work scale. g_*: gray at half work scale. Returns [(x, y, p)] work px.
        All crops (motion blobs + the tracker's prediction) go through ShuttleNet in ONE batch."""
        cands = motion_candidates(g_prev, g_now, g_next, roi=self.roi)
        s = self.s
        img_net = frame if abs(s - 1) < 1e-3 else cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        centres = [(2 * cx * s, 2 * cy * s) for cx, cy, _ in cands]
        if predict_xy is not None and np.all(np.isfinite(predict_xy)):
            px, py = predict_xy[0] * s, predict_xy[1] * s
            if all(np.hypot(px - cx, py - cy) > CROP / 3 for cx, cy in centres):
                centres.append((px, py))
        out = [(x / s, y / s, float(p)) for x, y, p in self.net.score_crops(img_net, centres, CROP)]
        out = [c for c in out if c[2] >= MIN_PROB]
        # de-duplicate (overlapping crops can find the same blob)
        out.sort(key=lambda c: -c[2])
        ded = []
        for c in out:
            if all(np.hypot(c[0] - d[0], c[1] - d[1]) > 6 for d in ded):
                ded.append(c)
        return ded


def gray_half(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- tracker (numpy only)
def viterbi_track(times, cands, img_diag: float, max_speed_frac: float = 2.2, miss_cost: float = 2.2):
    """Pick one candidate (or none) per frame.

    times: (T,) seconds. cands: list of lists [(x, y, p)]. Transition cost penalises implausible
    image speeds (> max_speed_frac image-diagonals per second) and changes of velocity; emission
    cost = -log p. Returns (T, 3) array of x, y, p with NaN where missing.
    """
    T = len(times)
    out = np.full((T, 3), np.nan)
    if T == 0:
        return out
    states = [[(np.nan, np.nan, 0.0)] + list(c) for c in cands]  # state 0 = missing
    vmax = max_speed_frac * img_diag
    cost = [np.array([miss_cost * 0.5] + [-np.log(max(c[2], 1e-3)) for c in states[0][1:]])]
    back = []
    for t in range(1, T):
        prev, cur = states[t - 1], states[t]
        dt = max(1e-3, times[t] - times[t - 1])
        C = np.empty((len(prev), len(cur)))
        for j, c in enumerate(cur):
            for i, q in enumerate(prev):
                if j == 0 or i == 0:
                    C[i, j] = 0.0
                else:
                    v = np.hypot(c[0] - q[0], c[1] - q[1]) / dt
                    C[i, j] = 0.0 if v < 0.25 * vmax else (3.0 * (v / vmax - 0.25) if v < vmax else 25.0)
        emit = np.array([miss_cost] + [-np.log(max(c[2], 1e-3)) for c in cur[1:]])
        tot = cost[-1][:, None] + C
        bi = np.argmin(tot, axis=0)
        cost.append(tot[bi, np.arange(len(cur))] + emit)
        back.append(bi)
    j = int(np.argmin(cost[-1]))
    for t in range(T - 1, -1, -1):
        if j > 0:
            out[t] = states[t][j]
        if t > 0:
            j = int(back[t - 1][j])
    return out


def clean_track(times, xy, img_diag, max_gap: int = 4, resid_frac: float = 0.02):
    """Outlier rejection with local parabola fits (image space) + gap filling of up to max_gap samples.

    Returns (xy_filled (T,2), observed mask, filled mask)."""
    T = len(times)
    xy = np.array(xy[:, :2], float)
    obs = np.isfinite(xy[:, 0])
    # 1. isolated detections (no neighbour within 2 samples) are dropped
    for t in np.where(obs)[0]:
        lo, hi = max(0, t - 2), min(T, t + 3)
        if obs[lo:hi].sum() <= 1:
            obs[t] = False
    # 2. one-sided extrapolation test: a point is an outlier only if NEITHER the samples before it
    #    nor the samples after it can explain it (a hit changes direction, so a two-sided fit would
    #    wrongly reject the samples right at the hit).
    tol = resid_frac * img_diag
    bad = []

    def side_err(t, nb):
        if len(nb) < 2:
            return None
        tt = times[nb] - times[t]
        deg = 2 if len(nb) >= 3 else 1
        e = []
        for d in (0, 1):
            coef = np.polyfit(tt, xy[nb, d], deg)
            e.append(np.polyval(coef, 0.0) - xy[t, d])
        step = np.hypot(*(xy[nb[-1]] - xy[nb[0]])) / max(1, len(nb) - 1)
        return np.hypot(*e) / max(tol, 0.8 * step)

    for t in np.where(obs)[0]:
        left = [k for k in range(max(0, t - 3), t) if obs[k]]
        right = [k for k in range(t + 1, min(T, t + 4)) if obs[k]]
        el, er = side_err(t, left), side_err(t, right)
        errs = [e for e in (el, er) if e is not None]
        if len(errs) == 2 and min(errs) > 2.5:
            bad.append(t)
    obs[bad] = False
    xy[~obs] = np.nan
    filled = np.zeros(T, bool)
    out = xy.copy()
    idx = np.where(obs)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            nb = [k for k in idx if a - 3 <= k <= b + 3]
            tt = times[nb]
            deg = 2 if len(nb) >= 4 else 1
            for d in (0, 1):
                coef = np.polyfit(tt - tt[0], xy[nb, d], deg)
                out[a + 1:b, d] = np.polyval(coef, times[a + 1:b] - tt[0])
            filled[a + 1:b] = True
    return out, obs, filled
