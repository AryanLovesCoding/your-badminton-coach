"""Automatic court calibration for broadcast frames (court-model fitting).

Pipeline
1. Court-mat mask: the playing mat is a large, saturated green/teal region (BWF standard); take the
   largest such connected component and its convex hull.
2. White-line mask inside the (dilated) mat: bright, low-saturation, thin (top-hat) pixels.
3. Line candidates: probabilistic Hough segments clustered into the near-horizontal family
   (baselines / service lines) and the left / right side-line families.
4. Model fitting: for pairs of horizontal lines x pairs of side lines, and every assignment of those
   lines to court-model lines (e.g. "this horizontal is the far baseline, that one the near short
   service line"), compute the homography and score it by how many points of ALL 12 projected court
   lines land on white pixels. Best hypothesis -> local refinement of the 4 corners.
The fit score (fraction of court-model line points that land on white pixels) doubles as a
"this is a badminton court" confidence for the image gate.
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH
from ..court import court_lines
from .camera import COURT_CORNERS_M, apply_h, order_corners

H_MODEL = [0.0, 0.76, 4.72, 8.68, 12.64, 13.4]    # horizontal court lines (y, metres)
X_MODEL = [0.0, 0.46, 5.64, 6.1]                   # side lines (x, metres)


def _model_points(step=0.12):
    pts = []
    for (x0, y0), (x1, y1) in court_lines():
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) / step))
        t = np.linspace(0, 1, n)
        pts.append(np.column_stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]))
    return np.vstack(pts)


MODEL_PTS = _model_points()


def court_mat_mask(img: np.ndarray) -> np.ndarray | None:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= 35) & (h <= 100) & (s >= 50) & (v >= 60)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.04 * img.shape[0] * img.shape[1]:
        return None
    comp = (lab == i).astype(np.uint8)
    hull = cv2.convexHull(cv2.findNonZero(comp))
    mask = np.zeros_like(comp)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask


def white_line_mask(img: np.ndarray, region: np.ndarray | None) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13)))
    # thin far-court lines are only 1-2 px wide and blend with the mat: use a relative threshold
    m = ((hsv[..., 1] < 95) & (hsv[..., 2] > 120) & (tophat > 14)).astype(np.uint8)
    if region is not None:
        m &= cv2.dilate(region, np.ones((25, 25), np.uint8))
    return m


def _cluster(values, weights, tol):
    order = np.argsort(values)
    clusters = []
    for i in order:
        if clusters and abs(values[i] - clusters[-1]["v"]) < tol:
            c = clusters[-1]
            c["idx"].append(i)
            c["w"] += weights[i]
            c["v"] = np.average(values[c["idx"]], weights=weights[c["idx"]])
        else:
            clusters.append({"v": values[i], "w": weights[i], "idx": [i]})
    return clusters


def _fit_line(segs):
    pts = np.vstack([segs[:, :2], segs[:, 2:]]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    p, q = np.array([x0, y0, 1.0]), np.array([x0 + vx, y0 + vy, 1.0])
    return np.cross(p, q)


def _intersect(l1, l2):
    p = np.cross(l1, l2)
    return None if abs(p[2]) < 1e-9 else p[:2] / p[2]


class _Scorer:
    def __init__(self, white: np.ndarray, mat: np.ndarray | None):
        self.w = cv2.dilate(white, np.ones((5, 5), np.uint8)).astype(bool)
        self.mat = None if mat is None else cv2.dilate(mat, np.ones((31, 31), np.uint8)).astype(bool)
        self.h, self.wd = white.shape

    def score(self, H_m2i: np.ndarray) -> float:
        if not plausible_court(corners_from_h(H_m2i), self.wd, self.h):
            return 0.0
        p = np.column_stack([MODEL_PTS, np.ones(len(MODEL_PTS))]) @ H_m2i.T
        if np.any(p[:, 2] <= 0):
            return 0.0
        uv = p[:, :2] / p[:, 2:3]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < self.wd) & (uv[:, 1] >= 0) & (uv[:, 1] < self.h)
        if inside.mean() < 0.6:
            return 0.0
        u = uv[inside].astype(int)
        hits = self.w[u[:, 1], u[:, 0]]
        s = hits.sum() / len(uv)
        if self.mat is not None:
            s -= 0.5 * (~self.mat[u[:, 1], u[:, 0]]).mean()
        return float(s)


def plausible_court(c: np.ndarray, w: int, h: int) -> bool:
    """Broadcast-view sanity: convex, far edge above & narrower than near edge, reasonable size."""
    c = np.asarray(c, dtype=float)
    if not np.all(np.isfinite(c)):
        return False
    fl, fr, nr, nl = c
    if not (fr[0] > fl[0] and nr[0] > nl[0]):
        return False
    if not (nl[1] > fl[1] + 0.1 * h and nr[1] > fr[1] + 0.1 * h):
        return False
    far_w, near_w = fr[0] - fl[0], nr[0] - nl[0]
    if not (0.25 < far_w / near_w <= 1.08):
        return False
    if not cv2.isContourConvex(c.astype(np.float32).reshape(-1, 1, 2)):
        return False
    area = cv2.contourArea(c.astype(np.float32))
    return 0.04 * w * h < area < 1.5 * w * h


def _h_from_lines(top, bot, left, right, ytop, ybot, xl, xr):
    pts = [_intersect(top, left), _intersect(top, right), _intersect(bot, right), _intersect(bot, left)]
    if any(p is None for p in pts):
        return None, None
    img_pts = np.array(pts, dtype=np.float64)
    mdl = np.array([[xl, ytop], [xr, ytop], [xr, ybot], [xl, ybot]], dtype=np.float64)
    H, _ = cv2.findHomography(mdl, img_pts)
    return H, img_pts


def corners_from_h(H_m2i: np.ndarray) -> np.ndarray:
    return apply_h(H_m2i, COURT_CORNERS_M)


def detect_court(img: np.ndarray) -> dict:
    """Return {'corners': (4,2) or None, 'score': fit score in [0,1], 'mat_fraction': float}."""
    h, w = img.shape[:2]
    mat = court_mat_mask(img)
    mat_frac = 0.0 if mat is None else float(mat.mean())
    white = white_line_mask(img, mat)
    segs = cv2.HoughLinesP(white, 1, np.pi / 360, threshold=40, minLineLength=int(0.035 * w), maxLineGap=12)
    fail = {"corners": None, "score": 0.0, "mat_fraction": mat_frac}
    if segs is None:
        return fail
    segs = np.asarray(segs).reshape(-1, 4).astype(float)
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    length = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dy, dx)) % 180
    dev = np.minimum(ang, 180 - ang)
    horiz = dev < 7
    slant = (dev > 20) & (dev < 88)
    if horiz.sum() < 2 or slant.sum() < 2:
        return fail

    Hs = segs[horiz]
    yc = Hs[:, 1] + (w / 2 - Hs[:, 0]) * (Hs[:, 3] - Hs[:, 1]) / np.where(np.abs(Hs[:, 2] - Hs[:, 0]) < 1e-6, 1e-6, Hs[:, 2] - Hs[:, 0])
    hcl = sorted(_cluster(yc, length[horiz], 5), key=lambda c: -c["w"])[:7]
    hlines = sorted([(c["v"], _fit_line(Hs[c["idx"]])) for c in hcl], key=lambda t: t[0])

    S = segs[slant]
    slope = (S[:, 2] - S[:, 0]) / np.where(np.abs(S[:, 3] - S[:, 1]) < 1e-6, 1e-6, S[:, 3] - S[:, 1])
    ymid = h * 0.6
    xm = S[:, 0] + (ymid - S[:, 1]) * slope
    side = []
    for sel in (slope < 0, slope > 0):
        if sel.sum() == 0:
            return fail
        cl = sorted(_cluster(xm[sel], length[slant][sel], 8), key=lambda c: -c["w"])[:4]
        side.append([_fit_line(S[sel][c["idx"]]) for c in cl])

    scorer = _Scorer(white, mat)
    best = (0.0, None)
    xpairs = [(0.0, 6.1), (0.46, 5.64), (0.0, 5.64), (0.46, 6.1)]
    ypairs = [(a, b) for a, b in itertools.combinations(H_MODEL, 2) if b - a > 3.0]
    for (i, (yi, lt)), (j, (yj, lb)) in itertools.combinations(enumerate(hlines), 2):
        if yj - yi < 0.12 * h:
            continue
        for L in side[0]:
            for R in side[1]:
                for ya, yb in ypairs:
                    for xl, xr in xpairs:
                        H, _ = _h_from_lines(lt, lb, L, R, ya, yb, xl, xr)
                        if H is None:
                            continue
                        s = scorer.score(H)
                        if s > best[0]:
                            best = (s, H)
    if best[1] is None:
        return fail
    corners = corners_from_h(best[1])
    corners, score = _refine(corners, scorer, best[0], w)
    return {"corners": order_corners(corners), "score": float(score), "mat_fraction": mat_frac}


def _refine(corners, scorer, score, w, iters=60):
    """Greedy coordinate search on the 4 corners (sub-pixel-ish polish of the best hypothesis)."""
    best = corners.copy()
    step = max(2.0, w / 400)
    for _ in range(iters):
        improved = False
        for k in range(4):
            for d in ((step, 0), (-step, 0), (0, step), (0, -step)):
                c = best.copy()
                c[k] += d
                H, _ = cv2.findHomography(COURT_CORNERS_M, c)
                if H is None:
                    continue
                s = scorer.score(H)
                if s > score + 1e-4:
                    best, score, improved = c, s, True
        if not improved:
            step /= 2
            if step < 0.5:
                break
    return best, score


def detect_court_corners(img: np.ndarray, min_score: float = 0.35):
    """Backward-compatible wrapper: (corners or None, confidence)."""
    r = detect_court(img)
    if r["corners"] is None or r["score"] < min_score:
        return None, r["score"]
    return r["corners"], r["score"]
