"""Reading the broadcast scoreboard overlay (pure numpy/OpenCV, no OCR binaries).

BWF broadcasts show the score in a corner box: two rows (one per player), each ending in the
current game score as white digits on a dark tile. We
1. find bright glyph-sized blobs in the top band of the frame, group them into 1-2 digit clusters
   that sit on a dark tile, and keep pairs of clusters stacked vertically (the two score rows);
2. read each glyph by normalised cross-correlation against digit templates rendered from a set of
   bold sans-serif fonts (models/digit_templates.npz, built by `build_templates()`), with small
   shifts and stroke-width variations baked in;
3. vote over several frames per moment.
Readings with low template confidence are dropped (the caller then falls back to physics).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import MODELS_DIR

TEMPLATES_FILE = MODELS_DIR / "digit_templates.npz"
GW, GH = 16, 24
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
    "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBold.otf",
    "/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/google-fonts/ofl/firasans/FiraSans-Bold.ttf",
    "/usr/share/fonts/truetype/google-fonts/ofl/firasans/FiraSans-SemiBold.ttf",
    "/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]


def normalise_glyph(binary: np.ndarray) -> np.ndarray | None:
    """Crop to the ink, scale to GH rows keeping the aspect, centre in a GW x GH box, zero-mean."""
    ys, xs = np.where(binary > 0)
    if len(xs) < 4:
        return None
    g = binary[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.float32)
    h, w = g.shape
    nw = max(1, min(GW, int(round(w * GH / h))))
    g = cv2.resize(g, (nw, GH), interpolation=cv2.INTER_AREA)
    out = np.zeros((GH, GW), np.float32)
    x0 = (GW - nw) // 2
    out[:, x0:x0 + nw] = g
    out -= out.mean()
    n = np.linalg.norm(out)
    return out / n if n > 1e-6 else None


def build_templates(out: Path = TEMPLATES_FILE) -> int:
    """Render digits 0-9 in the available bold sans fonts (with erosion/dilation variants)."""
    from PIL import Image, ImageDraw, ImageFont

    T, L = [], []
    for f in FONT_CANDIDATES:
        if not Path(f).exists():
            continue
        for size in (28, 40):
            font = ImageFont.truetype(f, size)
            for d in range(10):
                im = Image.new("L", (size * 2, size * 2), 0)
                ImageDraw.Draw(im).text((size // 2, size // 4), str(d), fill=255, font=font)
                a = (np.array(im) > 127).astype(np.uint8)
                for k in (-1, 0, 1):
                    b = a if k == 0 else (cv2.dilate(a, np.ones((2, 2), np.uint8)) if k > 0 else cv2.erode(a, np.ones((2, 2), np.uint8)))
                    g = normalise_glyph(b)
                    if g is not None:
                        T.append(g)
                        L.append(d)
    T = np.array(T, np.float32)
    np.savez_compressed(out, templates=T, labels=np.array(L, np.int8))
    return len(T)


_TPL = None


def _templates():
    global _TPL
    if _TPL is None:
        if not TEMPLATES_FILE.exists():
            return None
        z = np.load(TEMPLATES_FILE)
        _TPL = (z["templates"].reshape(len(z["templates"]), -1), z["labels"].astype(int))
    return _TPL


def read_glyph(binary: np.ndarray):
    tp = _templates()
    g = normalise_glyph(binary)
    if tp is None or g is None:
        return None, 0.0
    T, L = tp
    c = T @ g.ravel()
    best = np.full(10, -1.0)
    np.maximum.at(best, L, c)
    d = int(np.argmax(best))
    srt = np.sort(best)
    return d, float(best[d]) - 0.25 * float(max(0.0, srt[-2]))   # margin-aware confidence


def find_score_rows(gray: np.ndarray, band: float = 0.24):
    band = min(1.0, band * max(1.0, (gray.shape[1] * 9 / 16) / gray.shape[0]))  # band is relative to a 16:9 frame
    """Locate the two score clusters. Returns [(x0, y0, x1, y1) row1, row2] in px, or None."""
    H, W = gray.shape[:2]
    top = gray[: int(band * H)]
    H = W * 9 / 16   # glyph sizes are relative to a 16:9 frame (the input may be a top-band crop)
    bright = (top > 185).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bright, 8)
    hmin, hmax = max(6, int(0.011 * H)), int(0.05 * H)
    glyphs = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if hmin <= h <= hmax and 0.12 * h <= w <= 0.95 * h and a >= 0.18 * w * h:
            glyphs.append((x, y, w, h))
    if len(glyphs) < 2:
        return None
    glyphs.sort()
    clusters = []
    for g in glyphs:
        for c in clusters:
            lx, ly, lw, lh = c[-1]
            if abs((g[1] + g[3] / 2) - (ly + lh / 2)) < 0.3 * lh and abs(g[3] - lh) < 0.3 * lh and 0 <= g[0] - (lx + lw) < 0.6 * lh:
                c.append(g)
                break
        else:
            clusters.append([g])
    cand = []
    for c in clusters:
        if len(c) > 2:
            continue
        x0 = min(g[0] for g in c)
        y0 = min(g[1] for g in c)
        x1 = max(g[0] + g[2] for g in c)
        y1 = max(g[1] + g[3] for g in c)
        h = y1 - y0
        pad = int(0.35 * h) + 1
        ring = top[max(0, y0 - pad): y1 + pad, max(0, x0 - pad): x1 + pad]
        # digits sit on a dark tile: the surroundings of the cluster (excluding the ink) are dark
        if ring.size == 0 or np.median(ring) > 120:
            continue
        cand.append((x0, y0, x1, y1))
    pairs = []
    for i, a in enumerate(cand):
        for b in cand[i + 1:]:
            ha, hb = a[3] - a[1], b[3] - b[1]
            if abs(ha - hb) > 0.25 * max(ha, hb):
                continue
            up, dn = (a, b) if a[1] < b[1] else (b, a)
            gap = dn[1] - up[3]
            if not (-0.1 * ha <= gap <= 1.6 * ha):
                continue
            if abs(up[2] - dn[2]) > 1.2 * ha:   # right-aligned score column
                continue
            pairs.append((up, dn))
    if not pairs:
        return None
    # the score box is the top-most pair group; previous games' columns sit to the left of the
    # current game, so take the right-most column in that group (and report how many columns)
    ytop = min(p[0][1] for p in pairs)
    hh = pairs[0][0][3] - pairs[0][0][1]
    group = sorted([p for p in pairs if p[0][1] - ytop <= hh], key=lambda p: p[0][2])
    up, dn = group[-1]
    return [up, dn, len(group)]


def read_cluster(gray, box):
    x0, y0, x1, y1 = box
    crop = gray[y0: y1, x0: x1]
    b = (crop > 185).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    comps = sorted([(st[i][0], i) for i in range(1, n) if st[i][3] >= 0.6 * (y1 - y0)])
    digits, conf = [], []
    for _, i in comps:
        d, c = read_glyph((lab == i).astype(np.uint8))
        if d is None:
            return None, 0.0
        digits.append(d)
        conf.append(c)
    if not digits or len(digits) > 2:
        return None, 0.0
    val = int("".join(map(str, digits)))
    if val > 30:
        return None, 0.0
    return val, float(min(conf))


def read_scoreboard(frame_bgr_or_gray, min_conf: float = 0.55):
    """-> {'scores': (row1, row2), 'conf': c, 'boxes': [...]} or None."""
    g = frame_bgr_or_gray if frame_bgr_or_gray.ndim == 2 else cv2.cvtColor(frame_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    # upscale small frames so 1-digit glyphs have enough pixels
    s = 1.0
    if g.shape[1] < 1240:
        s = 1280.0 / g.shape[1]
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    rows = find_score_rows(g)
    if rows is None:
        return None
    n_cols = rows[2]
    rows = rows[:2]
    vals, confs = [], []
    for box in rows:
        v, c = read_cluster(g, box)
        if v is None or c < min_conf:
            return None
        vals.append(v)
        confs.append(c)
    return {"scores": tuple(vals), "conf": float(min(confs)), "game": int(n_cols), "boxes": [[round(v / s, 1) for v in b] for b in rows]}


def vote(readings):
    """Most common (row1, row2) among several frames' readings (None if no majority)."""
    rs = [r["scores"] for r in readings if r]
    if not rs:
        return None
    vals, counts = np.unique(np.array(rs), axis=0, return_counts=True)
    k = int(np.argmax(counts))
    if counts[k] < max(1, 0.5 * len(rs)):
        return None
    return (int(vals[k][0]), int(vals[k][1]))
