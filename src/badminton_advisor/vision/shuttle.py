"""Single-frame shuttlecock detection.

1. `ShuttleNet` - a small fully-convolutional heat-map network (~0.3 M params) trained on real
   broadcast frames with shuttle labels (TrackNetV3 sample data, see scripts/train_shuttle.py).
   Unlike TrackNet it sees ONE frame (the user uploads a photo), so it must rely on appearance
   (small, bright, feather-cone blob) and context rather than motion.
2. Classical fallback - bright, small, roughly-isotropic blobs that are not part of the white court
   lines, scored by contrast; used when torch / the weights are unavailable.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from ..config import MODELS_DIR

log = logging.getLogger(__name__)
WEIGHTS = MODELS_DIR / "shuttle_net.pt"
STRIDE = 2  # output heat-map resolution = input / 2

try:  # torch is optional at runtime
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _Block(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.c = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.c(x)

    class ShuttleNet(nn.Module):
        """U-Net-lite: 3 downsamplings, skip connections, heat-map logits at 1/2 resolution."""

        def __init__(self, w=16):
            super().__init__()
            self.e1 = _Block(3, w)            # 1/1
            self.e2 = _Block(w, 2 * w)        # 1/2
            self.e3 = _Block(2 * w, 4 * w)    # 1/4
            self.e4 = _Block(4 * w, 6 * w)    # 1/8
            self.d3 = _Block(6 * w + 4 * w, 4 * w)
            self.d2 = _Block(4 * w + 2 * w, 2 * w)
            self.head = nn.Conv2d(2 * w, 1, 1)
            nn.init.constant_(self.head.bias, -4.6)  # prior p = 0.01 (focal-loss style init)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(F.max_pool2d(e1, 2))
            e3 = self.e3(F.max_pool2d(e2, 2))
            e4 = self.e4(F.max_pool2d(e3, 2))
            d3 = self.d3(torch.cat([F.interpolate(e4, scale_factor=2, mode="nearest"), e3], 1))
            d2 = self.d2(torch.cat([F.interpolate(d3, scale_factor=2, mode="nearest"), e2], 1))
            return self.head(d2)  # logits at 1/2 resolution

    TORCH_OK = True
except Exception:  # noqa: BLE001
    TORCH_OK = False


MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
STD = np.array([0.25, 0.25, 0.25], dtype=np.float32)


def to_tensor(img_bgr: np.ndarray):
    x = (img_bgr[..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


@dataclass
class ShuttleDetection:
    xy: tuple[float, float] | None
    score: float
    method: str
    candidates: list


class ShuttleDetector:
    def __init__(self, weights=WEIGHTS):
        self.net = None
        if TORCH_OK and weights.exists():
            try:
                torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
                self.net = ShuttleNet()
                self.net.load_state_dict(torch.load(weights, map_location="cpu"))
                self.net.eval()
            except Exception as e:  # noqa: BLE001
                log.warning("shuttle net unavailable: %s", e)
                self.net = None
        self.method = "shuttlenet" if self.net is not None else "classical"

    # -------------------------------------------------------------- learned
    def heatmap(self, img: np.ndarray, zoom: float = 1.0) -> np.ndarray:
        h, w = img.shape[:2]
        # the network was trained on 1280x720 broadcast frames; resize anything else to ~that scale, and
        # by `zoom` < 1 when the court is much bigger in the frame than in a broadcast (a closer camera)
        scale = 1280.0 / w if abs(w - 1280) > 64 else 1.0
        scale *= zoom
        im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else img
        H, W = im.shape[:2]
        ph, pw = (-H) % 8, (-W) % 8
        im = cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        with torch.no_grad():
            logit = self.net(to_tensor(im)[None])[0, 0].numpy()
        prob = 1 / (1 + np.exp(-logit))
        prob = prob[: H // STRIDE, : W // STRIDE]
        return prob, scale

    def detect(self, img: np.ndarray, court_poly: np.ndarray | None = None, people_boxes=None,
               thresh: float = 0.5) -> ShuttleDetection:
        if self.net is None:
            return classical_detect(img, court_poly, people_boxes)
        prob, scale = self.heatmap(img, court_zoom(court_poly, img.shape[1]))
        cands = []
        p = prob.copy()
        for _ in range(5):
            idx = np.unravel_index(np.argmax(p), p.shape)
            s = float(p[idx])
            if s < 0.05:
                break
            # refine with a local centroid
            y0, x0 = idx
            win = prob[max(0, y0 - 2): y0 + 3, max(0, x0 - 2): x0 + 3]
            yy, xx = np.mgrid[max(0, y0 - 2): y0 + 3, max(0, x0 - 2): x0 + 3]
            cy, cx = (win * yy).sum() / win.sum(), (win * xx).sum() / win.sum()
            cands.append(((cx * STRIDE + 0.5) / scale, (cy * STRIDE + 0.5) / scale, s))
            p[max(0, y0 - 6): y0 + 7, max(0, x0 - 6): x0 + 7] = 0
        cands = _filter_candidates(cands, img.shape, court_poly)
        if cands and cands[0][2] >= thresh:
            x, y, s = cands[0]
            return ShuttleDetection((float(x), float(y)), float(s), "shuttlenet", cands)
        # consensus fallback: a weaker network peak confirmed by an independent bright-blob detection
        cl = classical_detect(img, court_poly, people_boxes)
        for x, y, s in cands:
            if s < 0.2:
                continue
            for cx, cy, cs in cl.candidates:
                if cs >= 0.75 and np.hypot(cx - x, cy - y) <= 5:
                    return ShuttleDetection((float(x), float(y)), float(s), "shuttlenet+blob", cands)
        return ShuttleDetection(None, float(cands[0][2]) if cands else 0.0, "shuttlenet", cands)


BROADCAST_PPM = 105.0   # court px per metre (mean of the baselines, at 1280 px): real training frames span 80-102


def court_zoom(court_poly, width: int) -> float:
    """Scale factor (<= 1) that brings a close-up court to the broadcast scale the network knows."""
    if court_poly is None:
        return 1.0
    c = np.asarray(court_poly, float).reshape(4, 2)
    k = (1280.0 / width) if abs(width - 1280) > 64 else 1.0
    ppm = 0.5 * (np.hypot(*(c[1] - c[0])) + np.hypot(*(c[2] - c[3]))) / 6.1 * k   # mean of far and near baselines
    return float(np.clip(BROADCAST_PPM / max(ppm, 1e-6), 0.45, 1.0))


def _filter_candidates(cands, shape, court_poly):
    """Keep candidates in a plausible region: above/around the court, not in the scoreboard strip."""
    if court_poly is None:
        return cands
    poly = np.asarray(court_poly, dtype=np.float32)
    x0, x1 = poly[:, 0].min(), poly[:, 0].max()
    top = poly[:, 1].min()
    span = poly[:, 1].max() - top
    posts = _net_post_boxes(poly)
    out = []
    for x, y, s in cands:
        # shuttle can be high above the far baseline (clears) but not far outside the court laterally
        if not (x0 - 0.25 * (x1 - x0) <= x <= x1 + 0.25 * (x1 - x0) and top - 1.3 * span <= y <= poly[:, 1].max() + 0.05 * span):
            continue
        # the net posts and their (often white or shiny) bases look like a shuttle to a single-frame detector
        if any(bx0 <= x <= bx1 and by0 <= y <= by1 for bx0, by0, bx1, by1 in posts):
            continue
        out.append((x, y, s))
    return out


def _net_post_boxes(poly):
    """Image boxes around the two net posts (court corners in COURT_CORNERS_M order): from just below the
    post's foot up to about the tape, and from 0.3 m inside the doubles line to 0.7 m outside it."""
    import cv2 as _cv2

    from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y

    src = np.array([[0, 0], [COURT_WIDTH, 0], [COURT_WIDTH, COURT_LENGTH], [0, COURT_LENGTH]], np.float32)
    H, _ = _cv2.findHomography(src, np.asarray(poly, np.float32))
    if H is None:
        return []

    def img(x, y):
        q = H @ np.array([x, y, 1.0])
        return q[:2] / q[2]

    out = []
    for xin, xout in ((0.3, -0.7), (COURT_WIDTH - 0.3, COURT_WIDTH + 0.7)):
        a, b = img(xin, NET_Y), img(xout, NET_Y)
        ppm = float(np.hypot(*(img(COURT_WIDTH, NET_Y) - img(0.0, NET_Y)))) / COURT_WIDTH   # px per metre at the net
        bx0, bx1 = min(a[0], b[0]), max(a[0], b[0])
        base_y = max(a[1], b[1])
        out.append((bx0, base_y - 1.7 * ppm, bx1, base_y + 0.3 * ppm))
    return out


def classical_detect(img, court_poly=None, people_boxes=None) -> ShuttleDetection:
    """Bright small blob detector (fallback)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.blur(gray, (15, 15))
    tophat = gray - bg
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = ((tophat > 35) & (hsv[..., 1] < 90) & (hsv[..., 2] > 150)).astype(np.uint8)
    # remove line-like structures: opening with small elongated kernels removes nothing for blobs,
    # but connected components that are long and thin (court lines, text) are rejected below.
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    cands = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (2 <= area <= 120) or max(w, h) > 18 or max(w, h) / max(1, min(w, h)) > 3.0:
            continue
        cx, cy = cent[i]
        if people_boxes is not None and any(b[0] - 4 <= cx <= b[2] + 4 and b[1] - 4 <= cy <= b[3] + 4 for b in people_boxes):
            continue
        contrast = float(tophat[lab == i].mean())
        cands.append((float(cx), float(cy), float(min(1.0, contrast / 120.0))))
    cands.sort(key=lambda c: -c[2])
    cands = _filter_candidates(cands, img.shape, court_poly)
    if not cands:
        return ShuttleDetection(None, 0.0, "classical", [])
    return ShuttleDetection(cands[0][:2], cands[0][2], "classical", cands[:5])


_DET: ShuttleDetector | None = None


def get_shuttle_detector() -> ShuttleDetector:
    global _DET
    if _DET is None:
        _DET = ShuttleDetector()
    return _DET
