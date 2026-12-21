"""Court <-> image geometry: homographies and a simple pinhole camera for synthetic frames."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH

# Court corner order used everywhere in the vision code and the UI:
#   0 far-left, 1 far-right, 2 near-right, 3 near-left   (doubles outer corners, A = near side)
COURT_CORNERS_M = np.array(
    [[0.0, 0.0], [COURT_WIDTH, 0.0], [COURT_WIDTH, COURT_LENGTH], [0.0, COURT_LENGTH]], dtype=np.float64
)


def homography_from_corners(corners_px) -> np.ndarray:
    """H mapping image pixels -> court metres from the 4 clicked/detected corners."""
    src = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    H, _ = cv2.findHomography(src, COURT_CORNERS_M)
    if H is None:
        raise ValueError("degenerate court corners")
    return H


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def order_corners(pts) -> np.ndarray:
    """Order 4 image points as far-left, far-right, near-right, near-left (broadcast view)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    by_y = pts[np.argsort(pts[:, 1])]
    far = by_y[:2][np.argsort(by_y[:2, 0])]
    near = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.array([far[0], far[1], near[1], near[0]])


class PinholeCamera:
    """Look-at pinhole camera; world = (x across, y along court from far baseline, z up) in metres."""

    def __init__(self, width=1280, height=720, position=(3.05, 38.0, 10.0), target=(3.05, 3.0, 0.0), fov_deg=25.0):
        # defaults fitted to the median annotated court corners of ShuttleSet broadcast videos
        self.w, self.h = width, height
        self.C = np.asarray(position, dtype=float)
        fwd = np.asarray(target, dtype=float) - self.C
        fwd /= np.linalg.norm(fwd)
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        # camera axes: x right, y down, z forward.  Court x grows to image-left when looking toward
        # -y, so flip "right" to keep court x increasing to image-right (as in broadcast footage).
        self.R = np.stack([-right, down, fwd])
        self.f = 0.5 * width / np.tan(np.radians(fov_deg) / 2)

    def project(self, P) -> tuple[np.ndarray, np.ndarray]:
        P = np.atleast_2d(np.asarray(P, dtype=float))
        Pc = (P - self.C) @ self.R.T
        z = Pc[:, 2]
        u = self.f * Pc[:, 0] / z + self.w / 2
        v = self.f * Pc[:, 1] / z + self.h / 2
        return np.column_stack([u, v]), z

    def court_corners_px(self) -> np.ndarray:
        pts = np.column_stack([COURT_CORNERS_M, np.zeros(4)])
        return self.project(pts)[0]


# --------------------------------------------------------------------------- 3-D camera from a homography
class CourtCamera:
    """Full 3x4 projection recovered from the court homography (Zhang-style).

    Assumes square pixels, zero skew and the principal point at the image centre, which holds well
    for broadcast cameras. World frame = court metres (x across, y far->near) with z = height
    above the floor (metres).
    """

    def __init__(self, H_court_to_img: np.ndarray, width: int, height: int):
        H = np.asarray(H_court_to_img, dtype=np.float64)
        cx, cy = width / 2.0, height / 2.0
        T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
        Hc = T @ H  # principal point moved to the origin
        h1, h2 = Hc[:, 0], Hc[:, 1]
        # r1.r2 = 0 and |r1| = |r2| with K = diag(f, f, 1) -> two estimates of f^2
        f2s = []
        d1 = h1[2] * h2[2]
        if abs(d1) > 1e-12:
            f2s.append(-(h1[0] * h2[0] + h1[1] * h2[1]) / d1)
        d2 = h1[2] ** 2 - h2[2] ** 2
        if abs(d2) > 1e-12:
            f2s.append(-((h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2)) / d2)
        f2s = [f for f in f2s if f > 0]
        f = float(np.sqrt(np.median(f2s))) if f2s else 1.2 * width
        self.f = f
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        M = np.linalg.inv(K) @ H
        lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
        r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
        if t[2] < 0:  # camera must be in front of the court
            r1, r2, t = -r1, -r2, -t
        r3 = np.cross(r1, r2)
        P = K @ np.column_stack([r1, r2, r3, t])
        # choose the sign of the z axis so that "up" moves points up in the image
        ground = P @ np.array([3.05, 6.7, 0, 1.0])
        up = P @ np.array([3.05, 6.7, 1.0, 1.0])
        if up[1] / up[2] > ground[1] / ground[2]:
            P = K @ np.column_stack([r1, r2, -r3, t])
        self.P = P
        self.K = K
        self.width, self.height = width, height

    def project(self, pts3d) -> np.ndarray:
        X = np.asarray(pts3d, dtype=np.float64)
        shp = X.shape[:-1]
        X = X.reshape(-1, 3)
        p = np.column_stack([X, np.ones(len(X))]) @ self.P.T
        uv = p[:, :2] / p[:, 2:3]
        return uv.reshape(*shp, 2)

    def pixels_per_metre(self, x, y) -> float:
        a = self.project([[x, y, 0.0]])[0]
        b = self.project([[x, y, 1.0]])[0]
        return float(np.hypot(*(a - b)))
