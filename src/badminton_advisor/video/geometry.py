"""Court geometry helpers shared by the video stages (pure numpy/OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y
from ..vision.camera import COURT_CORNERS_M, CourtCamera, apply_h
from ..physics.flight import NET_HEIGHT


def court_to_image_h(corners_px) -> np.ndarray:
    H, _ = cv2.findHomography(COURT_CORNERS_M, np.asarray(corners_px, float).reshape(4, 2))
    return H


def image_to_court_h(corners_px) -> np.ndarray:
    H, _ = cv2.findHomography(np.asarray(corners_px, float).reshape(4, 2), COURT_CORNERS_M)
    return H


class CourtGeom:
    """Everything derived from one court fit (corners in work-scale pixels)."""

    def __init__(self, corners_px, width: int, height: int):
        self.corners = np.asarray(corners_px, float).reshape(4, 2)
        self.w, self.h = width, height
        self.H_i2c = image_to_court_h(self.corners)
        self.H_c2i = court_to_image_h(self.corners)
        self.cam = CourtCamera(self.H_c2i, width, height)
        self.diag = float(np.hypot(width, height))

    def to_court(self, pts) -> np.ndarray:
        return apply_h(self.H_i2c, pts)

    def to_image(self, pts_xy) -> np.ndarray:
        return apply_h(self.H_c2i, pts_xy)

    def project3d(self, pts) -> np.ndarray:
        return self.cam.project(pts)

    def net_top_y(self, x_px: float) -> float:
        """Image row of the net tape at image column x_px (approx., via the centre of the net)."""
        a = self.cam.project([[0.0, NET_Y, NET_HEIGHT], [COURT_WIDTH, NET_Y, NET_HEIGHT]])
        t = np.clip((x_px - a[0, 0]) / max(1e-6, a[1, 0] - a[0, 0]), 0, 1)
        return float(a[0, 1] + t * (a[1, 1] - a[0, 1]))

    def net_base_y(self, x_px: float) -> float:
        a = self.to_image([[0.0, NET_Y], [COURT_WIDTH, NET_Y]])
        t = np.clip((x_px - a[0, 0]) / max(1e-6, a[1, 0] - a[0, 0]), 0, 1)
        return float(a[0, 1] + t * (a[1, 1] - a[0, 1]))

    def px_per_m(self, xy) -> float:
        return self.cam.pixels_per_metre(float(xy[0]), float(xy[1]))

    def to_dict(self) -> dict:
        return {"corners": self.corners.round(2).tolist(), "w": self.w, "h": self.h, "P": self.cam.P.round(6).tolist()}


def in_court(xy, margin: float = 0.0, singles: bool = False) -> bool:
    x, y = float(xy[0]), float(xy[1])
    x0 = 0.46 if singles else 0.0
    return (x0 - margin <= x <= COURT_WIDTH - x0 + margin) and (-margin <= y <= COURT_LENGTH + margin)
