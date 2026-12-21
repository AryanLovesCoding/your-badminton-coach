"""Person + 2-D pose detection.

Backend order:
  1. Ultralytics YOLO11n-pose (COCO-17 keypoints). Weights (~6 MB, AGPL-3.0, from the official
     ultralytics/assets GitHub release) are downloaded on first use into weights/.
  2. OpenCV HOG person detector - boxes only, no keypoints (stance features unavailable).
If both fail, the UI still works: the user drags the player markers by hand.
"""
from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import WEIGHTS_DIR

log = logging.getLogger(__name__)

YOLO_POSE_WEIGHTS = os.environ.get("BSA_POSE_WEIGHTS", "yolo11n-pose.pt")
YOLO_POSE_URL = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{YOLO_POSE_WEIGHTS}"


@dataclass
class Person:
    bbox: list[float]                 # x1, y1, x2, y2
    score: float
    keypoints: np.ndarray | None = None   # (17, 3) COCO x, y, conf
    meta: dict = field(default_factory=dict)

    def feet_px(self) -> tuple[float, float]:
        if self.keypoints is not None:
            ank = self.keypoints[[15, 16]]
            good = ank[ank[:, 2] > 0.3]
            if len(good):
                # ankles sit ~8-10 cm above the floor: push the contact point down by ~4.5 % of
                # the person's box height (measured on rendered frames with known ground truth)
                bh = self.bbox[3] - self.bbox[1]
                return float(good[:, 0].mean()), float(good[:, 1].max() + 0.045 * bh)
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, y2


def ensure_weights(name: str = YOLO_POSE_WEIGHTS) -> str:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    path = WEIGHTS_DIR / name
    if not path.exists():
        url = YOLO_POSE_URL if name == YOLO_POSE_WEIGHTS else f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}"
        log.info("downloading pose weights %s", url)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return str(path)


class PoseDetector:
    def __init__(self, backend: str = "auto"):
        self.backend = None
        self.model = None
        self.error = None
        if backend in ("auto", "yolo"):
            try:
                from ultralytics import YOLO

                self.model = YOLO(ensure_weights())
                self.backend = "yolo-pose"
            except Exception as e:  # noqa: BLE001 - any failure -> fallback
                self.error = f"YOLO pose unavailable: {e}"
                log.warning(self.error)
        if self.backend is None:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.backend = "opencv-hog"

    def detect(self, img: np.ndarray, conf: float = 0.15) -> list[Person]:
        if self.backend == "yolo-pose":
            # upscale small frames a little - far-side players are often < 120 px tall
            res = self.model(img, verbose=False, conf=conf, imgsz=max(640, min(1280, int(max(img.shape[:2]) / 32) * 32)))[0]
            out = []
            if res.boxes is None:
                return out
            boxes = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
            for i in range(len(boxes)):
                out.append(Person(boxes[i].tolist(), float(scores[i]), None if kps is None else kps[i]))
            return out
        rects, weights = self.hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=1.05)
        return [Person([float(x), float(y), float(x + w), float(y + h)], float(s))
                for (x, y, w, h), s in zip(rects, np.ravel(weights))]


_DETECTOR: PoseDetector | None = None


def get_detector() -> PoseDetector:
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = PoseDetector()
    return _DETECTOR
