import importlib.util
import json

import cv2
import numpy as np
import pytest

from badminton_advisor.config import ASSETS_DIR
from badminton_advisor.vision.court_detect import detect_court
from badminton_advisor.vision.gate import evaluate_gate

needs_yolo = pytest.mark.skipif(importlib.util.find_spec("ultralytics") is None, reason="ultralytics not installed")


def _negatives():
    imgs = []
    try:
        import skimage.data as d

        for n in ("astronaut", "coffee", "chelsea", "rocket", "camera"):
            im = getattr(d, n)()
            im = im if im.ndim == 3 else np.stack([im] * 3, -1)
            imgs.append(cv2.cvtColor(im[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR))
    except Exception:  # noqa: BLE001
        pass
    txt = np.full((720, 1280, 3), 255, np.uint8)
    for i in range(15):
        cv2.putText(txt, "The quick brown fox jumps over the lazy dog", (40, 50 + 40 * i), 0, 1, (0, 0, 0), 2)
    imgs.append(txt)
    green = np.zeros((720, 1280, 3), np.uint8)
    green[:] = (40, 150, 60)
    imgs.append(green)
    return imgs


@pytest.mark.parametrize("idx", range(len(_negatives())))
def test_gate_rejects_non_badminton(idx):
    img = _negatives()[idx]
    court = detect_court(img)
    g = evaluate_gate(court, [])
    assert not g["is_rally"] and g["reasons"]


def test_court_fit_on_synthetic_frame():
    img = cv2.imread(str(ASSETS_DIR / "sample_frame.jpg"))
    gt = json.loads((ASSETS_DIR / "sample_frame_gt.json").read_text())
    court = detect_court(img)
    assert court["score"] > 0.8
    assert np.abs(court["corners"] - np.array(gt["corners_px"])).max() < 6


@needs_yolo
def test_gate_accepts_rally_and_rejects_empty_court():
    from badminton_advisor.app.vision_worker import run_vision as analyze_image
    from badminton_advisor.vision.synthetic import PlayerSpec, render_frame

    out = analyze_image(cv2.imread(str(ASSETS_DIR / "sample_frame.jpg")))
    assert out["gate"]["is_rally"]
    empty, _ = render_frame(PlayerSpec(x=-30, y=40, facing=-1), PlayerSpec(x=-30, y=-40), seed=1)
    out = analyze_image(empty)
    assert not out["gate"]["is_rally"]
