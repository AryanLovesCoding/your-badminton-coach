import importlib.util

import cv2

import numpy as np
import pytest

from badminton_advisor.vision.camera import apply_h, homography_from_corners
from badminton_advisor.vision.court_detect import detect_court_corners
from badminton_advisor.vision.synthetic import demo_scene, render_frame


@pytest.fixture(scope="module")
def frame():
    return render_frame(*demo_scene(), seed=3)


def test_auto_court_detection_on_synthetic_frame(frame):
    img, gt = frame
    corners, conf = detect_court_corners(img)
    assert corners is not None and conf > 0
    assert np.abs(corners - np.array(gt["corners_px"])).max() < 6


def test_homography_maps_feet_to_court_positions(frame):
    img, gt = frame
    H = homography_from_corners(gt["corners_px"])
    for p in ("A", "B"):
        xy = apply_h(H, [gt[p]["feet_px"]])[0]
        assert np.allclose(xy, gt[p]["court_xy"], atol=0.05)


@pytest.mark.skipif(importlib.util.find_spec("ultralytics") is None, reason="ultralytics not installed")
def test_full_pipeline_locates_players(frame):
    from badminton_advisor.app.vision_worker import run_vision as analyze_image

    img, gt = frame
    out = analyze_image(img)
    assert out["pose_backend"] == "yolo-pose"
    for p in ("A", "B"):
        assert out["players"][p] is not None
        err = np.hypot(*(np.array(out["players"][p]["court_xy"]) - gt[p]["court_xy"]))
        assert err < 0.4, f"{p} localisation error {err:.2f} m"
    assert out["players"]["B"]["stance"] is not None


def test_swap_puts_far_player_in_hitter_frame(frame):
    pytest.importorskip("ultralytics")
    from badminton_advisor.app.vision_worker import run_vision as analyze_image

    img, gt = frame
    out = analyze_image(img, swap=True)
    a = out["players"]["A"]["court_xy"]
    assert a[1] > 6.7  # the (far) advised player is rotated onto the near half


def test_camera_from_homography_recovers_3d_projection():
    from badminton_advisor.vision.camera import CourtCamera, PinholeCamera

    cam = PinholeCamera()
    H = np.linalg.inv(homography_from_corners(cam.court_corners_px()))
    cc = CourtCamera(H, cam.w, cam.h)
    P = np.array([[3.05, 6.7, 1.55], [1.0, 2.0, 3.0], [5.0, 11.0, 2.5]])
    assert np.abs(cc.project(P) - cam.project(P)[0]).max() < 0.5


def test_landing_inference_from_one_frame():
    import json

    from badminton_advisor.config import ASSETS_DIR
    from badminton_advisor.physics.flight import infer_incoming
    from badminton_advisor.vision.camera import CourtCamera, PinholeCamera

    gt = json.loads((ASSETS_DIR / "sample_frame_gt.json").read_text())
    cam = PinholeCamera()
    cc = CourtCamera(np.linalg.inv(homography_from_corners(cam.court_corners_px())), cam.w, cam.h)
    prior = {"clear": 0.4, "drop": 0.2, "smash": 0.15, "drive": 0.1, "lift": 0.1, "net_shot": 0.05}
    est = infer_incoming(cc, gt["shuttle"]["px"], gt["B"]["court_xy"], prior)
    assert est.evidence == "shuttle"
    assert max(est.type_probs, key=est.type_probs.get) == "clear"
    assert np.hypot(*(est.landing_mean - np.array(gt["landing"]))) < 1.5
    assert est.fit_px < 3


def test_shuttle_detector_on_synthetic_frame():
    import json

    from badminton_advisor.config import ASSETS_DIR
    from badminton_advisor.vision.shuttle import get_shuttle_detector

    img = cv2.imread(str(ASSETS_DIR / "sample_frame.jpg"))
    gt = json.loads((ASSETS_DIR / "sample_frame_gt.json").read_text())
    d = get_shuttle_detector().detect(img, court_poly=np.array(gt["corners_px"]))
    assert d.xy is not None
    assert np.hypot(d.xy[0] - gt["shuttle"]["px"][0], d.xy[1] - gt["shuttle"]["px"][1]) < 10
