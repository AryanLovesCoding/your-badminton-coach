"""v5 coaching: safe targets, the draw sanity check, phase windows, shot clips, explanations, thumbnails,
colour-agnostic mat detection, partial court views and the photo phase check."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from badminton_advisor.config import COURT_LENGTH, COURT_WIDTH, NET_Y, SINGLES_MARGIN
from badminton_advisor.models.advisor import BUNDLE_FILE
from badminton_advisor.video import advice as ADV
from badminton_advisor.video.geometry import CourtGeom

ROOT = Path(__file__).resolve().parents[1]
REAL = sorted((ROOT / "data" / "real_frames").glob("*.jpg"))
needs_bundle = pytest.mark.skipif(not BUNDLE_FILE.exists(), reason="model bundle missing")


@pytest.fixture(scope="module")
def planner():
    from badminton_advisor.models.advisor import Advisor
    from badminton_advisor.models.planner import Planner

    return Planner(Advisor.load())


@pytest.fixture(scope="module")
def geom():
    # a broadcast-like camera (corners of a real TrackNetV3 fit)
    return CourtGeom(np.array([[436, 269], [842, 268], [977, 643], [306, 643]], float), 1280, 720)


@pytest.fixture(scope="module")
def synth_frame():
    from badminton_advisor.vision.synthetic import demo_scene, render_frame

    a, b = demo_scene()
    img, gt = render_frame(a, b, seed=1)
    return img, gt


# ------------------------------------------------------------------------------------ targets
@needs_bundle
@pytest.mark.parametrize("contact,b_xy,prev", [((3.0, 11.0, 2.8), (3.0, 2.5), "clear"), ((1.2, 8.0, 0.8), (4.5, 4.0), "drop"),
                                               ((5.0, 12.5, 1.0), (1.0, 1.5), "smash"), ((3.0, 7.6, 1.7), (3.0, 3.0), "net_shot")])
def test_every_recommended_target_is_inside_the_court_with_a_margin(planner, contact, b_xy, prev):
    from badminton_advisor.models.planner import TARGET_MARGIN

    g = planner.shot_grid(contact, b_xy, prev, 5, "advanced", "advanced", None)
    xy = planner.cells[g["agg"]["cell"].to_numpy()]
    m = TARGET_MARGIN - 1e-6
    assert (xy[:, 0] >= SINGLES_MARGIN + m).all() and (xy[:, 0] <= COURT_WIDTH - SINGLES_MARGIN - m).all()
    assert (xy[:, 1] >= m).all() and (xy[:, 1] <= NET_Y - m).all()


@needs_bundle
def test_photo_plan_targets_and_drawn_flight_stay_safe(planner):
    p = planner.plan((3.0, 10.5), (3.2, 2.8), incoming={"type": "clear", "landing": [2.0, 12.0]})
    for o in p["options"]:
        x, y = o["target"]
        assert SINGLES_MARGIN + 0.3 - 1e-6 <= x <= COURT_WIDTH - SINGLES_MARGIN - 0.3 + 1e-6 and 0.3 - 1e-6 <= y <= NET_Y - 0.3 + 1e-6


# ------------------------------------------------------------------------------------ geometry and drawing
def test_draw_check_rejects_off_court_low_fit_and_flipped_cameras(geom):
    assert ADV.draw_check(geom, 0.95, (3.0, 3.0))["ok"]
    assert ADV.draw_check(geom, 0.95, (3.0, -2.5))["reason"] == "off_court"       # behind their baseline
    assert ADV.draw_check(geom, 0.95, (8.0, 3.0))["reason"] == "off_court"        # in the stands
    assert ADV.draw_check(geom, 0.4, (3.0, 3.0))["reason"] == "court_fit"
    flipped = CourtGeom(geom.corners[[2, 3, 0, 1]], geom.w, geom.h)               # halves swapped
    assert not ADV.draw_check(flipped, 0.95, (3.0, 3.0))["ok"]
    high = np.array([[3.0, 11.0, 2.5], [3.0, 6.7, 9.0], [3.0, 3.0, 0.0]])         # a 9 m apex leaves the frame
    assert ADV.draw_check(geom, 0.95, (3.0, 3.0), high)["reason"] == "off_frame"


def test_fit_to_view_keeps_high_flights_inside_the_frame(geom):
    from badminton_advisor.models.planner import Planner

    path = np.asarray(Planner.shot_path((3.0, 11.0, 0.6), (3.0, 1.0), "lift"), float)
    assert geom.project3d(path)[:, 1].min() < 0                                   # a lift's apex is above the frame
    p2, f = ADV.fit_to_view(geom, path)
    assert 0 < f < 1 and geom.project3d(p2)[:, 1].min() >= 0.0
    assert np.allclose(p2[[0, -1]], path[[0, -1]])                                # same start and landing
    assert ADV.draw_check(geom, 0.95, path[-1, :2], p2)["ok"]


def test_rotated_or_mirrored_court_fits_are_normalised(geom):
    c = geom.corners
    for bad in (c[[2, 3, 0, 1]], c[[1, 0, 3, 2]], c[[3, 2, 1, 0]]):
        assert np.allclose(ADV.normalise_corners(bad), c)
    assert np.allclose(ADV.normalise_corners(c), c)
    g2 = CourtGeom(ADV.normalise_corners(c[[2, 3, 0, 1]]), geom.w, geom.h)
    near = g2.to_image([[3.05, COURT_LENGTH]])[0]
    far = g2.to_image([[3.05, 0.0]])[0]
    assert near[1] > far[1]                                                       # the near baseline is lower


# ------------------------------------------------------------------------------------ phases
def _shots(times_sides):
    return [{"t": t, "side": s, "type": "drop", "stroke": "drop"} for t, s in times_sides]


@pytest.mark.parametrize("seq", [[(1.0, "far"), (1.9, "near"), (2.7, "far"), (3.4, "near"), (4.6, "far")],
                                 [(0.5, "near"), (1.4, "far"), (2.0, "near")],
                                 [(1.0, "far"), (1.25, "near")]])
def test_your_recommendation_never_shows_after_your_contact(seq):
    shots = _shots(seq)
    ph = ADV.phase_windows(shots, 0.0, 6.0)
    for p in ph:
        tk = shots[p["shot"]]["t"]
        if p["kind"] == "incoming":
            assert p["t1"] == pytest.approx(tk) and p["t0"] < tk           # ends AT your contact
            assert shots[p["shot"] - 1]["side"] == "far" and p["t0"] == pytest.approx(shots[p["shot"] - 1]["t"])
            assert p["t0"] <= p["reply_from"] <= p["t1"] and p["t1"] - p["reply_from"] <= ADV.REPLY_LEAD + 1e-9
        else:
            assert p["t0"] == pytest.approx(tk)                             # outgoing starts at your contact
    # sampled every 0.05 s: incoming windows never contain a time after their contact
    for t in np.arange(0, 6, 0.05):
        for p in ph:
            if p["kind"] == "incoming" and p["t0"] <= t < p["t1"]:
                assert t < shots[p["shot"]]["t"]
    assert all(p["kind"] == "outgoing" or p["shot"] > 0 for p in ph)


# ------------------------------------------------------------------------------------ shot clips + explanations
def _rally(result="lost", how="winner", deltas=(0.02, 0.25, 0.06), late=False):
    shots, t = [], 1.0
    for k in range(7):
        side = "far" if k % 2 == 0 else "near"
        s = {"t": t, "side": side, "type": "drop", "stroke": "drop", "contact_z": 2.4, "hitter_xy": [3.0, 11.0 if side == "near" else 2.5]}
        if side == "near":
            d = deltas[(k // 2) % len(deltas)]
            s["feedback"] = {"played": {"shot": "drop", "label": "Drop", "p_win": 0.5, "zone": "front-left", "landing": [1.5, 5.5]},
                             "best": {"shot": "smash", "label": "Smash", "p_win": 0.5 + d, "zone": "mid-right", "target_court": [4.4, 3.4]},
                             "delta": d, "recovery": {"ideal": [3.1, 10.2], "actual": [1.6, 12.0] if late else [3.0, 10.4],
                                                      "distance_m": 2.3 if late else 0.2, "late": late}}
            s["advice"] = {"best": s["feedback"]["best"], "reply": {"label": "Lift", "zone": "rear-left", "landing": [1.4, 12.4]},
                           "recovery": {"point": [3.1, 10.2]}, "draw": {"ok": True}}
        shots.append(s)
        t += 0.9
    shots[-1]["path3d"] = [[2.5, 2.5, 2.6], [2.0, 8.0, 1.2], [1.2, 12.6, 0.0]]
    shots[-1]["path_dt"] = 0.3
    return {"t0": 0.5, "t1": t, "shots": shots, "result": result,
            "outcome": {"winner": "far" if result == "lost" else "near", "how": how, "landing": [1.2, 12.6], "receiver_distance_m": 1.9}}


def test_shot_clip_ranking_and_bounds():
    rallies = [_rally(), _rally("won", deltas=(0.0, 0.01, 0.0)), _rally(late=True, deltas=(0.0, 0.08, 0.3))]
    top = ADV.rank_shot_clips(rallies, per_rally=3, top=10)
    assert top and all(a["score"] >= b["score"] for a, b in zip(top, top[1:]))
    assert rallies[1]["shot_clips"] == []                          # a clean rally has nothing to fix
    for r in rallies:
        assert len(r["shot_clips"]) <= 3
        for c in r["shot_clips"]:
            s = r["shots"][c["shot"]]
            assert s["side"] == "near" and c["t"] == pytest.approx(s["t"])
            assert r["t0"] - 1e-9 <= c["t0"] < c["t"] < c["t1"] <= r["t1"] + 1e-9
            assert c["t0"] == pytest.approx(max(r["t0"], r["shots"][c["shot"] - 1]["t"] - 1.2))
            assert c["verdict"] and c["explanation"].count(".") >= 2
    assert top[0]["rally"] in (0, 2) and "smash" in top[0]["verdict"].lower()


def test_lost_point_explanations_are_concrete():
    r = _rally(late=True)
    w = ADV.explain_rally(r)
    assert w["title"] == "Why you lost the point"
    assert "They dropped from 2.4 m" in w["text"] and "2.3 m from the recovery spot" in w["text"]
    assert "smash" in w["text"].lower() and "%" in w["text"]
    assert w["facts"]["recovery_m"] == 2.3 and w["facts"]["late_s"] > 0
    own = _rally(how="net")
    own["shots"].append(dict(own["shots"][-2], t=own["shots"][-1]["t"] + 0.8))      # your shot ends it, into the net
    assert "into the net" in ADV.explain_rally(own)["text"]
    won = _rally("won", how="winner")
    won["shots"] = won["shots"][:-1]
    won["outcome"]["landing"] = [1.0, 1.0]
    t = ADV.explain_rally(won)["text"]
    assert t.startswith("Your drop") and "1.9 m" in t and "forehand" in t


# ------------------------------------------------------------------------------------ the thumbnail endpoint
def test_thumbnail_and_shot_clip_endpoints(tmp_path, monkeypatch):
    from badminton_advisor.app import video_jobs

    monkeypatch.setattr(video_jobs, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(video_jobs, "_MANAGER", video_jobs.JobManager(tmp_path / "jobs"))
    from fastapi.testclient import TestClient

    from badminton_advisor.app.server import app

    client = TestClient(app)
    job_id, dest = video_jobs.manager().new_job("clip.mp4")
    vw = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for i in range(90):
        f = np.full((180, 320, 3), 40, np.uint8)
        cv2.putText(f, str(i), (100, 120), 0, 2, (255, 255, 255), 3)
        vw.write(f)
    vw.release()
    rally = _rally()
    for s in rally["shots"]:
        s["t"] = min(2.8, s["t"] / 3)
    rally.update(t0=0.1, t1=2.9)
    ADV.rank_shot_clips([rally])
    (dest.parent / "report.json").write_text(json.dumps({"rallies": [rally], "time_base": {"start_time": 0.0}}))
    k = 3
    r = client.get(f"/api/video/{job_id}/thumb/0/{k}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[1] == 320
    assert (dest.parent / "thumbs" / f"r000_s{k:03d}.jpg").exists()               # cached
    assert client.get(f"/api/video/{job_id}/thumb/0/99").status_code == 404
    assert client.get(f"/api/video/{job_id}/thumb/5/0").status_code == 404
    from badminton_advisor.video.io import ffmpeg_exe

    if ffmpeg_exe():
        r = client.get(f"/api/video/{job_id}/shotclip/0/{k}")
        assert r.status_code == 200 and r.headers["content-type"] == "video/mp4" and len(r.content) > 1000


# ------------------------------------------------------------------------------------ colour-agnostic mats
def _hue_rotate(img, dh):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = ((hsv[..., 0].astype(int) + dh) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _frames(synth_frame, n=3):
    out = [cv2.imread(str(p)) for p in REAL[: n * 9: 9]]
    return out or [synth_frame[0]]


@pytest.mark.parametrize("name,target_hue", [("red", 0), ("blue", 110), ("purple", 140), ("orange", 12)])
def test_court_detection_works_on_any_mat_colour(synth_frame, name, target_hue):
    from badminton_advisor.vision.court_detect import detect_court, estimate_mat_hue
    from badminton_advisor.vision.gate import MIN_COURT_FIT, MIN_MAT

    for img in _frames(synth_frame, 2):
        ref = detect_court(img)
        h0, _ = estimate_mat_hue(img)
        rot = _hue_rotate(img, target_hue - h0)
        h1, share = estimate_mat_hue(rot)
        assert min(abs(h1 - target_hue), 180 - abs(h1 - target_hue)) <= 8, (name, h1)
        r = detect_court(rot)
        assert r["mat_fraction"] >= MIN_MAT and r["score"] >= MIN_COURT_FIT, (name, r["score"], r["mat_fraction"])
        assert np.abs(np.asarray(r["corners"]) - np.asarray(ref["corners"])).max() < 0.02 * img.shape[1]


def test_plain_colours_are_not_courts():
    from badminton_advisor.vision.court_detect import detect_court

    for bgr in ((40, 40, 200), (190, 90, 30), (40, 150, 60)):
        img = np.zeros((720, 1280, 3), np.uint8)
        img[:] = bgr
        assert detect_court(img)["corners"] is None


# ------------------------------------------------------------------------------------ partial views
@pytest.mark.parametrize("cut", [0.25, 0.35])
def test_court_fit_recovers_the_court_when_the_near_baseline_is_out_of_frame(synth_frame, cut):
    from badminton_advisor.vision.court_detect import detect_court

    for img in _frames(synth_frame, 3):
        ref = detect_court(img)
        if ref["corners"] is None:
            continue
        h = img.shape[0]
        crop = img[: int(round(h * (1 - cut)))]
        r = detect_court(crop)
        assert r["corners"] is not None
        far_err = np.abs(np.asarray(r["corners"])[:2] - np.asarray(ref["corners"])[:2]).max()
        # the near corners now lie below the cropped frame: compare where the near baseline would be
        near_err = np.abs(np.asarray(r["corners"])[2:] - np.asarray(ref["corners"])[2:]).max()
        # near corners are extrapolated below the frame, so they get a looser tolerance
        assert far_err < 0.015 * img.shape[1] and near_err < 0.06 * img.shape[1], (far_err, near_err)
        assert np.asarray(r["corners"])[2:, 1].max() > crop.shape[0]          # extends past the bottom edge


# ------------------------------------------------------------------------------------ photo: whose turn is it?
def _vision(px, b_bbox=(600, 200, 680, 330), H=None, P=None):
    return {"shuttle": {"px": px}, "players": {"B": {"bbox": list(b_bbox), "keypoints": None}},
            "homography": H, "camera": {"P": P} if P is not None else None}


@needs_bundle
def test_photo_phase_check(planner, geom):
    H = np.linalg.inv(geom.H_c2i).tolist()
    P = geom.cam.P.tolist()
    assert planner.shuttle_phase(_vision(None))["phase"] == "unclear"
    assert planner.shuttle_phase(_vision([640, 215], H=H, P=P))["phase"] == "opponent"          # at their racket
    low_far = geom.project3d([[3.0, 3.5, 0.6]])[0].tolist()                                       # low over their half
    assert planner.shuttle_phase(_vision(low_far, b_bbox=(400, 220, 460, 330), H=H, P=P))["phase"] == "opponent"
    over_you = geom.project3d([[3.0, 10.5, 2.5]])[0].tolist()
    inc = {"evidence": "shuttle", "shuttle_now": [3.0, 10.5, 2.5]}
    assert planner.shuttle_phase(_vision(over_you, b_bbox=(400, 220, 460, 330), H=H, P=P), inc)["phase"] == "incoming"
    inc_far = {"evidence": "shuttle", "shuttle_now": [3.0, 3.0, 4.0]}
    assert planner.shuttle_phase(_vision(over_you, b_bbox=(400, 220, 460, 330), H=H, P=P), inc_far)["phase"] == "opponent"


@needs_bundle
def test_wait_advice_gives_their_shots_and_a_ready_spot(planner):
    w = planner.wait_advice((3.0, 10.5), (3.0, 2.0), contact_z=2.8)
    assert len(w["their_shots"]) == 3 and abs(sum(s["prob"] for s in w["their_shots"])) <= 1.0 + 1e-6
    for s in w["their_shots"]:
        assert s["landing"][1] > NET_Y and 0 < s["landing"][0] < COURT_WIDTH
    assert NET_Y < w["ready"][1] < COURT_LENGTH
    low = planner.wait_advice((3.0, 10.5), (3.0, 5.6), contact_z=0.5)              # at the net, low: no smash
    assert "smash" not in [s["shot"] for s in low["their_shots"]][:1]


def test_let_it_go_needs_a_descending_shuttle_on_your_half():
    from badminton_advisor.models.planner import _descending_on_a

    tt = np.linspace(0, 1, 21)
    rising_far = np.column_stack([np.full(21, 3.0), 2 + 2 * tt, 2 + 3 * tt])
    falling_near = np.column_stack([np.full(21, 3.0), 9 + 4 * tt, 3 - 3 * tt])
    assert not _descending_on_a(rising_far, tt, 0.2)
    assert _descending_on_a(falling_near, tt, 0.2)


def test_photo_inputs_accept_the_formats_safari_hides():
    html = (ROOT / "src" / "badminton_advisor" / "app" / "static" / "index.html").read_text()
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif"):
        assert ext in html.split('id="file"')[1].split(">")[0]
    for ext in (".mov", ".mp4", ".m4v", ".webm", ".mkv", ".avi"):
        assert ext in html.split('id="vfile"')[1].split(">")[0]
    assert "Your B<span class=\"ai\">a</span>dm<span class=\"ai\">i</span>nton Coach" in html   # lowercase a and i, in green
    assert 'aria-label="Your Badminton Coach, home"' in html


# ------------------------------------------------------------------------------------ the right camera per rally
def test_a_court_fit_from_another_camera_is_caught(tmp_path, synth_frame):
    """vision_stage checks each rally's cached court fit against a frame of that rally (stitched matches mix
    venues whose courts look alike); a fit from another camera scores low and is refitted."""
    from badminton_advisor.video.io import probe
    from badminton_advisor.video.vision_stage import VERIFY_MIN, _verify_geom

    img, gt = synth_frame
    path = tmp_path / "court.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (img.shape[1], img.shape[0]))
    for _ in range(20):
        vw.write(img)
    vw.release()
    info = probe(path)
    right = CourtGeom(np.asarray(gt["corners_px"], float), img.shape[1], img.shape[0])
    other = CourtGeom(np.asarray(gt["corners_px"], float) + [[-40, 60], [40, 60], [60, 20], [-60, 20]], img.shape[1], img.shape[0])
    assert _verify_geom(info, right, 1.0) >= VERIFY_MIN
    assert _verify_geom(info, other, 1.0) < VERIFY_MIN
