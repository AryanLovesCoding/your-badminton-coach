"""Video analysis: segmentation, hits, outcomes, OCR, doubles, Range requests, job lifecycle."""
import json
import os
import sys
import time

import cv2
import numpy as np
import pytest

from badminton_advisor.models.advisor import BUNDLE_FILE


@pytest.fixture(scope="module")
def tiny_match(tmp_path_factory):
    """Two rendered phone-angle rallies (640x360) with exact ground truth."""
    from badminton_advisor.video.synthetic_video import make_rendered_match

    d = tmp_path_factory.mktemp("vid")
    path = d / "tiny.mp4"
    gt = make_rendered_match(str(path), n_rallies=2, size=(960, 540), seed=3, gap=(4.0, 5.0))
    return path, gt


def test_segmentation_finds_the_rallies(tiny_match):
    from badminton_advisor.video.io import probe, scan_frames
    from badminton_advisor.video.segment import SCAN_WIDTH, Scanner, classify_video, gameplay_segments, rally_candidates

    path, gt = tiny_match
    info = probe(path)
    sc = Scanner()
    for t, f in scan_frames(info, 3.0, SCAN_WIDTH):
        sc.add(t, f)
    res = sc.result((SCAN_WIDTH, 180))
    segs = gameplay_segments(res)
    assert segs and res.view.mean() > 0.6           # the whole video is the playing camera
    cands = rally_candidates(res, segs)
    assert len(cands) == len(gt["rallies"])
    for (a, b, _), g in zip(cands, gt["rallies"]):
        assert min(b, g["t1"]) - max(a, g["t0"]) > 0.5 * (g["t1"] - g["t0"])   # overlaps the true rally
    assert classify_video([(a, b) for a, b, _ in cands], info.duration)["kind"] == "match"
    assert classify_video([(1.0, 9.0)], 12.0)["kind"] == "rally"


def test_hmm_smoothing_removes_flicker():
    from badminton_advisor.video.segment import hmm_smooth, runs

    s = np.r_[np.zeros(20), np.ones(40), [0.1], np.ones(30), np.zeros(20)]
    on = hmm_smooth(s)
    assert runs(on) == [(20, 91)]


def _fake_player(side, times, box):
    T = len(times)
    return {"id": 0 if side == "near" else 1, "side": side, "xy": np.tile([3.0, 11.0 if side == "near" else 2.5], (T, 1)),
            "bbox": np.tile(box, (T, 1)).astype(float), "wrist": np.full((T, 2), np.nan)}


def test_hit_detector_on_a_synthetic_trajectory():
    from badminton_advisor.video.hits import detect_hits

    times = np.arange(0, 4.0, 0.1)
    near_box, far_box = [560, 420, 660, 640], [600, 150, 660, 260]
    p_near, p_far = np.array([600.0, 410.0]), np.array([630.0, 150.0])
    xy = np.zeros((len(times), 2))
    hit_t = [0.5, 1.5, 2.5, 3.5]
    for i, t in enumerate(times):  # shuttle shuttles between the two rackets, one flight per second
        k = int(np.clip(np.floor(t - 0.5), -1, 3))
        a, b = (p_near, p_far) if (k < 0 or k % 2 == 0) else (p_far, p_near)
        f = (t - 0.5 - k) if k >= 0 else 0.0
        xy[i] = a + (b - a) * f - [0, 120 * np.sin(np.pi * f)]
    obs = np.ones(len(times), bool)
    players = [_fake_player("near", times, near_box), _fake_player("far", times, far_box)]
    hits = detect_hits(times, xy, obs, players)
    got = [round(h["t"], 1) for h in hits]
    for t in hit_t[1:3]:
        assert any(abs(g - t) <= 0.1 for g in got), (got, t)
    sides = [h["side"] for h in hits]
    assert all(a != b for a, b in zip(sides, sides[1:]))   # strictly alternating


def test_line_calls_and_physics_outcome():
    from badminton_advisor.video.outcome import line_call, physics_outcome

    assert line_call([3.0, 3.0])["call"] == "IN"
    assert line_call([0.4, 3.0])["call"] == "CLOSE" and line_call([0.1, 3.0])["call"] == "OUT"  # singles sideline at 0.46 m
    assert line_call([0.3, 3.0], singles=False)["call"] == "IN"  # inside for doubles
    hits = [{"side": "near", "t": 0.0}, {"side": "far", "t": 1.0}, {"side": "near", "t": 2.0}]
    far_pos = lambda side, t: np.array([3.0, 2.5])  # noqa: E731
    win = physics_outcome(hits, {"kind": "floor", "t": 3.0, "court_xy": [1.0, 0.8]}, far_pos)
    assert win["winner"] == "near" and win["how"] == "winner"
    out = physics_outcome(hits, {"kind": "floor", "t": 3.0, "court_xy": [3.0, -0.6]}, far_pos)
    assert out["winner"] == "far" and out["how"] == "out"
    net = physics_outcome(hits, {"kind": "floor", "t": 3.0, "court_xy": [3.0, 6.9]}, far_pos)
    assert net["winner"] == "far" and net["how"] == "net"
    assert physics_outcome([], {"kind": "none"}, far_pos)["winner"] is None


def test_scoreboard_winners_follow_an_end_change():
    from badminton_advisor.video.outcome import score_winners

    seq = [((0, 0), (1, 0), 1), ((1, 0), (1, 1), 1), ((1, 1), (2, 1), 1),     # game 1: row 0 = near
           ((0, 0), (0, 1), 2), ((0, 1), (1, 1), 2)]                          # game 2: players changed ends
    phys = [("near", 0.8), ("far", 0.7), (None, 0), (None, 0), ("far", 0.6)]
    out = score_winners(seq, phys)
    assert [o["winner"] for o in out] == ["near", "far", "near", "near", "far"]


def test_scoreboard_ocr_reads_a_rendered_score_box():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from make_test_videos import draw_scoreboard

    from badminton_advisor.video.score_ocr import read_scoreboard

    img = np.full((720, 1280, 3), 40, np.uint8)
    for rows, prev in [((7, 13), None), ((20, 19), None), ((3, 11), (21, 17))]:
        r = read_scoreboard(draw_scoreboard(img.copy(), list(rows), list(prev) if prev else None))
        assert r is not None and r["scores"] == rows and r["game"] == (2 if prev else 1)


def test_doubles_is_detected_from_four_players():
    from badminton_advisor.video.coach import is_doubles
    from badminton_advisor.video.geometry import CourtGeom
    from badminton_advisor.video.players import PlayerTracker, select_people
    from badminton_advisor.vision.camera import PinholeCamera

    cam = PinholeCamera()
    geom = CourtGeom(cam.court_corners_px(), 1280, 720)
    people = []
    for x, y in [(1.5, 10.0), (4.5, 12.0), (1.8, 2.5), (4.3, 1.2), (-2.5, 6.0)]:  # 4 players + an umpire
        u, v = cam.project(np.array([[x, y, 0.0]]))[0][0]
        people.append(([u - 25, v - 150, u + 25, v], 0.9, None))
    tr = PlayerTracker()
    for t in np.arange(0, 2, 0.4):
        tr.update(t, select_people(people, geom))
    assert tr.n_players() == (2, 2)
    assert len(tr.finalize(0, 1.6)) == 4
    assert is_doubles([(2, 2), (2, 2), (1, 2)]) and not is_doubles([(1, 1), (1, 1), (2, 2)])


def test_doubles_rally_analysis_is_heuristic_only():
    from badminton_advisor.video.doubles import analyse_doubles_rally, formation
    from badminton_advisor.vision.camera import PinholeCamera

    assert formation(np.array([3.0, 8.0]), np.array([3.1, 11.5])) == "attack"
    assert formation(np.array([1.5, 10.0]), np.array([4.6, 10.2])) == "defence"
    cam = PinholeCamera()
    times = np.arange(0, 3, 0.1)
    T = len(times)
    pos = {("near", 0): (3.0, 8.5), ("near", 1): (3.0, 11.5), ("far", 0): (1.5, 3.0), ("far", 1): (4.6, 3.0)}
    players = []
    for k, ((side, i), (x, y)) in enumerate(pos.items()):
        u, v = cam.project(np.array([[x, y, 0.0]]))[0][0]
        players.append({"id": k, "side": side, "xy": np.tile([x, y], (T, 1)), "bbox": np.tile([u - 25, v - 150, u + 25, v], (T, 1)),
                        "wrist": np.full((T, 2), np.nan)})
    xy = np.full((T, 2), np.nan)
    land = cam.project(np.array([[3.0, 1.0, 0.0]]))[0][0]
    xy[-8:] = land
    r = {"times": times, "xy": xy, "obs": np.isfinite(xy[:, 0]), "players": players, "t0": 0.0, "t1": 3.0,
         "geom": {"corners": cam.court_corners_px().tolist(), "w": 1280, "h": 720}}
    out = analyse_doubles_rally(r)
    assert out["mode"] == "doubles" and out["formation"]["near"]["attack"] > 0.9 and out["formation"]["far"]["defence"] > 0.9
    assert all("feedback" not in s for s in out["shots"])   # no singles-model advice in doubles


def _client(tmp_path, monkeypatch):
    monkeypatch.setenv("BSA_JOBS_DIR", str(tmp_path / "jobs"))
    from badminton_advisor.app import video_jobs

    monkeypatch.setattr(video_jobs, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(video_jobs, "_MANAGER", video_jobs.JobManager(tmp_path / "jobs"))
    from fastapi.testclient import TestClient

    from badminton_advisor.app.server import app

    return TestClient(app), video_jobs


def test_media_supports_http_range_requests(tmp_path, monkeypatch):
    client, vj = _client(tmp_path, monkeypatch)
    job_id, dest = vj.manager().new_job("clip.mp4")
    data = bytes(range(256)) * 400
    dest.write_bytes(data)
    r = client.get(f"/api/video/{job_id}/media", headers={"Range": "bytes=100-199"})
    assert r.status_code == 206 and r.content == data[100:200]
    assert r.headers["content-range"] == f"bytes 100-199/{len(data)}" and r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-type"].startswith("video/mp4")
    r = client.get(f"/api/video/{job_id}/media", headers={"Range": "bytes=-16"})
    assert r.status_code == 206 and r.content == data[-16:]
    r = client.get(f"/api/video/{job_id}/media", headers={"Range": f"bytes={len(data) + 5}-"})
    assert r.status_code == 416
    r = client.get(f"/api/video/{job_id}/media")
    assert r.status_code == 200 and len(r.content) == len(data)
    assert client.get("/api/video/0123456789abcdef/media").status_code == 404


def test_upload_rejects_non_videos(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    r = client.post("/api/video?filename=notes.txt", content=b"x" * 5000, headers={"content-type": "application/octet-stream"})
    assert r.status_code == 415


REPORT_KEYS = {"version", "mode", "video", "video_type", "user_side", "user_note", "rallies", "summary", "final_score", "timings"}
RALLY_KEYS = {"t0", "t1", "mode", "shots", "outcome", "track", "players", "geom", "result", "n_shots"}


def validate_report(rep):
    assert REPORT_KEYS <= set(rep), REPORT_KEYS - set(rep)
    assert rep["user_side"] == "near" and "near-side" in rep["user_note"]
    assert rep["video_type"]["kind"] in ("rally", "match")
    for r in rep["rallies"]:
        assert RALLY_KEYS <= set(r), RALLY_KEYS - set(r)
        assert r["t1"] > r["t0"] and r["result"] in ("won", "lost", "unclear")
        for s in r["shots"]:
            assert s["side"] in ("near", "far") and r["t0"] - 0.5 <= s["t"] <= r["t1"] + 0.5
            fb = s.get("feedback")
            if fb:
                assert 0 <= fb["played"]["p_win"] <= 1 and 0 <= fb["best"]["p_win"] <= 1
        for row in r["track"]:
            assert -0.1 <= row[1] <= 1.1 and -0.1 <= row[2] <= 1.1   # normalised image coordinates
        if rep["version"] >= 2 and r["mode"] == "singles":
            for ph in r["phases"]:                                    # your advice never outlives your contact
                if ph["kind"] == "incoming":
                    assert ph["t1"] == r["shots"][ph["shot"]]["t"] and r["shots"][ph["shot"]]["side"] == "near"
            for s in r["shots"]:
                a = s.get("advice")
                if a:
                    assert s["side"] == "near"
                    x, y = a["best"]["target_court"]
                    assert 0.46 + 0.3 - 1e-6 <= x <= 6.1 - 0.46 - 0.3 + 1e-6 and 0.3 - 1e-6 <= y <= 6.7 - 0.3 + 1e-6
                    assert all(-0.03 <= q[0] <= 1.03 and -0.03 <= q[1] <= 1.03 for q in a["best"]["path_px"])
            for c in r.get("shot_clips", []):
                assert r["t0"] - 1e-6 <= c["t0"] < c["t"] <= c["t1"] <= r["t1"] + 1e-6
    pts = rep["summary"]["points"]
    assert pts["won"] + pts["lost"] + pts["unclear"] == len(rep["rallies"])
    json.dumps(rep)


@pytest.mark.skipif(not BUNDLE_FILE.exists(), reason="model bundle missing")
def test_video_job_lifecycle_and_process_isolation(tmp_path, monkeypatch, tiny_match):
    torch_before = "torch" in sys.modules
    client, vj = _client(tmp_path, monkeypatch)
    path, gt = tiny_match
    with client:
        r = client.post(f"/api/video?filename=tiny.mp4&preset=fast", content=path.read_bytes(),
                        headers={"content-type": "application/octet-stream"})
        assert r.status_code == 200
        job = r.json()["job_id"]
        seen = set()
        t0 = time.time()
        while time.time() - t0 < 300:
            s = client.get(f"/api/video/{job}/status").json()
            seen.add(s.get("stage"))
            if s["state"] in ("done", "failed", "cancelled"):
                break
            time.sleep(0.5)
        assert s["state"] == "done", s
        assert "track" in seen or "scan" in seen
        # the two child processes never mixed torch and LightGBM, and the API process loaded no torch
        info = s["info"]
        assert info["vision"]["torch_loaded"] and not info["vision"]["lightgbm_loaded"]
        assert info["coach"]["lightgbm_loaded"] and not info["coach"]["torch_loaded"]
        if not torch_before:
            assert "torch" not in sys.modules
        rep = client.get(f"/api/video/{job}/report").json()
        validate_report(rep)
        assert len(rep["rallies"]) == len(gt["rallies"]) and rep["video_type"]["kind"] == "match"
        assert "shots_to_fix" in rep and rep["time_base"]["start_time"] == 0.0
        r0 = next(r for r in rep["rallies"] if r["shots"])
        th = client.get(f"/api/video/{job}/thumb/{rep['rallies'].index(r0)}/0")
        assert th.status_code == 200 and th.headers["content-type"] == "image/jpeg"
        assert client.post(f"/api/video/{job}/kind", data={"kind": "rally"}).json()["kind"] == "rally"
        assert {"good", "ok", "fix"} <= set(rep["summary"]["ratings"]) and "levels" in rep and "outcome_sources" in rep
        # v6: new levels re-run only the coaching step (the LightGBM process), keeping the 'rally' override
        assert client.post(f"/api/video/{job}/levels", json={"you_level": 5}).status_code == 422
        seq = client.post(f"/api/video/{job}/levels", json={"you_level": 0.5, "opp_level": 2.8}).json()["seq"]
        t0 = time.time()
        while time.time() - t0 < 120:
            rc = client.get(f"/api/video/{job}/status").json().get("recoach") or {}
            if rc.get("state") in ("done", "failed") and rc.get("done_seq", 0) >= seq:
                break
            time.sleep(0.4)
        assert rc["state"] == "done", rc
        rep2 = client.get(f"/api/video/{job}/report").json()
        validate_report(rep2)
        assert rep2["levels"]["you"] == 0.5 and rep2["levels"]["opponent"] == 2.8 and rep2["levels"]["opponent_source"] == "set"
        assert rep2["video_type"]["kind"] == "rally"
        done = json.loads((vj.manager().job_dir(job) / "recoach_done.json").read_text())
        assert done["lightgbm_loaded"] and not done["torch_loaded"]
        if not torch_before:
            assert "torch" not in sys.modules
        # a second job, cancelled straight away
        r = client.post(f"/api/video?filename=tiny.mp4", content=path.read_bytes(), headers={"content-type": "application/octet-stream"})
        job2 = r.json()["job_id"]
        assert client.post(f"/api/video/{job2}/cancel").json()["state"] == "cancelled"
        time.sleep(1.0)
        s2 = client.get(f"/api/video/{job2}/status").json()
        assert s2["state"] == "cancelled" and s2["error"]
        assert client.get(f"/api/video/{job2}/report").status_code in (404, 409)
