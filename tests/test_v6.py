"""v6: continuous skill levels, GOOD / OK / FIX shot ratings, the point-winner decision chain ("too close to
call" is never counted), and the line judges' signal classifier."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stickpose import judge_pose  # noqa: E402

from badminton_advisor.models import levels as LV  # noqa: E402
from badminton_advisor.models.advisor import BUNDLE_FILE, EXECUTION_SIGMA  # noqa: E402
from badminton_advisor.physics.reach import Mover  # noqa: E402
from badminton_advisor.video import advice as ADV  # noqa: E402
from badminton_advisor.video.officials import classify_signal, nearest_line, read_officials, role_of  # noqa: E402
from badminton_advisor.video.outcome import decide, landing_outcome, margin_call  # noqa: E402

need_bundle = pytest.mark.skipif(not BUNDLE_FILE.exists(), reason="model bundle missing")


# ------------------------------------------------------------------------------------ levels
def test_level_values_and_interpolation():
    assert LV.level_value("beginner") == 0 and LV.level_value("professional") == 3 and LV.level_value(1.25) == 1.25
    assert LV.level_value(None, 2.0) == 2.0 and LV.level_value("2.5") == 2.5
    for bad in ("great", 3.5, -0.2, float("nan")):
        with pytest.raises(ValueError):
            LV.level_value(bad)
    # the named levels are reproduced exactly; in between is in between
    for i, name in enumerate(("beginner", "intermediate", "advanced", "professional")):
        assert LV.interp(EXECUTION_SIGMA, i) == pytest.approx(EXECUTION_SIGMA[name])
    mid = LV.interp(EXECUTION_SIGMA, 1.5)
    assert EXECUTION_SIGMA["advanced"] < mid < EXECUTION_SIGMA["intermediate"]
    assert LV.label(2.0) == "Advanced" and LV.label(2.5) == "Between advanced and professional"
    assert LV.expected_level({"beginner": 0, "intermediate": 0, "advanced": 0.5, "professional": 0.5}) == pytest.approx(2.5)
    # movement physics scale continuously with your level
    m0, m15, m3 = Mover.for_level(0.0), Mover.for_level(1.5), Mover.for_level(3.0)
    assert m0.vmax < m15.vmax < m3.vmax and Mover.for_level("advanced") == Mover.for_level(2.0)
    # a beginner isn't offered a jump smash or a tight net kill as readily
    assert LV.skill_playability("smash", 3.0, 0) < 0.4 < LV.skill_playability("smash", 3.0, 3)
    assert LV.skill_playability("net_kill", 1.6, 0) < LV.skill_playability("net_kill", 1.6, 2)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from badminton_advisor.app.server import app

    return TestClient(app)


@need_bundle
def test_api_levels_change_the_advice(client):
    base = {"a_pos": [3, 10.6], "b_pos": [3.4, 2.4], "incoming": {"type": "clear", "landing": [1.6, 12.4]}}
    pro = client.post("/api/plan", json={**base, "you_level": 3, "opp_level": 3}).json()
    beg = client.post("/api/plan", json={**base, "you_level": 0, "opp_level": 3}).json()
    mid = client.post("/api/plan", json={**base, "you_level": 1.5, "opp_level": 3}).json()
    assert pro["levels"]["you"] == 3 and beg["levels"]["you"] == 0 and mid["levels"]["you"] == 1.5
    # your level: noisier execution and slower movement, and the jump smash drops from the top
    assert beg["levels"]["execution_sigma_m"] > mid["levels"]["execution_sigma_m"] > pro["levels"]["execution_sigma_m"]
    assert beg["reach"]["mover"]["vmax"] < pro["reach"]["mover"]["vmax"]
    assert pro["chosen"]["shot"] == "smash" and beg["chosen"]["shot"] != "smash"
    # the opponent's level: weaker opponents are easier to beat from the same spot
    weak = client.post("/api/plan", json={**base, "you_level": 3, "opp_level": 0}).json()
    assert weak["chosen"]["p_win"] > pro["chosen"]["p_win"]
    # old clients: names still work and mean the same as the numbers
    old = client.post("/api/plan", json={**base, "accuracy": "professional", "level_override": "professional"}).json()
    assert old["levels"]["you"] == 3 and old["levels"]["opponent"] == 3
    assert old["chosen"]["p_win"] == pytest.approx(pro["chosen"]["p_win"])
    # validation
    assert client.post("/api/plan", json={**base, "you_level": 3.5}).status_code == 422
    assert client.post("/api/plan", json={**base, "accuracy": "great"}).status_code == 422
    assert client.get("/api/meta").json()["levels"]["stops"] == ["Beginner", "Intermediate", "Advanced", "Professional"]


@need_bundle
def test_whatif_takes_continuous_levels(client):
    st = {"contact": [2.0, 10.4, 3.1], "b_pos": [3.4, 2.4], "prev_shot": "clear", "target": [1.0, 5.8]}
    a = client.post("/api/whatif", json={**st, "level": 0.4, "accuracy": 2.6})
    b = client.post("/api/whatif", json={**st, "level": "professional", "accuracy": "advanced"})
    assert a.status_code == b.status_code == 200
    assert a.json()["chosen"]["p_win"] > b.json()["chosen"]["p_win"]       # weaker opponent, better player
    assert client.post("/api/whatif", json={**st, "level": 7}).status_code == 422


@need_bundle
def test_photo_analysis_with_levels_reuses_the_vision(client):
    r1 = client.post("/api/analyze", data={"sample_id": "sample_frame", "you_level": "0.5"}).json()
    r2 = client.post("/api/analyze", data={"sample_id": "sample_frame", "you_level": "3", "opp_level": "1"}).json()
    assert r1["plan"] and r2["plan"]
    assert r1["plan"]["levels"]["you"] == 0.5 and r2["plan"]["levels"]["opponent"] == 1
    assert r1["plan"]["levels"]["opponent_source"] == "estimated" and r2["plan"]["levels"]["opponent_source"] == "set"
    assert r2["ms"] < r1["ms"] or r2["ms"] < 1500       # the second call skips the vision step (cached)
    assert r1["plan"]["state"]["accuracy"] == 0.5


# ------------------------------------------------------------------------------------ GOOD / OK / FIX
def _shot(side, t, delta=None, stroke="clear", zone="rear-left", p=0.55, late=False):
    s = {"side": side, "t": t, "type": stroke, "stroke": stroke, "contact_z": 2.0}
    if delta is not None:
        s["feedback"] = {"played": {"shot": stroke, "label": stroke.title(), "p_win": p, "zone": zone},
                         "best": {"shot": "smash", "label": "Smash", "p_win": p + delta, "zone": "mid-left"}, "delta": delta,
                         "recovery": {"distance_m": 1.6 if late else 0.4, "late": late, "ideal": [3.0, 10.0], "actual": [3.2, 10.3]}}
    return s


def test_shot_ratings_good_ok_fix():
    shots = [_shot("near", 0.0), _shot("far", 1.0, 0.0), _shot("near", 2.0, 0.02), _shot("far", 3.0, 0.0),
             _shot("near", 4.0, 0.11), _shot("far", 5.0, 0.0), _shot("near", 6.0, 0.2), _shot("far", 7.0, 0.0),
             _shot("near", 8.0, 0.01, stroke="smash", zone="mid-right")]
    r = {"shots": shots, "outcome": {"winner": "near", "how": "winner"}, "result": "won"}
    counts = ADV.rate_shots(r)
    rt = [s.get("rating", {}).get("rating") for s in shots]
    assert rt == [None, None, "good", None, "ok", None, "fix", None, "good"]
    assert counts == {"good": 2, "ok": 1, "fix": 1}
    assert shots[8]["rating"]["why"] == "won_point" and "won the point" in shots[8]["rating"]["note"].lower() \
        or "too good" in shots[8]["rating"]["note"]
    assert shots[2]["rating"]["note"] and shots[4]["rating"]["note"] == "Fine choice"
    # an error into the net that lost the point is always a shot to fix, however good the choice was
    lost = {"shots": [_shot("far", 0.0), _shot("near", 1.0, 0.0)], "outcome": {"winner": "far", "how": "net"}, "result": "lost"}
    ADV.rate_shots(lost)
    assert lost["shots"][1]["rating"]["rating"] == "fix"
    # your last shot before their winner, when it gave a lot away, is to fix
    lost2 = {"shots": [_shot("far", 0.0), _shot("near", 1.0, 0.1), _shot("far", 2.0, 0.0)],
             "outcome": {"winner": "far", "how": "winner"}, "result": "lost"}
    ADV.rate_shots(lost2)
    assert lost2["shots"][1]["rating"]["rating"] == "fix"
    # the praise is worded from the shot and where it went, not one generic line
    notes = {ADV.praise(_shot("near", 0, 0.03, st, z), k=k) for st, z in (("clear", "rear-left"), ("drop", "front-right"), ("smash", "mid-left"))
             for k in (0, 1)}
    assert len(notes) >= 5 and any("rear left corner" in n for n in notes)


def test_only_fix_shots_are_shots_to_fix():
    shots = [_shot("far", 0.0), _shot("near", 1.0, 0.03), _shot("far", 2.0, 0.0), _shot("near", 3.0, 0.2), _shot("far", 4.0, 0.0),
             _shot("near", 5.0, 0.11)]
    r = {"t0": 0.0, "t1": 6.0, "shots": shots, "outcome": {"winner": "far", "how": "winner"}, "result": "lost"}
    ADV.rate_shots(r)
    clips = ADV.rank_shot_clips([r])
    assert {c["shot"] for c in clips} == {k for k, s in enumerate(shots) if (s.get("rating") or {}).get("rating") == "fix"}
    assert 1 not in {c["shot"] for c in clips}
    rs = []
    for i in range(3):
        rr = {"shots": [_shot("far", 0.0), _shot("near", 1.0, 0.02, "clear", "rear-left"), _shot("far", 2.0, 0.0),
                        _shot("near", 3.0, 0.02, "clear", "rear-right")], "outcome": {}, "result": "unclear"}
        ADV.rate_shots(rr)
        rs.append(rr)
    w = ADV.did_well(rs)
    assert w and "clears" in w["text"] and "6 of 6" in w["text"] and "rear corners" in w["text"]


# ------------------------------------------------------------------------------------ point winners
def test_margin_call_never_calls_inside_the_uncertainty():
    assert margin_call([3.0, 3.0], (0.05, 0.05))["call"] == "IN"
    assert margin_call([0.40, 3.0], (0.05, 0.05))["call"] == "CLOSE"      # 6 cm out of the singles line: too close
    assert margin_call([0.30, 3.0], (0.05, 0.05))["call"] == "OUT"        # 16 cm out, 2-sigma = 10 cm
    assert margin_call([0.30, 3.0], (0.12, 0.05))["call"] == "CLOSE"      # same point, wider ellipse
    assert margin_call([3.0, 13.48], (0.03, 0.03))["call"] == "CLOSE"     # never closer than 10 cm
    assert margin_call([3.0, 13.6], (0.03, 0.03))["call"] == "OUT"


def _land(xy, hitter="far", kind="floor", sig=(0.05, 0.05)):
    hits = [{"side": "near" if hitter == "far" else "far", "t": 0.0}, {"side": hitter, "t": 1.0}]
    return landing_outcome(hits, {"kind": kind, "t": 2.0, "court_xy": xy}, lambda s, t: np.array([3.0, 10.0]), sigma_xy=sig)


def test_winner_follows_where_it_landed():
    assert _land([3.0, 10.0])["winner"] == "far"            # inside your half: you didn't return it
    assert _land([3.0, 14.0])["winner"] == "near"           # beyond your baseline: they hit it out
    assert _land([3.0, -0.5], hitter="near")["winner"] == "far"
    # a misattributed last hitter doesn't flip a clear landing (inside the far half: far lost it)
    assert _land([3.0, 3.0], hitter="far")["winner"] == "near"
    close = _land([0.42, 10.0])
    assert close["winner"] is None and close["how"] == "close"


def test_decision_order_and_too_close_to_call():
    close = _land([0.42, 10.0])
    unclear = decide(close, None)
    assert unclear["winner"] is None and unclear["source"] == "unclear" and unclear["source_label"] == "Too close to call"
    assert "haven't counted this point" in unclear["reason"] and "line judge wasn't visible" in unclear["reason"]
    # 2. the line judge decides a close call (OUT on your half: they hit it out, your point)
    off = {"call": "out", "confidence": 0.6, "line": "left sideline", "judges_visible": 2, "frames_after": 6}
    o = decide(close, off)
    assert o["winner"] == "near" and o["source"] == "officials" and o["source_label"] == "Called by the line judge"
    assert decide(close, {**off, "call": "in"})["winner"] == "far"
    # 1. the scoreboard wins over everything
    sb = decide(close, off, "far")
    assert sb["winner"] == "far" and sb["source"] == "scoreboard"
    # 3. a clear landing decides on its own
    assert decide(_land([3.0, 10.0]), None)["source"] == "landing"
    # a broadcast that cut away straight after the landing
    cut = decide(close, {"call": None, "judges_visible": 1, "frames_after": 1})
    assert "cut away" in cut["reason"]


@need_bundle
def test_unclear_points_are_not_counted():
    from badminton_advisor.video.coach import match_report

    def rally(result, winner, how="winner"):
        return {"result": result, "n_shots": 4, "players": {}, "outcome": {"winner": winner, "how": how, "landing": [3.0, 10.0]},
                "shots": [_shot("far", 0.0), _shot("near", 1.0, 0.02), _shot("far", 2.0, 0.0), _shot("near", 3.0, 0.3)]}

    rs = [rally("won", "near"), rally("lost", "far"), rally("unclear", None, "close"), rally("unclear", None, "close")]
    for r in rs:
        ADV.rate_shots(r)
    rep = match_report(rs)
    assert rep["points"] == {"won": 1, "lost": 1, "unclear": 2, "total": 4}
    assert sum(rep["lost_how"].values()) == 1 and [u["rally"] for u in rep["unclear_points"]] == [2, 3]
    assert all(ADV.explain_rally(r) is None for r in rs[2:])
    # an unclear rally's last shot isn't called an error
    assert all(s.get("rating", {}).get("why") not in ("out", "net") for r in rs[2:] for s in r["shots"])


# ------------------------------------------------------------------------------------ the line judges
@pytest.mark.parametrize("signal,expect", [("out", "out"), ("in", "in"), ("unsighted", "unsighted"), ("rest", "none"),
                                           ("clap", "none"), ("one_arm_out", "none")])
def test_line_judge_signals_from_stick_poses(signal, expect):
    """Rendered stick poses of a seated line judge, facing the camera or away, tilted, small or large,
    with keypoint noise: every variant must read as the signal (and resting poses as nothing)."""
    got = []
    for tilt, face, noise, scale, seed in itertools.product([-12, 0, 12], ["camera", "away"], [0.0, 0.02], [24, 60], [0, 1]):
        got.append(classify_signal(judge_pose(signal, scale=scale, tilt_deg=tilt, noise=noise, seed=seed, facing=face))[0])
    assert all(g == expect for g in got), (signal, got)


def test_low_confidence_keypoints_are_ignored():
    kp = judge_pose("out")
    kp[[7, 9], 2] = 0.1                    # left arm not seen
    assert classify_signal(kp)[0] == "none"


def test_officials_roles_and_association():
    assert role_of([0.5, -3.0])["line"] == "left sideline"
    assert role_of([9.0, 13.3])["line"] == "near baseline"
    assert role_of([-1.8, 6.6])["role"] == "umpire"
    assert role_of([3.0, 5.0]) is None and role_of([3.0, -9.0]) is None    # a player; the crowd
    assert nearest_line([5.7, 3.0])[0] == "right sideline"

    class Geom:  # image px = court metres * 20 + 200 (a flat test camera)
        diag = 1500.0

        def to_court(self, pts):
            return (np.asarray(pts, float) - 200.0) / 20.0

    def person(court_xy, signal, seed=0):
        u, v = np.asarray(court_xy) * 20 + 200
        kp = judge_pose(signal, scale=14, centre=(u, v - 22), seed=seed)
        kp[15:17, :2] = [[u - 2, v], [u + 2, v]]          # feet on the floor at the seat
        return ([u - 8, v - 40, u + 8, v], 0.8, kp)

    pre = [(t, [person([5.64, -3.0], "rest"), person([0.46, -3.0], "rest")]) for t in (0.0, 0.5)]
    post = [(1.0 + 0.25 * k, [person([5.64, -3.0], "out", k), person([0.46, -3.0], "rest")]) for k in range(6)]
    off = read_officials({"pre": pre, "post": post, "cut_at": None}, Geom(), landing_xy=[5.75, 1.0])
    assert off["call"] == "out" and off["line"] == "right sideline" and off["judges_visible"] == 2
    # the call is only taken from the judge of the line nearest the landing
    off2 = read_officials({"pre": pre, "post": post, "cut_at": None}, Geom(), landing_xy=[0.5, 2.0])
    assert off2["call"] is None
    # a pose the judge was already in before the landing is not a call
    pre_out = [(t, [person([5.64, -3.0], "in")]) for t in (0.0, 0.5)]
    post_in = [(1.0 + 0.25 * k, [person([5.64, -3.0], "in", k)]) for k in range(4)]
    assert read_officials({"pre": pre_out, "post": post_in}, Geom(), [5.6, 1.0])["call"] is None
    # one frame only (the broadcast cut away): only the unmistakable OUT counts
    one_in = [(1.0, [person([5.64, -3.0], "in")])]
    assert read_officials({"pre": pre, "post": one_in}, Geom(), [5.6, 1.0])["call"] is None
    assert read_officials({"pre": [], "post": [], "cut_at": 1.2}, Geom(), [5.6, 1.0])["note"].startswith("the broadcast cut away")
