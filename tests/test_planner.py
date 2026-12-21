import time

import numpy as np
import pytest

from badminton_advisor.models.advisor import BUNDLE_FILE
from badminton_advisor.models.planner import playability

pytestmark = pytest.mark.skipif(not BUNDLE_FILE.exists(), reason="run scripts/train.py first")

SCENARIOS = [
    ((3.0, 12.2), (3.5, 5.5), {"type": "clear", "landing": [2.5, 12.6]}),
    ((3.0, 8.2), (3.0, 5.6), {"type": "net_shot", "landing": [3.4, 7.3]}),
    ((3.2, 10.5), (3.0, 2.0), {"type": "smash", "landing": [3.6, 10.6]}),
    ((3.0, 9.0), (3.5, 5.0), {"type": "lift", "landing": [5.2, 12.9]}),
    ((3.0, 7.6), (2.5, 1.0), {"type": "drop", "landing": [3.2, 7.6]}),
]


@pytest.fixture(scope="module")
def planner():
    from badminton_advisor.models.advisor import Advisor
    from badminton_advisor.models.planner import Planner

    return Planner(Advisor.load())


def test_playability_rules():
    assert playability("smash", 0.8, 3.0) == 0          # no smash from a low contact
    assert playability("smash", 2.8, 0.8) == 0          # ... nor right at the net (that's a net kill)
    assert playability("net_kill", 2.0, 0.8) > 0.9
    assert playability("net_shot", 2.8, 4.0) == 0
    assert playability("lift", 0.5, 1.0) == 1


def test_recommendations_vary_across_scenarios(planner):
    recs = [planner.plan(a, b, incoming=inc)["recommendation"]["shot"] for a, b, inc in SCENARIOS]
    assert len(set(recs)) >= 3, recs
    # at the net with a low contact the advisor must not smash
    low = planner.plan((3.0, 8.2), (3.0, 5.6), incoming={"type": "net_shot", "landing": [3.4, 7.3]})
    assert low["recommendation"]["shot"] != "smash"
    assert low["contact"][2] < 1.6


def test_plan_outputs_are_consistent(planner):
    r = planner.plan((3.0, 10.6), (3.4, 2.4), incoming={"type": "clear", "landing": [1.6, 12.4]})
    assert r["verdict"]["kind"] == "play" and r["reach"]["reachable"]
    assert 0 < r["recommendation"]["p_win"] < 1
    assert r["recommendation"]["target"][1] < 6.7
    assert 6.7 < r["recovery"]["point"][1] < 14
    assert len(r["reply"]["top"]) == 3
    assert np.isclose(sum(r["reply"]["zone_probs"]), 1, atol=1e-3)
    out = planner.plan((3.0, 10.6), (3.0, 1.2), incoming={"type": "clear", "landing": [3.0, 14.1]})
    assert out["verdict"]["kind"] == "leave"


def test_whatif_follows_dragged_target(planner):
    r = planner.plan((3.0, 10.6), (3.4, 2.4), incoming={"type": "clear", "landing": [1.6, 12.4]})
    st = {"contact": r["contact"], "b_pos": r["b_pos"], "prev_shot": "clear", "level": r["level"]}
    front = planner.whatif(st, [1.2, 6.0])["chosen"]
    rear = planner.whatif(st, [4.5, 0.8])["chosen"]
    assert front["shot"] in ("drop", "net_shot", "net_kill", "push")
    assert rear["shot"] in ("clear", "lift", "push", "drive")
    t0 = time.time()
    for x in np.linspace(1, 5, 5):
        planner.whatif(st, [x, 3.0])
    assert (time.time() - t0) / 5 < 0.15  # live-drag latency budget


def test_api_endpoints_and_latency():
    from fastapi.testclient import TestClient

    from badminton_advisor.app.server import app

    c = TestClient(app)
    assert c.get("/api/health").json()["status"] == "ok"
    meta = c.get("/api/meta").json()
    assert "shot_types" in meta and meta["samples"]
    body = {"a_pos": [3, 10.6], "b_pos": [3.4, 2.4], "incoming": {"type": "clear", "landing": [1.6, 12.4]}}
    r = c.post("/api/plan", json=body)
    assert r.status_code == 200
    plan = r.json()
    st = plan["state"]
    c.post("/api/whatif", json={**st, "target": [2, 3]})  # warm-up
    t0 = time.time()
    w = c.post("/api/whatif", json={**st, "target": [1.0, 5.5]})
    assert w.status_code == 200 and (time.time() - t0) < 0.15
    assert c.post("/api/plan", json={**body, "accuracy": "godlike"}).status_code == 422
