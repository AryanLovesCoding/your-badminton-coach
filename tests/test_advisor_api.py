import numpy as np
import pytest

from badminton_advisor.models.advisor import BUNDLE_FILE

pytestmark = pytest.mark.skipif(not BUNDLE_FILE.exists(), reason="run scripts/train.py first")


@pytest.fixture(scope="module")
def advisor():
    from badminton_advisor.models.advisor import Advisor

    return Advisor.load()


def test_advice_structure_and_probabilities(advisor):
    from badminton_advisor.models.advisor import AdviceRequest

    r = advisor.advise(AdviceRequest(a_pos=(3.0, 11.5), b_pos=(3.0, 3.0), prev_shot="lift"))
    rec = r["recommendation"]
    assert 0 < rec["p_win"] < 1 and 0 <= rec["p_win_outright"] <= 1
    assert rec["target"][1] < 6.7  # lands on B's half
    probs = rec["return"]["type_probs"]
    assert np.isclose(sum(probs.values()), 1, atol=1e-3)
    assert np.isclose(sum(r["skill"]["probabilities"].values()), 1, atol=1e-6)
    ranked = [rec["p_win"]] + [a["p_win"] for a in r["alternatives"]]
    assert ranked == sorted(ranked, reverse=True)


def test_targets_away_from_a_displaced_opponent(advisor):
    from badminton_advisor.models.advisor import AdviceRequest

    # B stranded at the front-right: the best shot should go to B's left side or the rear
    r = advisor.advise(AdviceRequest(a_pos=(3.0, 12.5), b_pos=(4.8, 5.8), prev_shot="clear"))
    t = r["recommendation"]["target"]
    assert np.hypot(t[0] - 4.8, t[1] - 5.8) > 2.0
    assert r["state_value"] > 0.55  # a good position for A


def test_level_override_rewards_rear_court_vs_beginners(advisor):
    from badminton_advisor.models.advisor import AdviceRequest

    base = dict(a_pos=(3.0, 11.5), b_pos=(3.0, 3.0), prev_shot="lift")
    pro = advisor.advise(AdviceRequest(**base, level_override="professional"))
    beg = advisor.advise(AdviceRequest(**base, level_override="beginner"))
    rear = lambda r: max(o["p_win"] for o in [r["recommendation"], *r["alternatives"]] if o["zone"] >= 6)
    assert rear(beg) > rear(pro)


