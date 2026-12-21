import numpy as np

from badminton_advisor.features.stance import J, readiness_score, stance_features
from badminton_advisor.models.skill import degrade_keypoints


def _skeleton(knee_out=0.0, feet=0.3):
    k = np.zeros((12, 2))
    k[J["l_shoulder"]] = [-0.2, -1.5]; k[J["r_shoulder"]] = [0.2, -1.5]
    k[J["l_elbow"]] = [-0.35, -1.2]; k[J["r_elbow"]] = [0.35, -1.25]
    k[J["l_wrist"]] = [-0.4, -1.3]; k[J["r_wrist"]] = [0.45, -1.6]
    k[J["l_hip"]] = [-0.12, -0.9]; k[J["r_hip"]] = [0.12, -0.9]
    # knee = midpoint of hip and ankle (straight leg) pushed outwards by knee_out
    k[J["l_knee"]] = [(-0.12 - feet) / 2 - knee_out, -0.45]; k[J["r_knee"]] = [(0.12 + feet) / 2 + knee_out, -0.45]
    k[J["l_ankle"]] = [-feet, 0.0]; k[J["r_ankle"]] = [feet, 0.0]
    return k * 100


def test_bent_knees_have_smaller_angle_and_higher_readiness():
    straight = stance_features(_skeleton(knee_out=0.0, feet=0.12))
    bent = stance_features(_skeleton(knee_out=0.25, feet=0.35))
    assert bent["knee_angle"] < straight["knee_angle"]
    assert bent["stance_width"] > straight["stance_width"]
    assert readiness_score(bent) > readiness_score(straight)


def test_racket_side_is_the_raised_wrist():
    assert stance_features(_skeleton())["racket_side"] == "right"


def test_degradation_straightens_legs_and_narrows_base():
    rng = np.random.default_rng(0)
    kp = np.stack([_skeleton(knee_out=0.3, feet=0.35)] * 8)
    sev0 = degrade_keypoints(kp, np.zeros(8), rng)
    sev1 = degrade_keypoints(kp, np.ones(8), rng)
    f0 = [stance_features(k) for k in sev0]
    f1 = [stance_features(k) for k in sev1]
    assert np.mean([f["knee_angle"] for f in f1]) > np.mean([f["knee_angle"] for f in f0]) + 10
    assert np.mean([f["stance_width"] for f in f1]) < np.mean([f["stance_width"] for f in f0])
