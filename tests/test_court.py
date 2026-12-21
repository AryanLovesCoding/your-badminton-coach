import numpy as np

from badminton_advisor.config import COURT_LENGTH, COURT_WIDTH, NET_Y
from badminton_advisor.court import rotate_180, zone_center, zone_index, zone_rect


def test_zone_centres_round_trip():
    for half in ("opponent", "hitter"):
        for z in range(9):
            x, y = zone_center(z, half)
            assert zone_index([x], [y], half)[0] == z


def test_zone_rects_tile_each_half():
    for half, (lo, hi) in (("opponent", (0, NET_Y)), ("hitter", (NET_Y, COURT_LENGTH))):
        area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in (zone_rect(z, half) for z in range(9)))
        assert np.isclose(area, 5.18 * (hi - lo))


def test_front_zone_is_next_to_net():
    # zone 1 = front-centre of B's half must touch the net; zone 7 = rear-centre touches the baseline
    assert np.isclose(zone_rect(1, "opponent")[3], NET_Y)
    assert np.isclose(zone_rect(7, "opponent")[1], 0.0)


def test_rotate_180_is_involution():
    x, y = rotate_180(*rotate_180(1.2, 3.4))
    assert np.isclose(x, 1.2) and np.isclose(y, 3.4)
    assert np.allclose(rotate_180(0, 0), (COURT_WIDTH, COURT_LENGTH))
