import numpy as np

from badminton_advisor.physics.flight import DT, V_TERMINAL, crosses_net, simulate, solve_to_target
from badminton_advisor.physics.reach import Mover, intercept, p_reach_from_margin, time_to_cover


def test_shuttle_reaches_terminal_velocity():
    traj, t, land, lt = simulate(np.array([[0, 0, 60.0]]), np.zeros((1, 3)), t_max=8)
    k = int(5.0 / DT)
    v = np.linalg.norm(traj[0, k + 1] - traj[0, k]) / DT
    assert abs(v - V_TERMINAL) < 0.15


def test_fast_launch_decays_quickly():
    # a 90 m/s smash loses most of its speed within 0.3 s (high drag)
    traj, t, _, _ = simulate(np.array([[3, 3, 2.8]]), np.array([[0, 90.0, -8]]), t_max=1)
    v = np.linalg.norm(np.diff(traj[0], axis=0), axis=1) / DT
    assert v[int(0.3 / DT)] < 0.45 * v[0]


def test_landing_distance_grows_with_speed_and_clear_clears_net():
    dists = []
    for sp in (15, 25, 35, 45):
        e = np.radians(30)
        _, _, land, _ = simulate(np.array([[3, 1.5, 2.6]]), np.array([[0, sp * np.cos(e), sp * np.sin(e)]]))
        dists.append(land[0, 1])
    assert np.all(np.diff(dists) > 0)
    traj, t, land, lt = solve_to_target((3.0, 1.5), (2.0, 12.5), "clear")
    assert np.hypot(*(land - [2.0, 12.5])) < 0.1
    assert crosses_net(traj[None], 1.5)[0]
    assert 1.2 < lt < 2.6  # clears take ~1.5-2 s


def test_movement_time_monotonic():
    d = np.linspace(0, 6, 50)
    tt = time_to_cover(d, 6.0, 4.2)
    assert np.all(np.diff(tt) > 0)
    assert np.all(np.diff(p_reach_from_margin(np.linspace(-1, 1, 20))) > 0)


def test_reachability_decreases_with_distance():
    traj, t, land, lt = solve_to_target((3.0, 2.0), (4.5, 8.2), "drop")
    margins = []
    for ax in np.linspace(4.0, 0.2, 8):  # A further and further away from the drop
        r = intercept(traj, t, (ax, 10.5), 0.0, Mover())
        margins.append(r["best_margin"])
    assert all(b <= a + 1e-9 for a, b in zip(margins, margins[1:]))
    assert margins[0] > 0 and margins[-1] < 0
