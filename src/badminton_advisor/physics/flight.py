"""Shuttlecock flight model and single-frame landing inference.

Physics: a shuttlecock is a high-drag projectile; its flight is well described by quadratic drag
    dv/dt = -g z_hat - (g / v_t^2) |v| v
with terminal velocity v_t ~ 6.7 m/s (Cooke 1999; Cohen, Darbois Texier, Quere & Clanet 2015,
"The physics of badminton", New J. Phys. 17 063001, who report v_t = 6.7 m/s for a feather shuttle).
The drag length L = v_t^2 / g ~ 4.6 m explains the characteristic "Tartaglia" trajectories: fast
launch, then an almost vertical fall at ~v_t.

Shot priors (launch speed, elevation, contact height) follow published ranges: smashes leave the
racket at 50-110 m/s (elite men >100 m/s), clears 30-55 m/s at 15-45 deg, lifts 25-45 m/s at 35-65 deg,
drives 20-40 m/s near-flat, drops 12-28 m/s slightly down/up from overhead contact, net shots
3-9 m/s. They are deliberately broad - the single-frame inference narrows them down.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y, SINGLES_MARGIN

G = 9.81
V_TERMINAL = 6.7
NET_HEIGHT = 1.55
DT = 0.006
T_MAX = 3.6


@dataclass(frozen=True)
class ShotPrior:
    speed: tuple[float, float]       # m/s (uniform range)
    elev: tuple[float, float]        # degrees above horizontal (negative = downward)
    contact: tuple[float, float]     # contact height (m)


SHOT_PRIORS = {
    "smash":    ShotPrior((45, 95), (-22, -5), (2.4, 3.1)),
    "clear":    ShotPrior((30, 55), (12, 42), (2.3, 3.0)),
    "drop":     ShotPrior((12, 26), (-12, 12), (2.2, 2.9)),
    "drive":    ShotPrior((20, 40), (-6, 9), (1.1, 1.9)),
    "push":     ShotPrior((12, 24), (-4, 14), (0.9, 1.5)),
    "lift":     ShotPrior((22, 45), (32, 65), (0.3, 1.2)),
    "net_shot": ShotPrior((3, 9), (15, 65), (0.4, 1.4)),
    "net_kill": ShotPrior((20, 45), (-25, -5), (1.6, 2.3)),
}


def simulate(p0: np.ndarray, v0: np.ndarray, dt: float = DT, t_max: float = T_MAX):
    """Vectorised flight simulation (semi-implicit Euler, which is ample at dt = 6 ms).

    p0, v0: (N, 3). Returns (traj (N, S, 3), t (S,), land_xy (N, 2), land_t (N,)).
    Positions after touchdown are frozen at the landing point.
    """
    p = np.array(p0, dtype=float)
    v = np.array(v0, dtype=float)
    n = len(p)
    steps = int(t_max / dt) + 1
    traj = np.empty((n, steps, 3))
    traj[:, 0] = p
    landed = np.zeros(n, bool)
    land_t = np.full(n, np.nan)
    land_xy = np.full((n, 2), np.nan)
    k = G / V_TERMINAL ** 2
    for s in range(1, steps):
        speed = np.linalg.norm(v, axis=1, keepdims=True)
        a = -k * speed * v
        a[:, 2] -= G
        v = v + a * dt
        p_new = p + v * dt
        hit = (~landed) & (p_new[:, 2] <= 0)
        if hit.any():
            f = p[hit, 2] / np.maximum(p[hit, 2] - p_new[hit, 2], 1e-9)
            land_xy[hit] = p[hit, :2] + f[:, None] * (p_new[hit, :2] - p[hit, :2])
            land_t[hit] = (s - 1 + f) * dt
            landed |= hit
        p_new[landed] = np.column_stack([land_xy[landed], np.zeros(landed.sum())])
        v[landed] = 0
        p = p_new
        traj[:, s] = p
    t = np.arange(steps) * dt
    return traj, t, land_xy, land_t


def launch_velocity(origin_xy, target_xy, speed, elev_deg):
    d = np.asarray(target_xy, float) - np.asarray(origin_xy, float)
    az = np.arctan2(d[..., 1], d[..., 0])
    e = np.radians(elev_deg)
    return np.stack([speed * np.cos(e) * np.cos(az), speed * np.cos(e) * np.sin(az), speed * np.sin(e)], axis=-1)


def crosses_net(traj: np.ndarray, start_y: float) -> np.ndarray:
    """True if the trajectory clears the net tape when it crosses y = NET_Y."""
    y = traj[..., 1]
    z = traj[..., 2]
    side = np.sign(y - NET_Y)
    cross = np.diff(side, axis=1) != 0
    ok = np.zeros(len(traj), bool)
    has = cross.any(1)
    idx = np.argmax(cross, axis=1)
    ok[has] = z[has, idx[has]] > NET_HEIGHT
    return ok


def in_singles(xy, half: str = "near") -> np.ndarray:
    x, y = np.asarray(xy)[..., 0], np.asarray(xy)[..., 1]
    inx = (x >= SINGLES_MARGIN) & (x <= COURT_WIDTH - SINGLES_MARGIN)
    iny = (y >= NET_Y) & (y <= COURT_LENGTH) if half == "near" else (y >= 0) & (y <= NET_Y)
    return inx & iny


def _prior_params(b_xy, types_prior: dict, n_per_type: int, rng, aim_density=None):
    """aim_density: optional {type: (cells (K,2) on A's half, probs (K,))} - where pros' shots of
    that type actually land (ShuttleSet), used as the aim prior instead of a uniform one."""
    rows, types, w = [], [], []
    for t, pw in types_prior.items():
        pr = SHOT_PRIORS[t]
        n = n_per_type
        if aim_density is not None and t in aim_density:
            cells, probs = aim_density[t]
            k = rng.choice(len(cells), size=n, p=probs)
            aim = cells[k] + rng.normal(0, 0.3, (n, 2))
        else:
            aim = np.column_stack([rng.uniform(SINGLES_MARGIN - 0.4, COURT_WIDTH - SINGLES_MARGIN + 0.4, n),
                                   rng.uniform(NET_Y + 0.3, COURT_LENGTH + 0.4, n)])
        rows.append(np.column_stack([
            np.full(n, b_xy[0]) + rng.normal(0, 0.25, n), np.full(n, b_xy[1]) + rng.normal(0, 0.25, n),
            rng.uniform(*pr.contact, n), rng.uniform(*pr.speed, n), rng.uniform(*pr.elev, n),
            aim[:, 0], aim[:, 1],
        ]))
        types += [t] * n
        w.append(np.full(n, pw / n))
    return np.array(types), np.vstack(rows), np.concatenate(w)


def _in_prior(types, th):
    ok = np.ones(len(th), bool)
    for t in set(types):
        pr = SHOT_PRIORS[t]
        m = types == t
        ok[m] &= (th[m, 2] >= pr.contact[0]) & (th[m, 2] <= pr.contact[1]) & (th[m, 3] >= pr.speed[0]) & \
            (th[m, 3] <= pr.speed[1]) & (th[m, 4] >= pr.elev[0]) & (th[m, 4] <= pr.elev[1])
    return ok


def _simulate_params(th):
    v0 = launch_velocity(th[:, 0:2], th[:, 5:7], th[:, 3], th[:, 4])
    return simulate(np.column_stack([th[:, 0], th[:, 1], th[:, 2]]), v0)


def sample_incoming(b_xy, types_prior: dict, n_per_type: int = 260, rng=None):
    """Sample B's possible shots toward A's half: returns (types, p0, v0, prior weights)."""
    rng = rng or np.random.default_rng(0)
    types, th, w = _prior_params(b_xy, types_prior, n_per_type, rng)
    v0 = launch_velocity(th[:, 0:2], th[:, 5:7], th[:, 3], th[:, 4])
    return types, th[:, :3], v0, w


def solve_to_target(b_xy, target_xy, shot: str, contact_h: float | None = None):
    """Deterministic trajectory of `shot` from B to a chosen landing point (used in the playground).

    Elevation = middle of the prior; the launch speed is found by bisection on the landing distance.
    """
    pr = SHOT_PRIORS[shot]
    h = contact_h if contact_h is not None else float(np.mean(pr.contact))
    elev = float(np.mean(pr.elev))
    lo, hi = 1.0, 140.0
    origin = np.array(b_xy, float)
    dist_target = np.hypot(*(np.asarray(target_xy) - origin))
    for _ in range(30):
        mid = (lo + hi) / 2
        v0 = launch_velocity(origin, target_xy, mid, elev)[None]
        _, _, lxy, _ = simulate(np.array([[origin[0], origin[1], h]]), v0, t_max=4.5)
        d = np.hypot(*(lxy[0] - origin)) if np.isfinite(lxy[0, 0]) else 1e9
        if d < dist_target:
            lo = mid
        else:
            hi = mid
    v0 = launch_velocity(origin, target_xy, (lo + hi) / 2, elev)[None]
    traj, t, lxy, lt = simulate(np.array([[origin[0], origin[1], h]]), v0, t_max=4.5)
    n = int(np.ceil(lt[0] / DT)) + 1 if np.isfinite(lt[0]) else traj.shape[1]
    return traj[0, :n], t[:n], lxy[0], float(lt[0])


@dataclass
class IncomingEstimate:
    type_probs: dict
    landing_mean: np.ndarray
    landing_cov: np.ndarray
    landing_samples: np.ndarray
    sample_weights: np.ndarray
    map_traj: np.ndarray
    map_t: np.ndarray
    map_type: str
    t_now: float              # seconds since B's hit at the frame moment
    time_to_land: float
    shuttle_now: np.ndarray   # 3-D position of the shuttle at the frame moment
    p_out: float
    p_net: float
    evidence: str             # 'shuttle' or 'prior'
    fit_px: float             # pixel residual of the best trajectory


def infer_incoming(cam, shuttle_px, b_xy, type_prior: dict, n_per_type: int = 260, sigma_px: float = 7.0,
                   seed: int = 0, aim_density=None) -> IncomingEstimate:
    """Posterior over B's shot given ONE observed shuttle pixel (or the prior only if None).

    Each sampled trajectory is projected with the calibrated camera; its likelihood is
    exp(-d^2 / 2 sigma^2) where d is the smallest pixel distance between the projected flight
    and the detected shuttle, evaluated only while the shuttle is in the air.
    """
    rng = np.random.default_rng(seed)
    types, th, W = _prior_params(b_xy, type_prior, n_per_type, rng, aim_density)
    traj, t, land_xy, land_t = _simulate_params(th)
    evidence = "prior"
    best_t = np.zeros(len(th))
    fit_px = float("nan")

    def likelihood(traj):
        uv = cam.project(traj)
        d2 = ((uv - np.asarray(shuttle_px)) ** 2).sum(-1)
        d2 = np.where(traj[..., 2] > 0.02, d2, np.inf)
        d2[:, : int(0.04 / DT)] = np.inf
        k = np.argmin(d2, axis=1)
        dmin = np.sqrt(d2[np.arange(len(k)), k])
        return np.exp(-0.5 * (dmin / sigma_px) ** 2), t[k], dmin

    if shuttle_px is not None and cam is not None:
        lik, best_t, dmin = likelihood(traj)
        if np.max(lik * W) > 1e-12:
            evidence = "shuttle"
            # sequential Monte Carlo refinement: resample consistent flights, jitter, re-weight
            prior_w = W.copy()
            for _ in range(2):
                w_post = lik * prior_w
                w_post /= w_post.sum()
                n = len(th)
                idx = rng.choice(n, size=n, p=w_post)
                th2 = th[idx].copy()
                th2[:, 0:2] += rng.normal(0, 0.08, (n, 2))
                th2[:, 2] += rng.normal(0, 0.04, n)
                th2[:, 3] *= np.exp(rng.normal(0, 0.05, n))
                th2[:, 4] += rng.normal(0, 1.5, n)
                th2[:, 5:7] += rng.normal(0, 0.25, (n, 2))
                types = types[idx]
                ok = _in_prior(types, th2)
                prior_w = np.where(ok, 1.0, 0.0)
                th = th2
                traj, t, land_xy, land_t = _simulate_params(th)
                lik, best_t, dmin = likelihood(traj)
            # importance weights after resampling: likelihood x (prior support indicator); the type
            # prior is already reflected in the resampled population
            W = lik * np.where(_in_prior(types, th), 1.0, 0.0) + 1e-300
            fit_px = float(np.min(dmin))
    ok_net = crosses_net(traj, b_xy[1])
    W = W * np.where(np.isfinite(land_t), 1.0, 1e-3)
    # pros rarely put the shuttle into the net (~5% of rally-ending errors in ShuttleSet are net
    # faults over all strokes, <1% per stroke): down-weight net-failing flights a priori
    W = W * np.where(ok_net, 1.0, 0.05)
    W = W / W.sum()
    tp = {tt: float(W[types == tt].sum()) for tt in type_prior}
    fin = np.isfinite(land_xy).all(1)

    def wmedian(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    lm = np.array([wmedian(land_xy[fin, 0], W[fin]), wmedian(land_xy[fin, 1], W[fin])])
    diff = np.where(fin[:, None], land_xy - lm, 0)
    cov = (W[:, None, None] * np.einsum("ni,nj->nij", diff, diff)).sum(0)
    # representative flight: among well-supported samples, the one landing closest to the median
    strong = fin & (W >= 0.1 * W.max())
    cand = np.where(strong)[0]
    i_map = int(cand[np.argmin(np.hypot(*(land_xy[cand] - lm).T))]) if len(cand) else int(np.argmax(W))
    t_now = float((W * best_t).sum()) if evidence == "shuttle" else 0.0
    t_now_map = float(best_t[i_map]) if evidence == "shuttle" else 0.0
    n_land = int(np.ceil(land_t[i_map] / DT)) + 1 if np.isfinite(land_t[i_map]) else traj.shape[1]
    map_traj = traj[i_map, :n_land]
    in_court = in_singles(land_xy, "near")
    p_out = float(W[(~in_court) & ok_net & (land_xy[:, 1] > NET_Y)].sum())
    p_net = float(W[~ok_net].sum())
    k_now = int(round(t_now_map / DT))
    return IncomingEstimate(
        type_probs=tp, landing_mean=lm, landing_cov=cov, landing_samples=land_xy, sample_weights=W,
        map_traj=map_traj, map_t=t[:n_land], map_type=str(types[i_map]), t_now=t_now_map,
        time_to_land=float(max(0.0, land_t[i_map] - t_now_map)), shuttle_now=traj[i_map, min(k_now, n_land - 1)],
        p_out=p_out, p_net=p_net, evidence=evidence, fit_px=fit_px,
    )
