"""Stroke classification by fitting the physical flight model to the tracked shuttle (pure numpy).

For each hit we know (roughly) where it started (the hitter's court position, contact height from
the camera ray), when and where it ended (the next player's contact, or the landing), and a few
image points in between. Candidate flights of every stroke type are sampled from the published
launch priors (physics/flight.py: speed, elevation, contact height), aimed around the observed end
point, simulated with quadratic drag, projected through the calibrated camera and weighted by how
well they explain the observed pixels at the observed times. The posterior gives the stroke type,
the 3-D path (apex, speed) and, for the last shot, where it would land.
"""
from __future__ import annotations

import numpy as np

from ..config import NET_Y, SHOT_TYPES
from ..physics.flight import DT, SHOT_PRIORS, crosses_net, launch_velocity, simulate

SIGMA_PX = 14.0
N_PER_TYPE = 45


def playable(shot: str, z: float, dist_net: float) -> float:
    from ..models.planner import playability

    return playability(shot, z, dist_net)


def contact_height(geom, player_xy, px, toward_net: float = 0.4) -> float:
    """Height at which the camera ray through the shuttle pixel passes above the hitter."""
    x, y = float(player_xy[0]), float(player_xy[1])
    y_c = y - toward_net if y > NET_Y else y + toward_net
    zs = np.linspace(0.05, 3.6, 72)
    uv = geom.project3d(np.column_stack([np.full_like(zs, x), np.full_like(zs, y_c), zs]))
    d = np.hypot(uv[:, 0] - px[0], uv[:, 1] - px[1])
    return float(zs[int(np.argmin(d))])


def _sample(origin, z0, end_xy, types_w, n, rng, end_sd):
    rows, types = [], []
    for t, w in types_w.items():
        if w <= 0:
            continue
        pr = SHOT_PRIORS[t]
        k = max(6, int(round(n * (0.5 + w))))
        aim = np.asarray(end_xy, float) + rng.normal(0, end_sd, (k, 2))
        zc = np.clip(z0 + rng.normal(0, 0.25, k), pr.contact[0] - 0.4, pr.contact[1] + 0.4)
        rows.append(np.column_stack([np.full(k, origin[0]), np.full(k, origin[1]), zc, rng.uniform(*pr.speed, k),
                                     rng.uniform(*pr.elev, k), aim[:, 0], aim[:, 1]]))
        types += [t] * k
    return np.array(types), np.vstack(rows)


def _score(geom, th, t_obs, px_obs, t_end, end_xyz, t_max):
    v0 = launch_velocity(th[:, 0:2], th[:, 5:7], th[:, 3], th[:, 4])
    traj, tt, land_xy, land_t = simulate(np.column_stack([th[:, 0], th[:, 1], th[:, 2]]), v0, t_max=t_max)
    err = np.zeros(len(th))
    if len(t_obs):
        k = np.clip(np.round(t_obs / DT).astype(int), 0, traj.shape[1] - 1)
        uv = geom.project3d(traj[:, k, :])                       # (N, K, 2)
        e = np.hypot(uv[..., 0] - px_obs[:, 0], uv[..., 1] - px_obs[:, 1])
        e = np.minimum(e, 4 * SIGMA_PX)                           # robust to tracker outliers
        err += (e ** 2).mean(1) / SIGMA_PX ** 2
    if end_xyz is not None:
        ke = min(traj.shape[1] - 1, int(round(t_end / DT)))
        d = np.hypot(traj[:, ke, 0] - end_xyz[0], traj[:, ke, 1] - end_xyz[1])
        dz = np.abs(traj[:, ke, 2] - end_xyz[2])
        err += (d / 0.9) ** 2 + (dz / 0.8) ** 2
    return err, traj, land_xy, land_t


def fit_shot(geom, hitter_xy, z0, t_hit, obs_t, obs_px, end: dict | None, seed: int = 0) -> dict:
    """end: {'t': time of the next contact/landing, 'xy': court point, 'z': height} or None."""
    rng = np.random.default_rng(seed)
    hx, hy = float(hitter_xy[0]), float(hitter_xy[1])
    toward = -0.4 if hy > NET_Y else 0.4
    origin = (hx, hy + toward)
    dist_net = abs(hy - NET_Y)
    w = {s: playable(s, z0, dist_net) for s in SHOT_TYPES}
    if sum(w.values()) < 1e-6:
        w = {s: 1.0 for s in SHOT_TYPES}
    tot = sum(w.values())
    w = {s: v / tot for s, v in w.items()}
    t_obs = np.asarray(obs_t, float) - t_hit
    px = np.asarray(obs_px, float).reshape(-1, 2)
    keep = (t_obs > 0.02) & (t_obs < 3.5)
    t_obs, px = t_obs[keep], px[keep]
    if end is not None:
        t_end = max(0.15, float(end["t"]) - t_hit)
        end_xy = end["xy"]
        end_xyz = (end_xy[0], end_xy[1], end.get("z", 1.0))
        end_sd = 0.7
    else:
        t_end, end_xyz = None, None
        end_xy = (3.05, 3.0 if hy > NET_Y else 10.4)
        end_sd = 2.2
    t_max = min(3.6, (t_end if t_end is not None else 2.5) + 0.6)
    types, th = _sample(origin, z0, end_xy, w, N_PER_TYPE, rng, end_sd)
    err, traj, land_xy, land_t = _score(geom, th, t_obs, px, t_end or 0, end_xyz, t_max)
    # one refinement round around the best flights
    lik = np.exp(-0.5 * (err - err.min()))
    p = lik / lik.sum()
    idx = rng.choice(len(th), size=len(th), p=p)
    th2 = th[idx].copy()
    th2[:, 2] += rng.normal(0, 0.08, len(th2))
    th2[:, 3] *= np.exp(rng.normal(0, 0.06, len(th2)))
    th2[:, 4] += rng.normal(0, 2.0, len(th2))
    th2[:, 5:7] += rng.normal(0, 0.25, (len(th2), 2))
    types2 = types[idx]
    err2, traj2, land2, landt2 = _score(geom, th2, t_obs, px, t_end or 0, end_xyz, t_max)
    types = np.concatenate([types, types2])
    th = np.vstack([th, th2])
    err = np.concatenate([err, err2])
    traj = np.concatenate([traj, traj2])
    land_xy = np.concatenate([land_xy, land2])
    land_t = np.concatenate([land_t, landt2])
    prior = np.array([w[t] for t in types])
    net_ok = crosses_net(traj, hy)
    post = np.exp(-0.5 * (err - err.min())) * np.sqrt(prior + 1e-3) * np.where(net_ok, 1.0, 0.15)
    post /= post.sum()
    probs = {s: float(post[types == s].sum()) for s in SHOT_TYPES}
    best = int(np.argmax(post))
    shot = max(probs, key=probs.get)
    # representative flight of the winning type
    m = types == shot
    bi = int(np.where(m)[0][np.argmax(post[m])]) if m.any() else best
    n_end = int(round((t_end if t_end is not None else (land_t[bi] if np.isfinite(land_t[bi]) else 1.5)) / DT)) + 1
    path = traj[bi, : max(2, min(n_end, traj.shape[1]))]
    rms_px = float(np.sqrt(err[bi] * SIGMA_PX ** 2)) if len(t_obs) else float("nan")
    return {
        "type": shot, "probs": probs, "confidence": float(probs[shot]),
        "contact_z": float(th[bi, 2]), "speed_kmh": float(th[bi, 3] * 3.6), "elev_deg": float(th[bi, 4]),
        "apex_m": float(path[:, 2].max()),
        "landing_xy": None if not np.isfinite(land_xy[bi, 0]) else land_xy[bi].tolist(),
        "path": path[:: max(1, len(path) // 30)].round(3).tolist(), "path_dt": DT * max(1, len(path) // 30),
        "n_obs": int(len(t_obs)), "fit_rms_px": rms_px, "net_ok": bool(net_ok[bi]),
    }
