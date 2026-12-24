"""Synthetic test footage with exact ground truth (for tests and evaluation only).

* `make_rendered_match` renders rallies with the project's simple renderer (vision/synthetic.py):
  moving players, a shuttle flying on the physics model, a phone-on-a-tripod camera behind the
  near baseline (or the broadcast camera), singles or doubles, with players walking back between
  points. Ground truth: rally start/end, every hit (time, side, stroke type), landing, winner.
* `write_video` encodes frames to H.264 with ffmpeg (imageio-ffmpeg) so browsers can play them.

This is NOT real phone footage: it validates the plumbing (segmentation, tracking, hits, strokes,
outcomes, doubles detection), not real-world accuracy.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y
from ..court import court_lines
from ..physics.flight import solve_to_target
from ..vision.camera import PinholeCamera
from ..vision.synthetic import PlayerSpec, draw_player, draw_shuttle
from .io import ffmpeg_exe

PHONE_CAM = dict(position=(3.05, COURT_LENGTH + 6.1, 2.6), target=(3.05, 6.5, 0.0), fov_deg=60.0)  # tripod 2.6 m high, 6 m behind
BROADCAST_CAM = dict(position=(3.05, 38.0, 10.0), target=(3.05, 3.0, 0.0), fov_deg=25.0)

CONTACT_Z = {"clear": 2.5, "drop": 2.4, "smash": 2.6, "drive": 1.3, "lift": 0.6, "net_shot": 0.6, "push": 1.0, "serve": 1.1}  # height at which each stroke is struck
NEXT_TYPES = {  # what the receiver plays back, by the incoming shot (badminton-plausible)
    "serve": ["lift", "push", "net_shot"], "clear": ["clear", "drop", "smash"], "lift": ["smash", "drop", "clear"],
    "drop": ["lift", "net_shot"], "net_shot": ["lift", "net_shot"], "smash": ["lift", "drive"], "drive": ["drive", "push", "lift"],
    "push": ["lift", "drive"],
}


def _target(shot, side_to, rng):
    """Landing target for a shot going to `side_to` ('near' = y > net)."""
    if shot in ("clear", "lift"):
        d = rng.uniform(5.3, 6.3)
    elif shot in ("drop", "net_shot", "serve"):
        d = rng.uniform(0.8, 2.3)
    else:
        d = rng.uniform(2.6, 4.6)
    x = rng.uniform(0.9, COURT_WIDTH - 0.9)
    y = NET_Y + d if side_to == "near" else NET_Y - d
    return np.array([x, y])


def simulate_rally(rng, doubles=False, server="near"):
    """Returns a list of shots with trajectories and the outcome."""
    n_shots = int(rng.integers(3, 11))
    base = {"near": np.array([3.05, 10.6]), "far": np.array([3.05, 2.8])}
    pos = {"near": base["near"] + rng.normal(0, 0.3, 2), "far": base["far"] + rng.normal(0, 0.3, 2)}
    side = server
    origin = pos[side] + np.array([0.0, -0.4 if side == "near" else 0.4])
    zc = 1.1
    shot = "serve"
    t = 0.0
    shots = []
    ending = rng.choice(["winner", "out", "net"], p=[0.55, 0.3, 0.15])
    for k in range(n_shots):
        to = "far" if side == "near" else "near"
        last = k == n_shots - 1
        tgt = _target(shot, to, rng)
        if last and ending == "out":
            tgt = tgt.copy()
            if rng.random() < 0.5:
                tgt[0] = rng.choice([0.46 - rng.uniform(0.25, 0.6), COURT_WIDTH - 0.46 + rng.uniform(0.25, 0.6)])
            else:
                tgt[1] = (COURT_LENGTH + rng.uniform(0.3, 0.8)) if to == "near" else -rng.uniform(0.3, 0.8)
        if last and ending == "net":
            tgt = np.array([origin[0] + rng.normal(0, 0.5), NET_Y + (0.35 if side == "near" else -0.35)])
        ptype = shot if shot != "serve" else "push"
        traj, tt, land, lt = solve_to_target(origin, tgt, ptype, zc)
        if last and ending == "net":
            # make it fall at the net: cut the flight where it reaches the net plane, then drop
            j = np.argmax((traj[:, 1] - NET_Y) * (1 if side == "far" else -1) >= -0.05) or len(traj) - 1
            drop = np.linspace(traj[j], [traj[j, 0], NET_Y + (0.15 if side == "near" else -0.15), 0.0], 25)
            traj = np.vstack([traj[: j + 1], drop])
            tt = np.arange(len(traj)) * (tt[1] - tt[0])
            land = traj[-1, :2]
            lt = float(tt[-1])
        hit = {"t": t, "side": side, "type": shot, "origin": origin.copy(), "z": zc, "traj": traj, "tt": tt}
        if last:
            hit["end_t"] = t + lt
            hit["landing"] = land
            shots.append(hit)
            break
        # receiver meets it on the descent at its contact height (or at the landing point)
        nxt = rng.choice(NEXT_TYPES.get(shot, ["lift"]))
        zr = CONTACT_Z[nxt]
        cand = np.where((tt >= 0.45) & (traj[:, 2] <= zr) & (np.gradient(traj[:, 2]) < 0) & ((traj[:, 1] > NET_Y + 0.6) if to == "near" else (traj[:, 1] < NET_Y - 0.6)))[0]
        j = int(cand[0]) if len(cand) else len(traj) - 1
        j = max(j, 5)
        hit["end_t"] = t + float(tt[j])
        shots.append(hit)
        t = t + float(tt[j])
        origin = traj[j, :2].copy()
        zc = float(traj[j, 2])
        side, shot = to, nxt
    last = shots[-1]
    land = last["landing"]
    s = last["side"]
    other = "far" if s == "near" else "near"
    from .outcome import line_call

    if ending == "net":
        winner, how = other, "net"
    elif line_call(land, singles=not doubles)["call"] == "OUT":
        winner, how = other, "out"
    else:
        winner, how = s, "winner"
    return {"shots": shots, "winner": winner, "how": how, "duration": last["end_t"]}


class SceneRenderer:
    def __init__(self, cam: PinholeCamera, seed=0):
        self.cam = cam
        rng = np.random.default_rng(seed)
        h, w = cam.h, cam.w
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = (38, 30, 28)
        crowd = rng.integers(0, 60, (h // 6, w // 6, 3)).astype(np.uint8)
        img = cv2.add(img, cv2.resize(crowd, (w, h), interpolation=cv2.INTER_NEAREST) // 2)
        P = lambda pts: cam.project(np.asarray(pts, float))[0]  # noqa: E731
        fl = P([[-6, -8, 0], [COURT_WIDTH + 6, -8, 0], [COURT_WIDTH + 6, COURT_LENGTH + 4.5, 0], [-6, COURT_LENGTH + 4.5, 0]])
        cv2.fillConvexPoly(img, np.int32(fl), (70, 60, 140), cv2.LINE_AA)
        ct = P([[-0.5, -0.5, 0], [COURT_WIDTH + 0.5, -0.5, 0], [COURT_WIDTH + 0.5, COURT_LENGTH + 0.5, 0], [-0.5, COURT_LENGTH + 0.5, 0]])
        cv2.fillConvexPoly(img, np.int32(ct), (80, 120, 40), cv2.LINE_AA)
        for (x0, y0), (x1, y1) in court_lines():
            # split long lines so the perspective projection stays accurate for near-camera views
            ts = np.linspace(0, 1, 12)
            pts = P(np.column_stack([x0 + (x1 - x0) * ts, y0 + (y1 - y0) * ts, np.zeros(12)]))
            z = cam.project(np.array([[(x0 + x1) / 2, (y0 + y1) / 2, 0]]))[1][0]
            cv2.polylines(img, [np.int32(pts)], False, (235, 235, 235), max(1, int(round(cam.f * 0.04 / max(z, 1e-3)))), cv2.LINE_AA)
        self.bg = img
        self.noise = rng.normal(0, 3, (h, w, 3)).astype(np.int16)

    def draw_net(self, img):
        cam = self.cam
        top = cam.project(np.array([[-0.2, NET_Y, 1.55], [COURT_WIDTH + 0.2, NET_Y, 1.55]], float))[0]
        bot = cam.project(np.array([[-0.2, NET_Y, 0.8], [COURT_WIDTH + 0.2, NET_Y, 0.8]], float))[0]
        poly = np.int32([top[0], top[1], bot[1], bot[0]])
        ov = img.copy()
        cv2.fillConvexPoly(ov, poly, (20, 20, 20), cv2.LINE_AA)
        cv2.addWeighted(ov, 0.35, img, 0.65, 0, dst=img)
        cv2.line(img, tuple(np.int32(top[0])), tuple(np.int32(top[1])), (245, 245, 245), 3, cv2.LINE_AA)
        for sx in (-0.2, COURT_WIDTH + 0.2):
            pp = cam.project(np.array([[sx, NET_Y, 0], [sx, NET_Y, 1.55]], float))[0]
            cv2.line(img, tuple(np.int32(pp[0])), tuple(np.int32(pp[1])), (40, 40, 40), 4, cv2.LINE_AA)

    def render(self, players: list[PlayerSpec], shuttle=None):
        img = self.bg.copy()
        cy = self.cam.C[1]
        order = sorted(players, key=lambda p: -abs(p.y - cy))
        net_done = False
        for p in order:
            if not net_done and p.y > NET_Y:
                self.draw_net(img)
                net_done = True
            draw_player(img, self.cam, p)
        if not net_done:
            self.draw_net(img)
        if shuttle is not None:
            draw_shuttle(img, self.cam, shuttle[0], shuttle[1])
        return np.clip(img.astype(np.int16) + self.noise, 0, 255).astype(np.uint8)


KITS = [((170, 90, 30), (25, 25, 25)), ((40, 40, 200), (240, 240, 240)), ((40, 160, 40), (30, 30, 30)), ((30, 160, 220), (60, 40, 20))]


def make_rendered_match(out_video: str, n_rallies=6, camera="phone", doubles=False, fps=30, size=(1280, 720), seed=0,
                        gap=(4.0, 7.0)) -> dict:
    """Render a whole synthetic 'match' (rallies + walking/standing between points) to a video file."""
    rng = np.random.default_rng(seed)
    cam = PinholeCamera(size[0], size[1], **(PHONE_CAM if camera == "phone" else BROADCAST_CAM))
    sr = SceneRenderer(cam, seed)
    team = {"near": [np.array([1.7, 10.2]), np.array([4.5, 11.8])] if doubles else [np.array([3.8, 10.9])],
            "far": [np.array([4.4, 2.8]), np.array([1.6, 1.6])] if doubles else [np.array([2.3, 2.7])]}
    kits = {"near": [KITS[0], KITS[2]], "far": [KITS[1], KITS[3]]}
    frames_gt = {"rallies": [], "fps": fps, "camera": camera, "doubles": doubles, "size": list(size)}
    writer = FFWriter(out_video, size, fps)
    t_glob = 0.0
    pos = {s: [p.copy() for p in team[s]] for s in team}

    def specs(t_local, hitting=None):
        out = []
        for s in ("near", "far"):
            for i, p in enumerate(pos[s]):
                shirt, shorts = kits[s][i]
                up = 0.9 if hitting and hitting[0] == s and hitting[1] == i else 0.45
                out.append(PlayerSpec(x=float(p[0]), y=float(p[1]), facing=-1 if s == "near" else 1, knee_bend=0.45, stance_width=0.55,
                                      racket_up=up, shirt=shirt, shorts=shorts))
        return out

    def emit(n, shuttle_fn=None, hit_fn=None, move_fn=None):
        nonlocal t_glob
        for _ in range(n):
            if move_fn:
                move_fn(t_glob)
            sh = shuttle_fn(t_glob) if shuttle_fn else None
            writer.write(sr.render(specs(t_glob, hit_fn(t_glob) if hit_fn else None), sh))
            t_glob += 1.0 / fps

    server = "near"
    for k in range(n_rallies):
        # between points: players walk back to their serving spots (slow), then stand
        g = rng.uniform(*gap)
        homes = {s: [p + rng.normal(0, 0.25, 2) for p in team[s]] for s in team}
        start = {s: [p.copy() for p in pos[s]] for s in pos}
        t0g = t_glob
        walk = min(g * 0.6, 3.0)

        def mv(t, start=start, homes=homes, t0g=t0g, walk=walk):
            f = min(1.0, (t - t0g) / walk)
            for s in pos:
                for i in range(len(pos[s])):
                    pos[s][i] = start[s][i] + (homes[s][i] - start[s][i]) * f

        emit(int(g * fps), move_fn=mv)
        rally = simulate_rally(rng, doubles, server)
        r0 = t_glob
        shots = rally["shots"]
        # hitter of each shot: the team member nearest the contact point
        for sh in shots:
            sh["player"] = int(np.argmin([np.hypot(*(p - sh["origin"])) for p in pos[sh["side"]]])) if doubles else 0
        dur = rally["duration"] + 1.0

        def shuttle_at(t, r0=r0, shots=shots):
            tl = t - r0
            cur = None
            for sh in shots:
                if sh["t"] <= tl:
                    cur = sh
            if cur is None:
                cur = shots[0]
                p = np.array([cur["origin"][0], cur["origin"][1], cur["z"]])
                return p, np.array([0, 1 if cur["side"] == "far" else -1, 0.2])
            j = int(np.clip(round((tl - cur["t"]) / (cur["tt"][1] - cur["tt"][0])), 0, len(cur["traj"]) - 1))
            p = cur["traj"][j]
            d = cur["traj"][min(j + 1, len(cur["traj"]) - 1)] - cur["traj"][max(0, j - 1)]
            if np.linalg.norm(d) < 1e-6:
                d = np.array([0.0, 1.0, -0.3])
            return p, d

        def mover(t, r0=r0, shots=shots):
            tl = t - r0
            for s in ("near", "far"):
                for i in range(len(pos[s])):
                    # the player who hits next moves toward the contact point; others drift to base
                    tgt = team[s][i]
                    for sh in shots:
                        if sh["side"] == s and sh["player"] == i and sh["t"] >= tl - 0.15:
                            body = sh["origin"] + np.array([0.0, 0.35 if s == "near" else -0.35])
                            if sh["t"] - tl < 1.2:
                                tgt = body
                            break
                    step = 4.0 / fps
                    d = tgt - pos[s][i]
                    nd = np.linalg.norm(d)
                    pos[s][i] = pos[s][i] + (d if nd <= step else d / nd * step)

        def hitting(t, r0=r0, shots=shots):
            tl = t - r0
            for sh in shots:
                if abs(sh["t"] - tl) < 0.12:
                    return (sh["side"], sh["player"])
            return None

        emit(int(dur * fps), shuttle_fn=shuttle_at, hit_fn=hitting, move_fn=mover)
        frames_gt["rallies"].append({
            "t0": round(r0, 3), "t1": round(r0 + rally["duration"], 3), "winner": rally["winner"], "how": rally["how"],
            "landing": np.round(shots[-1]["landing"], 3).tolist(),
            "hits": [{"t": round(r0 + sh["t"], 3), "side": sh["side"], "type": sh["type"], "player": sh["player"],
                      "z": round(sh["z"], 2)} for sh in shots]})
        server = rally["winner"]
    emit(int(2.0 * fps))
    writer.close()
    frames_gt["duration"] = round(t_glob, 3)
    Path(out_video).with_suffix(".json").write_text(json.dumps(frames_gt, indent=1))
    return frames_gt


class FFWriter:
    """H.264 writer through the ffmpeg binary (falls back to OpenCV mp4v, which browsers can't play)."""

    def __init__(self, path, size, fps):
        self.size = size
        exe = ffmpeg_exe()
        self.proc = None
        if exe:
            self.proc = subprocess.Popen([exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                          "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                                          "-crf", "23", "-pix_fmt", "yuv420p", "-g", str(int(fps * 2)), "-movflags", "+faststart", str(path)],
                                         stdin=subprocess.PIPE)
        else:
            self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, img):
        if self.proc:
            self.proc.stdin.write(np.ascontiguousarray(img).tobytes())
        else:
            self.vw.write(img)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.vw.release()
