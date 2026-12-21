"""Render synthetic broadcast-style badminton frames with known ground truth.

We cannot ship real broadcast frames (copyright), so the demo image and the vision tests use
frames rendered here: a perspective court, net, simple shaded humanoid players and a racket.
Because the renderer knows the exact 3-D scene, every frame comes with ground truth
(court corners in pixels, players' court positions, 2-D keypoints) for testing the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import COURT_LENGTH, COURT_WIDTH, NET_Y
from ..court import court_lines
from ..features.stance import JOINTS
from .camera import PinholeCamera


@dataclass
class PlayerSpec:
    x: float
    y: float
    facing: int = 1          # +1 = faces the camera (far player B), -1 = back to camera (near player A)
    knee_bend: float = 0.6   # 0 straight .. 1 deep crouch
    stance_width: float = 0.55
    racket_up: float = 0.7   # 0 hanging .. 1 high
    lean: float = 0.0        # lateral upper-body shift (m), + = court +x
    racket_right: bool = True
    shirt: tuple = (40, 60, 200)    # BGR
    shorts: tuple = (30, 30, 30)
    height: float = 1.78


def player_joints(p: PlayerSpec) -> dict[str, np.ndarray]:
    """3-D joints (metres, world) for a simple parametric ready / hitting stance."""
    s = p.height / 1.78
    fwd = -p.facing  # direction (in court y) the player faces: B faces +y? (toward camera) -> +1
    fwd = 1.0 if p.facing == 1 else -1.0
    w = p.stance_width / 2
    bend = np.clip(p.knee_bend, 0, 1)
    hip_z = (0.95 - 0.28 * bend) * s
    knee_z = (0.50 - 0.08 * bend) * s
    torso_lean = 0.12 * bend * s
    J = {}
    base = np.array([p.x, p.y, 0.0])
    J["l_ankle"] = base + [-w, 0, 0.08]
    J["r_ankle"] = base + [w, 0, 0.08]
    J["l_knee"] = base + [-w * 0.9 - 0.04 * bend, fwd * 0.14 * bend, knee_z]
    J["r_knee"] = base + [w * 0.9 + 0.04 * bend, fwd * 0.14 * bend, knee_z]
    J["l_hip"] = base + [-0.13 * s + p.lean * 0.3, -fwd * 0.05 * bend, hip_z]
    J["r_hip"] = base + [0.13 * s + p.lean * 0.3, -fwd * 0.05 * bend, hip_z]
    sh_z = hip_z + 0.52 * s
    J["l_shoulder"] = base + [-0.21 * s + p.lean, fwd * torso_lean, sh_z]
    J["r_shoulder"] = base + [0.21 * s + p.lean, fwd * torso_lean, sh_z]
    J["neck"] = (J["l_shoulder"] + J["r_shoulder"]) / 2 + [0, 0, 0.06 * s]
    J["head"] = J["neck"] + [0, fwd * 0.03, 0.17 * s]
    r = np.clip(p.racket_up, 0, 1)
    ra, oa = ("r", "l") if p.racket_right else ("l", "r")
    sgn = 1 if ra == "r" else -1
    sh = J[f"{ra}_shoulder"]
    J[f"{ra}_elbow"] = sh + [sgn * (0.16 + 0.06 * r), fwd * 0.12, -0.26 + 0.34 * r]
    J[f"{ra}_wrist"] = J[f"{ra}_elbow"] + [sgn * 0.06, fwd * (0.12 + 0.08 * r), -0.18 + 0.42 * r]
    osh = J[f"{oa}_shoulder"]
    J[f"{oa}_elbow"] = osh + [-sgn * 0.12, fwd * 0.16, -0.22 + 0.12 * r]
    J[f"{oa}_wrist"] = J[f"{oa}_elbow"] + [-sgn * 0.02, fwd * 0.2, 0.02 + 0.1 * r]
    wr = J[f"{ra}_wrist"]
    J["racket_head"] = wr + [sgn * 0.12, fwd * 0.05, 0.55 * (0.4 + 0.6 * r)]
    return J


SKIN = (150, 180, 220)


def _thick(cam: PinholeCamera, depth: float, metres: float) -> int:
    return max(2, int(round(cam.f * metres / max(depth, 1e-3))))


def draw_player(img, cam: PinholeCamera, p: PlayerSpec) -> dict[str, np.ndarray]:
    J = player_joints(p)
    names = list(J)
    uv, z = cam.project(np.array([J[n] for n in names]))
    P = {n: uv[i] for i, n in enumerate(names)}
    depth = float(np.mean(z))

    def line(a, b, color, m):
        cv2.line(img, tuple(np.int32(P[a])), tuple(np.int32(P[b])), color, _thick(cam, depth, m), cv2.LINE_AA)

    # shadow
    c = cam.project(np.array([[p.x, p.y, 0.0]]))[0][0]
    ax = _thick(cam, depth, 0.45)
    cv2.ellipse(img, tuple(np.int32(c)), (ax, max(2, ax // 4)), 0, 0, 360, (40, 80, 40), -1, cv2.LINE_AA)
    # legs (skin) + shoes
    for sd in ("l", "r"):
        line(f"{sd}_hip", f"{sd}_knee", SKIN, 0.13)
        line(f"{sd}_knee", f"{sd}_ankle", SKIN, 0.11)
        a = np.int32(P[f"{sd}_ankle"])
        cv2.circle(img, tuple(a), _thick(cam, depth, 0.07), (240, 240, 240), -1, cv2.LINE_AA)
    # shorts
    shorts = np.int32([P["l_hip"], P["r_hip"], (P["r_hip"] * 0.6 + P["r_knee"] * 0.4), (P["l_hip"] * 0.6 + P["l_knee"] * 0.4)])
    hip_pad = _thick(cam, depth, 0.06)
    cv2.fillConvexPoly(img, shorts, p.shorts, cv2.LINE_AA)
    cv2.polylines(img, [shorts], True, p.shorts, hip_pad, cv2.LINE_AA)
    # torso (shirt)
    torso = np.int32([P["l_shoulder"], P["r_shoulder"], P["r_hip"], P["l_hip"]])
    cv2.fillConvexPoly(img, torso, p.shirt, cv2.LINE_AA)
    cv2.polylines(img, [torso], True, p.shirt, _thick(cam, depth, 0.08), cv2.LINE_AA)
    # arms: sleeve + forearm
    for sd in ("l", "r"):
        line(f"{sd}_shoulder", f"{sd}_elbow", p.shirt, 0.10)
        line(f"{sd}_elbow", f"{sd}_wrist", SKIN, 0.075)
    # racket
    wr = "r_wrist" if p.racket_right else "l_wrist"
    line(wr, "racket_head", (60, 60, 60), 0.025)
    rh = np.int32(P["racket_head"])
    rr = _thick(cam, depth, 0.13)
    cv2.ellipse(img, tuple(rh), (int(rr * 0.75), rr), 0, 0, 360, (30, 30, 30), max(1, rr // 5), cv2.LINE_AA)
    # head + hair
    line("neck", "head", SKIN, 0.09)
    hc = np.int32(P["head"])
    hr = _thick(cam, depth, 0.115)
    cv2.circle(img, tuple(hc), hr, SKIN, -1, cv2.LINE_AA)
    if p.facing == -1:
        cv2.circle(img, tuple(hc), hr, (30, 30, 40), -1, cv2.LINE_AA)
    else:
        cv2.ellipse(img, tuple(hc - [0, hr // 3]), (hr, max(1, hr // 2)), 0, 180, 360, (30, 30, 40), -1, cv2.LINE_AA)
    kp2d = np.array([P[n] for n in JOINTS])
    return {"keypoints": kp2d, "feet_px": c, "joints3d": J}


def draw_shuttle(img, cam: PinholeCamera, xyz, direction=(0, 1, 0)):
    """Feather cone + cork, ~6.5 cm cork-to-skirt, oriented along the flight direction."""
    p = np.asarray(xyz, float)
    d = np.asarray(direction, float)
    d = d / (np.linalg.norm(d) + 1e-9)
    cork = cam.project(p[None])[0][0]
    tail = cam.project((p - d * 0.085)[None])[0][0]
    z = cam.project(p[None])[1][0]
    r = max(2, _thick(cam, z, 0.035))
    cv2.line(img, tuple(np.int32(cork)), tuple(np.int32(tail)), (245, 245, 245), max(2, r + 1), cv2.LINE_AA)
    cv2.circle(img, tuple(np.int32(tail)), max(2, r), (250, 250, 250), -1, cv2.LINE_AA)
    cv2.circle(img, tuple(np.int32(cork)), max(1, r - 1), (225, 235, 245), -1, cv2.LINE_AA)
    return cork


def render_frame(a: PlayerSpec, b: PlayerSpec, cam: PinholeCamera | None = None, seed: int = 0, noise: float = 4.0,
                 shuttle=None):
    """Render a frame; returns (BGR image, ground-truth dict)."""
    cam = cam or PinholeCamera()
    rng = np.random.default_rng(seed)
    h, w = cam.h, cam.w
    img = np.zeros((h, w, 3), np.uint8)
    # arena: dark stands with "crowd" texture, then floor
    img[:] = (38, 30, 28)
    crowd = rng.integers(0, 60, (h // 6, w // 6, 3)).astype(np.uint8)
    crowd = cv2.resize(crowd, (w, h), interpolation=cv2.INTER_NEAREST)
    img = cv2.add(img, crowd // 2)
    floor = np.array([[-6, -8, 0], [COURT_WIDTH + 6, -8, 0], [COURT_WIDTH + 6, COURT_LENGTH + 6, 0], [-6, COURT_LENGTH + 6, 0]], float)
    fl = cam.project(floor)[0]
    cv2.fillConvexPoly(img, np.int32(fl), (70, 60, 140), cv2.LINE_AA)  # maroon-ish surround
    court = np.array([[-0.5, -0.5, 0], [COURT_WIDTH + 0.5, -0.5, 0], [COURT_WIDTH + 0.5, COURT_LENGTH + 0.5, 0], [-0.5, COURT_LENGTH + 0.5, 0]], float)
    cv2.fillConvexPoly(img, np.int32(cam.project(court)[0]), (80, 120, 40), cv2.LINE_AA)  # green mat
    for (x0, y0), (x1, y1) in court_lines():
        p = cam.project(np.array([[x0, y0, 0], [x1, y1, 0]], float))[0]
        z = cam.project(np.array([[(x0 + x1) / 2, (y0 + y1) / 2, 0]], float))[1][0]
        cv2.line(img, tuple(np.int32(p[0])), tuple(np.int32(p[1])), (235, 235, 235), max(1, _thick(cam, z, 0.04)), cv2.LINE_AA)

    players = sorted([("A", a), ("B", b)], key=lambda t: -abs(t[1].y - cam.C[1]))  # far first
    gt = {"corners_px": cam.court_corners_px().round(2).tolist()}

    def draw_net():
        top = cam.project(np.array([[-0.2, NET_Y, 1.55], [COURT_WIDTH + 0.2, NET_Y, 1.55]], float))[0]
        bot = cam.project(np.array([[-0.2, NET_Y, 0.8], [COURT_WIDTH + 0.2, NET_Y, 0.8]], float))[0]
        poly = np.int32([top[0], top[1], bot[1], bot[0]])
        overlay = img.copy()
        cv2.fillConvexPoly(overlay, poly, (20, 20, 20), cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, dst=img)
        cv2.line(img, tuple(np.int32(top[0])), tuple(np.int32(top[1])), (245, 245, 245), 3, cv2.LINE_AA)
        for sx in (-0.2, COURT_WIDTH + 0.2):
            pp = cam.project(np.array([[sx, NET_Y, 0], [sx, NET_Y, 1.55]], float))[0]
            cv2.line(img, tuple(np.int32(pp[0])), tuple(np.int32(pp[1])), (40, 40, 40), 4, cv2.LINE_AA)

    net_drawn = False
    for name, spec in players:
        if not net_drawn and spec.y > NET_Y:
            draw_net()
            net_drawn = True
        info = draw_player(img, cam, spec)
        gt[name] = {"court_xy": [spec.x, spec.y], "feet_px": info["feet_px"].round(2).tolist(),
                    "keypoints_px": info["keypoints"].round(2).tolist()}
    if not net_drawn:
        draw_net()
    if shuttle is not None:
        xyz, direction = shuttle
        px = draw_shuttle(img, cam, xyz, direction)
        gt["shuttle"] = {"xyz": list(map(float, xyz)), "px": px.round(2).tolist()}
    if noise > 0:
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img, gt


def demo_scene() -> tuple[PlayerSpec, PlayerSpec]:
    """The bundled sample: A deep in the rear court about to hit, B pulled forward-right."""
    a = PlayerSpec(x=2.4, y=11.9, facing=-1, knee_bend=0.35, stance_width=0.6, racket_up=1.0,
                   shirt=(170, 90, 30), shorts=(25, 25, 25))
    b = PlayerSpec(x=4.1, y=4.3, facing=1, knee_bend=0.25, stance_width=0.35, racket_up=0.35, lean=0.06,
                   shirt=(40, 40, 200), shorts=(240, 240, 240))
    return a, b
