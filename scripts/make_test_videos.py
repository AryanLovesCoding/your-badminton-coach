"""Build the test videos for the video pipeline (writes .mp4 + a ground-truth .json next to each).

    python scripts/make_test_videos.py phone      # synthetic phone-angle singles match (rendered, no real footage)
    python scripts/make_test_videos.py doubles    # synthetic doubles rallies (rendered)
    python scripts/make_test_videos.py broadcast  # ~13 min "match" stitched from real TrackNetV3 rally clips
    python scripts/make_test_videos.py long       # the broadcast match looped to ~60 min (timing test)
    python scripts/make_test_videos.py all

The broadcast match needs `make real-frames` first (it downloads the TrackNetV3 clips). It is BWF
broadcast footage, so it stays local (test_videos/ is git-ignored). Between the real rallies it
inserts what a broadcast shows between points: a still court view while players get ready,
slow-motion zoomed replays, crowd shots and close-ups. The scoreboard in the corner is painted over
with a synthetic one, including a change of ends after game 1, so the scoreboard reader and the
end-change logic can be scored. Since v6 the painted winners follow the hand-checked real outcome of
each clip (data/labels/stitched_match_outcomes.json) where it can be told from the footage, and a random
draw otherwise (13 of 36). Before v6 they were all random, so the painted scoreboard disagreed with what
happens on screen in about half the rallies.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from badminton_advisor.data.tracknet import clips  # noqa: E402
from badminton_advisor.video.io import ffmpeg_exe  # noqa: E402
from badminton_advisor.video.score_ocr import read_scoreboard  # noqa: E402
from badminton_advisor.video.synthetic_video import FFWriter, make_rendered_match  # noqa: E402

OUT = ROOT / "test_videos"
FPS = 30
SIZE = (1280, 720)


def draw_scoreboard(img, rows, prev_game=None):
    """A broadcast-style score box at the top-left: two rows, white digits on dark tiles."""
    x0, y0 = 150, 30
    cv2.rectangle(img, (x0, y0), (x0 + 380, y0 + 66), (25, 25, 25), -1)
    cv2.rectangle(img, (x0 + 4, y0 + 4), (x0 + 50, y0 + 62), (240, 240, 240), -1)
    cv2.circle(img, (x0 + 27, y0 + 33), 15, (60, 60, 200), -1)
    names = ["PLAYER A", "PLAYER B"]
    for i in range(2):
        y = y0 + 6 + 30 * i
        cv2.rectangle(img, (x0 + 56, y), (x0 + 296, y + 24), (205, 205, 205), -1)
        cv2.putText(img, names[i], (x0 + 64, y + 19), cv2.FONT_HERSHEY_DUPLEX, 0.62, (30, 30, 30), 1, cv2.LINE_AA)
        cols = ([prev_game[i]] if prev_game else []) + [rows[i]]
        for j, v in enumerate(cols):
            tx = x0 + 300 - 38 * (len(cols) - 1 - j)
            cv2.rectangle(img, (tx, y), (tx + 34, y + 24), (45, 45, 45), -1)
            s = str(v)
            (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, 0.62, 2)
            cv2.putText(img, s, (tx + 17 - tw // 2, y + 19), cv2.FONT_HERSHEY_DUPLEX, 0.62, (250, 250, 250), 2, cv2.LINE_AA)
    return img


def _zoom(img, cx, cy, z):
    h, w = img.shape[:2]
    cw, ch = w / z, h / z
    x0 = int(np.clip(cx - cw / 2, 0, w - cw))
    y0 = int(np.clip(cy - ch / 2, 0, h - ch))
    return cv2.resize(img[y0:y0 + int(ch), x0:x0 + int(cw)], (w, h), interpolation=cv2.INTER_LINEAR)


def _frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f


def build_broadcast(n_clips: int = 36, seed: int = 0, out: Path | None = None, real_winners: bool = True) -> dict:
    out = out or OUT / "broadcast_match.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pool = []
    for split in ("train", "test"):
        for v, lab in clips(split):
            vis = lab[lab["Ball"] == 1]["Frame"]
            if len(lab) < 120 or len(vis) < 60:
                continue
            c = cv2.VideoCapture(str(v))
            c.set(cv2.CAP_PROP_POS_FRAMES, 5)
            ok, f = c.read()
            if ok and read_scoreboard(f) is not None:
                pool.append((v, lab))
    rng.shuffle(pool)
    pool = pool[:n_clips]
    if not pool:
        raise SystemExit("No TrackNetV3 clips found: run `make real-frames` first.")
    w = FFWriter(str(out), SIZE, FPS)
    t = 0.0
    gt = {"rallies": [], "fps": FPS, "source": "TrackNetV3 rally clips + synthetic between-point footage", "scoreboard": []}
    score = [0, 0]
    game, prev = 1, None
    half = len(pool) // 2
    winners = rng.choice(["near", "far"], size=len(pool))
    labels = ROOT / "data" / "labels" / "stitched_match_outcomes.json"
    if labels.exists() and real_winners:
        known = {r["clip"]: r["winner"] for r in json.loads(labels.read_text())["rallies"] if r.get("winner")}
        for k, (v, _) in enumerate(pool):
            key = f"{'raw_data2' if 'raw_data2' in str(v) else 'raw_data'}/{v.name}"
            if key in known:
                winners[k] = known[key]

    def emit(img):
        nonlocal t
        w.write(img)
        t += 1.0 / FPS

    def rows_for():  # row 0 = player A. Game 1: A is near. Game 2: ends changed, A is far.
        return score

    last = None
    for k, (v, lab) in enumerate(pool):
        frames = _frames(v)
        first = next(frames)
        if k == half:   # game 1 over: show the end-of-game score, then reset (players change ends)
            prev = [21, max(score)] if score[0] >= score[1] else [max(score), 21]
            score = [0, 0]
            game = 2
        # --- between points
        if last is not None:
            kind = rng.choice(["replay", "crowd", "closeup"])
            if kind == "replay":
                src = last[-int(min(len(last), 3 * FPS)):]
                cx, cy = rng.uniform(450, 830), rng.uniform(250, 450)
                for f in src[:: 1]:
                    z = _zoom(f, cx, cy, 1.9)
                    emit(z)
                    emit(z)   # half speed
            elif kind == "crowd":
                top = last[-1][0: 200]
                for i in range(int(rng.uniform(2.5, 4.0) * FPS)):
                    emit(_zoom(cv2.resize(top, SIZE), 640 + 3 * i, 360, 1.3))
            else:
                f = last[-1]
                for i in range(int(rng.uniform(2.0, 3.2) * FPS)):
                    emit(_zoom(f, 640, 520 - i, 2.8))
        # still court view while players get ready (score already updated)
        first0 = first.copy()
        first = first.copy()
        draw_scoreboard(first, rows_for(), prev)
        for i in range(int(rng.uniform(2.5, 4.5) * FPS)):
            g = first if i % 2 else cv2.add(first, np.full_like(first, 1))
            emit(g)
        # --- the rally
        t_clip = t
        vis = lab[lab["Ball"] == 1]["Frame"].to_numpy()
        tail = []
        for f in [first0, *frames]:
            tail.append(f.copy())
            if len(tail) > 3 * FPS:
                tail.pop(0)
            emit(draw_scoreboard(f, rows_for(), prev))
        winner = str(winners[k])
        before = list(score) if game == 1 else list(score)
        a_is_near = game == 1
        row = 0 if (winner == "near") == a_is_near else 1
        gt["rallies"].append({"t0": round(t_clip + vis[0] / FPS, 3), "t1": round(t_clip + vis[-1] / FPS, 3), "clip": v.name,
                              "painted_winner_source": "hand-checked" if real_winners and str(winners[k]) == winner_if_known(v) else "random",
                              "split": "test" if "raw_data2" in str(v) else "train", "winner": winner, "game": game,
                              "score_before": before})
        score[row] += 1
        gt["rallies"][-1]["score_after"] = list(score)
        last = tail
    # final still
    f = last[-1].copy()
    draw_scoreboard(f, rows_for(), prev)
    for _ in range(3 * FPS):
        emit(f)
    w.close()
    gt["duration"] = round(t, 2)
    out.with_suffix(".json").write_text(json.dumps(gt, indent=1))
    print(f"{out}: {t / 60:.1f} min, {len(gt['rallies'])} rallies")
    return gt


def winner_if_known(v):
    labels = ROOT / "data" / "labels" / "stitched_match_outcomes.json"
    if not labels.exists():
        return None
    key = f"{'raw_data2' if 'raw_data2' in str(v) else 'raw_data'}/{v.name}"
    return next((r["winner"] for r in json.loads(labels.read_text())["rallies"] if r["clip"] == key), None)


def write_long_gt(gt, n, minutes, dst):
    rallies = []
    for k in range(n):
        for r in gt["rallies"]:
            r2 = {kk: v for kk, v in r.items() if kk not in ("score_before", "score_after")}
            r2["t0"] = round(r["t0"] + k * gt["duration"], 3)
            r2["t1"] = round(r["t1"] + k * gt["duration"], 3)
            if r2["t1"] < minutes * 60:
                rallies.append(r2)
    dst.with_suffix(".json").write_text(json.dumps({"rallies": rallies, "duration": minutes * 60, "fps": gt["fps"],
                                                    "source": "broadcast_match.mp4 looped (timing test)"}, indent=1))


def build_long(src: Path = OUT / "broadcast_match.mp4", minutes: float = 60.0) -> Path:
    exe = ffmpeg_exe()
    gt = json.loads(src.with_suffix(".json").read_text())
    n = int(np.ceil(minutes * 60 / gt["duration"]))
    lst = OUT / "_loop.txt"
    lst.write_text("".join(f"file '{src.resolve()}'\n" for _ in range(n)))
    dst = OUT / "broadcast_match_60min.mp4"
    subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-t", str(minutes * 60), str(dst)], check=True)
    lst.unlink()
    write_long_gt(gt, n, minutes, dst)
    print(f"{dst}: {minutes:.0f} min ({n} loops)")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["phone", "doubles", "broadcast", "long", "rendered-broadcast", "all"])
    ap.add_argument("--rallies", type=int, default=None)
    ap.add_argument("--random-winners", action="store_true", help="paint random point winners (the pre-v6 test match)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.what in ("phone", "all"):
        make_rendered_match(str(OUT / "synthetic_phone_match.mp4"), n_rallies=a.rallies or 8, camera="phone", seed=11)
        print("synthetic_phone_match.mp4")
    if a.what in ("rendered-broadcast", "all"):
        make_rendered_match(str(OUT / "synthetic_broadcast_match.mp4"), n_rallies=a.rallies or 6, camera="broadcast", seed=12)
        print("synthetic_broadcast_match.mp4")
    if a.what in ("doubles", "all"):
        make_rendered_match(str(OUT / "synthetic_doubles.mp4"), n_rallies=a.rallies or 4, camera="phone", doubles=True, seed=13)
        print("synthetic_doubles.mp4")
    if a.what in ("broadcast", "all"):
        build_broadcast(n_clips=a.rallies or 36, real_winners=not a.random_winners)
    if a.what in ("long", "all"):
        build_long()


if __name__ == "__main__":
    main()
