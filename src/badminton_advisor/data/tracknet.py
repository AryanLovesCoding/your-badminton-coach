"""Real broadcast badminton clips with per-frame shuttle labels (TrackNetV3 sample data).

Source: https://github.com/alenzenx/TracknetV3 (MIT-licensed repository; `raw_data/` = 36 training
clips, `raw_data2/` = 10 test clips, 1280x720 @30 fps, CSV columns Frame, Ball(visible), x, y in
[0,1]). The footage itself is BWF World Tour broadcast video, so it is NOT redistributed here:
`fetch()` downloads it into data/raw/TracknetV3 (git-ignored) for training/evaluation and local demos.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..config import DATA_DIR, RAW_DIR

REPO_URL = "https://github.com/alenzenx/TracknetV3.git"
REPO_DIR = RAW_DIR / "TracknetV3"
REAL_FRAMES_DIR = DATA_DIR / "real_frames"


def fetch(repo_dir: Path = REPO_DIR) -> Path:
    if (repo_dir / "raw_data").exists() and any((repo_dir / "raw_data").glob("*.mp4")):
        return repo_dir
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        subprocess.run(["git", "-c", "gc.auto=0", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
                        REPO_URL, str(repo_dir)], check=True)
    subprocess.run(["git", "-c", "gc.auto=0", "checkout", "-q", "HEAD", "--", "raw_data", "raw_data2", "LICENSE"],
                   cwd=repo_dir, check=True)
    return repo_dir


def clips(split: str = "train", repo_dir: Path = REPO_DIR) -> list[tuple[Path, pd.DataFrame]]:
    sub = "raw_data" if split == "train" else "raw_data2"
    out = []
    for v in sorted((repo_dir / sub).glob("*.mp4")):
        lab = pd.read_csv(v.with_suffix(".csv"))
        out.append((v, lab))
    return out


def read_frame(video: Path, idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def export_demo_frames(n_per_clip: int = 1, split: str = "test", out_dir: Path = REAL_FRAMES_DIR, seed: int = 0) -> list[Path]:
    """Write frames where the shuttle is visible and mid-rally (for local testing/demo)."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for v, lab in clips(split):
        vis = lab[(lab["Ball"] == 1) & (lab["y"] > 0.15) & (lab["y"] < 0.75)]
        if vis.empty:
            continue
        # prefer frames from the middle of the clip
        mid = vis[(vis["Frame"] > lab["Frame"].max() * 0.2) & (vis["Frame"] < lab["Frame"].max() * 0.8)]
        pick = (mid if len(mid) else vis).sample(n=min(n_per_clip, len(mid) or len(vis)), random_state=int(rng.integers(1e6)))
        for _, r in pick.iterrows():
            img = read_frame(v, int(r["Frame"]))
            if img is None:
                continue
            p = out_dir / f"{split}_{v.stem}_f{int(r['Frame']):04d}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (p.with_suffix(".json")).write_text(
                f'{{"shuttle_px": [{r["x"] * img.shape[1]:.1f}, {r["y"] * img.shape[0]:.1f}], "source": "{v.name}", "frame": {int(r["Frame"])}}}')
            paths.append(p)
    return paths
