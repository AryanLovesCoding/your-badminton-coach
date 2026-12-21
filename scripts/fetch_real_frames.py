"""Download real broadcast clips with shuttle labels (TrackNetV3 sample data) and export test frames.

    python scripts/fetch_real_frames.py            # -> data/real_frames/*.jpg (+ .json shuttle labels)

The clips are BWF World Tour broadcast footage shared in github.com/alenzenx/TracknetV3 for
research; they are NOT committed to this repository. The app lists data/real_frames/ as demo
thumbnails when the folder exists.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from badminton_advisor.data.tracknet import REAL_FRAMES_DIR, export_demo_frames, fetch  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-clip", type=int, default=2, help="frames per test clip")
    a = ap.parse_args()
    fetch()
    paths = export_demo_frames(n_per_clip=a.per_clip, split="test")
    paths += export_demo_frames(n_per_clip=1, split="train", seed=1)
    print(f"wrote {len(paths)} frames to {REAL_FRAMES_DIR}")
