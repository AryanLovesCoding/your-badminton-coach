"""Download ShuttleSet / ShuttleSet22 / CoachAI pro skeletons into data/raw (sparse git clone)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from badminton_advisor.data.download import download  # noqa: E402
from badminton_advisor.data.shuttleset import load_strokes  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    download(force=args.force)
    df = load_strokes(rebuild=True)
    print(f"processed {len(df)} strokes from {df['match_id'].nunique()} matches -> data/processed/strokes.csv.gz")
