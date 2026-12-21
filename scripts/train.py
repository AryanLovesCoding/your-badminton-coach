"""Train every model and write models/advisor_bundle.joblib + reports/metrics.json."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from badminton_advisor.data.download import download, is_downloaded  # noqa: E402
from badminton_advisor.models.train_all import train_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild-data", action="store_true", help="re-parse the raw ShuttleSet CSVs")
    ap.add_argument("--skill-samples", type=int, default=6000, help="synthetic samples per skill level")
    args = ap.parse_args()
    if not is_downloaded():
        download()
    train_all(rebuild_data=args.rebuild_data, skill_n_per_level=args.skill_samples)
