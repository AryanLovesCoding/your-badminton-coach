Raw and processed data are **not** committed. Run `make data` (or `python scripts/download_data.py`)
to sparse-clone the ShuttleSet / ShuttleSet22 CSVs and the CoachAI pro-skeleton files from
https://github.com/wywyWang/CoachAI-Projects into `data/raw/`, and to build
`data/processed/strokes.csv.gz` (one row per stroke, court metres, hitter frame).
