PY ?= python

.PHONY: install data real-frames train train-shuttle evaluate eval-real test sample serve screenshot all clean

install:            ## install the package + dependencies (editable)
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e . --no-deps

data:               ## download ShuttleSet / ShuttleSet22 / pro skeletons and build the stroke table
	$(PY) scripts/download_data.py

real-frames:        ## download real broadcast clips (TrackNetV3 sample data) and export test frames
	$(PY) scripts/fetch_real_frames.py

train-shuttle:      ## train the single-frame shuttle detector on real labelled frames (~20 min CPU)
	$(PY) scripts/train_shuttle.py --iters 1600 --batch 16

eval-real:          ## end-to-end pipeline on real frames + non-badminton images
	$(PY) scripts/eval_real_frames.py --overlays

train: data         ## train all models -> models/advisor_bundle.joblib, reports/metrics.json
	$(PY) scripts/train.py

evaluate:           ## held-out metrics table, figures, scenario checks -> reports/
	$(PY) scripts/evaluate.py

sample:             ## re-render the synthetic demo frames in assets/
	$(PY) scripts/make_sample_image.py

test:
	$(PY) -m pytest -q

serve:              ## run the web app on http://127.0.0.1:8000
	$(PY) -m uvicorn badminton_advisor.app.server:app --host 127.0.0.1 --port 8000

screenshot:         ## needs a running server + playwright (pip install -r requirements-dev.txt)
	$(PY) scripts/screenshot.py

all: train evaluate test

clean:
	rm -rf data/processed .pytest_cache **/__pycache__
