# Rally Read

*A badminton shot advisor.*

**Drop in one frame of a badminton rally. Rally Read finds the court, both players and the shuttle in
mid-air. It works out where the shuttle will land and whether you can reach it. Then it picks the shot
most likely to win the rally, predicts your opponent's reply, and tells you where to recover.**
Afterwards everything is draggable: move the target, the players or the incoming landing spot, and the
advice updates live in a 3D court.

![Rally Read demo](reports/figures/v2_demo.gif)

| Start: drop a frame | Analyse a photo | Playground |
|---|---|---|
| ![upload screen](reports/figures/v2_upload.png) | ![photo mode](reports/figures/v2_photo_synthetic.png) | ![playground](reports/figures/v2_playground.png) |

<sub>The screenshots use a bundled synthetic frame (`assets/sample_frame.jpg`), uploaded like any other
image. Real broadcast frames can't be committed for copyright reasons; `make real-frames` downloads them
locally into `data/real_frames/` for testing.</sub>

## What happens when you upload a frame

```mermaid
flowchart LR
    I[frame] --> G{Is this a live<br/>badminton rally?}
    G -- no --> X[Says so, with the reasons]
    G -- yes --> CAL[Court-model fit<br/>-> homography -> 3-D camera]
    I --> Y[YOLO11 pose: players<br/>inside the court polygon]
    I --> SH[ShuttleNet: single-frame<br/>shuttle heat-map]
    CAL & Y & SH --> F[Flight inference: which shot did B play,<br/>where will it land, when]
    F --> R[Reachability: can A intercept,<br/>where, at what height]
    R --> P[Score every playable shot x target<br/>with the ShuttleSet win model]
    P --> RP[B's reply + A's recovery spot]
    RP --> UI[Overlay on the photo + live 3-D court<br/>drag target / players / landing]
```

1. **Gate.** The image counts as a rally only if three things hold: a badminton court model can be
   fitted to its white lines, there is a court-coloured mat, and at least one person stands on each
   side of the net inside the court. Otherwise the app says *"This doesn't look like a live badminton
   rally"* and lists the failed checks.
2. **Court calibration** (`vision/court_detect.py`) is automatic, with no clicks.
   - Lines are detected with Hough on a mask of white lines inside the mat.
   - Every assignment of the detected lines to court-model lines is scored by how much of the 12-line
     court lands on white pixels, and the best one is refined.
   - A full 3×4 camera is then recovered from the homography (`vision/camera.py`), assuming square
     pixels and a centred principal point. This lets 3D flight paths be projected onto the photo.
3. **Players** come from YOLO11n-pose, keeping only people whose feet are inside or near the court. That
   drops umpires, line judges and the audience. The near-side player is A (you, by default) and the far
   side is B. B's stance features come from the keypoints.
4. **Shuttle** (`vision/shuttle.py`): a small fully-convolutional heat-map network (0.38M parameters)
   trained by me on real labelled broadcast frames. Unlike TrackNet it sees **one** frame.
5. **Landing from one frame** (`physics/flight.py`). One pixel gives a ray, not a 3D point, so this is
   treated as inference:
   - **Flight model:** a quadratic-drag model with terminal velocity 6.7 m/s (Cohen et al. 2015, *The
     physics of badminton*).
   - **Candidate flights:** B's possible shots (clear, drop, smash, drive, lift, net shot, push) are
     sampled from B's position. Launch speed, angle and contact-height ranges come from published values.
   - **Aim prior:** where pros' shots of each type actually land in ShuttleSet.
   - **Shot-type prior:** what pros play from that position (the policy model).
   - **Weighting:** each flight is projected through the camera and weighted by how close it passes to
     the detected shuttle pixel. Two rounds of sequential Monte-Carlo resampling sharpen the posterior.
   - **Output:** shot-type probabilities, the median landing point with a 2σ uncertainty ellipse,
     time to land, P(out) and P(net).
   - If the shuttle sits at B's racket, B is striking now and the full flight is still ahead. If no
     shuttle is found, the pro prior alone is used, and the UI says so.
6. **Reach** (`physics/reach.py`): a time-optimal mover with 0.25 s reaction time, 6 m/s² acceleration,
   4.2 m/s top speed and 1.5 m reach, all scaled down for lower levels. It returns the best interception
   point and contact height along the flight, the time margin and P(reach). If you can't reach the
   shuttle it says so; if the shuttle is landing out it says *"Let it go - likely OUT"*.
7. **Best shot** (`models/planner.py`):
   - **Where:** targets on a continuous 16×20 grid over B's half.
   - **Which strokes:** only those physically playable from the contact height and position:
     - no smash or clear from a low contact;
     - a smash at the net becomes a net kill;
     - net shots and lifts are underarm.
   - **Scoring:** each candidate is scored by the calibrated ShuttleSet rally-win model, averaged over
     your execution noise. Strokes pros rarely play from that position are shrunk toward the value of the
     position, with support given by the pro policy renormalised over playable strokes.
8. **Reply and recovery.**
   - **Reply:** B's likely reply is shown as a type × zone heatmap with the top 3 returns.
   - **Recovery:** your recovery spot comes from a model of **where pros actually stand when the opponent
     strikes the reply**, learned from ShuttleSet. Median error is 0.38 m, against 0.94 m for always
     going to the median position.

## Results

### On real broadcast frames
**Source:** 56 frames from 46 BWF World Tour clips across 7 venues. They come from the labelled
TrackNetV3 sample data, so the true shuttle pixel is known. 20 frames come from the 10 held-out test
clips. The full run is in `reports/real_frames_eval.json`.

| Check | Result |
|---|---|
| Real frames accepted as a live rally | **56 / 56** |
| Court calibration visually correct (overlay audit, `make eval-real` writes overlays) | 56 / 56 |
| Non-badminton images rejected (scikit-image photos: astronaut, coffee, cat, rocket, ...; a text screenshot; a plain green image; an empty court) | **23 / 23** |
| Shuttle found and within 10 px of the label, held-out clips | **15 / 20** (no false detections) |
| Shuttle found and within 10 px of the label, all frames | 39 / 56 (1 wrong detection) |
| Median end-to-end time per frame (2-core CPU) | ≈ 2.2 s |

**Shuttle detector,** on 600 held-out test-clip frames with a 10 px tolerance:

| Detector | Recall | Precision | False positives on frames with no shuttle |
|---|---|---|---|
| ShuttleNet | **0.65** | **0.82** | 0.25 |
| Classical bright-blob baseline | 0.13 | 0.11 | 1.0 |

**Landing from one frame,** tested on 48 simulated rallies with known ground truth
(`scripts/eval_landing.py`, 2 px detection noise):

| Metric | Result |
|---|---|
| Median landing error | **0.91 m** |
| Landings within 1 m | 54% |
| Landings inside the 2σ ellipse | 98% (the uncertainty is honest) |
| Shot type identified (top-1) | 46% |

Drops and lifts are the hardest, at about 1.8 m median error.

### Tactical models (ShuttleSet: 94 matches, 79,410 strokes; split by match, 19 test matches)

| Model | Held-out result | Baseline |
|---|---|---|
| Rally win, calibrated LightGBM | AUC 0.604, Brier 0.230, ECE 0.004 | logistic regression 0.536; same model without the action 0.515 |
| Exchange outcome (win / lose / continue) | log-loss 0.397 | 0.603 |
| B's reply type | top-1 0.558, top-3 0.946 | 0.429 / 0.875 |
| B's reply zone | top-1 0.504 | 0.377 |
| Pro shot choice | top-1 0.524 | 0.461 |
| **Pro recovery position** | **median error 0.38 m** | 0.94 m |

Recommendations change sensibly with the situation (`reports/evaluation.md`):

| Situation | Recommendation |
|---|---|
| A under a clear at 3.1 m contact | smash to mid-court |
| A meets B's net shot at 0.9 m contact | lift |
| A meets a smash at the body at 0.7 m contact | block net shot |
| A under a deep lift at 2.9 m contact | drop |
| A rushes in to a tight drop | net shot |
| B's clear is going long | *let it go* |

The v1 problem of "smash in every scenario" was fixed with the playability rules plus the renormalised
policy prior.

## Quickstart

```bash
git clone https://github.com/AryanLovesCoding/badminton-shot-advisor.git
cd badminton-shot-advisor
python -m venv .venv && source .venv/bin/activate
# smaller CPU-only torch (optional): pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
make install
make serve            # http://127.0.0.1:8000
make real-frames      # optional: download real broadcast test frames (not committed) -> data/real_frames/
```

The trained tactical bundle (9 MB) and the shuttle detector (1.5 MB) are committed. The YOLO11 pose
weights download automatically on first run.

To rebuild everything from scratch:

```bash
make data && make train          # ShuttleSet -> tactical models (~1-15 min depending on CPU)
make real-frames && make train-shuttle   # TrackNetV3 clips -> shuttle detector (~20 min CPU)
make evaluate && make eval-real  # metrics, scenario table, real-frame + gate evaluation
python scripts/eval_landing.py   # single-frame landing accuracy
make test                        # 38 tests
```

API:

```bash
curl -X POST localhost:8000/api/analyze -F sample_id=sample_frame          # or -F file=@frame.jpg
curl -X POST localhost:8000/api/plan -H 'Content-Type: application/json' \
  -d '{"a_pos":[3,10.6],"b_pos":[3.4,2.4],"incoming":{"type":"clear","landing":[1.6,12.4]}}'
curl -X POST localhost:8000/api/whatif -H 'Content-Type: application/json' \
  -d '{"contact":[2.0,10.4,3.1],"b_pos":[3.4,2.4],"prev_shot":"clear","level":"advanced","target":[1.0,5.8]}'
```

`/api/whatif` is the live-drag endpoint. It reuses a cached candidate grid and answers in about
20-40 ms. While you drag, the UI also reads win chances straight from the returned grid, so dragging
never waits on the server.

## Repository layout

```
src/badminton_advisor/
  data/      download.py (ShuttleSet), shuttleset.py, skeleton.py, tracknet.py (real labelled clips)
  features/  state.py, stance.py
  models/    tabular.py (win, outcome, policy, return, position, recovery, landing density),
             skill.py, advisor.py (v1 zone advisor), planner.py (v2 rally planner), train_all.py
  physics/   flight.py (drag flight model + single-frame inference), reach.py (interception)
  vision/    court_detect.py, camera.py, gate.py, pose.py, shuttle.py (ShuttleNet), synthetic.py, pipeline.py
  app/       server.py (FastAPI) + static/ (index.html, style.css, app.js; three.js + fonts vendored)
scripts/     download_data.py, train.py, train_shuttle.py, fetch_real_frames.py, evaluate.py,
             eval_real_frames.py, eval_landing.py, make_sample_image.py, screenshot.py
tests/       38 tests: gate, court fit, camera, flight physics, reachability, planner variety, latency, API
```

## What's learned, what's physics, what's a rule

| Learned from data | Physics | Explicit rules / heuristics |
|---|---|---|
| rally-win and exchange models, pro shot policy, reply type and zone, pro recovery position, landing densities (ShuttleSet); ShuttleNet (TrackNetV3 frames); pro stance reference (CoachAI skeletons) | shuttle flight with quadratic drag, camera geometry, interception timing | stroke playability by contact height; gate thresholds; mover parameters; skill-level adjustments (synthetic lower levels, see below) |

**Skill level is weakly supervised.** No labelled amateur data exists, so the lower levels are
synthetic degradations of pro poses and positions. 73% of real held-out pro frames are rated
professional. Positioning is used as evidence only once B has had time to recover after their stroke.

## Limitations

- **One frame cannot tell direction of travel.** The app assumes the shuttle is coming toward you, as
  in the brief. If it's actually your own shot, the inference is wrong: use the Playground, or drag the
  landing marker.
- **Landing is uncertain.** A single pixel only constrains the flight to a ray, so expect about 1 m
  error, more for drops and lifts. The ellipse shows that uncertainty, and dragging the red landing
  marker overrides it.
- **Many "can't reach" verdicts on real frames.** 13 of 56 real frames gave this verdict. Some are
  correct, but others come from the direction ambiguity above.
- **The shuttle is missed in about a third of frames.** This happens with motion blur, the shuttle
  against white boards, or the shuttle occluded by a player. The app then falls back to the pro prior and
  says so.
- **CLIP was not used in the gate.** It was planned, but HuggingFace weights weren't reachable from the
  build environment. The gate is geometric and could be fooled by other sports on green courts with
  similar lines.
- **Court detection is tuned to standard broadcast views.** It expects the green/teal BWF mat and the
  standard camera angle; amateur phone footage from the side will often fail.
- **Win chances reflect pro-level play.** They are learned associations from elite singles, not causal
  effects.

## Data and credits
- **ShuttleSet / ShuttleSet22** (Wang et al., KDD 2023 / IJCAI-W 2023):
  [CoachAI-Projects](https://github.com/wywyWang/CoachAI-Projects). Research data, not redistributed;
  please cite the papers.
- **TrackNetV3 sample clips with shuttle labels:** [alenzenx/TracknetV3](https://github.com/alenzenx/TracknetV3)
  (MIT repository; the footage is BWF broadcast video). Used for training and evaluation only, and not
  redistributed: `make real-frames` fetches it.
- **YOLO11 pose:** Ultralytics (AGPL-3.0), downloaded at runtime.
- **three.js** (MIT) and the **Big Shoulders Display** and **Archivo** fonts (SIL OFL 1.1, licences in
  `app/static/vendor/fonts`) are vendored in `app/static/vendor`, so the app needs no CDN.

```bibtex
@inproceedings{wang2023shuttleset,
  title={ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for Badminton Tactical Analysis},
  author={Wang, Wei-Yao and Huang, Yung-Chang and Ik, Tsi-Ui and Peng, Wen-Chih},
  booktitle={KDD}, year={2023}}
@article{cohen2015physics,
  title={The physics of badminton}, author={Cohen, Caroline and Darbois Texier, Baptiste and Qu{\'e}r{\'e}, David and Clanet, Christophe},
  journal={New Journal of Physics}, volume={17}, pages={063001}, year={2015}}
```

MIT © 2026 Aryan (code). The data and weights keep their own licences.
