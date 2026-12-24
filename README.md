# Your Badminton Coach

Tactical badminton coaching from a single photo or a whole match video. It finds the court, both players and
the shuttle, then tells you which shot gives you the best chance of winning the rally, what is likely to come
back, and where to recover.

[![Watch the 3-minute demo](demo/thumbnail.jpg)](demo/your-badminton-coach-demo.mp4)

<sub>Click to watch the narrated demo (3:41).</sub>

## Three ways to use it

| Mode | You give it | You get |
|---|---|---|
| **Photo** | One frame with the whole court and both players | Your best shot and its win chance, the likely reply and where to recover, drawn on the photo. Drag the target to test any other shot. |
| **Playground** | Where both players stand and what is coming at you | The best reply on a 3D court, updated live as you move things |
| **Match video** | A single rally or a full match | The score, coach's notes, stats, advice during playback and clips of the shots to fix |

| Photo | Match video |
|---|---|
| ![photo mode](reports/figures/readme/photo_result.jpg) | ![advice during playback](reports/figures/readme/playback_advice.jpg) |
| **Match report** | **Shots to fix, frozen at contact** |
| ![match report](reports/figures/readme/match_report.jpg) | ![shot clip](reports/figures/readme/shot_clip.jpg) |

## How it works

- **Vision:** court-line fitting with a recovered camera, YOLO11 pose for the players, and a small
  single-frame shuttle detector trained on labelled broadcast frames.
- **Physics:** a drag-based shuttle flight model works out where the shuttle will land, and a movement model
  checks whether you can reach it.
- **Tactics:** LightGBM models trained on 79,410 strokes from 94 professional matches (ShuttleSet) score every
  playable shot and target, predict the reply and pick your recovery spot.
- **Video:** finds rallies, tracks the shuttle and players, detects hits, and decides each point from the
  scoreboard, the line judges' signals or the landing spot. Close calls are left uncounted rather than guessed.

Accuracy, design decisions and limitations are in [docs/TECHNICAL.md](docs/TECHNICAL.md).

## Quickstart

```bash
git clone https://github.com/AryanLovesCoding/your-badminton-coach.git
cd your-badminton-coach
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e . --no-deps
make serve            # open http://127.0.0.1:8000
```

## Limitations

- Trained on professional singles: doubles is experimental and advice for amateurs is approximate.
- One camera: landing spots and stroke types are estimates, best on broadcast-style views of the whole court.
- In match videos, "you" is the player nearest the camera.

## Credits

ShuttleSet and ShuttleSet22 (Wang et al., KDD 2023), TrackNetV3 sample clips, Ultralytics YOLO11 and three.js.
Screenshots and the demo show BWF World Tour broadcast footage from the TrackNetV3 research clips, used only to
illustrate the analysis; the footage belongs to BWF and its broadcasters.

MIT © 2026 Aryan Ajmera (code). Data, footage and model weights keep their own licences.
