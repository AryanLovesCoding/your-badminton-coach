# Your Badminton Coach

*Shot advice from one photo, coaching from a whole match. (The "a" and "i" of Badminton are set in green.)*

**New in v6: calmer coaching, honest point calls, and your level as a slider.**
- **Less nagging.** Every one of your shots is rated GOOD, OK or FIX from the win-chance numbers. Only FIX shots
  (an error, a lot of win chance given away, or the shot that set up their winner) get the yellow ring and a
  "Better: ..." line. A GOOD shot gets a quiet note after your contact (*"Well played: good placement to the rear
  left corner"*), an OK shot a neutral *"Fine choice"*. **Shots to fix** lists only FIX shots, and the report adds
  a **What you did well** line. Details in [Feedback thresholds](#feedback-thresholds).
- **Point winners you can trust.** Each point is decided in a fixed order: the scoreboard change, then the line
  judges' signals (read from their arm pose), then where the shuttle landed, and otherwise **Too close to call**:
  such a point is not counted for either player and the report says why in plain words. Every rally shows its
  evidence (*"Called by the line judge"*, *"From where the shuttle landed"*, ...). On the real stitched match the
  call from the video alone went from 11 of 25 right (44%) to 6 of 6 right, deciding fewer points; with a
  scoreboard that matches the footage, from 5 of 25 to 18 of 18
  ([How point winners are decided](#how-point-winners-are-decided)).
- **Levels are number lines.** The Settings column is gone. Your level and your opponent's are two sliders from
  Beginner to Professional (continuous in between); the opponent's starts at our estimate from their stance.
  Moving either updates the advice live, in photo mode, in the Playground and in the video report (where only the
  coaching step is re-run, in a few seconds). See [Skill levels](#skill-levels).
- **Replays no longer leak into rallies.** A camera cut ends the rally, so a zoomed replay's shuttle is never
  tracked as more of the point.

| A good shot: no ring, a quiet note after your contact | A shot to fix: the full guidance before your contact |
|---|---|
| ![well played](reports/figures/v6_well_played.png) | ![shot to fix](reports/figures/v6_fix.png) |

| Points not counted, and how each point was decided | What you did well, next to the coach's notes |
|---|---|
| ![too close to call](reports/figures/v6_report_unclear.png) | ![what you did well](reports/figures/v6_report_did_well.png) |

| Photo mode | Your level and your opponent's, as number lines |
|---|---|
| ![photo mode](reports/figures/v6_photo.png) | ![level sliders](reports/figures/v6_photo_levels.png) |

<sub>v6 screenshots use the bundled synthetic frame and the rendered test match (`make test-videos`), written by
`scripts/e2e_v6.py --out`. The same checks on the real clips write to the git-ignored `reports/figures/local/`.</sub>

**New in v3: drop in a video of one rally or a whole match.** Your Badminton Coach finds the rallies, follows the
shuttle and both players, detects every hit, names the strokes, calls the lines, works out who won each
point, and then coaches you: what you played versus the shot with the best win chance, what your opponent
should have played, and whether you got back to the right spot in time. A match gets a report with where
you lost points, rally-length and shot statistics, court heat-maps and the key moments as clips you can
replay with overlays. Details in [Video analysis](#video-analysis).

**Or drop in one frame of a badminton rally. It finds the court, both players and the shuttle in
mid-air. It works out where the shuttle will land and whether you can reach it. Then it picks the shot
most likely to win the rally, predicts your opponent's reply, and tells you where to recover.**
The advice is drawn straight onto your own frame: a yellow arc for the shot to play, a ring where to
aim, a dashed white ring where to recover and a thin red line for the reply you should expect. Drag the
yellow ring anywhere on your opponent's half, on the photo itself or on a small top-down court below it,
and the call, the win chance, the reply and the recovery update live. The **Playground** keeps a 3D court
where you can move both players and the incoming landing spot.

| Analyse a photo | After dragging the target |
|---|---|
| ![photo mode](reports/figures/v4_photo.png) | ![after a drag](reports/figures/v4_photo_drag.png) |

| The coaching page under the photo | Playground |
|---|---|
| ![coaching page](reports/figures/v4_photo_full.png) | ![playground](reports/figures/v4_playground.png) |

The interface is a calm coaching page: your footage is the hero, with the analysis drawn on it like a
line-call replay, and everything else sits on white paper in plain sentences, hairline rules and four
colours with fixed meanings (mat green for the product, shuttle yellow for your shot, blue for you, red
for your opponent). One typeface, Schibsted Grotesk, is used throughout; the lowercase "a" and "i" of
"Badminton" in the wordmark are set in Hanken Grotesk, in mat green. Both fonts are bundled locally under the OFL.

<sub>The screenshots use a bundled synthetic frame (`assets/sample_frame.jpg`), uploaded like any other
image. Real broadcast frames can't be committed for copyright reasons; `make real-frames` downloads them
locally into `data/real_frames/` for testing.</sub>

## Video analysis

Open the **Match video** tab and drop an MP4, MOV (including iPhone HEVC), M4V or WebM file. Footage can be a
TV broadcast or a phone on a tripod behind the baseline.

> **You = the near-side player** (nearest the camera). After an end change, the advice follows whoever is
> on the near side. The UI says this on every report.

| Match report (synthetic footage) | Player with overlays | Progress |
|---|---|---|
| ![match report](reports/figures/v4_match_report.png) | ![clip player](reports/figures/v4_match_clip.png) | ![progress](reports/figures/v4_video_progress.png) |

The video plays with the same overlays as the photo, synced to playback, and a white panel with the call
for each hit. Below it, the report reads like a coach's summary: one headline sentence, the score, three
coach's notes, the key moments (click one to watch it), every rally as a won/lost tick, and quiet charts.
The layout also works at narrower widths: see `reports/figures/v4_1100_*.png` (1100 px).

<sub>Screenshots of the reports use the rendered synthetic test match (`make test-videos`), because broadcast
footage can't be committed. `scripts/e2e_video.py` writes its screenshots to `reports/figures/e2e/`
(git-ignored), because they can show real footage.</sub>

### Coaching during playback

Advice for you (the near player) follows the phase of the rally, worked out from the hit times, and only speaks
up when it matters: what is shown depends on how your shot is rated ([Feedback thresholds](#feedback-thresholds)).

| Phase | When | FIX shot (an error or a much better shot was on) | GOOD shot | OK shot |
|---|---|---|---|---|
| **Incoming** | from the opponent's hit to your contact | the yellow target ring for the best shot and a marker where you'll take it; from 0.4 s before your contact, their likely reply (red dashed) and where to recover (white dashed). Panel: *Your best shot here: Smash to the mid left, 70%* | nothing (clean footage) | nothing |
| **Outgoing** | from your contact to their next hit | panel: *Better: a push to the rear right, +7%* | panel: a quiet note worded from the shot, where it went and what happened, e.g. *Well played: good placement to the rear left corner*, *Nice: that smash kept them under pressure* | panel: *Fine choice* |
| **End of the rally** | once the shuttle is down | the line call (or *Close call*) and *why you lost / won the point*, with the evidence (*From the scoreboard*, *Called by the line judge*, ...) | | |

The recovery ring is shown for FIX shots, and for a GOOD or OK shot only when the recovery after it was late
(more than 1.2 m off): *"Get back here sooner"*. Reports analysed before v6 have no ratings and keep the full
guidance on every shot.

The recommendation for a contact can never appear after that contact: the incoming window ends at the hit time
(`video/advice.py: phase_windows`, tested). The overlay is drawn strictly from `<video>.currentTime`, and in a
stitched match each moment uses the camera of the rally it belongs to. A debug hook, `window.__ybcPhase`, exposes
the overlay state for the browser checks (`scripts/e2e_coaching.py`).

**Why a point was lost (or won).** At the end of each rally, and in its shot list: *"They played a net shot from
0.5 m to your backhand side at the net. You were 1.6 m from the recovery spot when they hit, about 0.7 s of
running behind. A lift to the rear left instead of your drive would have kept you in the rally (+9%)."* It uses
your recovery distance when they hit, the time-optimal mover from `physics/reach.py` (could you have reached
their shot from the ideal spot, and from where you actually were?), the win-chance deltas of your last shot and
the outcome (net, out, winner). Points you won get the same treatment (*"Your smash from 3.5 m went to their
forehand rear corner; they were 1.1 m from it."*). Sides assume right-handed players.

**Shots to fix.** For each rally, up to 3 of your FIX shots, worst first, and across a match the top 10. GOOD and
OK shots are never listed. Each is a clip from 1.2 s before
the opponent's previous hit to 1 s after yours. Click one and it plays in the main player (with a *Slow motion*
toggle at half speed), loops once and stops at your contact with an illustration over the frame: what you
played (blue), the better shot (yellow arc and ring), their likely reply to it (red dashed) and where to recover
(white dashed), with a small top-down court beside it and a 2-3 sentence explanation. Thumbnails are frames
grabbed at your contact with OpenCV in the API process (`GET /api/video/<id>/thumb/<rally>/<shot>`), and
*Download clip* cuts just that shot (`GET .../shotclip/<rally>/<shot>`).

**Targets and drawing sanity.** Every recommended target is at least 0.3 m inside the singles court on the
opponent's half (the planner's candidate grid, for video and photo). Before anything is drawn on the footage it is
projected with the rally's camera: the court fit must score at least 0.6, the camera must reproduce the court
corners, the target ring must land inside the detected court and the flight inside the frame. A high flight
(a clear's 7 m apex is above a broadcast frame) is drawn with its height squashed to fit. Otherwise the call
panel shows the advice on a small top-down court and says *"View angle too uncertain to draw on the video"*.
Court fits that come out rotated or mirrored are put back in the near-camera order before use. Each rally's
camera is also checked against a frame from that rally: courts in different venues look alike, and in the
stitched 10-minute match a cached fit from another venue had been reused for many rallies, which put the
drawings in the wrong place. A fit that doesn't match the rally's own frame is refitted on that rally.

| Incoming phase: ring, reply, recovery | Outgoing phase: clean | Shot clip, frozen at contact |
|---|---|---|
| ![incoming](reports/figures/v5_incoming.png) | ![outgoing](reports/figures/v5_outgoing.png) | ![shot clip](reports/figures/v5_clip_frozen.png) |

| Shots to fix | The shot clip panel under the player |
|---|---|
| ![shots to fix](reports/figures/v5_shots_to_fix.png) | ![shot clip panel](reports/figures/v5_clip_panel.png) |

<sub>Synthetic footage (the rendered test match). The same views on the real clips are written to the
git-ignored `reports/figures/local/` by `scripts/e2e_coaching.py`.</sub>

### Architecture

PyTorch (YOLO pose, ShuttleNet) and LightGBM must never share a process on macOS: their OpenMP runtimes
crash each other. Video jobs therefore use two short-lived child processes, both started with `spawn`. The
API process itself never loads torch.

```mermaid
flowchart LR
    U[Browser: Match video tab] -- raw upload, streamed to disk --> API[FastAPI process<br/>LightGBM / sklearn only]
    API -- job folder + spawn --> VIS[Vision process<br/>torch only]
    VIS -- tracks.pkl --> COACH[Coach process<br/>LightGBM only]
    COACH -- report.json --> API
    API -- status / report / media with HTTP Range / clip download --> U
    subgraph VIS[Vision process: torch only]
      P1[Pass 1 scan ~2 fps, 320 px<br/>court view + activity] --> SEG[HMM -> gameplay segments<br/>hysteresis -> rally candidates]
      SEG --> P2[Pass 2 per rally 8-15 fps<br/>court fit per camera<br/>motion blobs -> ShuttleNet crops -> Viterbi track<br/>YOLO pose ~2 fps -> player tracks<br/>scoreboard OCR]
    end
    subgraph COACH[Coach process: LightGBM only]
      H[Hits + hitter] --> S[Stroke fit<br/>physics flight model] --> O[Point winner<br/>scoreboard or line call] --> F[Planner feedback<br/>+ recovery] --> R[Match report<br/>stats, key moments, takeaways]
    end
```

Each child watches its parent and exits if the server dies, and ignores Ctrl+C (the server stops it
cleanly on shutdown), so no orphans are left behind. Jobs run one at a time, separately from the photo-mode
worker, so photo analysis and the Playground stay responsive. Job state lives on disk
(`$TMPDIR/rally-read-jobs/<id>/`, override with `BSA_JOBS_DIR`), so a browser refresh, or reopening the
`#video/<id>` URL, finds the job again. Old jobs are cleaned up (newest 8 kept, 48 h maximum).

### How each stage works

1. **Ingest** (`video/io.py`). OpenCV reads frames by index; the ffmpeg binary from the `imageio-ffmpeg`
   wheel does the fast pass-1 scan (deblocking and non-reference frames skipped, scaling inside ffmpeg) and
   is the fallback reader for files OpenCV can't decode. Pass-2 frames are downscaled to at most 1280 px.
2. **Pass 1: finding the rallies** (`video/segment.py`). About 2 frames a second at 320 px.
   - **Court view:** court-mat colour fraction times the overlap of the white-line mask with a cached court
     template. The template comes from a full court fit, and a new one is added when the camera moves.
     Replays, close-ups and crowd shots score low.
   - **Smoothing:** a 2-state HMM turns this into gameplay segments.
   - **Rally candidates:** hysteresis on the motion inside the court region. The thresholds are anchored to
     absolute levels, so one long busy rally is not split at its quieter moments.
   - **Rally or match:** one rally means a rally clip, more means a match. You can override this in the UI.
3. **Pass 2: tracking, per rally** (`video/vision_stage.py`, `shuttle_track.py`, `players.py`). The shuttle is sampled at 8 fps
   (fast preset) or 15 fps (detailed).
   - **Court fit:** once per camera position, reused across the cut-aways.
   - **Shuttle:** ShuttleNet on a full 1280×720 frame costs 0.45 s on 2 cores, and at half resolution its
     recall halves. So the video version looks at motion first. It picks small bright blobs that are
     brighter than the same pixels in both the previous and the next sample, then runs ShuttleNet on 64 px
     crops around the best 5 blobs plus the tracker's prediction, all in one batch (about 12 ms a frame).
   - **Shuttle track:** a Viterbi tracker picks one candidate (or "missing") per frame under a speed model.
     One-sided parabola tests reject outliers without killing the samples right at a hit, and short gaps are
     filled.
   - **Players:** YOLO11 pose runs about twice a second on the court crop. If nobody is found on the far
     half, a second pass runs on an enlarged crop of it (phone footage). Feet are mapped to court metres,
     and tracks are kept per side of the net by distance gating plus a kit-colour cue. Singles vs doubles
     comes from the number of people inside the court on each side.
4. **Hits** (`video/hits.py`). A hit is a sharp change of the shuttle's image velocity close to a player's
   racket zone (the box extended upwards, or the wrist keypoint).
   - **Which player:** a dynamic programme picks the best sequence in which hits alternate sides of the net.
     Every player in range is a candidate, because players overlap in the image for cameras behind the
     baseline.
   - **Timing:** each hit time is refined between samples by intersecting line fits of the track before and
     after it.
   - **End of the rally:** the rally ends when the shuttle first comes to rest on the court floor for at
     least 0.4 s. In play it never stops (a clear hanging at its apex is above the court in the image).
5. **Strokes** (`video/strokes.py`). For each hit we know roughly the start (the hitter's position, with the
   contact height taken from the camera ray), the end (the next player's contact, or the landing) and a few
   image points in between.
   - **Candidates:** flights of every stroke type are sampled from the published launch priors and the
     quadratic-drag model, then projected through the calibrated camera.
   - **Weighting:** each candidate is weighted by its reprojection error, with one refinement round.
   - **Output:** the stroke type, the 3-D path (apex, speed) and, for the last shot, where it would land.
6. **Point winner** (`video/outcome.py`, `officials.py`, `score_ocr.py`): see
   [How point winners are decided](#how-point-winners-are-decided).
   - **Broadcast:** the score box is found as two stacked clusters of 1-2 bright digits on dark tiles, and
     the right-most column is the current game. Glyphs are read by normalised cross-correlation against
     digit templates rendered from 12 bold sans fonts (`models/digit_templates.npz`, no OCR binaries).
     Readings are voted over several frames. The change between rallies says which row won; which row is
     the near player is learned per end of the court from the officials / landing calls, and flips at each
     game and at 11 in game 3.
   - **Officials:** YOLO pose on crops around the line judges' seats, from just before the landing until the
     broadcast cuts away; the arm pose is classified into OUT / IN / UNSIGHTED.
   - **Landing:** where the shuttle came to rest, with its uncertainty ellipse; a call only when the ellipse is
     clear of the line. Otherwise the point is *too close to call* and isn't counted.
7. **Feedback** (`video/coach.py`).
   - **At every shot after the serve:** the existing ShuttleSet planner scores all playable shots from that
     contact point, given the opponent's tracked position and the incoming stroke type. It then compares
     the shot actually played (stroke + where it went) with the best one, for example *"You played lift
     (46%) → better: push to the rear right +7%"*. It does the same from your opponent's side, rotated by 180°.
   - **Recovery:** for your shots, where you actually were when your opponent hit is compared with the
     planner's recovery spot. More than 1.2 m away counts as late.
   - **Each rally gets:** a win-chance timeline, its turning point (the biggest drop) and its biggest missed
     opportunity, and each of your shots a GOOD / OK / FIX rating.
8. **Match report.**
   - **Points:** won / lost / too close to call (not counted), how each was decided, and how you lost them
     (your out, your net, their winner, forced error), broken down by your last shot.
   - **Rallies and shots:** rally-length distribution with win rate by length; win chance given away per
     stroke type, with the better alternative.
   - **Movement:** recovery distance and % late; a court map of where points ended, where your opponent's
     winners landed, and your coverage.
   - **Key moments:** about 5-8 automatically picked rallies (lost points with an avoidable choice, big
     swings, long rallies).
   - **Takeaways:** the top 3, in plain badminton language, ranked by how many points each issue cost, and one
     *What you did well* line (*"Your clears to the rear corners were well placed: 7 of 9 rated good."*).
9. **Clips.**
   - **Playback:** clips are time ranges of the original file, played in an HTML5 `<video>` (`playsinline`,
     muted) that the server streams with HTTP Range / 206 responses, which Safari requires.
   - **Overlays:** a canvas synced to the playback time draws the shuttle trail, hit bursts, the recommended
     flight (dashed yellow), the recovery ring and the final IN / OUT stamp.
   - **Navigation:** step hit to hit with ← / →.
   - **Download clip:** cuts the rally server-side with ffmpeg.
10. **Doubles (experimental).** It is detected automatically when 4 players stand inside the court. **The
    singles models are not used.** You get formations (front-and-back vs side-by-side), who hit last, the
    rally outcome, and the coverage gap where the shuttle landed. All of it is heuristic and clearly
    labelled in the UI.

### How point winners are decided

v5 called many points wrongly. Measuring it on the real footage showed three causes:

1. **The test match's own scoreboard was random.** The stitched 10-minute match paints a synthetic score box
   over the real clips, and its sequence of winners was drawn at random, so it disagreed with what happens on
   screen in 12 of the 23 rallies whose outcome can be told by eye (48% agreement). Any point "from the
   scoreboard" in that video looked wrong about half the time. `make test-videos` now paints the winners from
   the hand-checked outcomes (`data/labels/stitched_match_outcomes.json`) where they are known.
2. **Replays leaked into rallies.** After a point the broadcast cuts to a zoomed slow-motion replay; the
   tracker followed the replay's shuttle as more of the rally, so the "last hit" and the "landing" came from
   replay footage seen through the wrong camera. A camera cut (a jump in a 96×54 grey thumbnail between
   consecutive samples) now ends the rally.
3. **The landing was extrapolated and called with a fixed 12 cm tolerance.** When the shuttle was never seen at
   rest (the camera cut away as it landed, which is every clip of the stitched match), the landing came from the
   flight fit, which was often on the wrong half; the last hitter (the noisiest part of the pipeline) then
   decided who "hit it out".

The decision now runs in a fixed order, and the first signal that is clear wins:

| Order | Signal | Decides when | Shown as |
|---|---|---|---|
| 1 | **The scoreboard change** (the official result) | the score box is legible and changes between rallies | *From the scoreboard* |
| 2 | **The line judges** | a judge in line with the boundary nearest the landing (within 0.75 m) signals OUT, or IN on 3+ frames | *Called by the line judge* |
| 3 | **Where the shuttle landed** | the 2-sigma landing ellipse (at least 10 cm) is clear of the line, and of the net by 0.35 m | *From where the shuttle landed* |
| 4 | **Too close to call** | none of the above: the point is **not counted** for either player, is grey in the timeline, is left out of every statistic and "why you lost" explanation, and the report says why | *Too close to call* |

- **Who won follows from where it came down, not from who hit it.** Inside the court on side X: X failed to
  return it, X loses (this includes a shot into the net that drops on the hitter's side). Outside the lines on
  side X: the opponent hit it out, X wins. The last hitter is only used for the wording.
- **The landing ellipse.** A shuttle at rest on the floor: 3 px of detection error through the homography's
  local Jacobian plus 4 cm of court-fit error (6 cm if the fit is poor). A shuttle last seen falling just
  before the camera cut away: it can still have been up to 6.7 m/s × the time left high, so the landing lies on
  a stretch of the camera ray's floor footprint, which is metres long in depth for a broadcast camera, and a
  call needs the whole stretch on one side of the line. If even its floor-height end is far off the court,
  the shuttle was high in the air and nothing is called.
- **Rallies split by a tracking dropout** (the next rally starts within 1.5 s, with no camera cut) are not
  points of their own.
- **The officials reader** (`video/officials.py`, YOLO pose in the vision worker). Line judges sit in line with
  the line they watch: behind a baseline for a sideline, beside the court for a baseline (1.5-7 m off it). The
  worker crops the image around those seats (8 crops, YOLO at 320 px, so a 25 px tall judge becomes a usable
  80 px one) in two frames 0.5-1.4 s before the landing (each judge's resting pose) and from the landing until
  3 s later or the next camera cut (at 12 fps in the last 0.3 s before a cut). Each person is placed on the
  court by their feet, and their arms are classified from the keypoints, relative to the torso:
  **OUT** = both arms straight (elbow > 140°) and horizontal (60-120° from the torso's up axis), wrists out
  beyond the shoulders; **IN** = the right arm straight and pointing down (> 140° from up), reaching away from
  the hip, the left arm not held out; **UNSIGHTED** = both wrists at the eyes with bent elbows. A call needs 2
  agreeing frames (3 for IN, with the judge's feet visible, because a hand resting on a lap can look like IN),
  must not be the pose the judge was already in before the landing, and comes from the judge of the line
  nearest the landing. A single frame right at a camera cut counts only for an unmistakable OUT.
- **The umpire** (the high chair at the net post) is found, and a raised arm is recorded in the report, but it
  is never used: from a camera behind the baseline the direction the umpire points (toward the near or the far
  half) is foreshortened and can't be read reliably.

**Accuracy on real footage** (`python scripts/eval_outcomes.py --tracks <job>/tracks.pkl --old-src <v5 src>`
→ `reports/outcome_eval.json`). The truth is `data/labels/stitched_match_outcomes.json`: the 36 real rallies of
the stitched match, checked by eye on each clip's last frame with the fitted court lines, the net, the labelled
shuttle path and a zoom drawn on it. 23 can be told (13 can't: the clip ends with the shuttle in the air, or it
falls within ~0.35 m of the net). The scoreboard is switched off for these rows; otherwise the painted board
would decide almost everything.

| Point winner from the video alone | Decided (coverage) | Right, of the decided rallies with a known outcome |
|---|---|---|
| v5: last hitter + extrapolated landing, 12 cm tolerance | 35 of 36 (97%) | 11 of 25 (**44%**) |
| v6: landing only (signal 3) | 9 of 36 (25%) | 5 of 5 |
| v6: line judges + landing (signals 2-3) | 10 of 36 (28%) | **6 of 6** |

**With the scoreboard (signal 1)**, on a copy of the stitched match whose painted board follows the real
outcomes (`make test-videos` since v6; `reports/outcome_eval_consistent_board.json`):

| Point winner, all signals | Decided (coverage) | Right, of the decided rallies with a known outcome |
|---|---|---|
| v5 | 36 of 36 (100%) | 5 of 25 (**20%**) |
| v6 | 29 of 36 (81%) | **18 of 18** |

v5 did worse with the scoreboard than without it: it learned which scoreboard row is "you" separately for each
end of the court from its own landing calls, which were wrong half the time, and so flipped whole ends. v6 learns
that mapping only from the points the officials or a clear landing decide, and pools the votes of all ends into
one decision (players change ends at every game and at 11 in game 3, so the mapping alternates), so one wrong
call can't flip an end. On the old stitched match (random painted board)
no method can agree with the footage from the scoreboard, which is what made v5 look wrong so often.

The samples are small (a 10-minute video), so read 6 of 6 as "no wrong calls seen", not as 100% precision. The
coverage is low on this video because every clip ends on the frame the shuttle reaches the floor: the shuttle is
never seen at rest, so most landings are a long stretch along the camera ray. A real broadcast holds the shot
for a second or two after the landing, where the rest point (and the line judges) are visible.

**How often the officials are visible.** Line judges were in view around the landing in 33 of the 36 rallies
(1-4 judges each, mostly the two behind the far baseline and the two beside it; the near-end judges are below
the frame). Because the clips cut on the landing frame, a signal was on screen in only one rally (a clear OUT
by the judge behind the far baseline, checked by eye), and it was read correctly. One false IN (the umpire with
a hand on his lap, placed at the wrong spot because his feet are hidden by the chair) was rejected by the IN
rules. The classifier itself is tested on rendered stick poses (`tests/stickpose.py`: OUT / IN / UNSIGHTED and
four resting or misleading poses, facing toward and away from the camera, tilted ±12°, 24-60 px tall, with
keypoint noise; all 48 variants of each are classified right).

### Feedback thresholds

Each of your shots after the serve is rated from the existing win-chance numbers (`video/advice.py: rate_shots`),
where *gap* is the win chance given away against the best option from the same contact:

| Rating | Rule | Share of your shots on the real stitched match |
|---|---|---|
| **FIX** | an error into the net or out that lost the point; or a gap of **15 points or more**; or your last shot before their winner with a gap of more than 8 points | 21 of 118 (18%) |
| **GOOD** | the shot that won you the point, or a gap of **8 points or less** (the best option itself included) | 34 of 118 (29%) |
| **OK** | everything in between, and shots we couldn't compare | 63 of 118 (53%) |

The thresholds were set on the real match: gaps there are large across the board (median 11.5 points, because
the played stroke and landing are estimated from one camera), so 6 / 13 flagged 36% of shots to fix; 8 / 15
gives about a fifth. Photo mode advises a future shot, so it has no ratings; when the best options are within 6
points of each other it says so (*"Several good options here: smash (61%) or drop (59%)"*) instead of pushing one.

### Skill levels

Both levels are continuous from 0 (Beginner) to 3 (Professional). Every level-dependent number is interpolated
linearly between the four named levels (`models/levels.py`); the tables are heuristics, not learned:

| Level | What it changes | Beginner → Professional |
|---|---|---|
| **Yours** | execution noise (where your shots land around the aim, 1 sigma) | 0.85 m → 0.22 m |
| | movement and reach (`physics/reach.py`, scaled by level): reaction, acceleration, top speed, reach, highest contact | 62% → 100% of the pro mover; highest contact 2.97 m → 3.2 m |
| | how playable the demanding strokes are for you (multiplies the physical playability) | jump smash 0.25 → 1, smash 0.6 → 1, net kill 0.45 → 1, net shot 0.7 → 1, drop 0.75 → 1 |
| **The opponent's** | bonus for targets at the back, and at their backhand corner (logit) | +0.30 / +0.20 → 0 |
| | bonus for targets far from them (their movement physics scale the same way) | up to +0.28 → 0 |
| | how often they fail to return it at all | +17.5% of the way to "no return" → 0 |

The opponent's slider starts at the expected level from the skill model's probabilities (from their stance in a
photo; in a video, averaged over up to 8 poses of the far player per rally), with a small mark there and a *Back
to our estimate* link. The API takes `you_level` and `opp_level` (0-3) on `/api/plan` and `/api/analyze`, and
numbers or names for `accuracy` / `level` on `/api/whatif`; the old names still work. Photo analysis caches the
vision step per image, so a slider change only re-plans. For a video, `POST /api/video/<id>/levels`
(`{"you_level": 1.5, "opp_level": null}`) re-runs only the coaching step in the LightGBM coach process (never the
vision step), and `/status` reports it under `recoach`.

### Evaluation

`make test-videos && make eval-video` → `reports/video_eval.json`. All numbers are on a 2-core Linux laptop
CPU with the **fast** preset.

| What | Data | Result |
|---|---|---|
| Shuttle tracking (within 10 px), 8 fps | 10 held-out labelled TrackNetV3 clips | recall **0.61**, precision **0.84**, 12 ms/frame (full-frame ShuttleNet: 0.68 / 0.64 at 465 ms/frame) |
| Hit detection, ±3 frames / ±6 frames | same clips, semi-automatic ground truth¹ | P 0.57 / R 0.51 · P 0.74 / R 0.66 |
| **Hit timing** (predicted − labelled contact) | same clips, 104 matched hits (`scripts/eval_timing.py`) | median \|error\| **0.06 s**, 90th percentile 0.20 s, bias −0.007 s (none); 70% within 0.1 s |
| Hit detection, ±3 / ±6 frames | rendered phone-angle match (8 rallies, exact truth) | F1 0.42 / 0.57; hitter side correct 68% |
| Stroke type (8 classes) | rendered phone-angle match | 32% (n = 19) |
| Rally boundaries, F1 at ±1 s / ±2 s | 10.6-min stitched broadcast match² (36 real rallies) | 0.54 / 0.65; 86% of rallies found |
| Rally boundaries, F1 at ±1 s | rendered phone match / rendered broadcast match | 0.94 / 1.00 |
| Rally vs match classification | all test videos + single clips | all correct |
| Scoreboard reading → point winner | stitched broadcast match² | **100% of score changes assigned to the right row** (27 rallies; rows read correctly on 100%) |
| Point winner from the video alone (no scoreboard), real footage | stitched broadcast match², hand-checked outcomes | v5: 11 of 25 right, 97% decided; **v6: 6 of 6 right, 28% decided** ([details](#how-point-winners-are-decided)) |
| Point winner from physics (no scoreboard) | rendered phone / rendered broadcast match | 50% / 33% (v5) |
| Doubles detected (4 players) | rendered doubles rallies | yes |

¹ Sharp corners of the hand-labelled shuttle trajectory that happen at a YOLO-detected player's racket.
Corners at the apex of high shots are dropped (22 of them). No hand-annotated hit times exist for these
clips.
² 36 real TrackNetV3 rally clips stitched together, with synthetic between-point footage (stills while
players get ready, zoomed slow-motion replays, crowd shots, close-ups). The score box is painted over with a
synthetic one, including an end change. Until v6 its winners were random (they disagreed with the footage in
about half the rallies); now they follow the hand-checked outcomes where those are known. Built locally by
`scripts/make_test_videos.py broadcast`; it isn't redistributed.

What the numbers say:

- **Finding rallies, tracking the shuttle and reading the scoreboard work well.**
- **Hit timing has no bias.** Against the labelled contacts the median error is 0.06 s and 90% are within
  0.2 s, early as often as late. The "advice after I've hit it" problem in v4 was not the timing: the overlay
  showed the recommendation for a shot from the moment that shot was played. v5 shows it before the contact
  (see [Coaching during playback](#coaching-during-playback)). A full-frame-rate "hit zoom" around each bend of
  the track was tried and made the timing worse (the bends it fires on are already well timed), so it isn't used.
- **Time base.** Analysis times are presentation times on the file's own timeline (the video stream's
  `start_time` plus the decoder timestamp, or frame index / fps for constant-frame-rate files), the same clock as
  `<video>.currentTime`; OpenCV's frame-accurate seeking was checked against sequential decoding, and ffmpeg's
  `-ss` is offset by the start time.
- **Stroke types are weak; point winners are now cautious.** Strokes are right 32% of the time over 8
  classes (chance is 12.5%), with neighbouring strokes confused (drive vs lift, push vs net shot). Point
  winners from the video alone are only given when the evidence is clear, so many points are *too close to
  call*; the ones that are called were right on the real footage.
- **The detailed preset doesn't help here.** On the rendered footage it gave similar numbers
  (`synthetic_detailed` in the JSON).
- **The synthetic results test the plumbing, not real-world accuracy.** The rendered players and the
  physics shuttle are much cleaner than real footage.

### Speed

| Video | Measured | Notes |
|---|---|---|
| 10.6-min stitched broadcast match (720p) | v6: vision 297 s (+9% for the line-judge crops and the cut checks) + coach ~20 s; 292 s in v5 (vision 272 s + coach 20 s); 209 s in v4 | 57% of it is live rally, about twice a real match. v5 adds the per-rally camera check (and refits where a cached camera doesn't match); the v5 time was measured while other jobs shared the 2 cores |
| 60-min loop of that match (720p) | 1037 s (17.3 min) | same 57% rally density; measured with the earlier 10-fps setting of the fast preset |
| **Realistic 60-min match, estimate** | **about 12 min** | measured per-stage rates with ~35% rally time (typical singles), see below |

Per-stage rates on 2 cores:
- **Pass-1 scan:** 48 sampled frames/s, which is about 24× real time. The decode is the
  floor here.
- **Pass-2 tracking:** 22 frames/s, which is about 0.36 s of compute per second of rally.
- **Coach stage:** about 0.59 s per rally.

A real match spends roughly a third of its time in rallies. Pass 2 only runs on rallies, so the realistic
60-minute estimate is scan + 0.35 × 60 min × tracking rate + coach. That comes to **about 11.5 minutes at 720p on 2 cores: the ~10-minute target is missed by about 15%** on
this machine. 1080p input adds about 40% to the decode share. An Apple-Silicon Mac is several
times faster per core. The **detailed** preset (15 fps shuttle, pose every 3rd frame at 640 px) costs about
2×.

### Commands

```bash
make serve                         # open http://127.0.0.1:8000 -> Match video
make test-videos                   # synthetic phone/broadcast/doubles footage (+ the stitched broadcast match if you ran `make real-frames`)
make eval-video                    # -> reports/video_eval.json
python scripts/e2e_video.py        # browser end-to-end (needs a running server + playwright)
python scripts/eval_timing.py      # hit timing against the labelled TrackNetV3 contacts -> reports/timing_eval.json
python scripts/e2e_coaching.py --jobs <job_id> ...   # phase overlays, rings inside the court, shot clips (screenshots -> reports/figures/local/)
python scripts/e2e_v6.py --match <job> --rally <job> --photos a.jpg b.jpg   # sliders, ratings, evidence labels, wordmark
python scripts/eval_outcomes.py --tracks <job>/tracks.pkl [--old-src <v5>/src]  # point winners vs hand-checked outcomes -> reports/outcome_eval.json
curl -X POST "localhost:8000/api/video?filename=match.mp4&preset=fast" --data-binary @match.mp4   # -> {"job_id": ...}
curl localhost:8000/api/video/<job_id>/status                                                       # stage, progress, ETA
curl localhost:8000/api/video/<job_id>/report > report.json
curl -X POST localhost:8000/api/video/<job_id>/levels -H 'Content-Type: application/json' -d '{"you_level": 1.5, "opp_level": null}'  # re-coach only
```

Other endpoints: `GET /api/video/<id>/media` serves the original with Range support, `GET .../clip/<n>`
downloads a rally, `GET .../thumb/<rally>/<shot>` is a JPEG of your contact, `GET .../shotclip/<rally>/<shot>`
downloads one shot, `POST .../cancel`, `POST .../kind` (form field `kind=rally|match`), and
`GET /api/video/capabilities`. Environment variables: `BSA_JOBS_DIR`, `BSA_MAX_UPLOAD_MB` (default 8192),
`BSA_KEEP_JOBS`, `BSA_JOB_MAX_AGE_H`.

### Limitations of the video mode

- **Near-side assumption.** The user is whoever is nearest the camera. There is no player identity across
  end changes (the opponent's estimated level is also "whoever is on the far side").
- **Many points are left uncounted on cut-heavy footage.** When the broadcast cuts away on the landing frame and
  the scoreboard can't be read, most points are *too close to call*: by design, a wrong call is worse than no
  call. Footage that holds the shot after the landing (most real broadcasts, any phone on a tripod) gives the
  rest point and the line judges.
- **Which scoreboard row is you** is learned from the points the officials / landing decide (all ends pooled,
  alternating at each end change). With very few such points it rests on a handful of votes; on the old stitched
  match, whose painted winners were random, no mapping can agree with both the board and the footage.
- **Line-judge reading needs the judges in the frame and a signal on screen.** The near-end judges are usually
  below a broadcast frame; IN is accepted only with 3 agreeing frames because a resting hand can look like it;
  the umpire is never used. The pose classifier is tested on rendered stick poses and one real signal, not on a
  labelled set of real calls.
- **Levels are heuristic.** No amateur data exists: the level tables (execution noise, movement, playability,
  the opponent's bonuses) are documented guesses, and the win chances underneath are pro-singles associations.
- **Ratings inherit the pipeline's errors.** A GOOD / OK / FIX rating compares an estimated played shot with the
  planner's best; a misread stroke or landing can rate a shot wrongly.
- **Real phone footage has not been validated.** The phone-angle numbers come from rendered footage. Court
  detection still expects a green/teal mat with white lines and a camera that sees the whole court from
  behind the baseline, high enough that the far half isn't hidden: the rendered tripod is 2.6 m high, 6 m
  back. Low, side-on or hand-held footage will often fail ("We couldn't find a badminton court").
- **Doubles is experimental.** It was tested on rendered footage only, and no tactical model applies to it.
- **Scoreboard reading** assumes the BWF-style box (white digits on dark tiles at the top). Other layouts
  fall back to physics. The row-to-player mapping is learned from the physics calls, so a very noisy video
  can map it the wrong way round. Broadcast score updates that arrive late can shift a point onto the next
  rally.
- **One camera means depth ambiguity.** Contact heights, stroke types and landings come from fitting a
  physical flight to a 2-D track. Shots that are mostly toward or away from the camera, and hits hidden
  behind a player, are the least reliable. Hits are timed to a median of 0.06 s; on about 1 hit in 10 the
  error is over 0.2 s, so the yellow ring can disappear a little early or linger a little after the real contact.
- **Explanations and shot clips inherit the pipeline's errors.** A wrongly attributed hit or a misread
  stroke type gives a wrong verdict; "forehand / backhand" assumes right-handed players.
- **Drawn flights are illustrations.** High flights are squashed to stay in the frame, and the illustration
  shows *what you played* as a line on the floor to where the shuttle went next.
- **Win chances are pro-singles associations** (ShuttleSet). They are not causal and not tuned to club
  level.
- **Browser playback** of the clip player needs a format the browser can decode. HEVC .mov files play in
  Safari but not in every Chromium build. The analysis itself doesn't depend on that.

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
    RP --> UI[Overlay on the photo<br/>drag the target on the photo or a top-down court;<br/>3-D Playground: drag players / landing]
```

1. **Gate.** The image counts as a rally only if three things hold: a badminton court model can be
   fitted to its white lines, there is a uniformly coloured mat (any colour: the mat's hue is estimated from
   the bottom-centre of the frame, so green, teal, blue, red, purple and orange courts all work), and at least
   one person stands on each side of the net inside the court. Otherwise the app says *"This doesn't look like a live badminton
   rally"* and lists the failed checks.
2. **Court calibration** (`vision/court_detect.py`) is automatic, with no clicks.
   - Lines are detected with Hough on a mask of white lines inside the mat.
   - Every assignment of the detected lines to court-model lines is scored by how much of the 12-line
     court lands on white pixels (counting only the parts inside the frame) plus how much of the detected
     white lines the model explains, and the best one is refined. The second term stops a close camera that
     cuts off the near baseline from squeezing the whole court onto the visible half; the court corners can
     then lie outside the image.
   - A full 3×4 camera is then recovered from the homography (`vision/camera.py`), assuming square
     pixels and a centred principal point. This lets 3D flight paths be projected onto the photo.
3. **Players** come from YOLO11n-pose, keeping only people whose feet are inside or near the court. That
   drops umpires, line judges and the audience. The near-side player is A (you, by default) and the far
   side is B. B's stance features come from the keypoints. With two people inside the court on each side the
   photo is flagged as **doubles**: the near player closest to the shuttle is "you" and the result says the
   advice is trained on singles, so treat it as a rough guide.
4. **Whose turn is it?** Before any landing is predicted, the photo is classified: if the shuttle is at the
   opponent's racket, low over their half, or (from the flight fit) over their half, or if no shuttle is found
   while the opponent's racket arm is up, the result is **"Opponent to play"**: their three most likely shots from
   there (pro policy, renormalised over what's playable from their contact height) as soft red zones on your half,
   and the dashed **"Be ready here"** ring (where pros stand when the opponent strikes from that spot). No yellow
   target, no "let it go". With no shuttle and no swing it says so plainly and gives the same ready position.
   *"Let it go, likely OUT"* now needs the shuttle to be over your half and coming down, with P(out) above 0.8.
5. **Shuttle** (`vision/shuttle.py`): a small fully-convolutional heat-map network (0.38M parameters)
   trained by me on real labelled broadcast frames. Unlike TrackNet it sees **one** frame. Close cameras are
   scaled down to the broadcast scale it was trained on (from the court's size in pixels), and detections on
   the net posts and their bases are ignored.
6. **Landing from one frame** (`physics/flight.py`). One pixel gives a ray, not a 3D point, so this is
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
7. **Reach** (`physics/reach.py`): a time-optimal mover with 0.25 s reaction time, 6 m/s² acceleration,
   4.2 m/s top speed and 1.5 m reach, all scaled down for lower levels. It returns the best interception
   point and contact height along the flight, the time margin and P(reach). If you can't reach the
   shuttle it says so; if the shuttle is landing out it says *"Let it go - likely OUT"*.
8. **Best shot** (`models/planner.py`):
   - **Where:** targets on a continuous 16×20 grid over B's half, at least 0.3 m inside the singles lines.
   - **Which strokes:** only those physically playable from the contact height and position:
     - no smash or clear from a low contact;
     - a smash at the net becomes a net kill;
     - net shots and lifts are underarm.
   - **Scoring:** each candidate is scored by the calibrated ShuttleSet rally-win model, averaged over
     your execution noise. Strokes pros rarely play from that position are shrunk toward the value of the
     position, with support given by the pro policy renormalised over playable strokes.
9. **Reply and recovery.**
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
| Non-badminton images rejected (scikit-image photos: astronaut, coffee, cat, rocket, ...; a text screenshot; plain green, red and blue images; an empty court, and the same court hue-rotated to orange) | **15 / 15** (the v4 run also had 12 file copies of the same photos: 23 / 23) |
| Phase of the frame (v5), against the next hitter in the labels | **36 frames where the opponent plays next:** 23 say "Opponent to play", 13 "shuttle not found, be ready", 5 still give you a shot (the shuttle is on your half but moving away: one frame can't see direction). **8 frames where you play next:** 3 give your shot, 3 say "Opponent to play" (the shuttle is still at their racket, just hit), 2 "not found". v4 gave a shot (or "can't reach") on all 56 |
| Red / blue / purple / orange mats | hue-rotated real frames fit the same court (tests) |
| Near baseline cut off (bottom 25-35% cropped) | the same court is recovered: far corners within 1.5% of the width (tests) |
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
make test                        # 93 tests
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
             skill.py, levels.py (continuous skill levels), advisor.py (v1 zone advisor), planner.py (v2 rally planner), train_all.py
  physics/   flight.py (drag flight model + single-frame inference), reach.py (interception)
  vision/    court_detect.py, camera.py, gate.py, pose.py, shuttle.py (ShuttleNet), synthetic.py, pipeline.py
  video/     io.py (ingest), segment.py (pass 1), shuttle_track.py, players.py, vision_stage.py (pass 2, torch),
             hits.py, strokes.py, outcome.py, score_ocr.py, doubles.py, coach.py (feedback + report, LightGBM),
             advice.py (phases, draw sanity check, explanations, GOOD / OK / FIX ratings, shot clips),
             officials.py (line judges' signals from arm poses),
             geometry.py, synthetic_video.py (rendered test footage)
  app/       server.py (FastAPI), vision_worker.py (photo worker), video_jobs.py + video_worker.py (video jobs),
             static/ (index.html, style.css, app.js, video.js, levels.js; three.js + fonts vendored)
scripts/     download_data.py, train.py, train_shuttle.py, fetch_real_frames.py, evaluate.py,
             eval_real_frames.py, eval_landing.py, make_sample_image.py, screenshot.py,
             make_test_videos.py, eval_video.py, eval_timing.py, eval_outcomes.py, e2e_video.py, e2e_coaching.py, e2e_v6.py
data/labels/ stitched_match_outcomes.json (hand-checked outcomes of the 36 real rallies in the stitched match)
tests/       93 tests: gate, court fit, camera, flight physics, reachability, planner variety, latency, API,
             v6 (continuous levels in the planner and the API, GOOD / OK / FIX ratings, the point-winner decision
             order and "too close to call", the line judges' signals on rendered stick poses, re-coaching a video),
             video (segmentation, hits, outcomes, scoreboard OCR, doubles, Range requests, job lifecycle + process isolation),
             coaching (safe targets, draw sanity check, phase windows, shot clips, explanations, thumbnails,
             any mat colour, partial court views, photo phase check)
```

## What's learned, what's physics, what's a rule

| Learned from data | Physics | Explicit rules / heuristics |
|---|---|---|
| rally-win and exchange models, pro shot policy, reply type and zone, pro recovery position, landing densities (ShuttleSet); ShuttleNet (TrackNetV3 frames); pro stance reference (CoachAI skeletons) | shuttle flight with quadratic drag, camera geometry, interception timing | stroke playability by contact height; gate thresholds; mover parameters; skill-level adjustments (synthetic lower levels, see below) |

**Skill level is weakly supervised.** No labelled amateur data exists, so the lower levels are
synthetic degradations of pro poses and positions. 73% of real held-out pro frames are rated
professional. Positioning is used as evidence only once B has had time to recover after their stroke.

## Limitations

- **One frame cannot tell direction of travel.** v5 no longer assumes the shuttle is coming to you: anything on
  the opponent's side gives "Opponent to play" instead of a prediction about a shot they haven't played. A
  shuttle over your half that is actually on its way to them still gets your shot (5 of 36 such real frames);
  use the Playground to set the incoming shot yourself.
- **Landing is uncertain.** A single pixel only constrains the flight to a ray, so expect about 1 m
  error, more for drops and lifts. The Playground shows that uncertainty as an ellipse, and dragging
  its red landing marker overrides it.
- **"Can't reach" verdicts on real frames** dropped from 13 of 56 to 2 once frames where the opponent is
  about to play stopped being treated as incoming shots.
- **The shuttle is missed in about a third of frames.** This happens with motion blur, the shuttle
  against white boards, or the shuttle occluded by a player. The app then falls back to the pro prior and
  says so.
- **CLIP was not used in the gate.** It was planned, but HuggingFace weights weren't reachable from the
  build environment. The gate is geometric and could be fooled by other sports on green courts with
  similar lines.
- **Court detection is tuned to standard broadcast views** and high behind-the-baseline phone views (any mat
  colour, and the near baseline may be out of frame). Amateur phone footage from the side will often fail.
- **Photo files:** JPEG, PNG, HEIC, WebP, AVIF, GIF, BMP and TIFF are accepted (the browser decodes anything
  that isn't JPEG or PNG and uploads a JPEG); HEIC opens in Safari but not in every browser. You can also drop a
  photo or a video anywhere on the page.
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
- **three.js** (MIT) and the **Schibsted Grotesk** and **Hanken Grotesk** fonts (SIL OFL 1.1, from @fontsource; licences in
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
