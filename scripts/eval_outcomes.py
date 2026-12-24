"""Point-winner accuracy on the stitched real match, against hand-checked outcomes.

    python scripts/eval_outcomes.py --tracks <job>/tracks.pkl [--old-src /path/to/previous/src]

Ground truth: data/labels/stitched_match_outcomes.json (who really won each of the 36 real rallies, checked by
eye on the clips' final frames; 13 can't be told from the footage). The painted scoreboard of the stitched
match follows a RANDOM sequence of winners (scripts/make_test_videos.py), so it is only the truth for the
scoreboard reader itself; the other signals are scored against the hand-checked outcomes with the scoreboard
switched off (ablation), otherwise they would look trivially right.

Writes reports/outcome_eval.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
GT_TIMES = ROOT / "test_videos" / "broadcast_match.json"
LABELS = ROOT / "data" / "labels" / "stitched_match_outcomes.json"


def match_rallies(det, gt):
    """Detected rally -> ground-truth rally index (largest time overlap, at least 1 s)."""
    out = {}
    for i, r in enumerate(det):
        best, bo = None, 1.0
        for j, g in enumerate(gt):
            o = min(r["t1"], g["t1"] + 0.5) - max(r["t0"], g["t0"] - 0.5)
            if o > bo:
                best, bo = j, o
        if best is not None:
            out[i] = best
    return out


def score(rep, gt_times, labels, use_physics_winner=False):
    m = match_rallies(rep["rallies"], gt_times)
    rows = []
    for i, r in enumerate(rep["rallies"]):
        o = r.get("outcome") or {}
        w = o.get("physics_winner") if use_physics_winner and o.get("source") == "scoreboard" else o.get("winner")
        j = m.get(i)
        lab = labels[j] if j is not None else None
        rows.append({"rally": i, "gt_index": j, "pred": w, "truth": lab["winner"] if lab else None,
                     "painted": gt_times[j]["winner"] if j is not None else None, "source": o.get("source"),
                     "call": o.get("call")})
    matched = [x for x in rows if x["gt_index"] is not None]
    known = [x for x in matched if x["truth"] is not None]
    dec = [x for x in known if x["pred"] is not None]
    cor = [x for x in dec if x["pred"] == x["truth"]]
    dec_all = [x for x in matched if x["pred"] is not None]
    painted_ok = [x for x in dec_all if x["pred"] == x["painted"]]
    return {"rallies_detected": len(rows), "matched_to_real_rallies": len(matched), "with_known_truth": len(known),
            "decided": len(dec_all), "coverage": round(len(dec_all) / max(1, len(matched)), 3),
            "decided_with_known_truth": len(dec), "correct": len(cor),
            "precision": round(len(cor) / max(1, len(dec)), 3),
            "accuracy_over_known": round(len(cor) / max(1, len(known)), 3),
            "agrees_with_painted_scoreboard": round(len(painted_ok) / max(1, len(dec_all)), 3),
            "rows": rows}


def run_new(tracks, **kw):
    from badminton_advisor.video.coach import run

    out = Path(tempfile.mkdtemp()) / "report.json"
    run(str(tracks), str(out), **kw)
    return json.loads(out.read_text())


def run_old(tracks, old_src):
    out = Path(tempfile.mkdtemp()) / "report.json"
    code = ("import sys; sys.path.insert(0, %r); from badminton_advisor.video.coach import run; run(%r, %r)"
            % (str(old_src), str(tracks), str(out)))
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tempfile.gettempdir())
    return json.loads(out.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--old-src", default=None, help="src/ of the previous version, for the 'before' numbers")
    ap.add_argument("--gt-times", default=str(GT_TIMES), help="the stitched match's ground-truth json (rally times, painted winners)")
    ap.add_argument("--out", default=str(ROOT / "reports" / "outcome_eval.json"))
    a = ap.parse_args()
    gt_times = json.loads(Path(a.gt_times).read_text())["rallies"]
    labels = json.loads(LABELS.read_text())["rallies"]
    res = {"ground_truth": {"rallies": len(labels), "known": sum(1 for x in labels if x["winner"]),
                            "painted_scoreboard_agrees_with_truth": sum(1 for x in labels if x["winner"] and x["winner"] == x["painted_scoreboard_winner"])},
           "configs": {}}
    if a.old_src:
        old = run_old(a.tracks, a.old_src)
        res["configs"]["before_with_scoreboard"] = score(old, gt_times, labels)
        res["configs"]["before_without_scoreboard"] = score(old, gt_times, labels, use_physics_winner=True)
    full = run_new(a.tracks)
    res["configs"]["after_with_scoreboard"] = score(full, gt_times, labels)
    res["configs"]["after_without_scoreboard"] = score(run_new(a.tracks, use_scoreboard=False), gt_times, labels)
    res["configs"]["after_landing_only"] = score(run_new(a.tracks, use_scoreboard=False, use_officials=False), gt_times, labels)
    res["officials"] = full.get("officials_summary")
    res["sources_after"] = full.get("outcome_sources")
    res["ratings_after"] = (full.get("summary") or {}).get("ratings")
    for k, v in res["configs"].items():
        print(f"{k:28s} decided {v['decided']:2d}/{v['matched_to_real_rallies']:2d} (coverage {v['coverage']:.0%})  "
              f"precision {v['correct']}/{v['decided_with_known_truth']} = {v['precision']:.0%}  "
              f"agrees with painted board {v['agrees_with_painted_scoreboard']:.0%}")
    print("officials:", res["officials"], "sources:", res["sources_after"], "ratings:", res["ratings_after"])
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
