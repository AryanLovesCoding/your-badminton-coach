"""Evaluate the trained models: print the held-out metrics table, draw report figures and run
scenario sanity checks. Reads models/ and reports/metrics.json written by scripts/train.py."""
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from badminton_advisor.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, SKILL_LEVELS  # noqa: E402
from badminton_advisor.models.advisor import Advisor, AdviceRequest  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
})


def reliability(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    xs = np.array([p[idx == b].mean() for b in range(bins) if (idx == b).any()])
    ys = np.array([y[idx == b].mean() for b in range(bins) if (idx == b).any()])
    return xs, ys


def plot_calibration(preds, m):
    y = preds["y"]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    series = [("LightGBM + isotonic", preds["p"], BLUE, m["lightgbm_calibrated"]),
              ("Logistic regression (state + shot type)", preds["p_lr"], ORANGE, m["baseline_logreg_state_shot_type"])]
    for name, p, c, mm in series:
        xs, ys = reliability(y, p)
        ax.plot(xs, ys, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.2,
                label=f"{name}  (AUC {mm['auc']:.3f}, Brier {mm['brier']:.3f})")
    ax.set_xlim(0.15, 0.95)
    ax.set_ylim(0.15, 0.95)
    ax.set_xlabel("Predicted P(A wins rally)")
    ax.set_ylabel("Observed win rate (held-out matches)")
    ax.set_title("Rally-win model calibration (decile bins)", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "win_calibration.png", dpi=150)
    plt.close(fig)


def plot_baselines(m):
    rows = [
        ("Return shot type\n(top-1 acc.)", m["return_models"]["return_type"], "baseline_given_A_shot_type", "baseline_marginal", "top1_acc"),
        ("Return landing zone\n(top-1 acc.)", m["return_models"]["return_zone"], "baseline_given_return_type", "baseline_marginal", "top1_acc"),
        ("Pro shot choice\n(top-1 acc.)", m["policy_model"], "baseline_given_prev_shot", "baseline_marginal", "top1_acc"),
    ]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.26
    x = np.arange(len(rows))
    for j, (lab, key, col) in enumerate([("Marginal frequency", 3, MUTED), ("Conditional table baseline", 2, ORANGE), ("LightGBM", None, BLUE)]):
        vals = [r[1]["lightgbm"][r[4]] if key is None else r[1][r[key]][r[4]] for r in rows]
        bars = ax.bar(x + (j - 1) * w, vals, w - 0.03, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("Accuracy on held-out matches")
    ax.set_title("Learned models vs. baselines", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncols=3, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "baselines.png", dpi=150)
    plt.close(fig)


def plot_skill_confusion(m):
    cm = np.array(m["skill_model"]["confusion_matrix"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else TEXT, fontsize=9)
    ax.set_xticks(range(4), [s[:5] for s in SKILL_LEVELS])
    ax.set_yticks(range(4), [s[:5] for s in SKILL_LEVELS])
    ax.set_xlabel("Predicted level")
    ax.set_ylabel("Synthetic level")
    ax.grid(False)
    ax.set_title("Skill model on SYNTHETIC held-out data", color=TEXT, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "skill_confusion_synthetic.png", dpi=150)
    plt.close(fig)


SCENARIOS = [
    ("B pulled to the front-right, A in the rear court", AdviceRequest(a_pos=(3.0, 12.5), b_pos=(4.8, 5.8), prev_shot="clear", ball_round=7)),
    ("B stuck deep rear-left, A at the net", AdviceRequest(a_pos=(3.0, 8.0), b_pos=(1.0, 0.8), prev_shot="drop", ball_round=7)),
    ("B on base, A mid-court after a lift", AdviceRequest(a_pos=(3.0, 11.8), b_pos=(3.05, 2.9), prev_shot="lift", ball_round=5)),
    ("A defending a smash deep on the right", AdviceRequest(a_pos=(4.5, 11.5), b_pos=(3.0, 4.0), prev_shot="smash", ball_round=9)),
]


V2_SCENARIOS = [
    ("B clears to A's rear, A under it", (3.0, 12.2), (3.5, 5.5), {"type": "clear", "landing": [2.5, 12.6]}),
    ("B plays a net shot, A at the net", (3.0, 8.2), (3.0, 5.6), {"type": "net_shot", "landing": [3.4, 7.3]}),
    ("B smashes at A's body", (3.2, 10.5), (3.0, 2.0), {"type": "smash", "landing": [3.6, 10.6]}),
    ("B lifts deep to A's right", (3.0, 9.0), (3.5, 5.0), {"type": "lift", "landing": [5.2, 12.9]}),
    ("B drops tight, A rushes in", (3.0, 7.6), (2.5, 1.0), {"type": "drop", "landing": [3.2, 7.6]}),
    ("B drives flat down the line", (3.0, 10.0), (4.6, 3.0), {"type": "drive", "landing": [4.9, 10.0]}),
    ("B's clear is going long", (3.0, 10.5), (3.0, 1.2), {"type": "clear", "landing": [3.0, 14.1]}),
]


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    m = json.loads((REPORTS_DIR / "metrics.json").read_text())
    preds = joblib.load(MODELS_DIR / "test_predictions.joblib")
    plot_calibration(preds["win"], m["win_model"])
    plot_baselines(m)
    plot_skill_confusion(m)

    w = m["win_model"]
    lines = ["# Held-out evaluation", "",
             f"Data: {m['data']['matches']} matches, {m['data']['rallies']} rallies, {m['data']['strokes']} strokes; "
             f"test = {m['data']['test_matches']} unseen matches.", "",
             "## Rally-win model (P(A wins the rally | state, shot, target))", "",
             "| model | AUC | Brier | log-loss | ECE |", "|---|---|---|---|---|"]
    for k, name in [("baseline_base_rate", "base rate"), ("baseline_logreg_state_shot_type", "logistic regression"),
                    ("baseline_lightgbm_state_only", "LightGBM, state only (no action)"),
                    ("lightgbm_uncalibrated", "LightGBM, state + action"), ("lightgbm_calibrated", "LightGBM + isotonic (used)"),
                    ("lightgbm_calibrated_non_terminal_strokes", "  ...on non-final strokes only")]:
        r = w[k]
        lines.append(f"| {name} | {r['auc']:.3f} | {r['brier']:.4f} | {r['log_loss']:.4f} | {r['ece']:.4f} |")
    o = m["exchange_outcome_model"]
    lines += ["", "## Exchange-outcome model (next 2 strokes: win / lose / continue)", "",
              f"log-loss {o['lightgbm']['log_loss']:.3f} vs {o['baseline_given_A_shot_type']['log_loss']:.3f} (table baseline) "
              f"vs {o['baseline_marginal']['log_loss']:.3f} (marginal); AUC win-outright {o['win_outright_auc']:.3f}, "
              f"lose-exchange {o['lose_exchange_auc']:.3f}", "",
              "## Multiclass models (top-1 / top-3 accuracy, log-loss)", "", "| task | model | top-1 | top-3 | log-loss |", "|---|---|---|---|---|"]
    for task, mm in [("return shot type", m["return_models"]["return_type"]), ("return zone", m["return_models"]["return_zone"]),
                     ("pro shot choice", m["policy_model"])]:
        for k, r in mm.items():
            lines.append(f"| {task} | {k} | {r['top1_acc']:.3f} | {r['top3_acc']:.3f} | {r['log_loss']:.3f} |")
    s = m["skill_model"]
    lines += ["", "## Skill model (weakly supervised - see README)", "",
              f"Synthetic held-out accuracy {s['synthetic_test_accuracy_full']:.3f} (within one level {s['synthetic_test_within_one_level']:.3f}); "
              f"real held-out pro frames rated: " + ", ".join(f"{k} {v:.2f}" for k, v in s["real_heldout_pro_frames_rated"].items()), "",
              "## Scenario sanity checks", ""]
    adv = Advisor.load()
    for name, req in SCENARIOS:
        r = adv.advise(req)
        rec = r["recommendation"]
        ret = rec["return"]["most_likely"]
        lines.append(f"- **{name}** -> {rec['label']} to {rec['zone_name']} (P(win rally) {rec['p_win']:.2f}, position value "
                     f"{r['state_value']:.2f}); likely return: {ret['label']} to A's {ret['zone_name']}; {r['decision']['headline']}")
    # ---- v2 planner: incoming shuttle -> reach -> shot (contact-height aware)
    from badminton_advisor.models.planner import Planner

    planner = Planner(adv)
    lines += ["", "## v2 planner scenario checks (incoming shot -> intercept -> recommendation)", "",
              "| scenario | contact height | recommended | P(win) | pro policy for it | B's likely reply | recover to |",
              "|---|---|---|---|---|---|---|"]
    for name, a, b, inc in V2_SCENARIOS:
        r = planner.plan(a, b, incoming=inc)
        rec = r["recommendation"]
        rep = r["reply"]["top"][0]
        lines.append(f"| {name} | {r['contact'][2]:.2f} m | {r['verdict']['headline'] if r['verdict']['kind'] != 'play' else rec['label'] + ' to ' + rec['zone_name']} "
                     f"| {rec['p_win']:.2f} | {rec['pro_policy']:.2f} | {rep['label']} to {rep['zone_name']} ({rep['prob']:.2f}) "
                     f"| ({r['recovery']['point'][0]:.1f}, {r['recovery']['point'][1]:.1f}) |")
    (REPORTS_DIR / "evaluation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nfigures -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()
