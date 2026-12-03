"""Figures for the README, drawn from the course leaderboard and the team's results table.

    python python/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).resolve().parents[1] / "figures"

# Weighted score from the instructor's R scorer (higher is better)
SCORES = {
    "S1: tuned ensemble": {"Training": 10.18, "Test": 3.95, "Hidden": 0.79},
    "S2: tuned ensemble + DART": {"Training": 10.18, "Test": 3.49, "Hidden": 0.81},
    "S3: small calibrated blend (final)": {"Training": 9.41, "Test": 4.01, "Hidden": 1.49},
}
# Hidden-set leaderboard: best submission of each team
LEADERBOARD = {"Team 7 (ours)": (1.49, 0.820), "Team 1": (1.43, 0.808), "Team 5": (1.39, 0.781),
               "Team 2": (1.38, 0.792), "Team 6": (1.27, 0.792), "Team 4": (1.17, 0.790),
               "Team 8": (1.17, 0.791), "Team 3": (1.05, 0.792)}


def main():
    FIG.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    sets = ["Training", "Test", "Hidden"]
    colors = ["#9aa5b1", "#5d7d9a", "#1f4e79"]
    x = np.arange(len(sets))
    for k, (name, s) in enumerate(SCORES.items()):
        bars = ax.bar(x + (k - 1) * 0.27, [s[v] for v in sets], 0.27, color=colors[k], label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(x, ["Training data", "Test set", "Hidden set\n(new patients)"])
    ax.set_ylabel("Weighted score")
    ax.set_title("Near-perfect training scores did not carry over; the simpler model did")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "scores_by_submission.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    teams = list(LEADERBOARD)[::-1]
    vals = [LEADERBOARD[t][0] for t in teams]
    bars = ax.barh(teams, vals, color=["#1f4e79" if "ours" in t else "#9aa5b1" for t in teams])
    ax.bar_label(bars, labels=[f"{LEADERBOARD[t][0]:.2f}  (AUC {LEADERBOARD[t][1]:.3f})" for t in teams],
                 fontsize=8, padding=3)
    ax.set_xlim(0, 1.9)
    ax.set_xlabel("Hidden-set weighted score (best submission per team)")
    ax.set_title("Course leaderboard: 1st of 8 teams")
    fig.tight_layout()
    fig.savefig(FIG / "leaderboard.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
