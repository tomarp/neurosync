"""Figure 2: post-task outcomes after block 1 and block 2, from results/ of this study.

A: task-state ratings, B: acoustic ratings (means with 95% confidence intervals),
C: acoustic appraisal counts, with the individual transitions in quieter preference.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # study folder
summary = pd.read_csv(ROOT / "results" / "block_summary.csv")
counts = pd.read_csv(ROOT / "results" / "acoustic_counts.csv")
transitions = pd.read_csv(ROOT / "results" / "quieter_preference_transitions.csv").set_index("pattern")["count"]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "pdf.fonttype": 42, "svg.fonttype": "none"})
COLORS = {"block_1": "#4C78A8", "block_2": "#B98236"}
LABELS = {"block_1": "After block 1 (verbal-semantic, 10 Hz)", "block_2": "After block 2 (visuospatial, 40 Hz)"}

panels = [
    ("A   Task-state ratings", ["task_engagement", "task_focus", "last_task_alertness", "last_task_difficulty",
                                "overall_relaxation_alertness"],
     ["Engagement (1–9)", "Focus (1–7)", "Alertness during\nlast task (1–9)", "Difficulty of\nlast task (1–9)",
      "Overall relaxation/\nalertness (1–9)"], (1, 9)),
    ("B   Acoustic ratings", ["acoustic_assessment", "acoustic_satisfaction"],
     ["Room acoustics\n(1 very noisy – 5 very quiet)", "Acoustic satisfaction (1–5)"], (1, 5)),
]
fig, axs = plt.subplots(3, 1, figsize=(6.55, 6.4), gridspec_kw={"height_ratios": [5, 2.2, 3]})
for ax, (title, items, labels, xlim) in zip(axs[:2], panels):
    y = np.arange(len(items))[::-1]
    for offset, block in [(0.14, "block_1"), (-0.14, "block_2")]:
        rows = summary[summary.block == block].set_index("item_id").loc[items]
        ax.errorbar(rows["mean"], y + offset,
                    xerr=[rows["mean"] - rows["ci95_low"], rows["ci95_high"] - rows["mean"]],
                    fmt="o" if block == "block_1" else "D", ms=5, capsize=2.5, color=COLORS[block],
                    label=LABELS[block], zorder=3)
    ax.set(yticks=y, yticklabels=labels, xlim=xlim, xticks=range(xlim[0], xlim[1] + 1), ylim=(-0.6, len(items) - 0.4))
    ax.set_title(title, loc="left", fontweight="bold", pad=5)
    ax.set_xlabel("Mean score with 95% confidence interval (n = 40)")
    ax.grid(axis="x", alpha=0.2, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)

ax = axs[2]
outcomes = list(dict.fromkeys(counts.outcome))
short = {"Room rated noisy or very noisy": "Room noisy or very noisy",
         "Dissatisfied or very dissatisfied with acoustics": "Dissatisfied with acoustics",
         "Prefers quieter acoustic conditions": "Prefers quieter conditions"}
y = np.arange(len(outcomes))[::-1]
for offset, block in [(0.18, "block_1"), (-0.18, "block_2")]:
    k = counts[counts.block == block].set_index("outcome").loc[outcomes, "count"]
    ax.barh(y + offset, k, height=0.34, color=COLORS[block], zorder=3)
    for yy, v in zip(y + offset, k):
        ax.text(v + 0.6, yy, str(v), va="center", fontsize=8)
ax.set(yticks=y, yticklabels=[short.get(o, o) for o in outcomes], xlim=(0, 40), ylim=(-0.6, len(outcomes) - 0.4))
ax.set_title("C   Acoustic appraisal (number of participants out of 40)", loc="left", fontweight="bold", pad=5)
ax.set_xlabel("Participants")
ax.grid(axis="x", alpha=0.2, zorder=0)
ax.tick_params(axis="y", length=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.text(29.5, y[-1], f"Same participants:\n{transitions['Quieter after both blocks']} quieter after both blocks\n"
        f"{transitions['Quieter after block 1 only']} after block 1 only, {transitions['Quieter after block 2 only']} after block 2 only",
        ha="left", va="center", fontsize=7.5, color="#354D5B")

fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.6, 1.0), fontsize=8)
fig.subplots_adjust(left=0.33, right=0.97, top=0.92, bottom=0.07, hspace=0.75)
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"figure2.{ext}", dpi=350, bbox_inches="tight", pad_inches=0.08)
