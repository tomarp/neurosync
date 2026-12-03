#!/usr/bin/env python3
"""Post-task survey outcomes after task block 1 and task block 2, from the NEUROSYNC dataset.

Block 1 is the survey after the verbal-semantic task (10 Hz binaural-beat background
audio); block 2 the survey after the visuospatial task (40 Hz). Every participant
answered both surveys, so blocks are compared within participants.

Outputs (in --outdir):
  block_summary.csv                     n, mean, SD, median and 95% CI of the mean per outcome and block
  paired_differences.csv                block 2 minus block 1: mean, 95% CI, d_z, Wilcoxon signed-rank p, direction counts
  acoustic_counts.csv                   participants rating the room noisy, dissatisfied, or preferring quieter, per block
  quieter_preference_transitions.csv    the same participants' quieter preference at both checkpoints
  cohort_summary.csv                    cohort composition (aggregate counts only)
  session_intervals.csv                 observed intervals between survey submissions (summary statistics only)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BLOCKS = {"post_task1": "block_1", "post_task2": "block_2"}
# (item id, outcome label, scale maximum); all scales start at 1.
RATINGS = [
    ("task_engagement", "Engagement", 9),
    ("task_focus", "Focus", 7),
    ("last_task_alertness", "Alertness during the last task", 9),
    ("last_task_difficulty", "Difficulty of the last task", 9),
    ("overall_relaxation_alertness", "Overall relaxation/alertness during the session", 9),
    ("acoustic_assessment", "Room acoustics (1 very noisy - 5 very quiet)", 5),
    ("acoustic_satisfaction", "Acoustic satisfaction", 5),
]
COUNTS = [
    ("acoustic_assessment", "Room rated noisy or very noisy", lambda v: v <= 2),
    ("acoustic_satisfaction", "Dissatisfied or very dissatisfied with acoustics", lambda v: v <= 2),
    ("acoustic_preference", "Prefers quieter acoustic conditions", lambda v: v == 1),
]


def mean_ci(x: np.ndarray) -> tuple[float, float]:
    se = x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return float(x.mean() - h), float(x.mean() + h)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", type=Path, required=True,
                   help="Work cache with matrices/surveys/survey_item_long.csv and matrices/timeline/.")
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()

    long = pd.read_csv(args.outputs / "matrices/surveys/survey_item_long.csv")
    post = long[long.survey_stage.isin(BLOCKS)].assign(block=lambda d: d.survey_stage.map(BLOCKS))
    wide = post.pivot_table(index=["session_id", "item_id"], columns="block", values="numeric_value").reset_index()

    summary, paired = [], []
    for item, label, top in RATINGS:
        w = wide[wide.item_id == item].dropna(subset=["block_1", "block_2"])
        for block in ("block_1", "block_2"):
            x = w[block].to_numpy(float)
            lo, hi = mean_ci(x)
            summary.append({"item_id": item, "outcome": label, "scale": f"1-{top}", "block": block, "n": len(x),
                            "mean": x.mean(), "sd": x.std(ddof=1), "median": np.median(x), "ci95_low": lo, "ci95_high": hi})
        d = (w.block_2 - w.block_1).to_numpy(float)
        lo, hi = mean_ci(d)
        sd = d.std(ddof=1)
        wil = stats.wilcoxon(w.block_2, w.block_1) if np.any(d != 0) else None
        paired.append({"item_id": item, "outcome": label, "scale": f"1-{top}", "n_pairs": len(d),
                       "mean_block_1": w.block_1.mean(), "mean_block_2": w.block_2.mean(),
                       "mean_difference": d.mean(), "ci95_low": lo, "ci95_high": hi, "sd_difference": sd,
                       "d_z": d.mean() / sd if sd > 0 else np.nan,
                       "wilcoxon_p": wil.pvalue if wil is not None else np.nan,
                       "n_higher_in_block_2": int((d > 0).sum()), "n_lower_in_block_2": int((d < 0).sum()),
                       "n_unchanged": int((d == 0).sum())})

    counts = []
    flags = {}
    for item, label, rule in COUNTS:
        w = wide[wide.item_id == item]
        for block in ("block_1", "block_2"):
            v = w[block].dropna()
            k = int(rule(v).sum())
            counts.append({"item_id": item, "outcome": label, "block": block, "count": k, "n": len(v), "percent": 100 * k / len(v)})
        flags[item] = w.set_index("session_id")[["block_1", "block_2"]].apply(lambda s: rule(s))

    q = flags["acoustic_preference"]
    transitions = pd.DataFrame([
        {"pattern": "Quieter after both blocks", "count": int((q.block_1 & q.block_2).sum())},
        {"pattern": "Quieter after block 1 only", "count": int((q.block_1 & ~q.block_2).sum())},
        {"pattern": "Quieter after block 2 only", "count": int((~q.block_1 & q.block_2).sum())},
        {"pattern": "Quieter after neither block", "count": int((~q.block_1 & ~q.block_2).sum())},
    ])

    pre = long[long.survey_stage == "pre_experiment_context"]
    sessions = long.drop_duplicates("session_id")
    def pre_count(item, values):
        s = pre[pre.item_id == item].raw_response.astype(str)
        return int(s.isin(values).sum())
    cohort = pd.DataFrame([
        {"characteristic": "Sessions (one per participant)", "count": sessions.session_id.nunique()},
        *[{"characteristic": f"Lighting condition: {c}", "count": int(n)} for c, n in sessions.light_condition.value_counts().sort_index().items()],
        *[{"characteristic": f"Time-of-day stratum {t}", "count": int(n)} for t, n in sessions.time_cluster.value_counts().sort_index().items()],
        {"characteristic": "Age 18-30", "count": pre_count("pre_experiment_age_group", ["18 to 25", "26 to 30"])},
        {"characteristic": "Age above 30", "count": pre_count("pre_experiment_age_group", ["31 to 35", "36 to 40", "Above 40"])},
        {"characteristic": "Reported a visual impairment (screening item)", "count": pre_count("pre_experiment_visual_impairment", ["Yes"])},
        {"characteristic": "Reported a hearing impairment", "count": pre_count("pre_experiment_hearing_impairment", ["Yes"])},
        {"characteristic": "Reported a neurological condition", "count": pre_count("pre_experiment_neurological_condition", ["Yes"])},
        {"characteristic": "Reported medication that may affect mood or cognition", "count": pre_count("pre_experiment_mood_cognition_medication", ["Yes"])},
    ])

    timeline = pd.read_csv(args.outputs / "matrices/timeline/timeline_summary_matrix.csv")
    intervals = {
        "Entry survey to post-task survey 1 (acclimation, baseline, block 1, survey 1)": timeline.baseline_to_post_task1_observed_min,
        "Post-task survey 1 to post-task survey 2 (block 2, survey 2)": timeline.post_task1_to_post_task2_observed_min,
        "Entry survey to post-task survey 2": timeline.baseline_to_post_task1_observed_min + timeline.post_task1_to_post_task2_observed_min,
    }
    session_intervals = pd.DataFrame([{"interval": k, "n": int(v.notna().sum()), "mean_min": v.mean(), "median_min": v.median(),
                                       "min_min": v.min(), "max_min": v.max()} for k, v in intervals.items()])

    args.outdir.mkdir(parents=True, exist_ok=True)
    session_intervals.to_csv(args.outdir / "session_intervals.csv", index=False, float_format="%.2f")
    pd.DataFrame(summary).to_csv(args.outdir / "block_summary.csv", index=False, float_format="%.4f")
    paired = pd.DataFrame(paired)
    # Holm adjustment across the seven rating outcomes (exploratory family).
    order = paired.wilcoxon_p.sort_values().index
    m = len(order)
    holm = (paired.wilcoxon_p[order] * np.arange(m, 0, -1)).cummax().clip(upper=1)
    paired["wilcoxon_p_holm"] = holm.reindex(paired.index)
    pcols = ["wilcoxon_p", "wilcoxon_p_holm"]
    paired = paired.round(4).assign(**{c: paired[c].round(6) for c in pcols})
    paired.to_csv(args.outdir / "paired_differences.csv", index=False)
    pd.DataFrame(counts).to_csv(args.outdir / "acoustic_counts.csv", index=False, float_format="%.1f")
    transitions.to_csv(args.outdir / "quieter_preference_transitions.csv", index=False)
    cohort.to_csv(args.outdir / "cohort_summary.csv", index=False)
    print(paired[["outcome", "n_pairs", "mean_block_1", "mean_block_2", "mean_difference", "ci95_low", "ci95_high", "d_z", "wilcoxon_p"]].round(3).to_string(index=False))
    print(transitions.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
