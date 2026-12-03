#!/usr/bin/env python3
"""Recompute the brief report's survey aggregates from the dataset and compare.

The report's aggregates (results/reported_aggregates.csv) were transcribed from
the AIA conference paper. This script recomputes each one from the processed
survey items (data/processed/surveys/matrices/survey_item_long.csv). Block 1 is
the post-task-1 survey and block 2 the post-task-2 survey.

For a mean that does not match the item it is attributed to, the script also
reports which survey item, if any, reproduces the reported values. That helps
resolve item-identity questions.

Outputs (in --outdir):
  aggregates_from_dataset.csv          every outcome computed from the dataset
  reported_vs_dataset_verification.csv reported value, recomputed value, match, best-matching item
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# outcome -> (survey item, statistic, threshold rule for counts)
OUTCOMES = {
    "Engagement": ("task_engagement", "mean", None),
    "Focus": ("task_focus", "mean", None),
    "Overall relaxation/alertness": ("overall_relaxation_alertness", "mean", None),
    "Task difficulty": ("last_task_difficulty", "mean", None),
    "Room acoustics": ("acoustic_assessment", "mean", None),
    "Acoustic satisfaction": ("acoustic_satisfaction", "mean", None),
    "Noisy / very noisy": ("acoustic_assessment", "count", lambda v: v <= 2),           # 1 very noisy, 2 noisy
    "Dissatisfied / strongly dissatisfied": ("acoustic_satisfaction", "count", lambda v: v <= 2),  # 1-2 dissatisfied
    "Prefer quieter conditions": ("acoustic_preference", "count", lambda v: v == 1),    # +1 = quieter
}
BLOCKS = {"block_1": "post_task1", "block_2": "post_task2"}


def value(items: pd.DataFrame, item: str, stage: str, stat: str, rule) -> tuple[float, int]:
    v = items[(items.item_id == item) & (items.survey_stage == stage)].numeric_value.dropna()
    if stat == "mean":
        return float(v.mean()), int(v.size)
    return float(rule(v).sum()), int(v.size)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", type=Path, required=True, help="Work cache with matrices/surveys/survey_item_long.csv.")
    p.add_argument("--reported", type=Path, required=True, help="results/reported_aggregates.csv")
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()

    items = pd.read_csv(args.outputs / "matrices/surveys/survey_item_long.csv")
    items = items[items.survey_stage.isin(BLOCKS.values())]
    reported = pd.read_csv(args.reported).set_index("outcome")
    means = items.groupby(["item_id", "survey_stage"]).numeric_value.mean().unstack()

    computed, checks = [], []
    for outcome, (item, stat, rule) in OUTCOMES.items():
        for block, stage in BLOCKS.items():
            val, n = value(items, item, stage, stat, rule)
            computed.append({"outcome": outcome, "survey_item": item, "block": block, "statistic": stat,
                             "value": val, "n_responses": n})
            rep = float(reported.loc[outcome, block])
            shown = round(val, 2) if stat == "mean" else val
            checks.append({"outcome": outcome, "block": block, "reported": rep, "attributed_item": item,
                           "dataset_value": val, "dataset_rounded": shown, "match": shown == rep})

    check = pd.DataFrame(checks)
    # For mean outcomes that do not match, find the item whose means reproduce both blocks.
    best = {}
    for outcome, g in check.groupby("outcome", sort=False):
        if g.match.all() or OUTCOMES[outcome][1] != "mean":
            continue
        rep = g.set_index("block").reported
        hits = [i for i in means.index
                if all(round(float(means.loc[i, BLOCKS[b]]), 2) == rep[b] for b in BLOCKS)]
        best[outcome] = "; ".join(hits) if hits else "no single item reproduces the reported values"
    check["item_reproducing_reported_values"] = check.outcome.map(best).fillna("")

    args.outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(computed).to_csv(args.outdir / "aggregates_from_dataset.csv", index=False)
    check.to_csv(args.outdir / "reported_vs_dataset_verification.csv", index=False)
    n_ok = int(check.match.sum())
    print(f"{n_ok}/{len(check)} reported values reproduced from the dataset.")
    for outcome, item in best.items():
        print(f"  {outcome}: reported values match item '{item}', not '{OUTCOMES[outcome][0]}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
