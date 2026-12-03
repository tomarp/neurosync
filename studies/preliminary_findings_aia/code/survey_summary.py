#!/usr/bin/env python3
"""Descriptive summary of the post-task surveys, per task block.

Block 1 is the survey after the verbal-semantic task (10 Hz) and block 2 the
survey after the visuospatial task (40 Hz). For every survey item the script
reports n, mean, SD, median and the response distribution. These are the
preliminary findings presented at the AIA conference.

Outputs (in --outdir):
  post_task_item_summary.csv      one row per item and block
  post_task_response_counts.csv   one row per item, block and response option
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BLOCKS = {"post_task1": "block_1", "post_task2": "block_2"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", type=Path, required=True, help="Work cache with matrices/surveys/survey_item_long.csv.")
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()

    items = pd.read_csv(args.outputs / "matrices/surveys/survey_item_long.csv")
    items = items[items.survey_stage.isin(BLOCKS)].assign(block=lambda d: d.survey_stage.map(BLOCKS))

    keys = ["item_id", "item_label", "domain", "response_type", "block"]
    summary = (items.groupby(keys, dropna=False).numeric_value
               .agg(n="count", mean="mean", sd="std", median="median").reset_index()
               .sort_values(["domain", "item_id", "block"]))
    counts = (items.groupby(["item_id", "block", "raw_response"], dropna=False).size()
              .rename("n").reset_index().sort_values(["item_id", "block", "raw_response"]))

    args.outdir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.outdir / "post_task_item_summary.csv", index=False)
    counts.to_csv(args.outdir / "post_task_response_counts.csv", index=False)
    print(f"Summarized {summary.item_id.nunique()} items for {items.session_id.nunique()} sessions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
