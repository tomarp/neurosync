#!/usr/bin/env python3
"""Run the AIA conference paper's analysis (experiment design and preliminary findings).

Full chain: data/dataset -> shared survey processing (into data/processed)
            -> descriptive summary of the post-task surveys per task block.

Examples (from the repository root):

    python studies/preliminary_findings_aia/run_analysis.py --list
    python studies/preliminary_findings_aia/run_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parents[1] / "code"))

from workflow import Out, Step, study_main  # noqa: E402

STEPS: list[Step] = [
    Step("survey_summary", "n, mean, SD, median and response counts of every post-task survey item, per task block",
         STUDY / "code/survey_summary.py",
         [Out("aia/post_task_item_summary.csv", "results"), Out("aia/post_task_response_counts.csv", "results")],
         "results/post_task_item_summary.csv",
         lambda c: ["--outdir", str(c.cache / "aia")]),
]

PROCESSING = ["session_metadata", "protocol_timeline", "surveys"]


def main() -> int:
    return study_main(STUDY, STEPS, PROCESSING, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
