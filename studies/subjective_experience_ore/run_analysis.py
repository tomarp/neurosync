#!/usr/bin/env python3
"""Run the ORE brief report's analyses (subjective task experience and acoustic appraisal).

Full chain: data/dataset -> shared survey processing (into data/processed)
            -> block comparison, check of the conference values, figures.

Examples (from the repository root):

    python studies/subjective_experience_ore/run_analysis.py --list
    python studies/subjective_experience_ore/run_analysis.py
    python studies/subjective_experience_ore/run_analysis.py --step block_comparison
"""

from __future__ import annotations

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parents[1] / "code"))

from workflow import Out, Step, study_main  # noqa: E402

CODE = STUDY / "code"

STEPS: list[Step] = [
    Step("block_comparison",
         "Survey outcomes after block 1 and block 2: summaries, paired differences, acoustic counts, preference transitions",
         CODE / "block_comparison.py",
         [Out("ore/block_summary.csv", "results"), Out("ore/paired_differences.csv", "results"),
          Out("ore/acoustic_counts.csv", "results"), Out("ore/quieter_preference_transitions.csv", "results"),
          Out("ore/cohort_summary.csv", "results"), Out("ore/session_intervals.csv", "results")],
         "results/paired_differences.csv",
         lambda c: ["--outdir", str(c.cache / "ore")]),
    Step("verify_against_dataset",
         "Check the values reported at the AIA conference against the dataset",
         CODE / "verify_against_dataset.py",
         [Out("ore/aggregates_from_dataset.csv", "results"),
          Out("ore/reported_vs_dataset_verification.csv", "results")],
         "results/reported_vs_dataset_verification.csv",
         lambda c: ["--reported", str(c.extra["study"] / "results/reported_aggregates.csv"),
                    "--outdir", str(c.cache / "ore")]),
    # The figure scripts read the study's results/ and write its figures/ directly.
    Step("figure_protocol", "Figure 1: study design and session sequence", CODE / "generate_protocol.py", [],
         "figures/figure1.pdf", passes_outputs_arg=False),
    Step("figure_results", "Figure 2: post-task outcomes by block", CODE / "generate_figure.py", [],
         "figures/figure2.pdf", passes_outputs_arg=False),
]

# Shared processing this study needs: surveys, which depend on session metadata and the protocol timeline.
PROCESSING = ["session_metadata", "protocol_timeline", "surveys"]


def main() -> int:
    return study_main(STUDY, STEPS, PROCESSING, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
