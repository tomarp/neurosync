#!/usr/bin/env python3
"""Run the ORE brief report's analyses (subjective task experience and acoustic appraisal).

Full chain: data/dataset -> shared survey processing (into data/processed)
            -> verification against the dataset, derived quantities, figures and tests.

Examples (from the repository root):

    python studies/subjective_experience_ore/run_analysis.py --list
    python studies/subjective_experience_ore/run_analysis.py
    python studies/subjective_experience_ore/run_analysis.py --step verify_against_dataset
"""

from __future__ import annotations

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parents[1] / "code"))

from workflow import Out, Step, study_main  # noqa: E402

CODE = STUDY / "code"

STEPS: list[Step] = [
    Step("verify_against_dataset",
         "Recompute every reported aggregate from the dataset and compare it with the reported value",
         CODE / "verify_against_dataset.py",
         [Out("ore/aggregates_from_dataset.csv", "results"),
          Out("ore/reported_vs_dataset_verification.csv", "results")],
         "results/reported_vs_dataset_verification.csv",
         lambda c: ["--reported", str(c.extra["study"] / "results/reported_aggregates.csv"),
                    "--outdir", str(c.cache / "ore")]),
    # The following scripts read and write the study folder directly.
    Step("derived_quantities", "Block changes and preference bounds from the reported aggregates",
         CODE / "analyze_aggregates.py", [], "results/preference_bounds.csv", passes_outputs_arg=False),
    Step("figure_results", "Figure 2: reported means and counts", CODE / "generate_figure.py", [],
         "figures/figure2.pdf", passes_outputs_arg=False),
    Step("figure_protocol", "Figure 1: protocol schematic", CODE / "generate_protocol.py", [],
         "figures/figure1.pdf", passes_outputs_arg=False),
    Step("tests", "Unit tests of the derived quantities", CODE / "test_aggregates.py", [],
         "results/preference_bounds.csv", passes_outputs_arg=False),
]

# Shared processing this study needs: surveys, which depend on session metadata and the protocol timeline.
PROCESSING = ["session_metadata", "protocol_timeline", "surveys"]


def main() -> int:
    return study_main(STUDY, STEPS, PROCESSING, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
