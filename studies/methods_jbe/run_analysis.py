#!/usr/bin/env python3
"""Run the methods paper's analyses (protocol-to-data architecture, Journal of Building Engineering).

Full chain: data/dataset -> shared processing of the inventory, metadata, timeline and EEG
            (into data/processed) -> session completeness table and schematic figures.

Examples (from the repository root):

    python studies/methods_jbe/run_analysis.py --list
    python studies/methods_jbe/run_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parents[1] / "code"))

from workflow import Out, Step, study_main  # noqa: E402

STEPS: list[Step] = [
    Step("session_completeness", "Completeness and provenance of the 40 sessions (the paper's completeness table)",
         STUDY / "code/session_completeness.py",
         [Out("jbe/session_completeness.csv", "results")],
         "results/session_completeness.csv",
         lambda c: ["--dataset", str(c.dataset), "--outdir", str(c.cache / "jbe")]),
    Step("figures", "Figures 1-3: session flow, system overview, traceability summary (schematic; no data)",
         STUDY / "code/make_figures.py",
         [Out("jbe_figures", "figures/generated")],
         "figures/generated/neurosync_session_flow.svg",
         passes_outputs_arg=False, workdir="jbe_figures"),
]

PROCESSING = ["raw_inventory", "session_metadata", "protocol_timeline", "eeg"]


def main() -> int:
    return study_main(STUDY, STEPS, PROCESSING, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
