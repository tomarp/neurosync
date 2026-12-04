#!/usr/bin/env python3
"""Run the beat-entrainment study: EEG response at the binaural-beat frequencies (pre-registered).

Full chain: data/dataset (raw EEG and the reconstructed protocol timeline)
            -> narrowband spectra and SNR per session, phase and channel (row level, study data/)
            -> confirmatory and secondary tests (aggregate, results/).
The analysis plan is preregistration.md; do not run the spectra step before it is registered.

Examples (from the repository root):

    python studies/beat_entrainment_psyp/run_analysis.py --list
    python studies/beat_entrainment_psyp/run_analysis.py --step data_quality
    python studies/beat_entrainment_psyp/run_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parents[1] / "code"))

from workflow import Out, Step, study_main  # noqa: E402

CODE = STUDY / "code"

STEPS: list[Step] = [
    Step("data_quality",
         "Clean 10 s EEG segments per phase and channel (no spectra; safe before registration)",
         CODE / "beat_spectra.py",
         [Out("beat/out/data_quality.csv", "results")],
         "results/data_quality.csv",
         lambda c: ["--dataset", str(c.dataset), "--rowdir", str(c.cache / "beat/rows"),
                    "--outdir", str(c.cache / "beat/out"), "--inventory-only"],
         passes_outputs_arg=False),
    Step("spectra",
         "Narrowband spectra and SNR at the beat, control and carrier-alias frequencies",
         CODE / "beat_spectra.py",
         [Out("beat/rows/beat_snr_rows.csv", "data"), Out("beat/rows/beat_spectra.npz", "data"),
          Out("beat/out/data_quality.csv", "results")],
         "data/beat_snr_rows.csv",
         lambda c: ["--dataset", str(c.dataset), "--rowdir", str(c.cache / "beat/rows"),
                    "--outdir", str(c.cache / "beat/out")],
         passes_outputs_arg=False),
    Step("statistics",
         "H1 (40 Hz) and H2 (10 Hz), equivalence tests, secondary, robustness and exploratory analyses",
         CODE / "beat_statistics.py",
         [Out(f"beat/stats/{n}", "results") for n in
          ["primary_tests.csv", "secondary_tests.csv", "robustness_models.csv", "frequency_null.csv",
           "artefact_check.csv", "moderators.csv", "snr_summary.csv"]],
         "results/primary_tests.csv",
         lambda c: ["--rowdir", str(c.extra["study"] / "data"), "--outdir", str(c.cache / "beat/stats")],
         passes_outputs_arg=False),
]

# Reads the curated dataset directly; no shared processing step is needed.
PROCESSING: list[str] = []


def main() -> int:
    return study_main(STUDY, STEPS, PROCESSING, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
