#!/usr/bin/env python3
"""Session-level completeness and provenance of the 40-session cohort.

Recomputes the methods paper's completeness table from the dataset metadata
and the processed EEG quality checks, and records the manuscript's printed
value beside each computed one.

Output (in --outdir): session_completeness.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Values as printed in the manuscript (submission 2026-10-16), for comparison.
MANUSCRIPT = {
    "participant_sessions": "40/40",
    "collection_window_days": "not printed as days; manuscript gives the first and last date",
    "lighting_allocation": "20 red / 20 blue",
    "time_of_day_strata": "10 per stratum; red 6/4/6/4, blue 4/6/4/6 (t1-t4)",
    "survey_records": "40/40 at three stages",
    "peripheral_physiology": "40/40 for expected streams",
    "participant_videos": "40/40",
    "eeg_record_retained": "39/40",
    "eeg_without_valid_task_epochs": "P01_red_t4 (unavailable/invalid), P03_red_t1 (incomplete)",
    "protocol_phases": "8 phases per session",
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", type=Path, required=True, help="Work cache with the processed EEG QC and timeline.")
    p.add_argument("--dataset", type=Path, required=True, help="data/dataset")
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()

    idx = pd.read_csv(args.dataset / "metadata/session_index.csv")
    timeline = pd.read_csv(args.outputs / "matrices/timeline/timeline_phase_matrix.csv")
    eeg = pd.read_csv(args.outputs / "qc/eeg/eeg_phase_coverage.csv")
    n = len(idx)

    def frac(col: str) -> str:
        return f"{int(idx[col].sum())}/{n}"

    strata = idx.groupby(["light_condition", "time_cluster_code"]).size().unstack(fill_value=0)
    per_stratum = idx.time_cluster_code.value_counts().sort_index()
    starts = pd.to_datetime(idx.session_start_local, utc=True)
    task = eeg[eeg.phase_type == "task"].groupby("session_id").n_epochs_valid.sum()
    no_task_eeg = sorted(task[task == 0].index)
    phases = timeline.groupby("session_id").phase_order.nunique()

    rows = {
        "participant_sessions": f"{n}/{n}",
        "collection_window_days": f"{(starts.max().normalize() - starts.min().normalize()).days + 1}",
        "lighting_allocation": " / ".join(f"{v} {k}" for k, v in idx.light_condition.value_counts().items()),
        "time_of_day_strata": (f"{'/'.join(map(str, per_stratum.values))} per stratum; "
                               + ", ".join(f"{c} {'/'.join(map(str, strata.loc[c].values))}" for c in strata.index)),
        "survey_records": " ; ".join(frac(c) for c in ["has_survey_baseline", "has_survey_post_task1", "has_survey_post_task2"]),
        "peripheral_physiology": " ; ".join(f"{c[4:]} {frac(c)}" for c in ["has_acc", "has_bvp", "has_eda", "has_temp"]),
        "participant_videos": frac("has_video"),
        "eeg_record_retained": frac("has_eeg"),
        "eeg_without_valid_task_epochs": ", ".join(no_task_eeg),
        "protocol_phases": f"{phases.min()}-{phases.max()} phases per session",
    }
    out = pd.DataFrame({"metric": list(rows), "computed_from_dataset": list(rows.values()),
                        "manuscript": [MANUSCRIPT[k] for k in rows]})
    args.outdir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.outdir / "session_completeness.csv", index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
