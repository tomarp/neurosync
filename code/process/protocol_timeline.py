#!/usr/bin/env python3
"""
NEUROSYNC processing step protocol_timeline: timeline phase matrix and validation

Purpose
-------
Build the NEUROSYNC 8-phase timeline backbone from per-session
metadata/timeline_anchors.csv files and the validated metadata matrix.

This script creates one row per:

    session × canonical protocol phase

Expected output:

    40 sessions × 8 phases = 320 timeline rows

Scientific rule
---------------
This script reconstructs a protocol-constrained phase model from available
timestamp anchors. It does NOT claim hardware-level synchronization.

Inputs
------
1. outputs/matrices/metadata/session_metadata_matrix.csv
2. dataset/sessions/<session_id>/metadata/timeline_anchors.csv

Outputs
-------
1. outputs/matrices/timeline/timeline_phase_matrix.csv
2. outputs/matrices/timeline/timeline_summary_matrix.csv
3. outputs/qc/timeline/timeline_qc_matrix.csv
4. outputs/validation/timeline_validation_report.json
5. outputs/figures_svg/timeline/fig_timeline_phase_durations_by_session.svg
6. outputs/figures_svg/timeline/fig_timeline_deviation_from_protocol.svg
7. outputs/report_fragments/timeline_fragment.html
8. appends outputs/logs/warnings.csv
9. updates outputs/logs/pipeline_run_manifest.json

Run
---
Usually run as a pipeline step: python code/run_pipeline.py --step protocol_timeline
Direct call (here `outputs` is a working folder):
python code/process/protocol_timeline.py --sessions data/dataset/sessions --outputs outputs
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


LOCAL_TIMEZONE = "Europe/Rome"

VALID_LIGHT_CONDITIONS = {"red", "blue"}
VALID_TIME_CLUSTERS = {"t1", "t2", "t3", "t4"}
VALID_PHASE_TYPES = {
    "start",
    "survey",
    "acclimation",
    "baseline",
    "task",
    "survey_close",
}
VALID_QC_FLAGS = {
    "pass",
    "warning",
    "corrected",
    "low_confidence",
    "exclude_from_specific_analysis",
    "fail",
}


# Canonical protocol model used in the study.
# Durations are in minutes.
PHASE_MODEL = [
    {
        "phase_order": 1,
        "phase_name": "start_welcome_and_instructions",
        "phase_type": "start",
        "protocol_duration_min": 4.000,
    },
    {
        "phase_order": 2,
        "phase_name": "baseline_survey_response",
        "phase_type": "survey",
        "protocol_duration_min": 5.000,
    },
    {
        "phase_order": 3,
        "phase_name": "acclimation",
        "phase_type": "acclimation",
        "protocol_duration_min": 3.000,
    },
    {
        "phase_order": 4,
        "phase_name": "eyes_open_resting_baseline",
        "phase_type": "baseline",
        "protocol_duration_min": 5.000,
    },
    {
        "phase_order": 5,
        "phase_name": "task1_verbal_semantic_10hz",
        "phase_type": "task",
        "protocol_duration_min": 11.167,
    },
    {
        "phase_order": 6,
        "phase_name": "post_task1_survey_response",
        "phase_type": "survey",
        "protocol_duration_min": 4.000,
    },
    {
        "phase_order": 7,
        "phase_name": "task2_visuospatial_40hz",
        "phase_type": "task",
        "protocol_duration_min": 11.167,
    },
    {
        "phase_order": 8,
        "phase_name": "post_task2_survey_response_and_session_close",
        "phase_type": "survey_close",
        "protocol_duration_min": 4.000,
    },
]


ANCHOR_ALIASES = {
    "session_start": [
        "session_start",
        "session_start_utc",
        "start",
        "start_utc",
        "recording_start",
        "experiment_start",
    ],
    "baseline_survey_submission": [
        "baseline_survey_submission",
        "baseline_submission",
        "baseline_survey",
        "baseline_google_forms",
        "baseline_form",
    ],
    "post_task1_survey_submission": [
        "post_task1_survey_submission",
        "post_task1_submission",
        "post_task_1_survey_submission",
        "post_task_1_submission",
        "posttask1",
        "post_task1",
        "survey_post_task1",
    ],
    "post_task2_survey_submission": [
        "post_task2_survey_submission",
        "post_task2_submission",
        "post_task_2_survey_submission",
        "post_task_2_submission",
        "posttask2",
        "post_task2",
        "survey_post_task2",
        "session_end",
        "end",
    ],
}


@dataclass
class WarningRow:
    timestamp_utc: str
    level: str
    category: str
    session_id: str | None
    file_path: str | None
    message: str


@dataclass
class TimelinePhaseRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    timezone: str

    phase_order: int
    phase_name: str
    phase_type: str

    start_time_local: str
    end_time_local: str
    duration_min: float
    protocol_duration_min: float
    deviation_from_protocol_min: float

    timing_model: str
    start_anchor: str
    end_anchor: str
    qc_flag: str
    note: str


@dataclass
class TimelineSummaryRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    timezone: str

    timeline_start_local: str | None
    baseline_survey_submission_local: str | None
    post_task1_survey_submission_local: str | None
    post_task2_survey_submission_local: str | None
    timeline_end_local: str | None

    session_start_anchor_status: str
    baseline_anchor_status: str
    post_task1_anchor_status: str
    post_task2_anchor_status: str

    baseline_to_post_task1_observed_min: float | None
    baseline_to_post_task1_protocol_min: float
    baseline_to_post_task1_scale_factor: float | None

    post_task1_to_post_task2_observed_min: float | None
    post_task1_to_post_task2_protocol_min: float
    post_task1_to_post_task2_scale_factor: float | None

    total_timeline_duration_min: float | None
    min_phase_duration_min: float | None
    max_abs_deviation_from_protocol_min: float | None
    overlap_count: int
    missing_anchor_count: int

    alignment_status: str
    qc_flag: str
    notes: str


@dataclass
class TimelineQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str

    has_timeline_anchors_file: bool
    timeline_anchors_readable: bool
    n_anchor_rows: int
    anchor_codes_detected: str

    has_session_start_anchor: bool
    has_baseline_anchor: bool
    has_post_task1_anchor: bool
    has_post_task2_anchor: bool

    n_phase_rows: int
    has_8_phases: bool
    phase_order_complete: bool
    has_negative_or_zero_duration: bool
    overlap_count: int
    timezone_is_europe_rome: bool

    qc_flag: str
    qc_reason: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for sub in [
        "matrices/timeline",
        "qc/timeline",
        "validation",
        "figures_svg/timeline",
        "report_fragments",
        "logs",
    ]:
        (outputs / sub).mkdir(parents=True, exist_ok=True)


def write_csv_dataclass(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(asdict(rows[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def append_warnings(outputs: Path, warnings: list[WarningRow]) -> None:
    path = outputs / "logs" / "warnings.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(asdict(WarningRow("", "", "", None, None, "")).keys())
    existing = path.exists() and path.stat().st_size > 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not existing:
            writer.writeheader()
        for row in warnings:
            writer.writerow(asdict(row))


def parse_timestamp_to_local(value: Any) -> pd.Timestamp | None:
    """
    Parse timestamps safely and return timezone-aware Europe/Rome timestamps.

    Rules:
    - If timestamp contains timezone information, preserve instant and convert to Europe/Rome.
    - If timestamp is naive, localize as Europe/Rome.
    - If parsing fails, return None.
    """
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()
    if not text:
        return None

    try:
        ts = pd.to_datetime(text, errors="coerce")
    except Exception:
        return None

    if pd.isna(ts):
        return None

    ts = pd.Timestamp(ts)

    if ts.tzinfo is None:
        try:
            ts = ts.tz_localize(LOCAL_TIMEZONE)
        except Exception:
            return None
    else:
        ts = ts.tz_convert(LOCAL_TIMEZONE)

    return ts


def format_ts(ts: pd.Timestamp | None) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).isoformat()


def norm_anchor_code(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def canonical_anchor_from_code(anchor_code: str) -> str | None:
    code = norm_anchor_code(anchor_code)

    # Exact match first
    for canonical, aliases in ANCHOR_ALIASES.items():
        if code in aliases:
            return canonical

    # Fuzzy containment second
    if "session" in code and "start" in code:
        return "session_start"

    if "baseline" in code and any(x in code for x in ["survey", "submission", "form"]):
        return "baseline_survey_submission"

    if ("post_task1" in code or "post_task_1" in code or "posttask1" in code) and any(
        x in code for x in ["survey", "submission", "form", "post"]
    ):
        return "post_task1_survey_submission"

    if ("post_task2" in code or "post_task_2" in code or "posttask2" in code) and any(
        x in code for x in ["survey", "submission", "form", "post"]
    ):
        return "post_task2_survey_submission"

    if "session" in code and "end" in code:
        return "post_task2_survey_submission"

    return None


def read_anchor_file(path: Path) -> tuple[pd.DataFrame | None, str]:
    if not path.exists():
        return None, "missing"

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return None, f"read_error: {repr(exc)}"

    required = {"session_id", "participant_id", "light_condition", "anchor_code", "timestamp_value"}
    missing = required.difference(df.columns)
    if missing:
        return df, f"schema_warning_missing_columns: {sorted(missing)}"

    return df, "readable"


def extract_anchors(
    df: pd.DataFrame | None,
    session_id: str,
    anchor_file: Path,
    warnings: list[WarningRow],
) -> dict[str, pd.Timestamp | None]:
    anchors = {
        "session_start": None,
        "baseline_survey_submission": None,
        "post_task1_survey_submission": None,
        "post_task2_survey_submission": None,
    }

    if df is None or df.empty:
        return anchors

    for _, row in df.iterrows():
        raw_code = row.get("anchor_code")
        canonical = canonical_anchor_from_code(raw_code)
        if canonical is None:
            continue

        ts = parse_timestamp_to_local(row.get("timestamp_value"))
        if ts is None:
            warnings.append(
                WarningRow(
                    timestamp_utc=utc_now_iso(),
                    level="warning",
                    category="timeline_anchor_timestamp_unparseable",
                    session_id=session_id,
                    file_path=str(anchor_file),
                    message=f"Could not parse timestamp for anchor_code={raw_code}",
                )
            )
            continue

        existing = anchors.get(canonical)
        if existing is not None and existing != ts:
            warnings.append(
                WarningRow(
                    timestamp_utc=utc_now_iso(),
                    level="warning",
                    category="duplicate_timeline_anchor",
                    session_id=session_id,
                    file_path=str(anchor_file),
                    message=(
                        f"Multiple values detected for {canonical}. "
                        f"Keeping first={existing.isoformat()}, ignoring later={ts.isoformat()}."
                    ),
                )
            )
            continue

        anchors[canonical] = ts

    return anchors


def minutes_between(a: pd.Timestamp | None, b: pd.Timestamp | None) -> float | None:
    if a is None or b is None:
        return None
    return float((b - a).total_seconds() / 60.0)


def sum_protocol_duration(start_order: int, end_order: int) -> float:
    """
    Sum protocol durations for inclusive phase orders.
    """
    return float(
        sum(
            phase["protocol_duration_min"]
            for phase in PHASE_MODEL
            if start_order <= phase["phase_order"] <= end_order
        )
    )


def build_protocol_boundaries(
    anchors: dict[str, pd.Timestamp | None],
) -> tuple[list[pd.Timestamp | None], str, list[str]]:
    """
    Build 9 phase boundaries for 8 phases.

    Boundary index:
    b0 phase 1 start
    b1 phase 1 end / phase 2 start
    ...
    b8 phase 8 end

    Anchor interpretation:
    - session_start anchors phase 1 start.
    - baseline survey submission anchors phase 2 end.
    - post-task-1 survey submission anchors phase 6 end.
    - post-task-2 survey submission anchors phase 8 end.

    When survey anchors are available, intermediate intervals are scaled between
    anchors according to the canonical protocol duration proportions. This
    avoids inventing equal durations when observed session timing differs.

    If an anchor is missing, the script falls back to protocol duration from the
    nearest available anchor and flags the row as low confidence / corrected.
    """
    notes: list[str] = []

    b: list[pd.Timestamp | None] = [None] * 9

    session_start = anchors["session_start"]
    baseline_end = anchors["baseline_survey_submission"]
    post1_end = anchors["post_task1_survey_submission"]
    post2_end = anchors["post_task2_survey_submission"]

    b[0] = session_start
    b[2] = baseline_end
    b[6] = post1_end
    b[8] = post2_end

    # Segment A: phase 1-2 from session_start to baseline survey submission.
    # Protocol duration = 4 + 5 = 9 min.
    if b[0] is not None and b[2] is not None and b[2] > b[0]:
        observed = (b[2] - b[0]).total_seconds() / 60.0
        p1 = PHASE_MODEL[0]["protocol_duration_min"]
        p2 = PHASE_MODEL[1]["protocol_duration_min"]
        scale = observed / (p1 + p2)
        b[1] = b[0] + pd.Timedelta(minutes=p1 * scale)
    elif b[2] is not None:
        b[1] = b[2] - pd.Timedelta(minutes=PHASE_MODEL[1]["protocol_duration_min"])
        b[0] = b[1] - pd.Timedelta(minutes=PHASE_MODEL[0]["protocol_duration_min"])
        notes.append("session_start_missing_or_invalid_reconstructed_from_baseline_anchor")
    elif b[0] is not None:
        b[1] = b[0] + pd.Timedelta(minutes=PHASE_MODEL[0]["protocol_duration_min"])
        b[2] = b[1] + pd.Timedelta(minutes=PHASE_MODEL[1]["protocol_duration_min"])
        notes.append("baseline_anchor_missing_reconstructed_from_session_start")
    else:
        notes.append("session_start_and_baseline_anchor_missing")

    # Segment B: phases 3-6 from baseline survey end to post-task-1 survey end.
    # Protocol duration = phase 3 + 4 + 5 + 6.
    if b[2] is not None and b[6] is not None and b[6] > b[2]:
        observed = (b[6] - b[2]).total_seconds() / 60.0
        protocol = sum_protocol_duration(3, 6)
        scale = observed / protocol

        b[3] = b[2] + pd.Timedelta(minutes=PHASE_MODEL[2]["protocol_duration_min"] * scale)
        b[4] = b[3] + pd.Timedelta(minutes=PHASE_MODEL[3]["protocol_duration_min"] * scale)
        b[5] = b[4] + pd.Timedelta(minutes=PHASE_MODEL[4]["protocol_duration_min"] * scale)
    elif b[2] is not None:
        b[3] = b[2] + pd.Timedelta(minutes=PHASE_MODEL[2]["protocol_duration_min"])
        b[4] = b[3] + pd.Timedelta(minutes=PHASE_MODEL[3]["protocol_duration_min"])
        b[5] = b[4] + pd.Timedelta(minutes=PHASE_MODEL[4]["protocol_duration_min"])
        b[6] = b[5] + pd.Timedelta(minutes=PHASE_MODEL[5]["protocol_duration_min"])
        notes.append("post_task1_anchor_missing_reconstructed_from_baseline_anchor")
    elif b[6] is not None:
        b[5] = b[6] - pd.Timedelta(minutes=PHASE_MODEL[5]["protocol_duration_min"])
        b[4] = b[5] - pd.Timedelta(minutes=PHASE_MODEL[4]["protocol_duration_min"])
        b[3] = b[4] - pd.Timedelta(minutes=PHASE_MODEL[3]["protocol_duration_min"])
        b[2] = b[3] - pd.Timedelta(minutes=PHASE_MODEL[2]["protocol_duration_min"])
        notes.append("baseline_anchor_missing_reconstructed_from_post_task1_anchor")
    else:
        notes.append("baseline_and_post_task1_anchors_missing")

    # Segment C: phases 7-8 from post-task-1 survey end to post-task-2 survey/session end.
    # Protocol duration = phase 7 + 8.
    if b[6] is not None and b[8] is not None and b[8] > b[6]:
        observed = (b[8] - b[6]).total_seconds() / 60.0
        protocol = sum_protocol_duration(7, 8)
        scale = observed / protocol
        b[7] = b[6] + pd.Timedelta(minutes=PHASE_MODEL[6]["protocol_duration_min"] * scale)
    elif b[6] is not None:
        b[7] = b[6] + pd.Timedelta(minutes=PHASE_MODEL[6]["protocol_duration_min"])
        b[8] = b[7] + pd.Timedelta(minutes=PHASE_MODEL[7]["protocol_duration_min"])
        notes.append("post_task2_anchor_missing_reconstructed_from_post_task1_anchor")
    elif b[8] is not None:
        b[7] = b[8] - pd.Timedelta(minutes=PHASE_MODEL[7]["protocol_duration_min"])
        b[6] = b[7] - pd.Timedelta(minutes=PHASE_MODEL[6]["protocol_duration_min"])
        notes.append("post_task1_anchor_missing_reconstructed_from_post_task2_anchor")
    else:
        notes.append("post_task1_and_post_task2_anchors_missing")

    if any(x is None for x in b):
        timing_model = "failed_incomplete_anchor_reconstruction"
    elif notes:
        timing_model = "protocol_reconstructed_with_missing_anchor_fallback"
    else:
        timing_model = "protocol_scaled_between_observed_anchors"

    return b, timing_model, notes


def phase_qc_flag(
    duration_min: float | None,
    protocol_duration_min: float,
    timing_model: str,
    notes: list[str],
) -> tuple[str, str]:
    if duration_min is None or math.isnan(duration_min):
        return "fail", "missing_phase_boundary"

    if duration_min <= 0:
        return "fail", "non_positive_phase_duration"

    abs_dev = abs(duration_min - protocol_duration_min)

    if timing_model == "failed_incomplete_anchor_reconstruction":
        return "fail", "incomplete_anchor_reconstruction"

    if notes:
        return "corrected", ";".join(notes)

    # Observed scaled duration can differ from protocol because real anchors
    # define observed survey/task timing. Large deviations deserve warning.
    if abs_dev > 3.0:
        return "warning", "large_deviation_from_protocol_duration"

    return "pass", "phase_valid"


def count_phase_overlaps(phase_rows: list[TimelinePhaseRow]) -> int:
    if not phase_rows:
        return 0

    rows = sorted(phase_rows, key=lambda r: r.phase_order)
    count = 0

    for prev, curr in zip(rows[:-1], rows[1:]):
        prev_end = pd.Timestamp(prev.end_time_local)
        curr_start = pd.Timestamp(curr.start_time_local)
        if curr_start < prev_end:
            count += 1

    return count


def build_timeline_for_session(
    metadata_row: pd.Series,
    sessions_root: Path,
    warnings: list[WarningRow],
) -> tuple[list[TimelinePhaseRow], TimelineSummaryRow, TimelineQCRow]:
    session_id = str(metadata_row["session_id"])
    participant_id = str(metadata_row["participant_id"])
    light_condition = str(metadata_row["light_condition"]).lower()
    time_cluster = str(metadata_row["time_cluster"]).lower()

    anchor_path = sessions_root / session_id / "metadata" / "timeline_anchors.csv"
    anchor_df, anchor_status = read_anchor_file(anchor_path)

    has_anchor_file = anchor_path.exists()
    anchor_readable = anchor_status == "readable"
    n_anchor_rows = 0 if anchor_df is None else int(len(anchor_df))

    if has_anchor_file and not anchor_readable:
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="timeline_anchor_file_schema_or_read_warning",
                session_id=session_id,
                file_path=str(anchor_path),
                message=anchor_status,
            )
        )

    anchors = extract_anchors(
        df=anchor_df,
        session_id=session_id,
        anchor_file=anchor_path,
        warnings=warnings,
    )

    if anchor_df is not None and "anchor_code" in anchor_df.columns:
        anchor_codes_detected = ";".join(sorted(anchor_df["anchor_code"].dropna().astype(str).unique()))
    else:
        anchor_codes_detected = ""

    boundaries, timing_model, reconstruction_notes = build_protocol_boundaries(anchors)

    phase_rows: list[TimelinePhaseRow] = []

    for idx, phase in enumerate(PHASE_MODEL):
        start = boundaries[idx]
        end = boundaries[idx + 1]

        if start is None or end is None:
            duration_min = float("nan")
            deviation = float("nan")
            start_str = ""
            end_str = ""
        else:
            duration_min = float((end - start).total_seconds() / 60.0)
            deviation = float(duration_min - phase["protocol_duration_min"])
            start_str = format_ts(start) or ""
            end_str = format_ts(end) or ""

        qc_flag, note = phase_qc_flag(
            duration_min=duration_min,
            protocol_duration_min=phase["protocol_duration_min"],
            timing_model=timing_model,
            notes=reconstruction_notes,
        )

        start_anchor = "session_start" if phase["phase_order"] == 1 else "derived_from_previous_phase"
        if phase["phase_order"] == 3:
            start_anchor = "baseline_survey_submission"
        if phase["phase_order"] == 7:
            start_anchor = "post_task1_survey_submission"

        end_anchor = "derived_from_protocol_model"
        if phase["phase_order"] == 2:
            end_anchor = "baseline_survey_submission"
        elif phase["phase_order"] == 6:
            end_anchor = "post_task1_survey_submission"
        elif phase["phase_order"] == 8:
            end_anchor = "post_task2_survey_submission"

        phase_rows.append(
            TimelinePhaseRow(
                session_id=session_id,
                participant_id=participant_id,
                light_condition=light_condition,
                time_cluster=time_cluster,
                timezone=LOCAL_TIMEZONE,

                phase_order=int(phase["phase_order"]),
                phase_name=str(phase["phase_name"]),
                phase_type=str(phase["phase_type"]),

                start_time_local=start_str,
                end_time_local=end_str,
                duration_min=round(duration_min, 6) if not math.isnan(duration_min) else float("nan"),
                protocol_duration_min=float(phase["protocol_duration_min"]),
                deviation_from_protocol_min=round(deviation, 6) if not math.isnan(deviation) else float("nan"),

                timing_model=timing_model,
                start_anchor=start_anchor,
                end_anchor=end_anchor,
                qc_flag=qc_flag,
                note=note,
            )
        )

    overlap_count = count_phase_overlaps(phase_rows)

    durations = [
        row.duration_min
        for row in phase_rows
        if isinstance(row.duration_min, float) and not math.isnan(row.duration_min)
    ]

    max_abs_dev = (
        max(abs(row.deviation_from_protocol_min) for row in phase_rows if not math.isnan(row.deviation_from_protocol_min))
        if durations
        else None
    )

    missing_anchor_count = sum(v is None for v in anchors.values())

    baseline_to_post1_obs = minutes_between(
        anchors["baseline_survey_submission"],
        anchors["post_task1_survey_submission"],
    )
    post1_to_post2_obs = minutes_between(
        anchors["post_task1_survey_submission"],
        anchors["post_task2_survey_submission"],
    )

    baseline_to_post1_protocol = sum_protocol_duration(3, 6)
    post1_to_post2_protocol = sum_protocol_duration(7, 8)

    baseline_to_post1_scale = (
        baseline_to_post1_obs / baseline_to_post1_protocol
        if baseline_to_post1_obs is not None and baseline_to_post1_protocol > 0
        else None
    )

    post1_to_post2_scale = (
        post1_to_post2_obs / post1_to_post2_protocol
        if post1_to_post2_obs is not None and post1_to_post2_protocol > 0
        else None
    )

    timeline_start = boundaries[0]
    timeline_end = boundaries[8]
    total_duration = minutes_between(timeline_start, timeline_end)

    has_8_phases = len(phase_rows) == 8
    phase_order_complete = sorted(row.phase_order for row in phase_rows) == list(range(1, 9))
    has_non_positive_duration = any(
        pd.isna(row.duration_min) or row.duration_min <= 0
        for row in phase_rows
    )

    if not has_anchor_file:
        qc_flag = "fail"
        qc_reason = "missing_timeline_anchors_file"
    elif not anchor_readable:
        qc_flag = "fail"
        qc_reason = "timeline_anchor_file_unreadable_or_schema_invalid"
    elif missing_anchor_count > 0:
        qc_flag = "corrected"
        qc_reason = "one_or_more_anchors_missing_reconstructed"
    elif has_non_positive_duration:
        qc_flag = "fail"
        qc_reason = "non_positive_phase_duration"
    elif overlap_count > 0:
        qc_flag = "fail"
        qc_reason = "phase_overlap_detected"
    elif any(row.qc_flag == "warning" for row in phase_rows):
        qc_flag = "warning"
        qc_reason = "large_phase_duration_deviation"
    else:
        qc_flag = "pass"
        qc_reason = "timeline_valid"

    if qc_flag == "fail":
        alignment_status = "fail"
    elif qc_flag in {"corrected", "warning"}:
        alignment_status = "usable_with_documented_caution"
    else:
        alignment_status = "valid"

    summary = TimelineSummaryRow(
        session_id=session_id,
        participant_id=participant_id,
        light_condition=light_condition,
        time_cluster=time_cluster,
        timezone=LOCAL_TIMEZONE,

        timeline_start_local=format_ts(timeline_start),
        baseline_survey_submission_local=format_ts(anchors["baseline_survey_submission"]),
        post_task1_survey_submission_local=format_ts(anchors["post_task1_survey_submission"]),
        post_task2_survey_submission_local=format_ts(anchors["post_task2_survey_submission"]),
        timeline_end_local=format_ts(timeline_end),

        session_start_anchor_status="present" if anchors["session_start"] is not None else "missing_reconstructed",
        baseline_anchor_status="present" if anchors["baseline_survey_submission"] is not None else "missing_reconstructed",
        post_task1_anchor_status="present" if anchors["post_task1_survey_submission"] is not None else "missing_reconstructed",
        post_task2_anchor_status="present" if anchors["post_task2_survey_submission"] is not None else "missing_reconstructed",

        baseline_to_post_task1_observed_min=round(baseline_to_post1_obs, 6) if baseline_to_post1_obs is not None else None,
        baseline_to_post_task1_protocol_min=baseline_to_post1_protocol,
        baseline_to_post_task1_scale_factor=round(baseline_to_post1_scale, 6) if baseline_to_post1_scale is not None else None,

        post_task1_to_post_task2_observed_min=round(post1_to_post2_obs, 6) if post1_to_post2_obs is not None else None,
        post_task1_to_post_task2_protocol_min=post1_to_post2_protocol,
        post_task1_to_post_task2_scale_factor=round(post1_to_post2_scale, 6) if post1_to_post2_scale is not None else None,

        total_timeline_duration_min=round(total_duration, 6) if total_duration is not None else None,
        min_phase_duration_min=round(min(durations), 6) if durations else None,
        max_abs_deviation_from_protocol_min=round(max_abs_dev, 6) if max_abs_dev is not None else None,
        overlap_count=overlap_count,
        missing_anchor_count=missing_anchor_count,

        alignment_status=alignment_status,
        qc_flag=qc_flag,
        notes=";".join(reconstruction_notes) if reconstruction_notes else qc_reason,
    )

    qc = TimelineQCRow(
        session_id=session_id,
        participant_id=participant_id,
        light_condition=light_condition,
        time_cluster=time_cluster,

        has_timeline_anchors_file=has_anchor_file,
        timeline_anchors_readable=anchor_readable,
        n_anchor_rows=n_anchor_rows,
        anchor_codes_detected=anchor_codes_detected,

        has_session_start_anchor=anchors["session_start"] is not None,
        has_baseline_anchor=anchors["baseline_survey_submission"] is not None,
        has_post_task1_anchor=anchors["post_task1_survey_submission"] is not None,
        has_post_task2_anchor=anchors["post_task2_survey_submission"] is not None,

        n_phase_rows=len(phase_rows),
        has_8_phases=has_8_phases,
        phase_order_complete=phase_order_complete,
        has_negative_or_zero_duration=has_non_positive_duration,
        overlap_count=overlap_count,
        timezone_is_europe_rome=True,

        qc_flag=qc_flag,
        qc_reason=qc_reason,
    )

    return phase_rows, summary, qc


def validate_timeline_outputs(
    phase_rows: list[TimelinePhaseRow],
    summary_rows: list[TimelineSummaryRow],
    qc_rows: list[TimelineQCRow],
    expected_sessions: int,
) -> dict[str, Any]:
    errors = []
    warnings = []

    phase_df = pd.DataFrame([asdict(row) for row in phase_rows])
    summary_df = pd.DataFrame([asdict(row) for row in summary_rows])
    qc_df = pd.DataFrame([asdict(row) for row in qc_rows])

    expected_phase_rows = expected_sessions * 8

    if len(summary_df) != expected_sessions:
        errors.append(f"Expected {expected_sessions} timeline summaries, found {len(summary_df)}.")

    if len(phase_df) != expected_phase_rows:
        errors.append(f"Expected {expected_phase_rows} phase rows, found {len(phase_df)}.")

    if not phase_df.empty:
        required_cols = {
            "session_id",
            "participant_id",
            "light_condition",
            "time_cluster",
            "timezone",
            "phase_order",
            "phase_name",
            "phase_type",
            "start_time_local",
            "end_time_local",
            "duration_min",
            "protocol_duration_min",
            "deviation_from_protocol_min",
            "qc_flag",
        }

        missing_cols = required_cols.difference(phase_df.columns)
        if missing_cols:
            errors.append(f"timeline_phase_matrix missing columns: {sorted(missing_cols)}")

        bad_light = set(phase_df["light_condition"].dropna().unique()).difference(VALID_LIGHT_CONDITIONS)
        if bad_light:
            errors.append(f"Invalid light_condition values: {sorted(bad_light)}")

        bad_time_cluster = set(phase_df["time_cluster"].dropna().unique()).difference(VALID_TIME_CLUSTERS)
        if bad_time_cluster:
            errors.append(f"Invalid time_cluster values: {sorted(bad_time_cluster)}")

        bad_phase_types = set(phase_df["phase_type"].dropna().unique()).difference(VALID_PHASE_TYPES)
        if bad_phase_types:
            errors.append(f"Invalid phase_type values: {sorted(bad_phase_types)}")

        bad_qc = set(phase_df["qc_flag"].dropna().unique()).difference(VALID_QC_FLAGS)
        if bad_qc:
            errors.append(f"Invalid qc_flag values: {sorted(bad_qc)}")

        if (phase_df["timezone"] != LOCAL_TIMEZONE).any():
            errors.append("One or more timeline rows is not Europe/Rome timezone-labelled.")

        duration_numeric = pd.to_numeric(phase_df["duration_min"], errors="coerce")
        if duration_numeric.isna().any():
            errors.append("One or more phase durations is NaN/non-numeric.")

        if (duration_numeric <= 0).any():
            errors.append("One or more phase durations is <= 0.")

        expected_phase_orders = list(range(1, 9))

        grouped_orders = phase_df.groupby("session_id")["phase_order"].apply(
            lambda x: sorted(pd.to_numeric(x, errors="coerce").dropna().astype(int).tolist())
        )

        bad_sessions = grouped_orders[
            grouped_orders.apply(lambda orders: orders != expected_phase_orders)
        ]

        if len(bad_sessions) > 0:
            errors.append(
                f"Sessions with incomplete phase order: {bad_sessions.index.tolist()}"
            )        
        
        duplicate_keys = phase_df.duplicated(["session_id", "phase_order"]).sum()
        if duplicate_keys > 0:
            errors.append(f"Duplicate session_id × phase_order rows: {duplicate_keys}")

        if not qc_df.empty and (qc_df["overlap_count"] > 0).any():
            errors.append("One or more sessions has overlapping phases.")

        phase_warning_count = int((phase_df["qc_flag"] == "warning").sum())
        phase_corrected_count = int((phase_df["qc_flag"] == "corrected").sum())
        phase_fail_count = int((phase_df["qc_flag"] == "fail").sum())

        if phase_warning_count > 0:
            warnings.append(f"{phase_warning_count} phase rows have warning QC.")
        if phase_corrected_count > 0:
            warnings.append(f"{phase_corrected_count} phase rows were reconstructed/corrected.")
        if phase_fail_count > 0:
            errors.append(f"{phase_fail_count} phase rows failed QC.")
    else:
        errors.append("timeline_phase_matrix is empty.")

    return {
        "script": "code/process/protocol_timeline.py",
        "run_timestamp_utc": utc_now_iso(),
        "expected_sessions": expected_sessions,
        "expected_phase_rows": expected_phase_rows,
        "n_summary_rows": int(len(summary_df)),
        "n_phase_rows": int(len(phase_df)),
        "n_qc_rows": int(len(qc_df)),
        "n_timeline_qc_pass": int((qc_df["qc_flag"] == "pass").sum()) if not qc_df.empty else 0,
        "n_timeline_qc_warning": int((qc_df["qc_flag"] == "warning").sum()) if not qc_df.empty else 0,
        "n_timeline_qc_corrected": int((qc_df["qc_flag"] == "corrected").sum()) if not qc_df.empty else 0,
        "n_timeline_qc_fail": int((qc_df["qc_flag"] == "fail").sum()) if not qc_df.empty else 0,
        "validation_passed": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }


def create_timeline_figures(
    phase_rows: list[TimelinePhaseRow],
    outputs: Path,
) -> None:
    import matplotlib.pyplot as plt

    df = pd.DataFrame([asdict(row) for row in phase_rows])
    if df.empty:
        return

    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce")
    df["deviation_from_protocol_min"] = pd.to_numeric(
        df["deviation_from_protocol_min"],
        errors="coerce",
    )

    # Figure 1: phase durations by session
    pivot = df.pivot_table(
        index="session_id",
        columns="phase_order",
        values="duration_min",
        aggfunc="first",
    )

    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(pivot.values, aspect="auto")

    ax.set_title("NEUROSYNC Timeline: Phase Durations by Session")
    ax.set_xlabel("Phase order")
    ax.set_ylabel("Session")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=7)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Duration (min)")

    fig.tight_layout()
    path = outputs / "figures_svg" / "timeline" / "fig_timeline_phase_durations_by_session.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg")
    plt.close(fig)

    # Figure 2: deviation from protocol by phase
    fig, ax = plt.subplots(figsize=(9, 5))
    data = [
        df.loc[df["phase_order"] == phase_order, "deviation_from_protocol_min"].dropna().values
        for phase_order in range(1, 9)
    ]

    ax.boxplot(data, showfliers=True)
    # Tick labels set separately: boxplot's labels= keyword was removed in Matplotlib 3.11.
    ax.set_xticks(range(1, 9), [str(i) for i in range(1, 9)])
    ax.axhline(0, linewidth=1)
    ax.set_title("NEUROSYNC Timeline: Deviation from Protocol Duration")
    ax.set_xlabel("Phase order")
    ax.set_ylabel("Observed - protocol duration (min)")

    fig.tight_layout()
    path = outputs / "figures_svg" / "timeline" / "fig_timeline_deviation_from_protocol.svg"
    fig.savefig(path, format="svg")
    plt.close(fig)


def create_timeline_fragment(
    summary_rows: list[TimelineSummaryRow],
    validation_report: dict[str, Any],
    outputs: Path,
) -> None:
    df = pd.DataFrame([asdict(row) for row in summary_rows])

    if df.empty:
        table_html = "<p>No timeline summary rows generated.</p>"
    else:
        cols = [
            "session_id",
            "participant_id",
            "light_condition",
            "time_cluster",
            "timeline_start_local",
            "timeline_end_local",
            "total_timeline_duration_min",
            "missing_anchor_count",
            "alignment_status",
            "qc_flag",
            "notes",
        ]
        table_html = df[cols].to_html(index=False, escape=True)

    status = "PASS" if validation_report["validation_passed"] else "FAIL"

    html = f"""
<section id="timeline">
  <h2>Timeline Reconstruction and Validation</h2>
  <p><strong>Validation status:</strong> {status}</p>
  <p><strong>Expected phase rows:</strong> {validation_report["expected_phase_rows"]}</p>
  <p><strong>Observed phase rows:</strong> {validation_report["n_phase_rows"]}</p>
  <p><strong>Timeline QC pass:</strong> {validation_report["n_timeline_qc_pass"]}</p>
  <p><strong>Timeline QC warning:</strong> {validation_report["n_timeline_qc_warning"]}</p>
  <p><strong>Timeline QC corrected:</strong> {validation_report["n_timeline_qc_corrected"]}</p>
  <p><strong>Timeline QC fail:</strong> {validation_report["n_timeline_qc_fail"]}</p>

  <h3>Timeline Summary Preview</h3>
  {table_html}
</section>
""".strip()

    path = outputs / "report_fragments" / "timeline_fragment.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def update_manifest(outputs: Path, validation_report: dict[str, Any]) -> None:
    manifest_path = outputs / "logs" / "pipeline_run_manifest.json"

    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    else:
        manifest = {}

    manifest.setdefault("project", "NEUROSYNC")
    manifest.setdefault("runs", [])

    manifest["runs"].append(
        {
            "script": "code/process/protocol_timeline.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": validation_report["validation_passed"],
            "outputs": {
                "timeline_phase_matrix": "outputs/matrices/timeline/timeline_phase_matrix.csv",
                "timeline_summary_matrix": "outputs/matrices/timeline/timeline_summary_matrix.csv",
                "timeline_qc_matrix": "outputs/qc/timeline/timeline_qc_matrix.csv",
                "timeline_validation_report": "outputs/validation/timeline_validation_report.json",
                "timeline_phase_duration_figure": "outputs/figures_svg/timeline/fig_timeline_phase_durations_by_session.svg",
                "timeline_deviation_figure": "outputs/figures_svg/timeline/fig_timeline_deviation_from_protocol.svg",
                "timeline_report_fragment": "outputs/report_fragments/timeline_fragment.html",
            },
        }
    )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and validate NEUROSYNC timeline phase matrix."
    )
    parser.add_argument(
        "--sessions",
        type=Path,
        default=Path("dataset/sessions"),
        help="Path to session folders.",
    )
    parser.add_argument(
        "--outputs",
        type=Path,
        default=Path("outputs"),
        help="Path to outputs directory.",
    )
    parser.add_argument(
        "--metadata-matrix",
        type=Path,
        default=Path("outputs/matrices/metadata/session_metadata_matrix.csv"),
        help="Path to validated session metadata matrix.",
    )
    parser.add_argument(
        "--expected-sessions",
        type=int,
        default=40,
        help="Expected number of sessions.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    sessions_root = args.sessions.resolve()
    outputs = args.outputs.resolve()
    metadata_matrix = args.metadata_matrix.resolve()

    if not sessions_root.exists():
        print(f"ERROR: sessions directory does not exist: {sessions_root}", file=sys.stderr)
        return 2

    if not metadata_matrix.exists():
        print(f"ERROR: metadata matrix does not exist: {metadata_matrix}", file=sys.stderr)
        print("Run the session_metadata step first.", file=sys.stderr)
        return 2

    ensure_dirs(outputs)

    metadata_df = pd.read_csv(metadata_matrix)

    required_metadata_cols = {
        "session_id",
        "participant_id",
        "light_condition",
        "time_cluster",
    }
    missing_metadata_cols = required_metadata_cols.difference(metadata_df.columns)

    if missing_metadata_cols:
        print(
            f"ERROR: metadata matrix missing columns: {sorted(missing_metadata_cols)}",
            file=sys.stderr,
        )
        return 2

    phase_rows: list[TimelinePhaseRow] = []
    summary_rows: list[TimelineSummaryRow] = []
    qc_rows: list[TimelineQCRow] = []
    warnings: list[WarningRow] = []

    for _, meta_row in metadata_df.sort_values("session_id").iterrows():
        session_phase_rows, session_summary, session_qc = build_timeline_for_session(
            metadata_row=meta_row,
            sessions_root=sessions_root,
            warnings=warnings,
        )

        phase_rows.extend(session_phase_rows)
        summary_rows.append(session_summary)
        qc_rows.append(session_qc)

    validation_report = validate_timeline_outputs(
        phase_rows=phase_rows,
        summary_rows=summary_rows,
        qc_rows=qc_rows,
        expected_sessions=args.expected_sessions,
    )

    phase_path = outputs / "matrices" / "timeline" / "timeline_phase_matrix.csv"
    summary_path = outputs / "matrices" / "timeline" / "timeline_summary_matrix.csv"
    qc_path = outputs / "qc" / "timeline" / "timeline_qc_matrix.csv"
    validation_path = outputs / "validation" / "timeline_validation_report.json"

    write_csv_dataclass(phase_path, phase_rows)
    write_csv_dataclass(summary_path, summary_rows)
    write_csv_dataclass(qc_path, qc_rows)

    validation_path.write_text(
        json.dumps(validation_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    create_timeline_figures(phase_rows, outputs)
    create_timeline_fragment(summary_rows, validation_report, outputs)
    append_warnings(outputs, warnings)
    update_manifest(outputs, validation_report)

    print("\nNEUROSYNC timeline validation completed.")
    print(f"Expected phase rows: {validation_report['expected_phase_rows']}")
    print(f"Observed phase rows: {validation_report['n_phase_rows']}")
    print(f"Timeline QC pass: {validation_report['n_timeline_qc_pass']}")
    print(f"Timeline QC warning: {validation_report['n_timeline_qc_warning']}")
    print(f"Timeline QC corrected: {validation_report['n_timeline_qc_corrected']}")
    print(f"Timeline QC fail: {validation_report['n_timeline_qc_fail']}")
    print(f"Validation passed: {validation_report['validation_passed']}")

    print("\nCreated:")
    print(f"  - {phase_path}")
    print(f"  - {summary_path}")
    print(f"  - {qc_path}")
    print(f"  - {validation_path}")
    print(f"  - {outputs / 'figures_svg/timeline/fig_timeline_phase_durations_by_session.svg'}")
    print(f"  - {outputs / 'figures_svg/timeline/fig_timeline_deviation_from_protocol.svg'}")
    print(f"  - {outputs / 'report_fragments/timeline_fragment.html'}")

    if validation_report["validation_warnings"]:
        print("\nValidation warnings:")
        for warning in validation_report["validation_warnings"]:
            print(f"  - {warning}")

    if not validation_report["validation_passed"]:
        print("\nValidation errors:")
        for error in validation_report["validation_errors"]:
            print(f"  - {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
