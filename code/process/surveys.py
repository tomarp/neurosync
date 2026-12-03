#!/usr/bin/env python3
"""
NEUROSYNC processing step surveys: survey items, scores and change scores

Purpose
-------
Process pre-experiment-context, post-task-1, and post-task-2 survey CSV files into:

1. item-level long matrix
2. item-level wide matrix
3. descriptive numeric score matrix
4. within-survey-stage and between-stage change-score matrix
5. item dictionary
6. survey QC matrix
7. validation report
8. SVG figures
9. HTML report fragment

Scientific rule
---------------
This script does NOT invent validated psychometric scale scores.
It creates item-level numeric values and transparent descriptive domain indices
only where numeric or ordinal response mappings are explicitly defined.

Inputs
------
dataset/sessions/<session_id>/surveys/survey_pre_experiment.csv
dataset/sessions/<session_id>/surveys/survey_post_task1.csv
dataset/sessions/<session_id>/surveys/survey_post_task2.csv

outputs/matrices/metadata/session_metadata_matrix.csv
outputs/matrices/timeline/timeline_phase_matrix.csv

Run
---
Usually run as a pipeline step: python code/run_pipeline.py --step surveys
Direct call (here `outputs` is a working folder):
python code/process/surveys.py \
  --sessions data/dataset/sessions \
  --outputs outputs \
  --metadata-matrix outputs/matrices/metadata/session_metadata_matrix.csv \
  --timeline-matrix outputs/matrices/timeline/timeline_phase_matrix.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LOCAL_TIMEZONE = "Europe/Rome"

SURVEY_FILES = {
    "pre_experiment_context": "survey_pre_experiment.csv",
    "post_task1": "survey_post_task1.csv",
    "post_task2": "survey_post_task2.csv",
}

# Backward-compatible fallback for older local folders.
SURVEY_FILE_FALLBACKS = {
    "pre_experiment_context": ["survey_pre_experiment.csv", "survey_baseline.csv"],
    "post_task1": ["survey_post_task1.csv"],
    "post_task2": ["survey_post_task2.csv"],
}

SURVEY_PHASE_ORDER = {
    "pre_experiment_context": 2,
    "post_task1": 6,
    "post_task2": 8,
}

SURVEY_STAGE_LABEL = {
    "pre_experiment_context": "pre_experiment_context_survey_response",
    "post_task1": "post_task1_survey_response",
    "post_task2": "post_task2_survey_response_and_session_close",
}


QC_PASS = "pass"
QC_WARNING = "warning"
QC_LOW_CONFIDENCE = "low_confidence"
QC_EXCLUDE = "exclude_from_specific_analysis"
QC_FAIL = "fail"


@dataclass
class WarningRow:
    timestamp_utc: str
    level: str
    category: str
    session_id: str | None
    file_path: str | None
    message: str


@dataclass
class SurveyInventoryRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    survey_stage: str
    file_path: str
    file_exists: bool
    file_size_bytes: int | None
    readable: bool
    n_rows: int | None
    n_columns: int | None
    columns_json: str | None
    timestamp_local: str | None
    read_status: str


@dataclass
class SurveyItemDictionaryRow:
    survey_stage: str
    source_column: str
    item_id: str
    item_label: str
    domain: str
    construct: str
    response_type: str
    numeric_min: float | None
    numeric_max: float | None
    numeric_direction: str
    scoring_note: str


@dataclass
class SurveyItemLongRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    survey_stage: str
    survey_stage_order: int
    survey_timestamp_local: str | None

    item_id: str
    item_label: str
    source_column: str
    domain: str
    construct: str
    response_type: str

    raw_response: str | None
    numeric_value: float | None
    numeric_min: float | None
    numeric_max: float | None
    numeric_direction: str

    missing_response: bool
    parsed_numeric: bool
    item_qc_flag: str
    item_qc_reason: str


@dataclass
class SurveyNumericScoreRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    survey_stage: str
    survey_stage_order: int
    domain: str
    score_name: str
    score_type: str
    score_value: float | None
    n_items_expected: int
    n_items_available: int
    item_coverage_pct: float
    qc_flag: str
    qc_reason: str


@dataclass
class SurveyChangeScoreRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    comparison: str
    level: str
    domain: str
    variable_id: str
    reference_value: float | None
    comparison_value: float | None
    change_value: float | None
    pct_change_value: float | None
    n_values_used: int
    qc_flag: str
    qc_reason: str


@dataclass
class SurveyQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str

    has_pre_experiment_context: bool
    has_post_task1: bool
    has_post_task2: bool

    pre_experiment_context_readable: bool
    post_task1_readable: bool
    post_task2_readable: bool

    pre_experiment_context_n_rows: int
    post_task1_n_rows: int
    post_task2_n_rows: int

    pre_experiment_context_timestamp_local: str | None
    post_task1_timestamp_local: str | None
    post_task2_timestamp_local: str | None

    chronology_valid: bool
    missing_stage_count: int
    duplicate_submission_count: int

    n_item_rows: int
    n_missing_item_responses: int
    n_numeric_items: int

    qc_flag: str
    qc_reason: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for sub in [
        "inventory",
        "matrices/surveys",
        "qc/surveys",
        "validation",
        "figures_svg/surveys",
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

    existing = path.exists() and path.stat().st_size > 0
    fieldnames = list(asdict(WarningRow("", "", "", None, None, "")).keys())

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not existing:
            writer.writeheader()
        for row in warnings:
            writer.writerow(asdict(row))


def parse_timestamp_to_local(value: Any) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()
    if not text:
        return None

    tz_pattern = re.compile(r"(Z$|[+-]\d{2}:?\d{2}$)")

    if tz_pattern.search(text):
        ts = pd.to_datetime(text, errors="coerce", utc=True)
        if pd.isna(ts):
            return None
        return pd.Timestamp(ts).tz_convert(LOCAL_TIMEZONE)

    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        return None

    ts = pd.Timestamp(ts)

    if ts.tzinfo is None:
        try:
            return ts.tz_localize(LOCAL_TIMEZONE)
        except Exception:
            return None

    return ts.tz_convert(LOCAL_TIMEZONE)


def iso_or_none(ts: Any) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).isoformat()


def safe_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None

    if isinstance(value, (int, float, np.integer, np.floating)):
        x = float(value)
        if np.isfinite(x):
            return round(x, 6)
        return None

    text = str(value).strip()
    if not text:
        return None

    # Handles "4: Somewhat Difficult", "3 - Neutral", etc.
    match = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*[:\-]?", text)
    if match:
        try:
            x = float(match.group(1))
            if np.isfinite(x):
                return round(x, 6)
        except Exception:
            return None

    try:
        x = float(text)
        if np.isfinite(x):
            return round(x, 6)
    except Exception:
        return None

    return None


def clean_response(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return text


def normalize_col(col: str) -> str:
    return (
        str(col)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def preference_to_numeric(value: Any, kind: str) -> float | None:
    text = clean_response(value)
    if text is None:
        return None

    t = text.lower().strip()

    if kind == "thermal_preference":
        if "cool" in t:
            return -1.0
        if "no" in t or "without" in t or "change" in t:
            return 0.0
        if "warm" in t:
            return 1.0

    if kind == "air_movement_preference":
        if "less" in t:
            return -1.0
        if "no" in t or "without" in t or "change" in t:
            return 0.0
        if "more" in t:
            return 1.0

    if kind == "lighting_preference":
        if "brighter" in t:
            return -1.0
        if "no" in t or "without" in t or "change" in t:
            return 0.0
        if "dimmer" in t:
            return 1.0

    if kind == "acoustic_preference":
        if "louder" in t:
            return -1.0
        if "no" in t or "without" in t or "change" in t:
            return 0.0
        if "quiet" in t or "quiter" in t or "quieter" in t:
            return 1.0

    return None


def pre_experiment_thermal_to_numeric(value: Any) -> float | None:
    text = clean_response(value)
    if text is None:
        return None

    t = text.lower()

    mapping = {
        "cold": 1,
        "cool": 2,
        "slightly cool": 2,
        "neutral": 3,
        "warm": 4,
        "slightly warm": 4,
        "hot": 5,
    }

    for key, val in mapping.items():
        if key in t:
            return float(val)

    return safe_float(value)


def yes_no_to_numeric(value: Any, yes_value: float = 1.0, no_value: float = 0.0) -> float | None:
    text = clean_response(value)
    if text is None:
        return None

    t = text.lower()
    if t in {"yes", "y", "true", "1"}:
        return yes_value
    if t in {"no", "n", "false", "0"}:
        return no_value

    return None


def build_item_dictionary() -> dict[str, dict[str, Any]]:
    """
    Maps discovered CSV column names to stable canonical item IDs.

    The mapping is intentionally based on actual column names discovered in
    your exported survey files, while preserving the scientific meaning from
    the questionnaire documents.
    """
    d: dict[str, dict[str, Any]] = {}

    def add(
        stage: str,
        source_column: str,
        item_id: str,
        item_label: str,
        domain: str,
        construct: str,
        response_type: str,
        numeric_min: float | None,
        numeric_max: float | None,
        numeric_direction: str,
        scoring_note: str,
    ) -> None:
        d[f"{stage}::{source_column}"] = {
            "survey_stage": stage,
            "source_column": source_column,
            "item_id": item_id,
            "item_label": item_label,
            "domain": domain,
            "construct": construct,
            "response_type": response_type,
            "numeric_min": numeric_min,
            "numeric_max": numeric_max,
            "numeric_direction": numeric_direction,
            "scoring_note": scoring_note,
        }

    # -------------------------
    # Pre-experiment context survey
    # -------------------------
    add(
        "pre_experiment_context",
        "light_condiiton",
        "pre_experiment_light_condition_reported",
        "Reported light condition",
        "metadata_check",
        "reported_condition",
        "categorical",
        None,
        None,
        "not_numeric",
        "Typo preserved from source column; used for consistency check only.",
    )

    add(
        "pre_experiment_context",
        "age_group",
        "pre_experiment_age_group",
        "Age group",
        "demographics",
        "age_group",
        "categorical",
        None,
        None,
        "not_numeric",
        "Categorical demographic descriptor.",
    )

    add(
        "pre_experiment_context",
        "gender",
        "pre_experiment_gender",
        "Gender",
        "demographics",
        "gender",
        "categorical",
        None,
        None,
        "not_numeric",
        "Categorical demographic descriptor.",
    )

    medical_items = {
        "do_you_have_any_known_hearing_impairments": (
            "pre_experiment_hearing_impairment",
            "Known hearing impairment",
        ),
        "do_you_have_any_known_visual_impairments": (
            "pre_experiment_visual_impairment",
            "Known visual impairment",
        ),
        "do_you_have_any_neurological_conditions": (
            "pre_experiment_neurological_condition",
            "Known neurological condition",
        ),
        "are_you_currently_taking_any_medications_that_might_affect_your_mood_or_cognitive_function": (
            "pre_experiment_mood_cognition_medication",
            "Medication that might affect mood or cognition",
        ),
    }

    for source, (item_id, label) in medical_items.items():
        add(
            "pre_experiment_context",
            source,
            item_id,
            label,
            "medical_screening",
            item_id.replace("pre_experiment_", ""),
            "binary_yes_no",
            0,
            1,
            "higher_indicates_presence",
            "Yes=1, No=0.",
        )

    add(
        "pre_experiment_context",
        "how_would_you_rate_your_current_level_of_fatigue_linear_scale_15_with_labels_1__very_fatigued_and_5__very_alert",
        "pre_experiment_mental_fatigue_alertness",
        "Current mental fatigue / alertness",
        "pre_experiment_state",
        "mental_fatigue_alertness",
        "numeric_likert_1_5",
        1,
        5,
        "higher_indicates_more_alert",
        "1=very fatigued, 5=very alert.",
    )

    add(
        "pre_experiment_context",
        "how_would_you_rate_your_current_mood_emotional_state_linear_scale_15__with_labels_1__very_negative_to_5__very_positive",
        "pre_experiment_mood_valence",
        "Current mood / emotional valence",
        "pre_experiment_state",
        "mood_valence",
        "numeric_likert_1_5",
        1,
        5,
        "higher_indicates_more_positive",
        "1=very negative, 5=very positive.",
    )

    add(
        "pre_experiment_context",
        "how_would_you_rate_your_current_arousal_energy_level_emotional_state_linear_scale_15__with_labels_1__very_calm_to_5__very_energetic",
        "pre_experiment_arousal_energy",
        "Current arousal / energy level",
        "pre_experiment_state",
        "arousal_energy",
        "numeric_likert_1_5",
        1,
        5,
        "higher_indicates_more_energetic",
        "1=very calm, 5=very energetic.",
    )

    add(
        "pre_experiment_context",
        "how_do_you_feel__thermlly_at_the_moment",
        "pre_experiment_thermal_sensation",
        "Pre-experiment thermal sensation",
        "environment_pre_experiment",
        "thermal_sensation",
        "ordinal_thermal_1_5",
        1,
        5,
        "higher_indicates_warmer",
        "Cold/cool/neutral/warm/hot mapped to 1-5. Typo preserved from source column.",
    )

    # -------------------------
    # Post-task survey items
    # same CSV columns appear in post_task1 and post_task2
    # -------------------------
    for stage in ["post_task1", "post_task2"]:
        add(
            stage,
            "1_how_would_you_rate_your_overall_level_of_relaxationalertness_during_this_session",
            "overall_relaxation_alertness",
            "Overall relaxation / alertness",
            "general_experience",
            "relaxation_alertness",
            "numeric_likert_1_9",
            1,
            9,
            "higher_indicates_more_alert",
            "1=very relaxed, 9=almost fully alert.",
        )

        add(
            stage,
            "2_how_would_you_rate_the_emotional_stability_you_experienced_during_this_session",
            "emotional_stability",
            "Emotional stability during session",
            "general_experience",
            "emotional_stability",
            "numeric_likert_1_9",
            1,
            9,
            "higher_indicates_more_stable",
            "1=very unstable, 9=almost completely stable.",
        )

        add(
            stage,
            "3_how_engaging_did_you_find_the_tasks_overall",
            "task_engagement",
            "Task engagement",
            "general_experience",
            "engagement",
            "numeric_likert_1_9",
            1,
            9,
            "higher_indicates_more_engaged",
            "1=not engaging, 9=almost completely engaging.",
        )

        add(
            stage,
            "1_how_would_you_rate_the_difficulty_of_last_task_activity",
            "last_task_difficulty",
            "Difficulty of last task activity",
            "task_performance",
            "task_difficulty",
            "numeric_likert_1_9",
            1,
            9,
            "higher_indicates_more_difficult",
            "Post-task-1 refers to task 1; post-task-2 refers to task 2.",
        )

        add(
            stage,
            "2_how_would_you_rate_your_alertness_during_the_last_task",
            "last_task_alertness",
            "Alertness during last task",
            "task_performance",
            "task_alertness",
            "numeric_likert_1_9",
            1,
            9,
            "higher_indicates_more_alert",
            "Numeric prefix parsed from response. Check questionnaire wording if labels are inconsistent.",
        )

        add(
            stage,
            "3_how_focused_did_you_feel_during_the_tasks",
            "task_focus",
            "Focus during tasks",
            "task_performance",
            "focus",
            "numeric_likert_1_7",
            1,
            7,
            "higher_indicates_more_focused",
            "1=not focused, 7=extremely focused.",
        )

        add(
            stage,
            "1_how_would_you_rate_your_overall_cognitive_load_during_this_session",
            "cognitive_load",
            "Overall cognitive load",
            "cognitive_emotional_state",
            "cognitive_load",
            "numeric_likert_1_9",
            1,
            9,
            "higher_indicates_higher_load",
            "Simplified NASA-TLX-inspired item; not full NASA-TLX scoring.",
        )

        add(
            stage,
            "2_how_would_you_rate_your_emotional_valence_during_this_session",
            "emotional_valence",
            "Emotional valence",
            "cognitive_emotional_state",
            "valence",
            "numeric_likert_1_9",
            1,
            9,
            "higher_indicates_happier",
            "SAM-inspired valence item.",
        )

        add(
            stage,
            "3_how_would_you_rate_your_emotional_arousal_during_this_session",
            "emotional_arousal",
            "Emotional arousal",
            "cognitive_emotional_state",
            "arousal",
            "numeric_likert_1_9",
            1,
            9,
            "higher_indicates_more_excited",
            "SAM-inspired arousal item.",
        )

        add(
            stage,
            "1_what_is_your_thermal_sensation",
            "thermal_sensation",
            "Thermal sensation",
            "thermal",
            "thermal_sensation",
            "numeric_likert_1_5",
            1,
            5,
            "higher_indicates_warmer",
            "1=cold, 5=hot.",
        )

        add(
            stage,
            "2_how_satisfied_are_you_with_the_thermal_environment",
            "thermal_satisfaction",
            "Thermal environment satisfaction",
            "thermal",
            "thermal_satisfaction",
            "numeric_likert_1_5",
            1,
            5,
            "higher_indicates_more_satisfied",
            "1=very dissatisfied, 5=very satisfied.",
        )

        add(
            stage,
            "3_would_you_prefer_to_be",
            "thermal_preference",
            "Thermal preference",
            "thermal",
            "thermal_preference",
            "ordinal_preference_minus1_0_1",
            -1,
            1,
            "negative_cooler_positive_warmer",
            "Cooler=-1, no change=0, warmer=1.",
        )

        add(
            stage,
            "1_would_you_prefer",
            "air_movement_preference",
            "Air movement preference",
            "air_quality",
            "air_movement_preference",
            "ordinal_preference_minus1_0_1",
            -1,
            1,
            "negative_less_positive_more",
            "Less air movement=-1, no change=0, more air movement=1.",
        )

        add(
            stage,
            "2__how_do_you_assess_the_air_quality_of_the_room",
            "air_quality_assessment",
            "Room air quality assessment",
            "air_quality",
            "air_quality_assessment",
            "numeric_likert_1_5",
            1,
            5,
            "higher_indicates_better",
            "1=very bad, 5=very good.",
        )

        add(
            stage,
            "3__how_satisfied_are_you_with_the_air_quality",
            "air_quality_satisfaction",
            "Air quality satisfaction",
            "air_quality",
            "air_quality_satisfaction",
            "numeric_likert_1_5",
            1,
            5,
            "higher_indicates_more_satisfied",
            "1=very dissatisfied, 5=very satisfied.",
        )

        add(
            stage,
            "1_how_do_you_assess_the_light_environment_of_the_room",
            "light_environment_assessment",
            "Light environment assessment",
            "visual",
            "light_environment_assessment",
            "numeric_likert_1_5",
            1,
            5,
            "higher_indicates_darker",
            "1=bright, 5=dark.",
        )

        add(
            stage,
            "2__how_satisfied_are_you_with_the_light_condition",
            "light_satisfaction",
            "Light condition satisfaction",
            "visual",
            "light_satisfaction",
            "numeric_likert_1_5",
            1,
            5,
            "higher_indicates_more_satisfied",
            "1=very dissatisfied, 5=very satisfied.",
        )

        add(
            stage,
            "3__would_you_prefer_the_lighting_condition_to_be",
            "lighting_preference",
            "Lighting preference",
            "visual",
            "lighting_preference",
            "ordinal_preference_minus1_0_1",
            -1,
            1,
            "negative_brighter_positive_dimmer",
            "Brighter=-1, no change=0, dimmer=1.",
        )

        add(
            stage,
            "1__how_do_you_assess_the_acoustics_of_the_room",
            "acoustic_assessment",
            "Acoustic environment assessment",
            "acoustics",
            "acoustic_assessment",
            "numeric_likert_1_5",
            1,
            5,
            "higher_indicates_quieter",
            "1=very noisy, 5=very quiet.",
        )

        add(
            stage,
            "2_how_satisfied_are_you_with_the_acoustics",
            "acoustic_satisfaction",
            "Acoustic satisfaction",
            "acoustics",
            "acoustic_satisfaction",
            "numeric_likert_1_5",
            1,
            5,
            "higher_indicates_more_satisfied",
            "1=very dissatisfied, 5=very satisfied.",
        )

        add(
            stage,
            "3_hould_you_prefer_the_acoustic_environment_to_be",
            "acoustic_preference",
            "Acoustic preference",
            "acoustics",
            "acoustic_preference",
            "ordinal_preference_minus1_0_1",
            -1,
            1,
            "negative_louder_positive_quieter",
            "Louder=-1, no change=0, quieter=1. Typo preserved from source column.",
        )

    return d


def parse_numeric_by_item(item_id: str, response_type: str, raw_response: Any) -> float | None:
    if raw_response is None or pd.isna(raw_response):
        return None

    if response_type == "binary_yes_no":
        return yes_no_to_numeric(raw_response)

    if response_type.startswith("numeric_likert"):
        return safe_float(raw_response)

    if response_type == "ordinal_thermal_1_5":
        return pre_experiment_thermal_to_numeric(raw_response)

    if response_type == "ordinal_preference_minus1_0_1":
        if item_id == "thermal_preference":
            return preference_to_numeric(raw_response, "thermal_preference")
        if item_id == "air_movement_preference":
            return preference_to_numeric(raw_response, "air_movement_preference")
        if item_id == "lighting_preference":
            return preference_to_numeric(raw_response, "lighting_preference")
        if item_id == "acoustic_preference":
            return preference_to_numeric(raw_response, "acoustic_preference")

    return safe_float(raw_response)


def item_qc(
    raw_response: Any,
    numeric_value: float | None,
    response_type: str,
    numeric_min: float | None,
    numeric_max: float | None,
) -> tuple[str, str, bool, bool]:
    text = clean_response(raw_response)

    missing = text is None
    parsed_numeric = numeric_value is not None

    if missing:
        return QC_WARNING, "missing_response", True, False

    if response_type in {"categorical"}:
        return QC_PASS, "categorical_response_present", False, False

    if response_type == "binary_yes_no":
        if parsed_numeric:
            return QC_PASS, "binary_response_parsed", False, True
        return QC_WARNING, "binary_response_unparsed", False, False

    if numeric_min is not None and numeric_max is not None:
        if numeric_value is None:
            return QC_WARNING, "numeric_response_unparsed", False, False
        if numeric_value < numeric_min or numeric_value > numeric_max:
            return QC_WARNING, "numeric_value_outside_declared_range", False, True
        return QC_PASS, "numeric_response_parsed", False, True

    return QC_PASS, "response_present", False, parsed_numeric


def resolve_survey_path(
    survey_dir: Path,
    stage: str,
    session_id: str,
    warnings: list[WarningRow],
) -> Path:
    """Return the preferred survey file path, with legacy fallback support."""
    candidates = SURVEY_FILE_FALLBACKS.get(stage, [SURVEY_FILES[stage]])

    for idx, filename in enumerate(candidates):
        path = survey_dir / filename
        if path.exists():
            if idx > 0:
                warnings.append(
                    WarningRow(
                        timestamp_utc=utc_now_iso(),
                        level="warning",
                        category="survey_legacy_filename_used",
                        session_id=session_id,
                        file_path=str(path),
                        message=(
                            f"Using legacy filename {filename} for stage {stage}. "
                            f"Preferred filename is {SURVEY_FILES[stage]}."
                        ),
                    )
                )
            return path

    return survey_dir / SURVEY_FILES[stage]


def read_survey_file(path: Path, session_id: str, stage: str, warnings: list[WarningRow]) -> tuple[pd.DataFrame | None, str]:
    if not path.exists():
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="survey_missing_file",
                session_id=session_id,
                file_path=str(path),
                message=f"{stage} survey file missing.",
            )
        )
        return None, "missing"

    if path.stat().st_size == 0:
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="survey_empty_file",
                session_id=session_id,
                file_path=str(path),
                message=f"{stage} survey file exists but is empty.",
            )
        )
        return None, "present_empty"

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="survey_read_error",
                session_id=session_id,
                file_path=str(path),
                message=repr(exc),
            )
        )
        return None, f"read_error: {repr(exc)}"

    if df.empty:
        return df, "readable_empty_table"

    if "timestamp" not in df.columns:
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="survey_missing_timestamp_column",
                session_id=session_id,
                file_path=str(path),
                message=f"{stage} survey missing timestamp column.",
            )
        )
        return df, "missing_timestamp_column"

    return df, "readable"


def make_inventory_row(
    meta: pd.Series,
    stage: str,
    path: Path,
    df: pd.DataFrame | None,
    status: str,
) -> SurveyInventoryRow:
    exists = path.exists()
    size = path.stat().st_size if exists else None
    readable = status == "readable"

    timestamp_local = None

    if df is not None and not df.empty and "timestamp" in df.columns:
        ts = parse_timestamp_to_local(df.iloc[0]["timestamp"])
        timestamp_local = iso_or_none(ts)

    return SurveyInventoryRow(
        session_id=str(meta["session_id"]),
        participant_id=str(meta["participant_id"]),
        light_condition=str(meta["light_condition"]),
        time_cluster=str(meta["time_cluster"]),
        survey_stage=stage,
        file_path=str(path),
        file_exists=exists,
        file_size_bytes=size,
        readable=readable,
        n_rows=int(len(df)) if df is not None else None,
        n_columns=int(len(df.columns)) if df is not None else None,
        columns_json=json.dumps(list(df.columns), ensure_ascii=False) if df is not None else None,
        timestamp_local=timestamp_local,
        read_status=status,
    )


def make_dictionary_rows(item_map: dict[str, dict[str, Any]]) -> list[SurveyItemDictionaryRow]:
    rows = []

    for item in item_map.values():
        rows.append(
            SurveyItemDictionaryRow(
                survey_stage=item["survey_stage"],
                source_column=item["source_column"],
                item_id=item["item_id"],
                item_label=item["item_label"],
                domain=item["domain"],
                construct=item["construct"],
                response_type=item["response_type"],
                numeric_min=item["numeric_min"],
                numeric_max=item["numeric_max"],
                numeric_direction=item["numeric_direction"],
                scoring_note=item["scoring_note"],
            )
        )

    return sorted(rows, key=lambda r: (r.survey_stage, r.domain, r.item_id))


def extract_item_rows_for_stage(
    meta: pd.Series,
    stage: str,
    df: pd.DataFrame | None,
    item_map: dict[str, dict[str, Any]],
    warnings: list[WarningRow],
    file_path: Path,
) -> list[SurveyItemLongRow]:
    if df is None or df.empty:
        return []

    session_id = str(meta["session_id"])

    # If there are duplicate submissions, keep the latest by timestamp.
    if len(df) > 1 and "timestamp" in df.columns:
        temp = df.copy()
        temp["_timestamp_local"] = temp["timestamp"].map(parse_timestamp_to_local)
        temp = temp.sort_values("_timestamp_local")
        row = temp.iloc[-1]
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="survey_duplicate_submissions",
                session_id=session_id,
                file_path=str(file_path),
                message=f"{stage} survey has {len(df)} rows. Latest timestamp row was used.",
            )
        )
    else:
        row = df.iloc[0]

    timestamp_local = None
    if "timestamp" in df.columns:
        timestamp_local = iso_or_none(parse_timestamp_to_local(row.get("timestamp")))

    rows: list[SurveyItemLongRow] = []

    for col in df.columns:
        if col == "timestamp":
            continue

        key = f"{stage}::{col}"

        if key not in item_map:
            item = {
                "survey_stage": stage,
                "source_column": col,
                "item_id": f"unmapped_{normalize_col(col)}",
                "item_label": col,
                "domain": "unmapped",
                "construct": "unmapped",
                "response_type": "unknown",
                "numeric_min": None,
                "numeric_max": None,
                "numeric_direction": "unknown",
                "scoring_note": "Column not found in explicit item dictionary; retained but not used for domain scores.",
            }
            warnings.append(
                WarningRow(
                    timestamp_utc=utc_now_iso(),
                    level="warning",
                    category="survey_unmapped_column",
                    session_id=session_id,
                    file_path=str(file_path),
                    message=f"Unmapped survey column in {stage}: {col}",
                )
            )
        else:
            item = item_map[key]

        raw_response = row.get(col)
        numeric_value = parse_numeric_by_item(
            item_id=item["item_id"],
            response_type=item["response_type"],
            raw_response=raw_response,
        )

        qc_flag, qc_reason, missing, parsed_numeric = item_qc(
            raw_response=raw_response,
            numeric_value=numeric_value,
            response_type=item["response_type"],
            numeric_min=item["numeric_min"],
            numeric_max=item["numeric_max"],
        )

        rows.append(
            SurveyItemLongRow(
                session_id=session_id,
                participant_id=str(meta["participant_id"]),
                light_condition=str(meta["light_condition"]),
                time_cluster=str(meta["time_cluster"]),
                survey_stage=stage,
                survey_stage_order={"pre_experiment_context": 1, "post_task1": 2, "post_task2": 3}[stage],
                survey_timestamp_local=timestamp_local,

                item_id=item["item_id"],
                item_label=item["item_label"],
                source_column=col,
                domain=item["domain"],
                construct=item["construct"],
                response_type=item["response_type"],

                raw_response=clean_response(raw_response),
                numeric_value=numeric_value,
                numeric_min=item["numeric_min"],
                numeric_max=item["numeric_max"],
                numeric_direction=item["numeric_direction"],

                missing_response=missing,
                parsed_numeric=parsed_numeric,
                item_qc_flag=qc_flag,
                item_qc_reason=qc_reason,
            )
        )

    return rows


def build_wide_matrix(item_rows: list[SurveyItemLongRow]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in item_rows])

    if df.empty:
        return df

    id_cols = [
        "session_id",
        "participant_id",
        "light_condition",
        "time_cluster",
        "survey_stage",
        "survey_stage_order",
        "survey_timestamp_local",
    ]

    numeric = df.pivot_table(
        index=id_cols,
        columns="item_id",
        values="numeric_value",
        aggfunc="first",
    ).reset_index()

    raw = df.pivot_table(
        index=id_cols,
        columns="item_id",
        values="raw_response",
        aggfunc="first",
    ).reset_index()

    numeric.columns = [
        c if isinstance(c, str) and c in id_cols else f"{c}_numeric"
        for c in numeric.columns
    ]

    raw.columns = [
        c if isinstance(c, str) and c in id_cols else f"{c}_raw"
        for c in raw.columns
    ]

    wide = numeric.merge(raw, on=id_cols, how="outer")
    return wide


def score_qc_from_coverage(n_available: int, n_expected: int) -> tuple[str, str, float]:
    if n_expected <= 0:
        return QC_FAIL, "no_items_expected", 0.0

    coverage = round(float((n_available / n_expected) * 100.0), 6)

    if coverage >= 80:
        return QC_PASS, "domain_item_coverage_strong", coverage
    if coverage >= 60:
        return QC_WARNING, "domain_item_coverage_usable_with_warning", coverage
    if coverage >= 50:
        return QC_LOW_CONFIDENCE, "domain_item_coverage_low_confidence", coverage

    return QC_EXCLUDE, "domain_item_coverage_insufficient", coverage


def build_numeric_scores(item_rows: list[SurveyItemLongRow]) -> list[SurveyNumericScoreRow]:
    df = pd.DataFrame([asdict(r) for r in item_rows])

    if df.empty:
        return []

    numeric_df = df[
        df["parsed_numeric"]
        & df["numeric_value"].notna()
        & ~df["domain"].isin(["demographics", "metadata_check", "unmapped"])
    ].copy()

    rows: list[SurveyNumericScoreRow] = []

    group_cols = [
        "session_id",
        "participant_id",
        "light_condition",
        "time_cluster",
        "survey_stage",
        "survey_stage_order",
        "domain",
    ]

    expected_counts = (
        df[
            ~df["domain"].isin(["demographics", "metadata_check", "unmapped"])
            & ~df["response_type"].isin(["categorical", "unknown"])
        ]
        .groupby(group_cols)["item_id"]
        .nunique()
        .reset_index(name="n_items_expected")
    )

    available = (
        numeric_df.groupby(group_cols)
        .agg(
            score_value=("numeric_value", "mean"),
            n_items_available=("item_id", "nunique"),
        )
        .reset_index()
    )

    merged = expected_counts.merge(available, on=group_cols, how="left")
    merged["score_value"] = merged["score_value"].where(merged["score_value"].notna(), np.nan)
    merged["n_items_available"] = merged["n_items_available"].fillna(0).astype(int)

    for _, row in merged.iterrows():
        qc_flag, qc_reason, coverage = score_qc_from_coverage(
            int(row["n_items_available"]),
            int(row["n_items_expected"]),
        )

        rows.append(
            SurveyNumericScoreRow(
                session_id=str(row["session_id"]),
                participant_id=str(row["participant_id"]),
                light_condition=str(row["light_condition"]),
                time_cluster=str(row["time_cluster"]),
                survey_stage=str(row["survey_stage"]),
                survey_stage_order=int(row["survey_stage_order"]),
                domain=str(row["domain"]),
                score_name=f"{row['domain']}_descriptive_mean",
                score_type="descriptive_domain_mean_not_validated_scale",
                score_value=None if pd.isna(row["score_value"]) else round(float(row["score_value"]), 6),
                n_items_expected=int(row["n_items_expected"]),
                n_items_available=int(row["n_items_available"]),
                item_coverage_pct=coverage,
                qc_flag=qc_flag,
                qc_reason=qc_reason,
            )
        )

    return rows


def build_change_scores(
    item_rows: list[SurveyItemLongRow],
    score_rows: list[SurveyNumericScoreRow],
) -> list[SurveyChangeScoreRow]:
    rows: list[SurveyChangeScoreRow] = []

    item_df = pd.DataFrame([asdict(r) for r in item_rows])
    score_df = pd.DataFrame([asdict(r) for r in score_rows])

    # Item-level post_task1 to post_task2 changes for repeated items.
    if not item_df.empty:
        numeric_items = item_df[
            item_df["parsed_numeric"]
            & item_df["numeric_value"].notna()
            & item_df["survey_stage"].isin(["post_task1", "post_task2"])
        ].copy()

        key_cols = [
            "session_id",
            "participant_id",
            "light_condition",
            "time_cluster",
            "domain",
            "item_id",
        ]

        wide = numeric_items.pivot_table(
            index=key_cols,
            columns="survey_stage",
            values="numeric_value",
            aggfunc="first",
        ).reset_index()

        if {"post_task1", "post_task2"}.issubset(wide.columns):
            for _, row in wide.iterrows():
                a = row.get("post_task1")
                b = row.get("post_task2")

                if pd.isna(a) or pd.isna(b):
                    qc_flag = QC_WARNING
                    qc_reason = "missing_value_for_change_score"
                    change = None
                    pct = None
                    n_used = int(pd.notna(a)) + int(pd.notna(b))
                else:
                    a = float(a)
                    b = float(b)
                    change = round(b - a, 6)
                    pct = round(((b - a) / abs(a)) * 100.0, 6) if a != 0 else None
                    n_used = 2
                    qc_flag = QC_PASS
                    qc_reason = "change_score_computed"

                rows.append(
                    SurveyChangeScoreRow(
                        session_id=str(row["session_id"]),
                        participant_id=str(row["participant_id"]),
                        light_condition=str(row["light_condition"]),
                        time_cluster=str(row["time_cluster"]),
                        comparison="post_task2_minus_post_task1",
                        level="item",
                        domain=str(row["domain"]),
                        variable_id=str(row["item_id"]),
                        reference_value=None if pd.isna(row.get("post_task1")) else round(float(row.get("post_task1")), 6),
                        comparison_value=None if pd.isna(row.get("post_task2")) else round(float(row.get("post_task2")), 6),
                        change_value=change,
                        pct_change_value=pct,
                        n_values_used=n_used,
                        qc_flag=qc_flag,
                        qc_reason=qc_reason,
                    )
                )

    # Domain descriptive score changes.
    if not score_df.empty:
        key_cols = [
            "session_id",
            "participant_id",
            "light_condition",
            "time_cluster",
            "domain",
            "score_name",
        ]

        wide_scores = score_df.pivot_table(
            index=key_cols,
            columns="survey_stage",
            values="score_value",
            aggfunc="first",
        ).reset_index()

        comparisons = [
            ("post_task2_minus_post_task1", "post_task1", "post_task2"),
            ("post_task1_minus_pre_experiment_context", "pre_experiment_context", "post_task1"),
            ("post_task2_minus_pre_experiment_context", "pre_experiment_context", "post_task2"),
        ]

        for comparison_name, ref_col, comp_col in comparisons:
            if ref_col not in wide_scores.columns or comp_col not in wide_scores.columns:
                continue

            for _, row in wide_scores.iterrows():
                a = row.get(ref_col)
                b = row.get(comp_col)

                if pd.isna(a) or pd.isna(b):
                    continue

                a = float(a)
                b = float(b)
                change = round(b - a, 6)
                pct = round(((b - a) / abs(a)) * 100.0, 6) if a != 0 else None

                rows.append(
                    SurveyChangeScoreRow(
                        session_id=str(row["session_id"]),
                        participant_id=str(row["participant_id"]),
                        light_condition=str(row["light_condition"]),
                        time_cluster=str(row["time_cluster"]),
                        comparison=comparison_name,
                        level="domain_descriptive_score",
                        domain=str(row["domain"]),
                        variable_id=str(row["score_name"]),
                        reference_value=round(a, 6),
                        comparison_value=round(b, 6),
                        change_value=change,
                        pct_change_value=pct,
                        n_values_used=2,
                        qc_flag=QC_PASS,
                        qc_reason="domain_descriptive_change_computed",
                    )
                )

    return rows


def validate_chronology(stage_timestamps: dict[str, pd.Timestamp | None]) -> tuple[bool, str]:
    pre = stage_timestamps.get("pre_experiment_context")
    p1 = stage_timestamps.get("post_task1")
    p2 = stage_timestamps.get("post_task2")

    if pre is None or p1 is None or p2 is None:
        return False, "one_or_more_survey_timestamps_missing"

    if pre < p1 < p2:
        return True, "pre_experiment_context_before_post_task1_before_post_task2"

    return False, "invalid_survey_chronology"

def build_session_qc(
    meta: pd.Series,
    stage_dfs: dict[str, pd.DataFrame | None],
    stage_status: dict[str, str],
    stage_timestamps: dict[str, pd.Timestamp | None],
    item_rows: list[SurveyItemLongRow],
) -> SurveyQCRow:
    chronology_valid, chronology_reason = validate_chronology(stage_timestamps)

    missing_stage_count = sum(stage_status.get(stage) != "readable" for stage in SURVEY_FILES)

    duplicate_submission_count = 0
    for stage, df in stage_dfs.items():
        if df is not None and len(df) > 1:
            duplicate_submission_count += int(len(df) - 1)

    n_missing_items = sum(r.missing_response for r in item_rows)
    n_numeric_items = sum(r.parsed_numeric for r in item_rows)

    flags = []
    reasons = []

    for stage in SURVEY_FILES:
        if stage_status.get(stage) != "readable":
            flags.append(QC_FAIL)
            reasons.append(f"{stage}_{stage_status.get(stage)}")
        else:
            flags.append(QC_PASS)

    if not chronology_valid:
        flags.append(QC_WARNING)
        reasons.append(chronology_reason)

    if duplicate_submission_count > 0:
        flags.append(QC_WARNING)
        reasons.append("duplicate_submissions_latest_used")

    if n_missing_items > 0:
        flags.append(QC_WARNING)
        reasons.append(f"missing_item_responses_{n_missing_items}")

    severity = {
        QC_PASS: 0,
        QC_WARNING: 1,
        QC_LOW_CONFIDENCE: 2,
        QC_EXCLUDE: 3,
        QC_FAIL: 4,
    }

    qc_flag = max(flags, key=lambda f: severity.get(f, 4)) if flags else QC_FAIL
    qc_reason = ";".join(reasons) if reasons else "survey_inputs_valid"

    return SurveyQCRow(
        session_id=str(meta["session_id"]),
        participant_id=str(meta["participant_id"]),
        light_condition=str(meta["light_condition"]),
        time_cluster=str(meta["time_cluster"]),

        has_pre_experiment_context=stage_dfs.get("pre_experiment_context") is not None,
        has_post_task1=stage_dfs.get("post_task1") is not None,
        has_post_task2=stage_dfs.get("post_task2") is not None,

        pre_experiment_context_readable=stage_status.get("pre_experiment_context") == "readable",
        post_task1_readable=stage_status.get("post_task1") == "readable",
        post_task2_readable=stage_status.get("post_task2") == "readable",

        pre_experiment_context_n_rows=int(len(stage_dfs["pre_experiment_context"])) if stage_dfs.get("pre_experiment_context") is not None else 0,
        post_task1_n_rows=int(len(stage_dfs["post_task1"])) if stage_dfs.get("post_task1") is not None else 0,
        post_task2_n_rows=int(len(stage_dfs["post_task2"])) if stage_dfs.get("post_task2") is not None else 0,

        pre_experiment_context_timestamp_local=iso_or_none(stage_timestamps.get("pre_experiment_context")),
        post_task1_timestamp_local=iso_or_none(stage_timestamps.get("post_task1")),
        post_task2_timestamp_local=iso_or_none(stage_timestamps.get("post_task2")),

        chronology_valid=chronology_valid,
        missing_stage_count=missing_stage_count,
        duplicate_submission_count=duplicate_submission_count,

        n_item_rows=len(item_rows),
        n_missing_item_responses=n_missing_items,
        n_numeric_items=n_numeric_items,

        qc_flag=qc_flag,
        qc_reason=qc_reason,
    )


def process_all_sessions(
    sessions_root: Path,
    metadata_df: pd.DataFrame,
    warnings: list[WarningRow],
) -> tuple[
    list[SurveyInventoryRow],
    list[SurveyItemLongRow],
    list[SurveyQCRow],
]:
    item_map = build_item_dictionary()

    inventory_rows: list[SurveyInventoryRow] = []
    item_rows_all: list[SurveyItemLongRow] = []
    qc_rows: list[SurveyQCRow] = []

    for _, meta in metadata_df.sort_values("session_id").iterrows():
        session_id = str(meta["session_id"])
        survey_dir = sessions_root / session_id / "surveys"

        stage_dfs: dict[str, pd.DataFrame | None] = {}
        stage_status: dict[str, str] = {}
        stage_timestamps: dict[str, pd.Timestamp | None] = {}
        session_item_rows: list[SurveyItemLongRow] = []

        for stage, filename in SURVEY_FILES.items():
            path = resolve_survey_path(survey_dir, stage, session_id, warnings)
            df, status = read_survey_file(path, session_id, stage, warnings)

            stage_dfs[stage] = df if status == "readable" else None
            stage_status[stage] = status

            if df is not None and not df.empty and "timestamp" in df.columns:
                timestamp = parse_timestamp_to_local(df.iloc[-1]["timestamp"])
            else:
                timestamp = None

            stage_timestamps[stage] = timestamp

            inventory_rows.append(
                make_inventory_row(meta, stage, path, df, status)
            )

            stage_item_rows = extract_item_rows_for_stage(
                meta=meta,
                stage=stage,
                df=df if status == "readable" else None,
                item_map=item_map,
                warnings=warnings,
                file_path=path,
            )

            session_item_rows.extend(stage_item_rows)

        item_rows_all.extend(session_item_rows)

        qc_rows.append(
            build_session_qc(
                meta=meta,
                stage_dfs=stage_dfs,
                stage_status=stage_status,
                stage_timestamps=stage_timestamps,
                item_rows=session_item_rows,
            )
        )

    return inventory_rows, item_rows_all, qc_rows


def validate_outputs(
    metadata_df: pd.DataFrame,
    inventory_rows: list[SurveyInventoryRow],
    item_rows: list[SurveyItemLongRow],
    qc_rows: list[SurveyQCRow],
    score_rows: list[SurveyNumericScoreRow],
    change_rows: list[SurveyChangeScoreRow],
) -> dict[str, Any]:
    errors = []
    warnings = []

    expected_sessions = int(metadata_df["session_id"].nunique())
    expected_inventory_rows = expected_sessions * 3

    if len(inventory_rows) != expected_inventory_rows:
        errors.append(
            f"Expected {expected_inventory_rows} survey inventory rows, found {len(inventory_rows)}."
        )

    if len(qc_rows) != expected_sessions:
        errors.append(
            f"Expected {expected_sessions} survey QC rows, found {len(qc_rows)}."
        )

    qc_df = pd.DataFrame([asdict(r) for r in qc_rows])
    item_df = pd.DataFrame([asdict(r) for r in item_rows])
    score_df = pd.DataFrame([asdict(r) for r in score_rows])

    if not qc_df.empty:
        n_fail = int((qc_df["qc_flag"] == QC_FAIL).sum())
        n_warning = int((qc_df["qc_flag"] == QC_WARNING).sum())

        if n_fail > 0:
            errors.append(f"{n_fail} sessions failed survey QC.")
        if n_warning > 0:
            warnings.append(f"{n_warning} sessions have warning-level survey QC.")

    if not item_df.empty:
        unmapped = int((item_df["domain"] == "unmapped").sum())
        missing = int(item_df["missing_response"].sum())
        unparsed_numeric = int(
            (
                ~item_df["parsed_numeric"]
                & ~item_df["response_type"].isin(["categorical", "unknown"])
                & ~item_df["missing_response"]
            ).sum()
        )

        if unmapped > 0:
            warnings.append(f"{unmapped} survey item rows came from unmapped columns.")
        if missing > 0:
            warnings.append(f"{missing} survey item rows have missing responses.")
        if unparsed_numeric > 0:
            warnings.append(f"{unparsed_numeric} numeric/ordinal survey responses could not be parsed.")

    if not score_df.empty:
        low_scores = int(
            score_df["qc_flag"]
            .isin([QC_LOW_CONFIDENCE, QC_EXCLUDE, QC_FAIL])
            .sum()
        )
        if low_scores > 0:
            warnings.append(f"{low_scores} descriptive score rows are low confidence/excluded/failed.")

    return {
        "script": "code/process/surveys.py",
        "run_timestamp_utc": utc_now_iso(),
        "expected_sessions": expected_sessions,
        "expected_inventory_rows": expected_inventory_rows,
        "n_inventory_rows": len(inventory_rows),
        "n_item_long_rows": len(item_rows),
        "n_session_qc_rows": len(qc_rows),
        "n_numeric_score_rows": len(score_rows),
        "n_change_score_rows": len(change_rows),
        "n_session_qc_pass": int((qc_df["qc_flag"] == QC_PASS).sum()) if not qc_df.empty else 0,
        "n_session_qc_warning": int((qc_df["qc_flag"] == QC_WARNING).sum()) if not qc_df.empty else 0,
        "n_session_qc_low_confidence": int((qc_df["qc_flag"] == QC_LOW_CONFIDENCE).sum()) if not qc_df.empty else 0,
        "n_session_qc_excluded": int((qc_df["qc_flag"] == QC_EXCLUDE).sum()) if not qc_df.empty else 0,
        "n_session_qc_fail": int((qc_df["qc_flag"] == QC_FAIL).sum()) if not qc_df.empty else 0,
        "validation_passed": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }


def create_figures(
    item_rows: list[SurveyItemLongRow],
    score_rows: list[SurveyNumericScoreRow],
    outputs: Path,
) -> None:
    import matplotlib.pyplot as plt

    item_df = pd.DataFrame([asdict(r) for r in item_rows])
    score_df = pd.DataFrame([asdict(r) for r in score_rows])

    if not item_df.empty:
        missing = (
            item_df.groupby(["survey_stage", "domain"])["missing_response"]
            .mean()
            .reset_index()
        )
        missing["missing_pct"] = missing["missing_response"] * 100.0

        pivot = missing.pivot_table(
            index="domain",
            columns="survey_stage",
            values="missing_pct",
            fill_value=0,
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(pivot.values, aspect="auto")

        ax.set_title("Survey Missingness by Stage and Domain")
        ax.set_xlabel("Survey stage")
        ax.set_ylabel("Domain")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)

        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Missing responses (%)")

        fig.tight_layout()
        path = outputs / "figures_svg" / "surveys" / "fig_survey_missingness_heatmap.svg"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="svg")
        plt.close(fig)

    if not score_df.empty:
        plot_df = score_df[
            score_df["score_value"].notna()
            & score_df["survey_stage"].isin(["post_task1", "post_task2"])
        ].copy()

        if not plot_df.empty:
            summary = (
                plot_df.groupby(["survey_stage", "light_condition", "domain"])["score_value"]
                .agg(["mean", "sem", "count"])
                .reset_index()
            )

            selected_domains = [
                "task_performance",
                "general_experience",
                "cognitive_emotional_state",
                "thermal",
                "air_quality",
                "visual",
                "acoustics",
            ]

            summary = summary[summary["domain"].isin(selected_domains)]

            for domain in selected_domains:
                sub = summary[summary["domain"] == domain]
                if sub.empty:
                    continue

                fig, ax = plt.subplots(figsize=(7, 4.5))

                for condition, cond_df in sub.groupby("light_condition"):
                    cond_df = cond_df.sort_values("survey_stage")
                    x = range(len(cond_df))
                    ax.errorbar(
                        x,
                        cond_df["mean"],
                        yerr=cond_df["sem"].fillna(0),
                        marker="o",
                        label=f"{condition}",
                    )

                ax.set_title(f"Survey Descriptive Domain Score: {domain}")
                ax.set_xlabel("Survey stage")
                ax.set_ylabel("Descriptive mean score")
                ax.set_xticks([0, 1])
                ax.set_xticklabels(["post_task1", "post_task2"])
                ax.legend()
                fig.tight_layout()

                path = outputs / "figures_svg" / "surveys" / f"fig_survey_{domain}_post_task_profiles.svg"
                fig.savefig(path, format="svg")
                plt.close(fig)


def create_report_fragment(
    validation_report: dict[str, Any],
    qc_rows: list[SurveyQCRow],
    outputs: Path,
) -> None:
    qc_df = pd.DataFrame([asdict(r) for r in qc_rows])

    if qc_df.empty:
        table_html = "<p>No survey QC rows generated.</p>"
    else:
        cols = [
            "session_id",
            "light_condition",
            "time_cluster",
            "pre_experiment_context_timestamp_local",
            "post_task1_timestamp_local",
            "post_task2_timestamp_local",
            "chronology_valid",
            "n_item_rows",
            "n_missing_item_responses",
            "n_numeric_items",
            "qc_flag",
            "qc_reason",
        ]
        table_html = qc_df[cols].to_html(index=False, escape=True)

    status = "PASS" if validation_report["validation_passed"] else "FAIL"

    html = f"""
<section id="surveys">
  <h2>Survey Processing and QC</h2>
  <p><strong>Validation status:</strong> {status}</p>
  <p><strong>Inventory rows:</strong> {validation_report["n_inventory_rows"]}</p>
  <p><strong>Item-long rows:</strong> {validation_report["n_item_long_rows"]}</p>
  <p><strong>Numeric score rows:</strong> {validation_report["n_numeric_score_rows"]}</p>
  <p><strong>Change-score rows:</strong> {validation_report["n_change_score_rows"]}</p>
  <p><strong>Session QC pass:</strong> {validation_report["n_session_qc_pass"]}</p>
  <p><strong>Session QC warning:</strong> {validation_report["n_session_qc_warning"]}</p>
  <p><strong>Session QC fail:</strong> {validation_report["n_session_qc_fail"]}</p>

  <h3>Session-Level Survey QC</h3>
  {table_html}
</section>
""".strip()

    path = outputs / "report_fragments" / "surveys_fragment.html"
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
            "script": "code/process/surveys.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": validation_report["validation_passed"],
            "outputs": {
                "survey_raw_inventory": "outputs/inventory/survey_raw_inventory.csv",
                "survey_item_long": "outputs/matrices/surveys/survey_item_long.csv",
                "survey_item_wide": "outputs/matrices/surveys/survey_item_wide.csv",
                "survey_numeric_scores": "outputs/matrices/surveys/survey_numeric_scores.csv",
                "survey_change_scores": "outputs/matrices/surveys/survey_change_scores.csv",
                "survey_item_dictionary": "outputs/matrices/surveys/survey_item_dictionary.csv",
                "survey_qc_matrix": "outputs/qc/surveys/survey_qc_matrix.csv",
                "survey_validation_report": "outputs/validation/survey_validation_report.json",
                "survey_report_fragment": "outputs/report_fragments/surveys_fragment.html",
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
        description="Run NEUROSYNC survey pipeline."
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
        help="Path to validated metadata matrix.",
    )

    parser.add_argument(
        "--timeline-matrix",
        type=Path,
        default=Path("outputs/matrices/timeline/timeline_phase_matrix.csv"),
        help="Path to validated timeline phase matrix. Currently used for contract checking.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    sessions_root = args.sessions.resolve()
    outputs = args.outputs.resolve()
    metadata_matrix = args.metadata_matrix.resolve()
    timeline_matrix = args.timeline_matrix.resolve()

    if not sessions_root.exists():
        print(f"ERROR: sessions directory does not exist: {sessions_root}", file=sys.stderr)
        return 2

    if not metadata_matrix.exists():
        print(f"ERROR: metadata matrix does not exist: {metadata_matrix}", file=sys.stderr)
        return 2

    if not timeline_matrix.exists():
        print(f"ERROR: timeline matrix does not exist: {timeline_matrix}", file=sys.stderr)
        return 2

    ensure_dirs(outputs)

    metadata_df = pd.read_csv(metadata_matrix)
    _timeline_df = pd.read_csv(timeline_matrix)

    required_meta = {
        "session_id",
        "participant_id",
        "light_condition",
        "time_cluster",
    }

    missing_meta = required_meta.difference(metadata_df.columns)
    if missing_meta:
        print(f"ERROR: metadata matrix missing columns: {sorted(missing_meta)}", file=sys.stderr)
        return 2

    warnings: list[WarningRow] = []

    inventory_rows, item_rows, qc_rows = process_all_sessions(
        sessions_root=sessions_root,
        metadata_df=metadata_df,
        warnings=warnings,
    )

    item_dictionary_rows = make_dictionary_rows(build_item_dictionary())
    score_rows = build_numeric_scores(item_rows)
    change_rows = build_change_scores(item_rows, score_rows)
    wide_df = build_wide_matrix(item_rows)

    validation_report = validate_outputs(
        metadata_df=metadata_df,
        inventory_rows=inventory_rows,
        item_rows=item_rows,
        qc_rows=qc_rows,
        score_rows=score_rows,
        change_rows=change_rows,
    )

    inventory_path = outputs / "inventory" / "survey_raw_inventory.csv"
    item_long_path = outputs / "matrices" / "surveys" / "survey_item_long.csv"
    item_wide_path = outputs / "matrices" / "surveys" / "survey_item_wide.csv"
    score_path = outputs / "matrices" / "surveys" / "survey_numeric_scores.csv"
    change_path = outputs / "matrices" / "surveys" / "survey_change_scores.csv"
    dictionary_path = outputs / "matrices" / "surveys" / "survey_item_dictionary.csv"
    qc_path = outputs / "qc" / "surveys" / "survey_qc_matrix.csv"
    validation_path = outputs / "validation" / "survey_validation_report.json"

    write_csv_dataclass(inventory_path, inventory_rows)
    write_csv_dataclass(item_long_path, item_rows)
    write_csv_dataclass(score_path, score_rows)
    write_csv_dataclass(change_path, change_rows)
    write_csv_dataclass(dictionary_path, item_dictionary_rows)
    write_csv_dataclass(qc_path, qc_rows)

    item_wide_path.parent.mkdir(parents=True, exist_ok=True)
    wide_df.to_csv(item_wide_path, index=False)

    validation_path.write_text(
        json.dumps(validation_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    create_figures(item_rows, score_rows, outputs)
    create_report_fragment(validation_report, qc_rows, outputs)
    append_warnings(outputs, warnings)
    update_manifest(outputs, validation_report)

    print("\nNEUROSYNC survey pipeline completed.")
    print(f"Inventory rows: {validation_report['n_inventory_rows']}")
    print(f"Item-long rows: {validation_report['n_item_long_rows']}")
    print(f"Numeric score rows: {validation_report['n_numeric_score_rows']}")
    print(f"Change-score rows: {validation_report['n_change_score_rows']}")
    print(f"Session QC rows: {validation_report['n_session_qc_rows']}")
    print(f"Session QC pass: {validation_report['n_session_qc_pass']}")
    print(f"Session QC warning: {validation_report['n_session_qc_warning']}")
    print(f"Session QC fail: {validation_report['n_session_qc_fail']}")
    print(f"Validation passed: {validation_report['validation_passed']}")

    print("\nCreated:")
    print(f"  - {inventory_path}")
    print(f"  - {item_long_path}")
    print(f"  - {item_wide_path}")
    print(f"  - {score_path}")
    print(f"  - {change_path}")
    print(f"  - {dictionary_path}")
    print(f"  - {qc_path}")
    print(f"  - {validation_path}")
    print(f"  - {outputs / 'figures_svg/surveys/fig_survey_missingness_heatmap.svg'}")
    print(f"  - {outputs / 'report_fragments/surveys_fragment.html'}")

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