#!/usr/bin/env python3
"""
NEUROSYNC processing step wearable: Empatica wrist physiology

Behaviour
---------
1. A phase without samples yields missing features, not an error.
2. Every feature extraction branch returns the same keys.
3. Empty or incomplete modality data are recorded as QC states.
4. Phase-level coverage is computed separately for ACC, BVP, EDA, and TEMP.
5. Output matrices keep missing values missing (never zero-filled).

Inputs
------
dataset/sessions/<session_id>/physiology/acc.csv
dataset/sessions/<session_id>/physiology/bvp.csv
dataset/sessions/<session_id>/physiology/eda.csv
dataset/sessions/<session_id>/physiology/temp.csv

outputs/matrices/metadata/session_metadata_matrix.csv
outputs/matrices/timeline/timeline_phase_matrix.csv

Run
---
Usually run as a pipeline step: python code/run_pipeline.py --step wearable
Direct call (here `outputs` is a working folder):
python code/process/wearable.py \
  --sessions data/dataset/sessions \
  --outputs outputs \
  --metadata-matrix outputs/matrices/metadata/session_metadata_matrix.csv \
  --timeline-matrix outputs/matrices/timeline/timeline_phase_matrix.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LOCAL_TIMEZONE = "Europe/Rome"

EMPATICA_FILES = {
    "acc": "acc.csv",
    "bvp": "bvp.csv",
    "eda": "eda.csv",
    "temp": "temp.csv",
}

PLAUSIBILITY = {
    "eda": {"min": 0.01, "max": 60.0},
    "temp": {"min": 20.0, "max": 45.0},
    "bvp": {"min": None, "max": None},
}

COVERAGE_THRESHOLDS = {
    "pass": 80.0,
    "warning": 60.0,
    "low_confidence": 50.0,
}

MIN_VALID_SAMPLES_FOR_FEATURE = 3
FLATLINE_UNIQUE_THRESHOLD = 3
HIGH_MOTION_ENMO_G = 0.20


@dataclass
class WarningRow:
    timestamp_utc: str
    level: str
    category: str
    session_id: str | None
    file_path: str | None
    message: str


@dataclass
class EmpaticaInventoryRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    modality: str
    file_path: str
    file_exists: bool
    file_size_bytes: int | None
    readable: bool
    n_rows: int | None
    n_columns: int | None
    columns: str | None
    start_time_local: str | None
    end_time_local: str | None
    inferred_sampling_rate_hz: float | None
    read_status: str


@dataclass
class EmpaticaQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str

    has_acc: bool
    has_bvp: bool
    has_eda: bool
    has_temp: bool

    acc_readable: bool
    bvp_readable: bool
    eda_readable: bool
    temp_readable: bool

    acc_n_rows: int
    bvp_n_rows: int
    eda_n_rows: int
    temp_n_rows: int

    acc_sampling_rate_hz: float | None
    bvp_sampling_rate_hz: float | None
    eda_sampling_rate_hz: float | None
    temp_sampling_rate_hz: float | None

    eda_valid_pct_global: float | None
    temp_valid_pct_global: float | None
    bvp_valid_pct_global: float | None
    acc_valid_pct_global: float | None
    acc_high_motion_pct_global: float | None

    qc_flag: str
    qc_reason: str


@dataclass
class EmpaticaPhaseCoverageRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    phase_order: int
    phase_name: str
    phase_type: str
    modality: str

    expected_duration_sec: float
    n_samples: int
    n_valid_samples: int
    inferred_sampling_rate_hz: float | None
    expected_samples: float | None
    coverage_pct: float
    valid_pct: float

    qc_flag: str
    qc_reason: str


@dataclass
class EmpaticaMinuteFeatureRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    minute_start_local: str
    minute_end_local: str

    eda_mean: float | None
    eda_sd: float | None
    eda_slope_per_min: float | None
    eda_n_samples: int
    eda_valid_pct: float | None
    eda_qc_flag: str

    bvp_mean: float | None
    bvp_sd: float | None
    bvp_abs_mean: float | None
    bvp_n_samples: int
    bvp_valid_pct: float | None
    bvp_qc_flag: str

    temp_mean: float | None
    temp_sd: float | None
    temp_slope_per_min: float | None
    temp_n_samples: int
    temp_valid_pct: float | None
    temp_qc_flag: str

    acc_enmo_mean: float | None
    acc_enmo_sd: float | None
    acc_high_motion_pct: float | None
    acc_n_samples: int
    acc_valid_pct: float | None
    acc_qc_flag: str


@dataclass
class EmpaticaPhaseFeatureRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str

    phase_order: int
    phase_name: str
    phase_type: str
    start_time_local: str
    end_time_local: str
    duration_min: float

    eda_mean: float | None
    eda_median: float | None
    eda_sd: float | None
    eda_min: float | None
    eda_max: float | None
    eda_slope_per_min: float | None
    eda_n_samples: int
    eda_valid_pct: float | None
    eda_coverage_pct: float | None
    eda_qc_flag: str

    bvp_mean: float | None
    bvp_sd: float | None
    bvp_abs_mean: float | None
    bvp_abs_median: float | None
    bvp_n_samples: int
    bvp_valid_pct: float | None
    bvp_coverage_pct: float | None
    bvp_qc_flag: str

    temp_mean: float | None
    temp_median: float | None
    temp_sd: float | None
    temp_slope_per_min: float | None
    temp_n_samples: int
    temp_valid_pct: float | None
    temp_coverage_pct: float | None
    temp_qc_flag: str

    acc_enmo_mean: float | None
    acc_enmo_median: float | None
    acc_enmo_sd: float | None
    acc_high_motion_pct: float | None
    acc_n_samples: int
    acc_valid_pct: float | None
    acc_coverage_pct: float | None
    acc_qc_flag: str

    phase_qc_flag: str
    phase_qc_reason: str


@dataclass
class ArtifactWindowRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    window_start_local: str
    window_end_local: str
    artifact_type: str
    acc_enmo_mean: float | None
    acc_high_motion_pct: float | None
    qc_flag: str
    reason: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for sub in [
        "inventory",
        "matrices/empatica",
        "qc/empatica",
        "validation",
        "figures_svg/empatica",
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


def safe_float(value: Any, digits: int = 6) -> float | None:
    try:
        x = float(value)
    except Exception:
        return None

    if not np.isfinite(x):
        return None

    return round(x, digits)


def parse_datetime_to_local(series: pd.Series) -> pd.Series:
    """
    Parse timestamps to Europe/Rome.

    Logic:
    - If strings contain explicit timezone information, parse as UTC-aware and convert.
    - If strings appear naive, localize as Europe/Rome.
    """
    s = series.astype(str).str.strip()

    tz_pattern = re.compile(r"(Z$|[+-]\d{2}:?\d{2}$)")
    has_tz = s.map(lambda x: bool(tz_pattern.search(x))).mean() > 0.5

    if has_tz:
        ts = pd.to_datetime(s, errors="coerce", utc=True)
        return ts.dt.tz_convert(LOCAL_TIMEZONE)

    ts = pd.to_datetime(s, errors="coerce")
    try:
        return ts.dt.tz_localize(
            LOCAL_TIMEZONE,
            nonexistent="shift_forward",
            ambiguous="NaT",
        )
    except Exception:
        return ts


def parse_single_time_to_local(value: Any) -> pd.Timestamp:
    if pd.isna(value):
        return pd.NaT

    text = str(value).strip()
    tz_pattern = re.compile(r"(Z$|[+-]\d{2}:?\d{2}$)")

    if tz_pattern.search(text):
        ts = pd.to_datetime(text, errors="coerce", utc=True)
        if pd.isna(ts):
            return pd.NaT
        return pd.Timestamp(ts).tz_convert(LOCAL_TIMEZONE)

    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        return pd.NaT

    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        try:
            return ts.tz_localize(LOCAL_TIMEZONE)
        except Exception:
            return pd.NaT

    return ts.tz_convert(LOCAL_TIMEZONE)


def iso_or_none(ts: Any) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).isoformat()


def infer_sampling_rate_hz(timestamp_local: pd.Series) -> float | None:
    ts = pd.Series(timestamp_local).dropna().sort_values()

    if len(ts) < 3:
        return None

    diffs = ts.diff().dropna().dt.total_seconds()
    diffs = diffs[(diffs > 0) & np.isfinite(diffs)]

    if diffs.empty:
        return None

    median_dt = float(diffs.median())

    if median_dt <= 0:
        return None

    return round(1.0 / median_dt, 6)


def coverage_flag(coverage_pct: float) -> tuple[str, str]:
    if coverage_pct >= COVERAGE_THRESHOLDS["pass"]:
        return "pass", "coverage_strong"
    if coverage_pct >= COVERAGE_THRESHOLDS["warning"]:
        return "warning", "coverage_usable_with_warning"
    if coverage_pct >= COVERAGE_THRESHOLDS["low_confidence"]:
        return "low_confidence", "coverage_low_confidence"
    return "exclude_from_specific_analysis", "insufficient_phase_coverage"


def valid_pct_flag(valid_pct: float | None) -> str:
    if valid_pct is None or pd.isna(valid_pct):
        return "fail"
    if valid_pct >= 80:
        return "pass"
    if valid_pct >= 60:
        return "warning"
    if valid_pct >= 50:
        return "low_confidence"
    return "exclude_from_specific_analysis"


def combine_qc_flags(flags: list[str]) -> str:
    severity = {
        "pass": 0,
        "corrected": 1,
        "warning": 1,
        "low_confidence": 2,
        "exclude_from_specific_analysis": 3,
        "fail": 4,
    }

    clean = [f for f in flags if f]

    if not clean:
        return "fail"

    return max(clean, key=lambda f: severity.get(f, 4))


def numeric_summary(values: pd.Series) -> dict[str, float | None]:
    v = pd.to_numeric(values, errors="coerce").dropna()
    v = v[np.isfinite(v)]

    if len(v) == 0:
        return {
            "mean": None,
            "median": None,
            "sd": None,
            "min": None,
            "max": None,
            "abs_mean": None,
            "abs_median": None,
        }

    return {
        "mean": safe_float(v.mean()),
        "median": safe_float(v.median()),
        "sd": safe_float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "min": safe_float(v.min()),
        "max": safe_float(v.max()),
        "abs_mean": safe_float(v.abs().mean()),
        "abs_median": safe_float(v.abs().median()),
    }


def flatline_flag(values: pd.Series) -> bool:
    v = pd.to_numeric(values, errors="coerce").dropna()

    if len(v) < 10:
        return False

    return v.nunique() <= FLATLINE_UNIQUE_THRESHOLD


def slope_per_minute(times: pd.Series, values: pd.Series) -> float | None:
    if times is None or values is None:
        return None

    df = pd.DataFrame({"t": times, "v": values}).dropna()

    if len(df) < MIN_VALID_SAMPLES_FOR_FEATURE:
        return None

    df = df[np.isfinite(pd.to_numeric(df["v"], errors="coerce"))]

    if len(df) < MIN_VALID_SAMPLES_FOR_FEATURE:
        return None

    t0 = df["t"].min()
    x = (df["t"] - t0).dt.total_seconds().to_numpy() / 60.0
    y = pd.to_numeric(df["v"], errors="coerce").to_numpy(dtype=float)

    if len(np.unique(x)) < 2:
        return None

    try:
        slope = np.polyfit(x, y, deg=1)[0]
    except Exception:
        return None

    return safe_float(slope)


def empty_scalar_result(
    n_samples: int = 0,
    n_valid: int = 0,
    valid_pct: float | None = None,
    qc_flag: str = "fail",
    qc_reason: str = "missing_or_empty_modality",
) -> dict[str, Any]:
    empty_times = pd.Series(dtype="datetime64[ns]")
    empty_values = pd.Series(dtype=float)
    empty_df = pd.DataFrame()

    return {
        "mean": None,
        "median": None,
        "sd": None,
        "min": None,
        "max": None,
        "abs_mean": None,
        "abs_median": None,
        "n_samples": n_samples,
        "n_valid": n_valid,
        "valid_pct": valid_pct,
        "times": empty_times,
        "values": empty_values,
        "sub": empty_df,
        "valid_sub": empty_df,
        "qc_flag": qc_flag,
        "qc_reason": qc_reason,
    }


def extract_scalar_features(
    df: pd.DataFrame | None,
    modality: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, Any]:
    """
    Always returns the same keys.

    This prevents crashes when a modality exists but:
    - has no samples in a phase,
    - has no valid samples,
    - is empty,
    - is missing a derived feature such as acc_enmo_g.
    """
    if df is None or df.empty:
        return empty_scalar_result(
            n_samples=0,
            n_valid=0,
            valid_pct=None,
            qc_flag="fail",
            qc_reason="missing_or_empty_modality",
        )

    sub = df[
        (df["timestamp_local"] >= start)
        & (df["timestamp_local"] < end)
    ].copy()

    if sub.empty:
        return empty_scalar_result(
            n_samples=0,
            n_valid=0,
            valid_pct=0.0,
            qc_flag="exclude_from_specific_analysis",
            qc_reason="no_samples_in_window",
        )

    if "valid_raw" in sub.columns:
        valid_sub = sub[sub["valid_raw"]].copy()
    else:
        valid_sub = sub.copy()

    n_samples = int(len(sub))
    n_valid = int(len(valid_sub))
    valid_pct = round(float((n_valid / n_samples) * 100.0), 6) if n_samples > 0 else 0.0

    if n_valid < MIN_VALID_SAMPLES_FOR_FEATURE:
        return empty_scalar_result(
            n_samples=n_samples,
            n_valid=n_valid,
            valid_pct=valid_pct,
            qc_flag="exclude_from_specific_analysis",
            qc_reason="insufficient_valid_samples",
        )

    if modality == "acc":
        if "acc_enmo_g" not in valid_sub.columns:
            return empty_scalar_result(
                n_samples=n_samples,
                n_valid=n_valid,
                valid_pct=valid_pct,
                qc_flag="fail",
                qc_reason="acc_enmo_missing",
            )
        values = valid_sub["acc_enmo_g"]
    else:
        if "values" not in valid_sub.columns:
            return empty_scalar_result(
                n_samples=n_samples,
                n_valid=n_valid,
                valid_pct=valid_pct,
                qc_flag="fail",
                qc_reason=f"{modality}_values_column_missing",
            )
        values = valid_sub["values"]

    if modality != "acc" and flatline_flag(values):
        qc_flag = "warning"
        qc_reason = "possible_flatline"
    else:
        qc_flag = valid_pct_flag(valid_pct)
        qc_reason = "validity_threshold"

    summary = numeric_summary(values)

    return {
        **summary,
        "n_samples": n_samples,
        "n_valid": n_valid,
        "valid_pct": valid_pct,
        "times": valid_sub["timestamp_local"] if len(valid_sub) else pd.Series(dtype="datetime64[ns]"),
        "values": values if len(valid_sub) else pd.Series(dtype=float),
        "sub": sub,
        "valid_sub": valid_sub,
        "qc_flag": qc_flag,
        "qc_reason": qc_reason,
    }


def read_empatica_file(
    path: Path,
    modality: str,
    session_id: str,
    warnings: list[WarningRow],
) -> tuple[pd.DataFrame | None, str]:
    if not path.exists():
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="empatica_missing_file",
                session_id=session_id,
                file_path=str(path),
                message=f"{modality} file missing.",
            )
        )
        return None, "missing"

    if path.stat().st_size == 0:
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="empatica_empty_file",
                session_id=session_id,
                file_path=str(path),
                message=f"{modality} file exists but is empty.",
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
                category="empatica_read_error",
                session_id=session_id,
                file_path=str(path),
                message=repr(exc),
            )
        )
        return None, f"read_error: {repr(exc)}"

    if df.empty:
        return df, "readable_empty_table"

    if "datetime" not in df.columns:
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="empatica_missing_datetime_column",
                session_id=session_id,
                file_path=str(path),
                message=f"{modality} file missing datetime column.",
            )
        )
        return df, "missing_datetime_column"

    required = {"x", "y", "z"} if modality == "acc" else {"values"}
    missing = required.difference(df.columns)

    if missing:
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="empatica_missing_required_columns",
                session_id=session_id,
                file_path=str(path),
                message=f"{modality} missing columns: {sorted(missing)}",
            )
        )
        return df, f"missing_required_columns: {sorted(missing)}"

    df = df.copy()
    df["timestamp_local"] = parse_datetime_to_local(df["datetime"])
    df = df.dropna(subset=["timestamp_local"])
    df = df.sort_values("timestamp_local")
    df = df.drop_duplicates(subset=["timestamp_local"])

    if df.empty:
        return df, "readable_but_no_valid_timestamps"

    if modality == "acc":
        for col in ["x", "y", "z"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["valid_raw"] = df[["x", "y", "z"]].notna().all(axis=1)

        # Infer ACC unit scale from vector magnitude.
        #
        # Common cases:
        # 1. Raw integer counts around 2048 counts/g
        # 2. Raw integer counts around 1024 counts/g
        # 3. Empatica-style raw integer counts around 64 counts/g
        # 4. m/s² export, gravity around 9.81
        # 5. already in g, gravity around 1
        #
        # Values around ±2000 are treated as 2048 counts/g and handled
        # explicitly.

        raw_mag = np.sqrt(df["x"] ** 2 + df["y"] ** 2 + df["z"] ** 2)
        finite_mag = raw_mag[np.isfinite(raw_mag)]

        median_mag = float(np.nanmedian(finite_mag)) if len(finite_mag) else np.nan

        if np.isfinite(median_mag) and 1500 <= median_mag <= 2600:
            acc_unit_scale = 2048.0
            acc_unit_inferred = "raw_counts_1g_approx_2048"
        elif np.isfinite(median_mag) and 700 <= median_mag < 1500:
            acc_unit_scale = 1024.0
            acc_unit_inferred = "raw_counts_1g_approx_1024"
        elif np.isfinite(median_mag) and 40 <= median_mag < 120:
            acc_unit_scale = 64.0
            acc_unit_inferred = "raw_counts_1g_approx_64"
        elif np.isfinite(median_mag) and 7 <= median_mag <= 12:
            acc_unit_scale = 9.80665
            acc_unit_inferred = "meters_per_second_squared"
        elif np.isfinite(median_mag) and 0.5 <= median_mag <= 2.0:
            acc_unit_scale = 1.0
            acc_unit_inferred = "g"
        else:
            acc_unit_scale = 2048.0
            acc_unit_inferred = "unknown_assumed_raw_counts_2048"

        df["x_g"] = df["x"] / acc_unit_scale
        df["y_g"] = df["y"] / acc_unit_scale
        df["z_g"] = df["z"] / acc_unit_scale

        mag_g = np.sqrt(df["x_g"] ** 2 + df["y_g"] ** 2 + df["z_g"] ** 2)

        # Euclidean Norm Minus One.
        df["acc_enmo_g"] = np.maximum(mag_g - 1.0, 0.0)

        # High-motion threshold in g.
        df["acc_high_motion"] = df["acc_enmo_g"] >= HIGH_MOTION_ENMO_G

        df["acc_unit_scale"] = acc_unit_scale
        df["acc_unit_inferred"] = acc_unit_inferred
        df["acc_median_magnitude_raw"] = median_mag

    else:
        df["values"] = pd.to_numeric(df["values"], errors="coerce")
        df["valid_raw"] = df["values"].notna() & np.isfinite(df["values"])

        limits = PLAUSIBILITY.get(modality, {"min": None, "max": None})
        low = limits["min"]
        high = limits["max"]

        if low is not None:
            df["valid_raw"] &= df["values"] >= float(low)
        if high is not None:
            df["valid_raw"] &= df["values"] <= float(high)

    return df, "readable"


def make_inventory_row(
    meta: pd.Series,
    modality: str,
    path: Path,
    df: pd.DataFrame | None,
    read_status: str,
) -> EmpaticaInventoryRow:
    file_exists = path.exists()
    size = path.stat().st_size if file_exists else None
    readable = read_status == "readable"

    if df is not None:
        n_rows = int(len(df))
        n_columns = int(len(df.columns))
        columns = json.dumps(list(df.columns), ensure_ascii=False)
    else:
        n_rows = None
        n_columns = None
        columns = None

    if df is not None and not df.empty and "timestamp_local" in df.columns:
        start_time = iso_or_none(df["timestamp_local"].min())
        end_time = iso_or_none(df["timestamp_local"].max())
        sr = infer_sampling_rate_hz(df["timestamp_local"])
    else:
        start_time = None
        end_time = None
        sr = None

    return EmpaticaInventoryRow(
        session_id=str(meta["session_id"]),
        participant_id=str(meta["participant_id"]),
        light_condition=str(meta["light_condition"]),
        time_cluster=str(meta["time_cluster"]),
        modality=modality,
        file_path=str(path),
        file_exists=file_exists,
        file_size_bytes=size,
        readable=readable,
        n_rows=n_rows,
        n_columns=n_columns,
        columns=columns,
        start_time_local=start_time,
        end_time_local=end_time,
        inferred_sampling_rate_hz=sr,
        read_status=read_status,
    )


def modality_global_valid_pct(df: pd.DataFrame | None) -> float | None:
    if df is None or df.empty or "valid_raw" not in df.columns:
        return None
    return round(float(df["valid_raw"].mean() * 100.0), 6)


def acc_high_motion_pct(df: pd.DataFrame | None) -> float | None:
    if df is None or df.empty or "acc_high_motion" not in df.columns:
        return None
    return round(float(df["acc_high_motion"].mean() * 100.0), 6)


def expected_samples_from_rate(duration_sec: float, sampling_rate_hz: float | None) -> float | None:
    if sampling_rate_hz is None or sampling_rate_hz <= 0:
        return None
    return duration_sec * sampling_rate_hz


def coverage_pct_from_samples(n_valid: int, expected_samples: float | None) -> float:
    if expected_samples is None or expected_samples <= 0:
        return 0.0
    return round(float(min(100.0, (n_valid / expected_samples) * 100.0)), 6)


def build_phase_coverage_row(
    meta: pd.Series,
    phase: pd.Series,
    modality: str,
    df: pd.DataFrame | None,
    sampling_rate_hz: float | None,
) -> EmpaticaPhaseCoverageRow:
    start = parse_single_time_to_local(phase["start_time_local"])
    end = parse_single_time_to_local(phase["end_time_local"])
    duration_sec = float((end - start).total_seconds())

    if df is None or df.empty:
        n_samples = 0
        n_valid = 0
    else:
        sub = df[
            (df["timestamp_local"] >= start)
            & (df["timestamp_local"] < end)
        ]
        n_samples = int(len(sub))
        n_valid = int(sub["valid_raw"].sum()) if "valid_raw" in sub.columns else 0

    expected_samples = expected_samples_from_rate(duration_sec, sampling_rate_hz)
    coverage_pct = coverage_pct_from_samples(n_valid, expected_samples)
    valid_pct = round(float((n_valid / n_samples) * 100.0), 6) if n_samples > 0 else 0.0
    qc_flag, qc_reason = coverage_flag(coverage_pct)

    if df is None:
        qc_flag = "fail"
        qc_reason = "missing_modality_file_or_unreadable"

    return EmpaticaPhaseCoverageRow(
        session_id=str(meta["session_id"]),
        participant_id=str(meta["participant_id"]),
        light_condition=str(meta["light_condition"]),
        time_cluster=str(meta["time_cluster"]),
        phase_order=int(phase["phase_order"]),
        phase_name=str(phase["phase_name"]),
        phase_type=str(phase["phase_type"]),
        modality=modality,
        expected_duration_sec=round(duration_sec, 6),
        n_samples=n_samples,
        n_valid_samples=n_valid,
        inferred_sampling_rate_hz=sampling_rate_hz,
        expected_samples=round(expected_samples, 6) if expected_samples is not None else None,
        coverage_pct=coverage_pct,
        valid_pct=valid_pct,
        qc_flag=qc_flag,
        qc_reason=qc_reason,
    )


def build_session_qc(
    meta: pd.Series,
    data: dict[str, pd.DataFrame | None],
    read_status: dict[str, str],
    sampling_rates: dict[str, float | None],
) -> EmpaticaQCRow:
    n_rows = {
        modality: int(len(data[modality])) if data.get(modality) is not None else 0
        for modality in EMPATICA_FILES
    }

    readable = {
        modality: read_status.get(modality) == "readable"
        for modality in EMPATICA_FILES
    }

    eda_v = modality_global_valid_pct(data.get("eda"))
    temp_v = modality_global_valid_pct(data.get("temp"))
    bvp_v = modality_global_valid_pct(data.get("bvp"))
    acc_v = modality_global_valid_pct(data.get("acc"))
    motion_v = acc_high_motion_pct(data.get("acc"))

    flags = []
    reasons = []

    for modality in EMPATICA_FILES:
        if not readable[modality]:
            flags.append("fail")
            reasons.append(f"{modality}_{read_status.get(modality, 'not_readable')}")
        elif n_rows[modality] == 0:
            flags.append("fail")
            reasons.append(f"{modality}_zero_rows")
        else:
            flags.append("pass")

    for modality, valid_pct in [
        ("eda", eda_v),
        ("temp", temp_v),
        ("bvp", bvp_v),
        ("acc", acc_v),
    ]:
        vf = valid_pct_flag(valid_pct)
        flags.append(vf)

        if vf != "pass":
            reasons.append(f"{modality}_global_valid_pct_{valid_pct}")

    qc_flag = combine_qc_flags(flags)
    qc_reason = ";".join(reasons) if reasons else "empatica_raw_inputs_readable"

    return EmpaticaQCRow(
        session_id=str(meta["session_id"]),
        participant_id=str(meta["participant_id"]),
        light_condition=str(meta["light_condition"]),
        time_cluster=str(meta["time_cluster"]),

        has_acc=data.get("acc") is not None,
        has_bvp=data.get("bvp") is not None,
        has_eda=data.get("eda") is not None,
        has_temp=data.get("temp") is not None,

        acc_readable=readable["acc"],
        bvp_readable=readable["bvp"],
        eda_readable=readable["eda"],
        temp_readable=readable["temp"],

        acc_n_rows=n_rows["acc"],
        bvp_n_rows=n_rows["bvp"],
        eda_n_rows=n_rows["eda"],
        temp_n_rows=n_rows["temp"],

        acc_sampling_rate_hz=sampling_rates["acc"],
        bvp_sampling_rate_hz=sampling_rates["bvp"],
        eda_sampling_rate_hz=sampling_rates["eda"],
        temp_sampling_rate_hz=sampling_rates["temp"],

        eda_valid_pct_global=eda_v,
        temp_valid_pct_global=temp_v,
        bvp_valid_pct_global=bvp_v,
        acc_valid_pct_global=acc_v,
        acc_high_motion_pct_global=motion_v,

        qc_flag=qc_flag,
        qc_reason=qc_reason,
    )


def build_minute_features(
    meta: pd.Series,
    data: dict[str, pd.DataFrame | None],
) -> list[EmpaticaMinuteFeatureRow]:
    timestamps = []

    for df in data.values():
        if df is not None and not df.empty and "timestamp_local" in df.columns:
            timestamps.extend(df["timestamp_local"].dropna().tolist())

    if not timestamps:
        return []

    start_all = min(timestamps).floor("min")
    end_all = max(timestamps).ceil("min")

    minute_starts = pd.date_range(
        start=start_all,
        end=end_all,
        freq="1min",
        inclusive="left",
    )

    rows: list[EmpaticaMinuteFeatureRow] = []

    for minute_start in minute_starts:
        minute_end = minute_start + pd.Timedelta(minutes=1)

        eda = extract_scalar_features(data.get("eda"), "eda", minute_start, minute_end)
        bvp = extract_scalar_features(data.get("bvp"), "bvp", minute_start, minute_end)
        temp = extract_scalar_features(data.get("temp"), "temp", minute_start, minute_end)
        acc = extract_scalar_features(data.get("acc"), "acc", minute_start, minute_end)

        acc_high_motion = None
        if isinstance(acc["sub"], pd.DataFrame) and not acc["sub"].empty:
            if "acc_high_motion" in acc["sub"].columns:
                acc_high_motion = safe_float(acc["sub"]["acc_high_motion"].mean() * 100.0)

        rows.append(
            EmpaticaMinuteFeatureRow(
                session_id=str(meta["session_id"]),
                participant_id=str(meta["participant_id"]),
                light_condition=str(meta["light_condition"]),
                time_cluster=str(meta["time_cluster"]),
                minute_start_local=minute_start.isoformat(),
                minute_end_local=minute_end.isoformat(),

                eda_mean=eda["mean"],
                eda_sd=eda["sd"],
                eda_slope_per_min=slope_per_minute(eda["times"], eda["values"]),
                eda_n_samples=eda["n_valid"],
                eda_valid_pct=eda["valid_pct"],
                eda_qc_flag=eda["qc_flag"],

                bvp_mean=bvp["mean"],
                bvp_sd=bvp["sd"],
                bvp_abs_mean=bvp["abs_mean"],
                bvp_n_samples=bvp["n_valid"],
                bvp_valid_pct=bvp["valid_pct"],
                bvp_qc_flag=bvp["qc_flag"],

                temp_mean=temp["mean"],
                temp_sd=temp["sd"],
                temp_slope_per_min=slope_per_minute(temp["times"], temp["values"]),
                temp_n_samples=temp["n_valid"],
                temp_valid_pct=temp["valid_pct"],
                temp_qc_flag=temp["qc_flag"],

                acc_enmo_mean=acc["mean"],
                acc_enmo_sd=acc["sd"],
                acc_high_motion_pct=acc_high_motion,
                acc_n_samples=acc["n_valid"],
                acc_valid_pct=acc["valid_pct"],
                acc_qc_flag=acc["qc_flag"],
            )
        )

    return rows


def build_artifact_windows(
    minute_rows: list[EmpaticaMinuteFeatureRow],
) -> list[ArtifactWindowRow]:
    rows: list[ArtifactWindowRow] = []

    for row in minute_rows:
        if row.acc_high_motion_pct is None:
            continue

        if row.acc_high_motion_pct >= 50.0:
            rows.append(
                ArtifactWindowRow(
                    session_id=row.session_id,
                    participant_id=row.participant_id,
                    light_condition=row.light_condition,
                    time_cluster=row.time_cluster,
                    window_start_local=row.minute_start_local,
                    window_end_local=row.minute_end_local,
                    artifact_type="high_motion",
                    acc_enmo_mean=row.acc_enmo_mean,
                    acc_high_motion_pct=row.acc_high_motion_pct,
                    qc_flag="warning",
                    reason=f"acc_high_motion_pct >= 50%; enmo_threshold_g={HIGH_MOTION_ENMO_G}",
                )
            )

    return rows


def build_phase_features(
    meta: pd.Series,
    session_phases: pd.DataFrame,
    data: dict[str, pd.DataFrame | None],
    coverage_lookup: dict[tuple[str, int, str], EmpaticaPhaseCoverageRow],
) -> list[EmpaticaPhaseFeatureRow]:
    rows: list[EmpaticaPhaseFeatureRow] = []
    session_id = str(meta["session_id"])

    for _, phase in session_phases.sort_values("phase_order").iterrows():
        phase_order = int(phase["phase_order"])
        start = parse_single_time_to_local(phase["start_time_local"])
        end = parse_single_time_to_local(phase["end_time_local"])

        eda = extract_scalar_features(data.get("eda"), "eda", start, end)
        bvp = extract_scalar_features(data.get("bvp"), "bvp", start, end)
        temp = extract_scalar_features(data.get("temp"), "temp", start, end)
        acc = extract_scalar_features(data.get("acc"), "acc", start, end)

        eda_cov = coverage_lookup[(session_id, phase_order, "eda")]
        bvp_cov = coverage_lookup[(session_id, phase_order, "bvp")]
        temp_cov = coverage_lookup[(session_id, phase_order, "temp")]
        acc_cov = coverage_lookup[(session_id, phase_order, "acc")]

        acc_high_motion = None
        if isinstance(acc["sub"], pd.DataFrame) and not acc["sub"].empty:
            if "acc_high_motion" in acc["sub"].columns:
                acc_high_motion = safe_float(acc["sub"]["acc_high_motion"].mean() * 100.0)

        eda_qc = combine_qc_flags([eda["qc_flag"], eda_cov.qc_flag])
        bvp_qc = combine_qc_flags([bvp["qc_flag"], bvp_cov.qc_flag])
        temp_qc = combine_qc_flags([temp["qc_flag"], temp_cov.qc_flag])
        acc_qc = combine_qc_flags([acc["qc_flag"], acc_cov.qc_flag])

        phase_qc = combine_qc_flags([eda_qc, bvp_qc, temp_qc, acc_qc])
        phase_reason = ";".join(
            sorted(
                set(
                    [
                        eda["qc_reason"],
                        bvp["qc_reason"],
                        temp["qc_reason"],
                        acc["qc_reason"],
                        eda_cov.qc_reason,
                        bvp_cov.qc_reason,
                        temp_cov.qc_reason,
                        acc_cov.qc_reason,
                    ]
                )
            )
        )

        rows.append(
            EmpaticaPhaseFeatureRow(
                session_id=session_id,
                participant_id=str(meta["participant_id"]),
                light_condition=str(meta["light_condition"]),
                time_cluster=str(meta["time_cluster"]),

                phase_order=phase_order,
                phase_name=str(phase["phase_name"]),
                phase_type=str(phase["phase_type"]),
                start_time_local=str(phase["start_time_local"]),
                end_time_local=str(phase["end_time_local"]),
                duration_min=float(phase["duration_min"]),

                eda_mean=eda["mean"],
                eda_median=eda["median"],
                eda_sd=eda["sd"],
                eda_min=eda["min"],
                eda_max=eda["max"],
                eda_slope_per_min=slope_per_minute(eda["times"], eda["values"]),
                eda_n_samples=eda["n_valid"],
                eda_valid_pct=eda["valid_pct"],
                eda_coverage_pct=eda_cov.coverage_pct,
                eda_qc_flag=eda_qc,

                bvp_mean=bvp["mean"],
                bvp_sd=bvp["sd"],
                bvp_abs_mean=bvp["abs_mean"],
                bvp_abs_median=bvp["abs_median"],
                bvp_n_samples=bvp["n_valid"],
                bvp_valid_pct=bvp["valid_pct"],
                bvp_coverage_pct=bvp_cov.coverage_pct,
                bvp_qc_flag=bvp_qc,

                temp_mean=temp["mean"],
                temp_median=temp["median"],
                temp_sd=temp["sd"],
                temp_slope_per_min=slope_per_minute(temp["times"], temp["values"]),
                temp_n_samples=temp["n_valid"],
                temp_valid_pct=temp["valid_pct"],
                temp_coverage_pct=temp_cov.coverage_pct,
                temp_qc_flag=temp_qc,

                acc_enmo_mean=acc["mean"],
                acc_enmo_median=acc["median"],
                acc_enmo_sd=acc["sd"],
                acc_high_motion_pct=acc_high_motion,
                acc_n_samples=acc["n_valid"],
                acc_valid_pct=acc["valid_pct"],
                acc_coverage_pct=acc_cov.coverage_pct,
                acc_qc_flag=acc_qc,

                phase_qc_flag=phase_qc,
                phase_qc_reason=phase_reason,
            )
        )

    return rows


def process_all_sessions(
    sessions_root: Path,
    metadata_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    warnings: list[WarningRow],
) -> tuple[
    list[EmpaticaInventoryRow],
    list[EmpaticaQCRow],
    list[EmpaticaPhaseCoverageRow],
    list[EmpaticaMinuteFeatureRow],
    list[EmpaticaPhaseFeatureRow],
    list[ArtifactWindowRow],
]:
    inventory_rows: list[EmpaticaInventoryRow] = []
    qc_rows: list[EmpaticaQCRow] = []
    coverage_rows: list[EmpaticaPhaseCoverageRow] = []
    minute_rows_all: list[EmpaticaMinuteFeatureRow] = []
    phase_rows_all: list[EmpaticaPhaseFeatureRow] = []
    artifact_rows_all: list[ArtifactWindowRow] = []

    for _, meta in metadata_df.sort_values("session_id").iterrows():
        session_id = str(meta["session_id"])
        phys_dir = sessions_root / session_id / "physiology"

        data: dict[str, pd.DataFrame | None] = {}
        read_status: dict[str, str] = {}
        sampling_rates: dict[str, float | None] = {}

        for modality, filename in EMPATICA_FILES.items():
            path = phys_dir / filename
            df, status = read_empatica_file(path, modality, session_id, warnings)

            data[modality] = df if status == "readable" else None
            read_status[modality] = status

            sampling_rates[modality] = (
                infer_sampling_rate_hz(df["timestamp_local"])
                if df is not None and not df.empty and "timestamp_local" in df.columns
                else None
            )

            inventory_rows.append(
                make_inventory_row(meta, modality, path, df, status)
            )

        qc_rows.append(
            build_session_qc(meta, data, read_status, sampling_rates)
        )

        session_phases = timeline_df[timeline_df["session_id"] == session_id].copy()

        coverage_lookup: dict[tuple[str, int, str], EmpaticaPhaseCoverageRow] = {}

        for _, phase in session_phases.sort_values("phase_order").iterrows():
            for modality in EMPATICA_FILES:
                cov = build_phase_coverage_row(
                    meta=meta,
                    phase=phase,
                    modality=modality,
                    df=data.get(modality),
                    sampling_rate_hz=sampling_rates.get(modality),
                )
                coverage_rows.append(cov)
                coverage_lookup[(session_id, int(phase["phase_order"]), modality)] = cov

        minute_rows = build_minute_features(meta, data)
        minute_rows_all.extend(minute_rows)
        artifact_rows_all.extend(build_artifact_windows(minute_rows))

        phase_rows_all.extend(
            build_phase_features(
                meta=meta,
                session_phases=session_phases,
                data=data,
                coverage_lookup=coverage_lookup,
            )
        )

    return (
        inventory_rows,
        qc_rows,
        coverage_rows,
        minute_rows_all,
        phase_rows_all,
        artifact_rows_all,
    )


def validate_outputs(
    metadata_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    inventory_rows: list[EmpaticaInventoryRow],
    qc_rows: list[EmpaticaQCRow],
    coverage_rows: list[EmpaticaPhaseCoverageRow],
    minute_rows: list[EmpaticaMinuteFeatureRow],
    phase_rows: list[EmpaticaPhaseFeatureRow],
    artifact_rows: list[ArtifactWindowRow],
) -> dict[str, Any]:
    errors = []
    warnings = []

    expected_sessions = int(metadata_df["session_id"].nunique())
    expected_inventory_rows = expected_sessions * 4

    expected_phase_rows = int(
        timeline_df[["session_id", "phase_order"]]
        .drop_duplicates()
        .shape[0]
    )

    expected_coverage_rows = expected_phase_rows * 4

    if len(inventory_rows) != expected_inventory_rows:
        errors.append(
            f"Expected {expected_inventory_rows} inventory rows, found {len(inventory_rows)}."
        )

    if len(qc_rows) != expected_sessions:
        errors.append(
            f"Expected {expected_sessions} session QC rows, found {len(qc_rows)}."
        )

    if len(coverage_rows) != expected_coverage_rows:
        errors.append(
            f"Expected {expected_coverage_rows} phase coverage rows, found {len(coverage_rows)}."
        )

    if len(phase_rows) != expected_phase_rows:
        errors.append(
            f"Expected {expected_phase_rows} phase feature rows, found {len(phase_rows)}."
        )

    qc_df = pd.DataFrame([asdict(row) for row in qc_rows])
    cov_df = pd.DataFrame([asdict(row) for row in coverage_rows])
    phase_df = pd.DataFrame([asdict(row) for row in phase_rows])

    if not qc_df.empty:
        n_fail = int((qc_df["qc_flag"] == "fail").sum())
        if n_fail > 0:
            warnings.append(f"{n_fail} sessions have failed Empatica input QC.")

    if not cov_df.empty:
        low_cov = int(
            cov_df["qc_flag"]
            .isin(["low_confidence", "exclude_from_specific_analysis", "fail"])
            .sum()
        )
        if low_cov > 0:
            warnings.append(f"{low_cov} session-phase-modality coverage rows are low/excluded/failed.")

    if not phase_df.empty:
        low_phase = int(
            phase_df["phase_qc_flag"]
            .isin(["low_confidence", "exclude_from_specific_analysis", "fail"])
            .sum()
        )
        if low_phase > 0:
            warnings.append(f"{low_phase} phase feature rows are low/excluded/failed.")

    return {
        "script": "code/process/wearable.py",
        "run_timestamp_utc": utc_now_iso(),
        "expected_sessions": expected_sessions,
        "expected_inventory_rows": expected_inventory_rows,
        "expected_phase_feature_rows": expected_phase_rows,
        "expected_phase_coverage_rows": expected_coverage_rows,
        "n_inventory_rows": len(inventory_rows),
        "n_session_qc_rows": len(qc_rows),
        "n_phase_coverage_rows": len(coverage_rows),
        "n_minute_feature_rows": len(minute_rows),
        "n_phase_feature_rows": len(phase_rows),
        "n_artifact_windows": len(artifact_rows),
        "n_session_qc_pass": int((qc_df["qc_flag"] == "pass").sum()) if not qc_df.empty else 0,
        "n_session_qc_warning": int((qc_df["qc_flag"] == "warning").sum()) if not qc_df.empty else 0,
        "n_session_qc_low_confidence": int((qc_df["qc_flag"] == "low_confidence").sum()) if not qc_df.empty else 0,
        "n_session_qc_excluded": int((qc_df["qc_flag"] == "exclude_from_specific_analysis").sum()) if not qc_df.empty else 0,
        "n_session_qc_fail": int((qc_df["qc_flag"] == "fail").sum()) if not qc_df.empty else 0,
        "validation_passed": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }


def create_figures(phase_rows: list[EmpaticaPhaseFeatureRow], outputs: Path) -> None:
    import matplotlib.pyplot as plt

    df = pd.DataFrame([asdict(row) for row in phase_rows])

    if df.empty:
        return

    def plot_phase_profile(value_col: str, ylabel: str, title: str, filename: str) -> None:
        plot_df = df.dropna(subset=[value_col]).copy()

        if plot_df.empty:
            return

        plot_df["phase_order"] = pd.to_numeric(plot_df["phase_order"], errors="coerce")

        summary = (
            plot_df.groupby(["light_condition", "phase_order"])[value_col]
            .agg(["mean", "sem", "count"])
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        for condition, sub in summary.groupby("light_condition"):
            ax.errorbar(
                sub["phase_order"],
                sub["mean"],
                yerr=sub["sem"].fillna(0),
                marker="o",
                label=f"{condition}, n={int(sub['count'].max())}",
            )

        ax.set_title(title)
        ax.set_xlabel("Protocol phase order")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(1, 9))
        ax.legend()
        fig.tight_layout()

        path = outputs / "figures_svg" / "empatica" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="svg")
        plt.close(fig)

    plot_phase_profile(
        value_col="eda_mean",
        ylabel="EDA mean",
        title="Empatica EDA Phase Profiles by Light Condition",
        filename="fig_empatica_eda_phase_profiles.svg",
    )

    plot_phase_profile(
        value_col="temp_mean",
        ylabel="Skin temperature mean (°C)",
        title="Empatica Skin Temperature Phase Profiles by Light Condition",
        filename="fig_empatica_temp_phase_profiles.svg",
    )

    plot_phase_profile(
        value_col="acc_high_motion_pct",
        ylabel="High-motion samples (%)",
        title="Empatica Motion Burden by Phase and Light Condition",
        filename="fig_empatica_motion_burden.svg",
    )


def create_report_fragment(
    validation_report: dict[str, Any],
    qc_rows: list[EmpaticaQCRow],
    outputs: Path,
) -> None:
    qc_df = pd.DataFrame([asdict(row) for row in qc_rows])

    if qc_df.empty:
        table_html = "<p>No Empatica QC rows generated.</p>"
    else:
        cols = [
            "session_id",
            "light_condition",
            "time_cluster",
            "acc_n_rows",
            "bvp_n_rows",
            "eda_n_rows",
            "temp_n_rows",
            "acc_sampling_rate_hz",
            "bvp_sampling_rate_hz",
            "eda_sampling_rate_hz",
            "temp_sampling_rate_hz",
            "acc_high_motion_pct_global",
            "qc_flag",
            "qc_reason",
        ]
        table_html = qc_df[cols].to_html(index=False, escape=True)

    status = "PASS" if validation_report["validation_passed"] else "FAIL"

    html = f"""
<section id="empatica">
  <h2>Empatica / Wearable Physiology</h2>
  <p><strong>Validation status:</strong> {status}</p>
  <p><strong>Session QC pass:</strong> {validation_report["n_session_qc_pass"]}</p>
  <p><strong>Session QC warning:</strong> {validation_report["n_session_qc_warning"]}</p>
  <p><strong>Session QC low confidence:</strong> {validation_report["n_session_qc_low_confidence"]}</p>
  <p><strong>Session QC excluded:</strong> {validation_report["n_session_qc_excluded"]}</p>
  <p><strong>Session QC fail:</strong> {validation_report["n_session_qc_fail"]}</p>
  <p><strong>Minute feature rows:</strong> {validation_report["n_minute_feature_rows"]}</p>
  <p><strong>Phase feature rows:</strong> {validation_report["n_phase_feature_rows"]}</p>
  <p><strong>Artifact windows:</strong> {validation_report["n_artifact_windows"]}</p>

  <h3>Session-Level Empatica QC</h3>
  {table_html}
</section>
""".strip()

    path = outputs / "report_fragments" / "empatica_fragment.html"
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
            "script": "code/process/wearable.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": validation_report["validation_passed"],
            "outputs": {
                "empatica_raw_inventory": "outputs/inventory/empatica_raw_inventory.csv",
                "empatica_minute_features": "outputs/matrices/empatica/empatica_minute_features.csv",
                "empatica_phase_features": "outputs/matrices/empatica/empatica_phase_features.csv",
                "empatica_qc_matrix": "outputs/qc/empatica/empatica_qc_matrix.csv",
                "empatica_phase_coverage": "outputs/qc/empatica/empatica_phase_coverage.csv",
                "empatica_artifact_windows": "outputs/qc/empatica/empatica_artifact_windows.csv",
                "empatica_validation_report": "outputs/validation/empatica_validation_report.json",
                "empatica_report_fragment": "outputs/report_fragments/empatica_fragment.html",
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
        description="Run NEUROSYNC Empatica wearable physiology pipeline."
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
        help="Path to validated timeline phase matrix.",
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
    timeline_df = pd.read_csv(timeline_matrix)

    required_meta = {
        "session_id",
        "participant_id",
        "light_condition",
        "time_cluster",
    }

    required_timeline = {
        "session_id",
        "participant_id",
        "light_condition",
        "time_cluster",
        "phase_order",
        "phase_name",
        "phase_type",
        "start_time_local",
        "end_time_local",
        "duration_min",
    }

    missing_meta = required_meta.difference(metadata_df.columns)
    missing_timeline = required_timeline.difference(timeline_df.columns)

    if missing_meta:
        print(f"ERROR: metadata matrix missing columns: {sorted(missing_meta)}", file=sys.stderr)
        return 2

    if missing_timeline:
        print(f"ERROR: timeline matrix missing columns: {sorted(missing_timeline)}", file=sys.stderr)
        return 2

    warnings: list[WarningRow] = []

    (
        inventory_rows,
        qc_rows,
        coverage_rows,
        minute_rows,
        phase_rows,
        artifact_rows,
    ) = process_all_sessions(
        sessions_root=sessions_root,
        metadata_df=metadata_df,
        timeline_df=timeline_df,
        warnings=warnings,
    )

    validation_report = validate_outputs(
        metadata_df=metadata_df,
        timeline_df=timeline_df,
        inventory_rows=inventory_rows,
        qc_rows=qc_rows,
        coverage_rows=coverage_rows,
        minute_rows=minute_rows,
        phase_rows=phase_rows,
        artifact_rows=artifact_rows,
    )

    inventory_path = outputs / "inventory" / "empatica_raw_inventory.csv"
    minute_path = outputs / "matrices" / "empatica" / "empatica_minute_features.csv"
    phase_path = outputs / "matrices" / "empatica" / "empatica_phase_features.csv"
    qc_path = outputs / "qc" / "empatica" / "empatica_qc_matrix.csv"
    coverage_path = outputs / "qc" / "empatica" / "empatica_phase_coverage.csv"
    artifact_path = outputs / "qc" / "empatica" / "empatica_artifact_windows.csv"
    validation_path = outputs / "validation" / "empatica_validation_report.json"

    write_csv_dataclass(inventory_path, inventory_rows)
    write_csv_dataclass(minute_path, minute_rows)
    write_csv_dataclass(phase_path, phase_rows)
    write_csv_dataclass(qc_path, qc_rows)
    write_csv_dataclass(coverage_path, coverage_rows)
    write_csv_dataclass(artifact_path, artifact_rows)

    validation_path.write_text(
        json.dumps(validation_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    create_figures(phase_rows, outputs)
    create_report_fragment(validation_report, qc_rows, outputs)
    append_warnings(outputs, warnings)
    update_manifest(outputs, validation_report)

    print("\nNEUROSYNC Empatica pipeline completed.")
    print(f"Inventory rows: {validation_report['n_inventory_rows']}")
    print(f"Session QC rows: {validation_report['n_session_qc_rows']}")
    print(f"Minute feature rows: {validation_report['n_minute_feature_rows']}")
    print(f"Phase feature rows: {validation_report['n_phase_feature_rows']}")
    print(f"Phase coverage rows: {validation_report['n_phase_coverage_rows']}")
    print(f"Artifact windows: {validation_report['n_artifact_windows']}")
    print(f"Validation passed: {validation_report['validation_passed']}")

    print("\nCreated:")
    print(f"  - {inventory_path}")
    print(f"  - {minute_path}")
    print(f"  - {phase_path}")
    print(f"  - {qc_path}")
    print(f"  - {coverage_path}")
    print(f"  - {artifact_path}")
    print(f"  - {validation_path}")
    print(f"  - {outputs / 'figures_svg/empatica/fig_empatica_eda_phase_profiles.svg'}")
    print(f"  - {outputs / 'figures_svg/empatica/fig_empatica_temp_phase_profiles.svg'}")
    print(f"  - {outputs / 'figures_svg/empatica/fig_empatica_motion_burden.svg'}")
    print(f"  - {outputs / 'report_fragments/empatica_fragment.html'}")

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
