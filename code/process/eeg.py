#!/usr/bin/env python3
"""
NEUROSYNC processing step eeg: Muse EEG quality control and spectral features

Purpose
-------
Process raw EEG CSV files into epoch-level and phase-level EEG feature matrices
with explicit file, channel, epoch, and phase QC.

Expected EEG file structure
---------------------------
Timestamp, TP9, AF7, AF8, TP10

Important timestamp issue
-------------------------
The Muse EEG files contain repeated second-level timestamps. This script
therefore reconstructs sub-second timestamps from row order within each repeated
timestamp group. This is a timestamp-precision correction, not proof of
hardware-level synchronization.

Inputs
------
dataset/sessions/<session_id>/physiology/eeg.csv
or
dataset/sessions/<session_id>/physiology/eeg/eeg.csv

outputs/matrices/metadata/session_metadata_matrix.csv
outputs/matrices/timeline/timeline_phase_matrix.csv

Outputs
-------
outputs/inventory/eeg_raw_inventory.csv
outputs/qc/eeg/eeg_file_qc.csv
outputs/qc/eeg/eeg_channel_qc.csv
outputs/qc/eeg/eeg_epoch_qc.csv
outputs/qc/eeg/eeg_phase_coverage.csv
outputs/matrices/eeg/eeg_epoch_features.csv
outputs/matrices/eeg/eeg_phase_features.csv
outputs/validation/eeg_validation_report.json
outputs/figures_svg/eeg/fig_eeg_phase_band_power.svg
outputs/figures_svg/eeg/fig_eeg_channel_quality.svg
outputs/report_fragments/eeg_fragment.html

Run
---
Usually run as a pipeline step: python code/run_pipeline.py --step eeg
Direct call (here `outputs` is a working folder):
python code/process/eeg.py \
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

# np.trapz was renamed np.trapezoid in NumPy 2.0 and later removed; same computation.
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
import pandas as pd

try:
    from scipy.signal import welch
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: scipy\n"
        "Install with:\n"
        "  pip install scipy pandas numpy matplotlib\n"
    ) from exc


LOCAL_TIMEZONE = "Europe/Rome"

EEG_CHANNELS = ["TP9", "AF7", "AF8", "TP10"]

BANDS_HZ = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

QC_PASS = "pass"
QC_WARNING = "warning"
QC_LOW_CONFIDENCE = "low_confidence"
QC_EXCLUDE = "exclude_from_specific_analysis"
QC_FAIL = "fail"

DEFAULT_EPOCH_SEC = 2.0
DEFAULT_EPOCH_STEP_SEC = 2.0

AMPLITUDE_ABS_UV_THRESHOLD = 500.0
FLATLINE_STD_UV_THRESHOLD = 0.10
MIN_VALID_EPOCH_SAMPLES = 32
MIN_PHASE_COVERAGE_PCT_PASS = 80.0
MIN_PHASE_COVERAGE_PCT_WARNING = 60.0
MIN_PHASE_COVERAGE_PCT_LOW = 50.0


@dataclass
class WarningRow:
    timestamp_utc: str
    level: str
    category: str
    session_id: str | None
    file_path: str | None
    message: str


@dataclass
class EEGInventoryRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    file_path: str | None
    file_exists: bool
    file_size_bytes: int | None
    readable: bool
    n_rows: int
    n_columns: int
    columns_json: str | None
    timestamp_column: str | None
    timestamp_reconstruction_method: str | None
    start_time_local: str | None
    end_time_local: str | None
    inferred_sampling_rate_hz: float | None
    read_status: str


@dataclass
class EEGFileQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    file_exists: bool
    readable: bool
    empty_file_or_table: bool
    has_timestamp_column: bool
    n_channel_columns_present: int
    missing_channels: str
    n_rows: int
    inferred_sampling_rate_hz: float | None
    timestamp_reconstruction_method: str | None
    qc_flag: str
    qc_reason: str


@dataclass
class EEGChannelQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    channel: str
    channel_present: bool
    n_samples: int
    n_valid_samples: int
    valid_pct: float
    mean_uv: float | None
    sd_uv: float | None
    min_uv: float | None
    max_uv: float | None
    abs_max_uv: float | None
    flatline_flag: bool
    extreme_amplitude_pct: float
    qc_flag: str
    qc_reason: str


@dataclass
class EEGPhaseCoverageRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    phase_order: int
    phase_name: str
    phase_type: str
    expected_duration_sec: float
    eeg_overlap_duration_sec: float
    coverage_pct: float
    n_epochs_total: int
    n_epochs_valid: int
    valid_epoch_pct: float
    qc_flag: str
    qc_reason: str


@dataclass
class EEGEpochQCRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    epoch_id: str
    epoch_start_local: str
    epoch_end_local: str
    phase_order: int | None
    phase_name: str | None
    channel: str
    n_samples: int
    n_valid_samples: int
    valid_pct: float
    sd_uv: float | None
    abs_max_uv: float | None
    flatline_flag: bool
    extreme_amplitude_flag: bool
    qc_flag: str
    qc_reason: str


@dataclass
class EEGEpochFeatureRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    epoch_id: str
    epoch_start_local: str
    epoch_end_local: str
    phase_order: int | None
    phase_name: str | None
    phase_type: str | None
    channel: str
    band: str
    band_low_hz: float
    band_high_hz: float
    absolute_power: float | None
    relative_power: float | None
    n_samples: int
    sampling_rate_hz: float | None
    epoch_qc_flag: str


@dataclass
class EEGPhaseFeatureRow:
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
    channel: str
    band: str
    band_low_hz: float
    band_high_hz: float
    absolute_power_mean: float | None
    absolute_power_median: float | None
    absolute_power_sd: float | None
    relative_power_mean: float | None
    relative_power_median: float | None
    relative_power_sd: float | None
    n_epochs_total: int
    n_epochs_valid: int
    epoch_valid_pct: float
    phase_coverage_pct: float
    qc_flag: str
    qc_reason: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for sub in [
        "inventory",
        "matrices/eeg",
        "qc/eeg",
        "validation",
        "figures_svg/eeg",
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


def parse_timestamp_to_local_series(series: pd.Series) -> pd.Series:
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


def parse_single_time(value: Any) -> pd.Timestamp:
    if value is None or pd.isna(value):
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


def resolve_eeg_path(session_dir: Path) -> Path | None:
    candidates = [
        session_dir / "physiology" / "eeg.csv",
        session_dir / "physiology" / "eeg" / "eeg.csv",
        session_dir / "eeg.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def infer_timestamp_column(df: pd.DataFrame) -> str | None:
    for candidate in ["Timestamp", "timestamp", "datetime", "time", "DateTime"]:
        if candidate in df.columns:
            return candidate

    for col in df.columns:
        if "time" in str(col).lower() or "date" in str(col).lower():
            return str(col)

    return None


def reconstruct_sample_times(
    df: pd.DataFrame,
    timestamp_col: str,
) -> tuple[pd.Series, float | None, str]:
    """
    If timestamps are unique and sub-second precise, use them directly.
    If timestamps repeat at second precision, reconstruct sample times by
    spreading rows evenly within each repeated timestamp bin.

    This is auditable and data-derived:
    - sampling rate is estimated from median samples per timestamp group.
    - no external device sampling rate is invented.
    """
    base_ts = parse_timestamp_to_local_series(df[timestamp_col])
    valid_mask = base_ts.notna()

    if valid_mask.sum() == 0:
        return base_ts, None, "failed_no_parseable_timestamps"

    tmp = pd.DataFrame({"base_ts": base_ts, "row_order": np.arange(len(df))})
    tmp = tmp.sort_values(["base_ts", "row_order"])

    unique_count = int(tmp["base_ts"].nunique())
    n = int(len(tmp))

    # Unique timestamp case.
    if unique_count >= max(3, int(0.8 * n)):
        sorted_ts = tmp["base_ts"].sort_values()
        diffs = sorted_ts.diff().dropna().dt.total_seconds()
        diffs = diffs[(diffs > 0) & np.isfinite(diffs)]
        sr = round(1.0 / float(diffs.median()), 6) if len(diffs) else None
        return base_ts, sr, "timestamp_precise_or_mostly_unique"

    # Repeated timestamp case.
    group_sizes = tmp.groupby("base_ts")["row_order"].transform("count")
    within_rank = tmp.groupby("base_ts").cumcount()

    # Spread samples over one second per timestamp bin.
    offsets_sec = within_rank / group_sizes
    reconstructed = tmp["base_ts"] + pd.to_timedelta(offsets_sec, unit="s")

    result = pd.Series(index=tmp.index, data=reconstructed).sort_index()
    median_group_size = float(tmp.groupby("base_ts").size().median())
    sr = round(median_group_size, 6)

    return result, sr, "reconstructed_within_repeated_timestamp_bins"


def read_eeg_file(
    path: Path | None,
    session_id: str,
    warnings: list[WarningRow],
) -> tuple[pd.DataFrame | None, str, str | None, float | None, str | None]:
    if path is None or not path.exists():
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="eeg_missing_file",
                session_id=session_id,
                file_path=str(path) if path is not None else None,
                message="EEG file missing.",
            )
        )
        return None, "missing", None, None, None

    if path.stat().st_size == 0:
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="eeg_empty_file",
                session_id=session_id,
                file_path=str(path),
                message="EEG file exists but is empty.",
            )
        )
        return None, "present_empty", None, None, None

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        warnings.append(
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="warning",
                category="eeg_read_error",
                session_id=session_id,
                file_path=str(path),
                message=repr(exc),
            )
        )
        return None, f"read_error: {repr(exc)}", None, None, None

    if df.empty:
        return df, "readable_empty_table", None, None, None

    timestamp_col = infer_timestamp_column(df)
    if timestamp_col is None:
        return df, "missing_timestamp_column", None, None, None

    channel_present = [ch for ch in EEG_CHANNELS if ch in df.columns]
    if not channel_present:
        return df, "missing_eeg_channels", timestamp_col, None, None

    df = df.copy()
    timestamp_local, sr, reconstruction_method = reconstruct_sample_times(df, timestamp_col)
    df["timestamp_local"] = timestamp_local
    df = df.dropna(subset=["timestamp_local"]).sort_values("timestamp_local").reset_index(drop=True)

    for ch in channel_present:
        df[ch] = pd.to_numeric(df[ch], errors="coerce")

    if df.empty:
        return df, "readable_but_no_valid_timestamps", timestamp_col, sr, reconstruction_method

    return df, "readable", timestamp_col, sr, reconstruction_method


def channel_qc_flag(valid_pct: float, sd_uv: float | None, extreme_pct: float) -> tuple[str, str]:
    reasons = []
    flags = []

    if valid_pct < 50:
        flags.append(QC_EXCLUDE)
        reasons.append("channel_valid_pct_below_50")
    elif valid_pct < 80:
        flags.append(QC_WARNING)
        reasons.append("channel_valid_pct_below_80")
    else:
        flags.append(QC_PASS)

    if sd_uv is not None and sd_uv < FLATLINE_STD_UV_THRESHOLD:
        flags.append(QC_EXCLUDE)
        reasons.append("channel_flatline_low_sd")

    if extreme_pct > 20:
        flags.append(QC_EXCLUDE)
        reasons.append("extreme_amplitude_pct_above_20")
    elif extreme_pct > 5:
        flags.append(QC_WARNING)
        reasons.append("extreme_amplitude_pct_above_5")

    return combine_qc_flags(flags), ";".join(reasons) if reasons else "channel_valid"


def combine_qc_flags(flags: list[str]) -> str:
    severity = {
        QC_PASS: 0,
        "corrected": 1,
        QC_WARNING: 1,
        QC_LOW_CONFIDENCE: 2,
        QC_EXCLUDE: 3,
        QC_FAIL: 4,
    }
    clean = [f for f in flags if f]
    if not clean:
        return QC_FAIL
    return max(clean, key=lambda f: severity.get(f, 4))


def build_channel_qc(meta: pd.Series, df: pd.DataFrame | None) -> list[EEGChannelQCRow]:
    rows = []

    for ch in EEG_CHANNELS:
        if df is None or df.empty or ch not in df.columns:
            rows.append(
                EEGChannelQCRow(
                    session_id=str(meta["session_id"]),
                    participant_id=str(meta["participant_id"]),
                    light_condition=str(meta["light_condition"]),
                    time_cluster=str(meta["time_cluster"]),
                    channel=ch,
                    channel_present=False,
                    n_samples=0,
                    n_valid_samples=0,
                    valid_pct=0.0,
                    mean_uv=None,
                    sd_uv=None,
                    min_uv=None,
                    max_uv=None,
                    abs_max_uv=None,
                    flatline_flag=False,
                    extreme_amplitude_pct=0.0,
                    qc_flag=QC_FAIL,
                    qc_reason="channel_missing",
                )
            )
            continue

        v = pd.to_numeric(df[ch], errors="coerce")
        n = int(len(v))
        finite = v[np.isfinite(v)]
        n_valid = int(len(finite))
        valid_pct = round((n_valid / n) * 100.0, 6) if n else 0.0

        sd = safe_float(finite.std(ddof=1)) if n_valid > 1 else None
        abs_max = safe_float(finite.abs().max()) if n_valid else None
        extreme_pct = round(float((finite.abs() > AMPLITUDE_ABS_UV_THRESHOLD).mean() * 100.0), 6) if n_valid else 0.0
        flat = bool(sd is not None and sd < FLATLINE_STD_UV_THRESHOLD)

        qc_flag, qc_reason = channel_qc_flag(valid_pct, sd, extreme_pct)

        rows.append(
            EEGChannelQCRow(
                session_id=str(meta["session_id"]),
                participant_id=str(meta["participant_id"]),
                light_condition=str(meta["light_condition"]),
                time_cluster=str(meta["time_cluster"]),
                channel=ch,
                channel_present=True,
                n_samples=n,
                n_valid_samples=n_valid,
                valid_pct=valid_pct,
                mean_uv=safe_float(finite.mean()) if n_valid else None,
                sd_uv=sd,
                min_uv=safe_float(finite.min()) if n_valid else None,
                max_uv=safe_float(finite.max()) if n_valid else None,
                abs_max_uv=abs_max,
                flatline_flag=flat,
                extreme_amplitude_pct=extreme_pct,
                qc_flag=qc_flag,
                qc_reason=qc_reason,
            )
        )

    return rows


def file_qc_flag(
    file_exists: bool,
    readable: bool,
    empty: bool,
    has_timestamp: bool,
    missing_channels: list[str],
    n_rows: int,
    sr: float | None,
) -> tuple[str, str]:
    reasons = []
    flags = []

    if not file_exists:
        return QC_FAIL, "eeg_file_missing"

    if empty:
        return QC_FAIL, "eeg_file_empty"

    if not readable:
        return QC_FAIL, "eeg_file_unreadable_or_invalid_schema"

    if not has_timestamp:
        flags.append(QC_FAIL)
        reasons.append("timestamp_column_missing")

    if len(missing_channels) == len(EEG_CHANNELS):
        flags.append(QC_FAIL)
        reasons.append("all_expected_channels_missing")
    elif missing_channels:
        flags.append(QC_WARNING)
        reasons.append(f"missing_channels_{';'.join(missing_channels)}")
    else:
        flags.append(QC_PASS)

    if n_rows < MIN_VALID_EPOCH_SAMPLES:
        flags.append(QC_EXCLUDE)
        reasons.append("too_few_rows_for_epoching")

    if sr is None or sr <= 0:
        flags.append(QC_EXCLUDE)
        reasons.append("sampling_rate_not_inferable")

    return combine_qc_flags(flags), ";".join(reasons) if reasons else "eeg_file_valid"


def band_power_from_epoch(values: np.ndarray, sampling_rate_hz: float, band: tuple[float, float]) -> float | None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < MIN_VALID_EPOCH_SAMPLES:
        return None

    fs = float(sampling_rate_hz)
    if fs <= 0:
        return None

    nperseg = min(len(values), int(max(32, min(512, fs * 2))))
    if nperseg <= 8:
        return None

    freqs, psd = welch(values, fs=fs, nperseg=nperseg)
    low, high = band
    idx = (freqs >= low) & (freqs < high)
    if not idx.any():
        return None

    power = _trapezoid(psd[idx], freqs[idx])
    return safe_float(power)


def total_power(values: np.ndarray, sampling_rate_hz: float) -> float | None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < MIN_VALID_EPOCH_SAMPLES:
        return None
    fs = float(sampling_rate_hz)
    nperseg = min(len(values), int(max(32, min(512, fs * 2))))
    freqs, psd = welch(values, fs=fs, nperseg=nperseg)
    idx = (freqs >= 1.0) & (freqs < min(45.0, fs / 2.0))
    if not idx.any():
        return None
    power = _trapezoid(psd[idx], freqs[idx])
    return safe_float(power)


def assign_phase(timestamp: pd.Timestamp, timeline_session: pd.DataFrame) -> tuple[int | None, str | None, str | None]:
    for _, phase in timeline_session.iterrows():
        start = parse_single_time(phase["start_time_local"])
        end = parse_single_time(phase["end_time_local"])
        if pd.notna(start) and pd.notna(end) and start <= timestamp < end:
            return int(phase["phase_order"]), str(phase["phase_name"]), str(phase["phase_type"])
    return None, None, None


def epoch_qc_for_channel(values: pd.Series) -> tuple[str, str, int, int, float, float | None, float | None, bool, bool]:
    v = pd.to_numeric(values, errors="coerce")
    n = int(len(v))
    finite = v[np.isfinite(v)]
    n_valid = int(len(finite))
    valid_pct = round((n_valid / n) * 100.0, 6) if n else 0.0

    if n_valid < MIN_VALID_EPOCH_SAMPLES:
        return QC_EXCLUDE, "insufficient_valid_epoch_samples", n, n_valid, valid_pct, None, None, False, False

    sd = safe_float(finite.std(ddof=1)) if n_valid > 1 else None
    abs_max = safe_float(finite.abs().max())
    flat = bool(sd is not None and sd < FLATLINE_STD_UV_THRESHOLD)
    extreme = bool(abs_max is not None and abs_max > AMPLITUDE_ABS_UV_THRESHOLD)

    flags = [QC_PASS]
    reasons = []

    if valid_pct < 80:
        flags.append(QC_WARNING)
        reasons.append("epoch_valid_pct_below_80")

    if flat:
        flags.append(QC_EXCLUDE)
        reasons.append("epoch_flatline")

    if extreme:
        flags.append(QC_WARNING)
        reasons.append("epoch_extreme_amplitude")

    qc = combine_qc_flags(flags)
    return qc, ";".join(reasons) if reasons else "epoch_valid", n, n_valid, valid_pct, sd, abs_max, flat, extreme


def build_epochs_and_features(
    meta: pd.Series,
    df: pd.DataFrame | None,
    timeline_session: pd.DataFrame,
    sampling_rate_hz: float | None,
    epoch_sec: float,
    epoch_step_sec: float,
) -> tuple[list[EEGEpochQCRow], list[EEGEpochFeatureRow]]:
    qc_rows: list[EEGEpochQCRow] = []
    feature_rows: list[EEGEpochFeatureRow] = []

    if df is None or df.empty or sampling_rate_hz is None or sampling_rate_hz <= 0:
        return qc_rows, feature_rows

    start_all = df["timestamp_local"].min()
    end_all = df["timestamp_local"].max()

    if pd.isna(start_all) or pd.isna(end_all) or end_all <= start_all:
        return qc_rows, feature_rows

    epoch_starts = pd.date_range(
        start=start_all,
        end=end_all,
        freq=pd.Timedelta(seconds=epoch_step_sec),
        inclusive="left",
    )

    session_id = str(meta["session_id"])

    for i, epoch_start in enumerate(epoch_starts):
        epoch_end = epoch_start + pd.Timedelta(seconds=epoch_sec)
        sub = df[(df["timestamp_local"] >= epoch_start) & (df["timestamp_local"] < epoch_end)]

        if sub.empty:
            continue

        phase_order, phase_name, phase_type = assign_phase(epoch_start, timeline_session)
        epoch_id = f"{session_id}_epoch_{i:06d}"

        for ch in EEG_CHANNELS:
            if ch not in sub.columns:
                continue

            (
                qc_flag,
                qc_reason,
                n_samples,
                n_valid,
                valid_pct,
                sd_uv,
                abs_max_uv,
                flat,
                extreme,
            ) = epoch_qc_for_channel(sub[ch])

            qc_rows.append(
                EEGEpochQCRow(
                    session_id=session_id,
                    participant_id=str(meta["participant_id"]),
                    light_condition=str(meta["light_condition"]),
                    time_cluster=str(meta["time_cluster"]),
                    epoch_id=epoch_id,
                    epoch_start_local=epoch_start.isoformat(),
                    epoch_end_local=epoch_end.isoformat(),
                    phase_order=phase_order,
                    phase_name=phase_name,
                    channel=ch,
                    n_samples=n_samples,
                    n_valid_samples=n_valid,
                    valid_pct=valid_pct,
                    sd_uv=sd_uv,
                    abs_max_uv=abs_max_uv,
                    flatline_flag=flat,
                    extreme_amplitude_flag=extreme,
                    qc_flag=qc_flag,
                    qc_reason=qc_reason,
                )
            )

            values = pd.to_numeric(sub[ch], errors="coerce").to_numpy(dtype=float)
            total = total_power(values, sampling_rate_hz)

            for band_name, band_range in BANDS_HZ.items():
                abs_power = band_power_from_epoch(values, sampling_rate_hz, band_range)
                rel_power = safe_float(abs_power / total) if abs_power is not None and total not in [None, 0] else None

                feature_rows.append(
                    EEGEpochFeatureRow(
                        session_id=session_id,
                        participant_id=str(meta["participant_id"]),
                        light_condition=str(meta["light_condition"]),
                        time_cluster=str(meta["time_cluster"]),
                        epoch_id=epoch_id,
                        epoch_start_local=epoch_start.isoformat(),
                        epoch_end_local=epoch_end.isoformat(),
                        phase_order=phase_order,
                        phase_name=phase_name,
                        phase_type=phase_type,
                        channel=ch,
                        band=band_name,
                        band_low_hz=float(band_range[0]),
                        band_high_hz=float(band_range[1]),
                        absolute_power=abs_power,
                        relative_power=rel_power,
                        n_samples=n_valid,
                        sampling_rate_hz=sampling_rate_hz,
                        epoch_qc_flag=qc_flag,
                    )
                )

    return qc_rows, feature_rows


def coverage_qc(coverage_pct: float, n_valid_epochs: int) -> tuple[str, str]:
    if n_valid_epochs == 0:
        return QC_EXCLUDE, "no_valid_epochs_in_phase"
    if coverage_pct >= MIN_PHASE_COVERAGE_PCT_PASS:
        return QC_PASS, "phase_coverage_strong"
    if coverage_pct >= MIN_PHASE_COVERAGE_PCT_WARNING:
        return QC_WARNING, "phase_coverage_usable_with_warning"
    if coverage_pct >= MIN_PHASE_COVERAGE_PCT_LOW:
        return QC_LOW_CONFIDENCE, "phase_coverage_low_confidence"
    return QC_EXCLUDE, "insufficient_phase_coverage"


def build_phase_coverage(
    meta: pd.Series,
    timeline_session: pd.DataFrame,
    df: pd.DataFrame | None,
    epoch_qc_rows: list[EEGEpochQCRow],
) -> list[EEGPhaseCoverageRow]:
    rows = []
    epoch_qc_df = pd.DataFrame([asdict(r) for r in epoch_qc_rows]) if epoch_qc_rows else pd.DataFrame()

    for _, phase in timeline_session.sort_values("phase_order").iterrows():
        start = parse_single_time(phase["start_time_local"])
        end = parse_single_time(phase["end_time_local"])
        duration_sec = float((end - start).total_seconds())

        if df is None or df.empty:
            overlap_sec = 0.0
        else:
            eeg_start = df["timestamp_local"].min()
            eeg_end = df["timestamp_local"].max()
            overlap_start = max(start, eeg_start)
            overlap_end = min(end, eeg_end)
            overlap_sec = max(0.0, float((overlap_end - overlap_start).total_seconds())) if overlap_end > overlap_start else 0.0

        coverage_pct = round((overlap_sec / duration_sec) * 100.0, 6) if duration_sec > 0 else 0.0

        if epoch_qc_df.empty:
            n_total = 0
            n_valid = 0
        else:
            sub = epoch_qc_df[epoch_qc_df["phase_order"] == int(phase["phase_order"])]
            n_total = int(sub["epoch_id"].nunique()) if not sub.empty else 0
            valid_sub = sub[sub["qc_flag"].isin([QC_PASS, QC_WARNING])]
            n_valid = int(valid_sub["epoch_id"].nunique()) if not valid_sub.empty else 0

        valid_epoch_pct = round((n_valid / n_total) * 100.0, 6) if n_total > 0 else 0.0
        qc_flag, qc_reason = coverage_qc(coverage_pct, n_valid)

        rows.append(
            EEGPhaseCoverageRow(
                session_id=str(meta["session_id"]),
                participant_id=str(meta["participant_id"]),
                light_condition=str(meta["light_condition"]),
                time_cluster=str(meta["time_cluster"]),
                phase_order=int(phase["phase_order"]),
                phase_name=str(phase["phase_name"]),
                phase_type=str(phase["phase_type"]),
                expected_duration_sec=round(duration_sec, 6),
                eeg_overlap_duration_sec=round(overlap_sec, 6),
                coverage_pct=coverage_pct,
                n_epochs_total=n_total,
                n_epochs_valid=n_valid,
                valid_epoch_pct=valid_epoch_pct,
                qc_flag=qc_flag,
                qc_reason=qc_reason,
            )
        )

    return rows


def build_phase_features(
    timeline_df: pd.DataFrame,
    epoch_features: list[EEGEpochFeatureRow],
    phase_coverage_rows: list[EEGPhaseCoverageRow],
) -> list[EEGPhaseFeatureRow]:
    rows: list[EEGPhaseFeatureRow] = []
    feat_df = pd.DataFrame([asdict(r) for r in epoch_features])
    cov_df = pd.DataFrame([asdict(r) for r in phase_coverage_rows])

    if feat_df.empty:
        return rows

    valid_feat = feat_df[
        feat_df["epoch_qc_flag"].isin([QC_PASS, QC_WARNING])
        & feat_df["phase_order"].notna()
    ].copy()

    if valid_feat.empty:
        return rows

    group_cols = [
        "session_id", "participant_id", "light_condition", "time_cluster",
        "phase_order", "phase_name", "phase_type", "channel", "band",
        "band_low_hz", "band_high_hz",
    ]

    agg = (
        valid_feat.groupby(group_cols)
        .agg(
            absolute_power_mean=("absolute_power", "mean"),
            absolute_power_median=("absolute_power", "median"),
            absolute_power_sd=("absolute_power", "std"),
            relative_power_mean=("relative_power", "mean"),
            relative_power_median=("relative_power", "median"),
            relative_power_sd=("relative_power", "std"),
            n_epochs_valid=("epoch_id", "nunique"),
        )
        .reset_index()
    )

    total_epochs = (
        feat_df[feat_df["phase_order"].notna()]
        .groupby(["session_id", "phase_order", "channel", "band"])["epoch_id"]
        .nunique()
        .reset_index(name="n_epochs_total")
    )

    agg = agg.merge(total_epochs, on=["session_id", "phase_order", "channel", "band"], how="left")

    timeline_small = timeline_df[
        ["session_id", "phase_order", "start_time_local", "end_time_local", "duration_min"]
    ].drop_duplicates()

    agg = agg.merge(timeline_small, on=["session_id", "phase_order"], how="left")

    cov_small = cov_df[["session_id", "phase_order", "coverage_pct", "qc_flag", "qc_reason"]].rename(
        columns={"qc_flag": "phase_coverage_qc_flag", "qc_reason": "phase_coverage_qc_reason"}
    )
    agg = agg.merge(cov_small, on=["session_id", "phase_order"], how="left")

    for _, row in agg.iterrows():
        n_total = int(row["n_epochs_total"]) if pd.notna(row["n_epochs_total"]) else 0
        n_valid = int(row["n_epochs_valid"]) if pd.notna(row["n_epochs_valid"]) else 0
        epoch_valid_pct = round((n_valid / n_total) * 100.0, 6) if n_total > 0 else 0.0

        qc_flag = combine_qc_flags([str(row.get("phase_coverage_qc_flag", QC_PASS))])
        qc_reason = str(row.get("phase_coverage_qc_reason", "phase_feature_valid"))

        rows.append(
            EEGPhaseFeatureRow(
                session_id=str(row["session_id"]),
                participant_id=str(row["participant_id"]),
                light_condition=str(row["light_condition"]),
                time_cluster=str(row["time_cluster"]),
                phase_order=int(row["phase_order"]),
                phase_name=str(row["phase_name"]),
                phase_type=str(row["phase_type"]),
                start_time_local=str(row["start_time_local"]),
                end_time_local=str(row["end_time_local"]),
                duration_min=float(row["duration_min"]),
                channel=str(row["channel"]),
                band=str(row["band"]),
                band_low_hz=float(row["band_low_hz"]),
                band_high_hz=float(row["band_high_hz"]),
                absolute_power_mean=safe_float(row["absolute_power_mean"]),
                absolute_power_median=safe_float(row["absolute_power_median"]),
                absolute_power_sd=safe_float(row["absolute_power_sd"]),
                relative_power_mean=safe_float(row["relative_power_mean"]),
                relative_power_median=safe_float(row["relative_power_median"]),
                relative_power_sd=safe_float(row["relative_power_sd"]),
                n_epochs_total=n_total,
                n_epochs_valid=n_valid,
                epoch_valid_pct=epoch_valid_pct,
                phase_coverage_pct=safe_float(row["coverage_pct"]) or 0.0,
                qc_flag=qc_flag,
                qc_reason=qc_reason,
            )
        )

    return rows


def build_inventory_row(
    meta: pd.Series,
    path: Path | None,
    df: pd.DataFrame | None,
    status: str,
    timestamp_col: str | None,
    sr: float | None,
    reconstruction_method: str | None,
) -> EEGInventoryRow:
    exists = bool(path is not None and path.exists())
    size = path.stat().st_size if exists and path is not None else None
    return EEGInventoryRow(
        session_id=str(meta["session_id"]),
        participant_id=str(meta["participant_id"]),
        light_condition=str(meta["light_condition"]),
        time_cluster=str(meta["time_cluster"]),
        file_path=str(path) if path is not None else None,
        file_exists=exists,
        file_size_bytes=size,
        readable=status == "readable",
        n_rows=int(len(df)) if df is not None else 0,
        n_columns=int(len(df.columns)) if df is not None else 0,
        columns_json=json.dumps(list(df.columns), ensure_ascii=False) if df is not None else None,
        timestamp_column=timestamp_col,
        timestamp_reconstruction_method=reconstruction_method,
        start_time_local=iso_or_none(df["timestamp_local"].min()) if df is not None and not df.empty and "timestamp_local" in df.columns else None,
        end_time_local=iso_or_none(df["timestamp_local"].max()) if df is not None and not df.empty and "timestamp_local" in df.columns else None,
        inferred_sampling_rate_hz=sr,
        read_status=status,
    )


def build_file_qc_row(
    meta: pd.Series,
    path: Path | None,
    df: pd.DataFrame | None,
    status: str,
    timestamp_col: str | None,
    sr: float | None,
    reconstruction_method: str | None,
) -> EEGFileQCRow:
    exists = bool(path is not None and path.exists())
    readable = status == "readable"
    empty = status in {"present_empty", "readable_empty_table"} or (df is not None and df.empty)
    present_channels = [ch for ch in EEG_CHANNELS if df is not None and ch in df.columns]
    missing_channels = [ch for ch in EEG_CHANNELS if ch not in present_channels]
    n_rows = int(len(df)) if df is not None else 0

    qc_flag, qc_reason = file_qc_flag(
        file_exists=exists,
        readable=readable,
        empty=empty,
        has_timestamp=timestamp_col is not None,
        missing_channels=missing_channels,
        n_rows=n_rows,
        sr=sr,
    )

    return EEGFileQCRow(
        session_id=str(meta["session_id"]),
        participant_id=str(meta["participant_id"]),
        light_condition=str(meta["light_condition"]),
        time_cluster=str(meta["time_cluster"]),
        file_exists=exists,
        readable=readable,
        empty_file_or_table=empty,
        has_timestamp_column=timestamp_col is not None,
        n_channel_columns_present=len(present_channels),
        missing_channels=";".join(missing_channels),
        n_rows=n_rows,
        inferred_sampling_rate_hz=sr,
        timestamp_reconstruction_method=reconstruction_method,
        qc_flag=qc_flag,
        qc_reason=qc_reason,
    )


def process_all_sessions(
    sessions_root: Path,
    metadata_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    epoch_sec: float,
    epoch_step_sec: float,
    warnings: list[WarningRow],
) -> tuple[
    list[EEGInventoryRow],
    list[EEGFileQCRow],
    list[EEGChannelQCRow],
    list[EEGEpochQCRow],
    list[EEGPhaseCoverageRow],
    list[EEGEpochFeatureRow],
    list[EEGPhaseFeatureRow],
]:
    inventory_rows: list[EEGInventoryRow] = []
    file_qc_rows: list[EEGFileQCRow] = []
    channel_qc_rows: list[EEGChannelQCRow] = []
    epoch_qc_rows_all: list[EEGEpochQCRow] = []
    phase_coverage_rows_all: list[EEGPhaseCoverageRow] = []
    epoch_features_all: list[EEGEpochFeatureRow] = []
    phase_features_all: list[EEGPhaseFeatureRow] = []

    for _, meta in metadata_df.sort_values("session_id").iterrows():
        session_id = str(meta["session_id"])
        session_dir = sessions_root / session_id
        eeg_path = resolve_eeg_path(session_dir)

        df, status, timestamp_col, sr, reconstruction_method = read_eeg_file(eeg_path, session_id, warnings)

        inventory_rows.append(build_inventory_row(meta, eeg_path, df, status, timestamp_col, sr, reconstruction_method))
        file_qc_rows.append(build_file_qc_row(meta, eeg_path, df, status, timestamp_col, sr, reconstruction_method))
        channel_qc_rows.extend(build_channel_qc(meta, df if status == "readable" else None))

        timeline_session = timeline_df[timeline_df["session_id"] == session_id].copy()

        epoch_qc_rows, epoch_features = build_epochs_and_features(
            meta=meta,
            df=df if status == "readable" else None,
            timeline_session=timeline_session,
            sampling_rate_hz=sr,
            epoch_sec=epoch_sec,
            epoch_step_sec=epoch_step_sec,
        )
        epoch_qc_rows_all.extend(epoch_qc_rows)
        epoch_features_all.extend(epoch_features)

        phase_coverage_rows = build_phase_coverage(
            meta=meta,
            timeline_session=timeline_session,
            df=df if status == "readable" else None,
            epoch_qc_rows=epoch_qc_rows,
        )
        phase_coverage_rows_all.extend(phase_coverage_rows)

    phase_features_all = build_phase_features(timeline_df, epoch_features_all, phase_coverage_rows_all)

    return (
        inventory_rows,
        file_qc_rows,
        channel_qc_rows,
        epoch_qc_rows_all,
        phase_coverage_rows_all,
        epoch_features_all,
        phase_features_all,
    )


def validate_outputs(
    metadata_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    inventory_rows: list[EEGInventoryRow],
    file_qc_rows: list[EEGFileQCRow],
    channel_qc_rows: list[EEGChannelQCRow],
    epoch_qc_rows: list[EEGEpochQCRow],
    phase_coverage_rows: list[EEGPhaseCoverageRow],
    epoch_feature_rows: list[EEGEpochFeatureRow],
    phase_feature_rows: list[EEGPhaseFeatureRow],
) -> dict[str, Any]:
    errors = []
    warnings = []

    expected_sessions = int(metadata_df["session_id"].nunique())
    expected_inventory_rows = expected_sessions
    expected_file_qc_rows = expected_sessions
    expected_channel_qc_rows = expected_sessions * len(EEG_CHANNELS)
    expected_phase_coverage_rows = int(timeline_df[["session_id", "phase_order"]].drop_duplicates().shape[0])

    if len(inventory_rows) != expected_inventory_rows:
        errors.append(f"Expected {expected_inventory_rows} EEG inventory rows, found {len(inventory_rows)}.")
    if len(file_qc_rows) != expected_file_qc_rows:
        errors.append(f"Expected {expected_file_qc_rows} EEG file QC rows, found {len(file_qc_rows)}.")
    if len(channel_qc_rows) != expected_channel_qc_rows:
        errors.append(f"Expected {expected_channel_qc_rows} EEG channel QC rows, found {len(channel_qc_rows)}.")
    if len(phase_coverage_rows) != expected_phase_coverage_rows:
        errors.append(f"Expected {expected_phase_coverage_rows} EEG phase coverage rows, found {len(phase_coverage_rows)}.")

    file_qc_df = pd.DataFrame([asdict(r) for r in file_qc_rows])
    channel_qc_df = pd.DataFrame([asdict(r) for r in channel_qc_rows])
    phase_cov_df = pd.DataFrame([asdict(r) for r in phase_coverage_rows])

    if not file_qc_df.empty:
        n_file_fail = int((file_qc_df["qc_flag"] == QC_FAIL).sum())
        if n_file_fail > 0:
            warnings.append(f"{n_file_fail} sessions have failed/missing EEG file QC. This excludes EEG only, not the whole session.")

    if not channel_qc_df.empty:
        n_bad_channels = int(channel_qc_df["qc_flag"].isin([QC_EXCLUDE, QC_FAIL]).sum())
        if n_bad_channels > 0:
            warnings.append(f"{n_bad_channels} channel-level EEG QC rows are excluded/failed.")

    if not phase_cov_df.empty:
        n_bad_phase = int(phase_cov_df["qc_flag"].isin([QC_LOW_CONFIDENCE, QC_EXCLUDE, QC_FAIL]).sum())
        if n_bad_phase > 0:
            warnings.append(f"{n_bad_phase} EEG phase coverage rows are low/excluded/failed.")

    return {
        "script": "code/process/eeg.py",
        "run_timestamp_utc": utc_now_iso(),
        "expected_sessions": expected_sessions,
        "expected_inventory_rows": expected_inventory_rows,
        "expected_file_qc_rows": expected_file_qc_rows,
        "expected_channel_qc_rows": expected_channel_qc_rows,
        "expected_phase_coverage_rows": expected_phase_coverage_rows,
        "n_inventory_rows": len(inventory_rows),
        "n_file_qc_rows": len(file_qc_rows),
        "n_channel_qc_rows": len(channel_qc_rows),
        "n_epoch_qc_rows": len(epoch_qc_rows),
        "n_phase_coverage_rows": len(phase_coverage_rows),
        "n_epoch_feature_rows": len(epoch_feature_rows),
        "n_phase_feature_rows": len(phase_feature_rows),
        "n_file_qc_pass": int((file_qc_df["qc_flag"] == QC_PASS).sum()) if not file_qc_df.empty else 0,
        "n_file_qc_warning": int((file_qc_df["qc_flag"] == QC_WARNING).sum()) if not file_qc_df.empty else 0,
        "n_file_qc_excluded": int((file_qc_df["qc_flag"] == QC_EXCLUDE).sum()) if not file_qc_df.empty else 0,
        "n_file_qc_fail": int((file_qc_df["qc_flag"] == QC_FAIL).sum()) if not file_qc_df.empty else 0,
        "validation_passed": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }


def create_figures(phase_features: list[EEGPhaseFeatureRow], channel_qc: list[EEGChannelQCRow], outputs: Path) -> None:
    import matplotlib.pyplot as plt

    pf = pd.DataFrame([asdict(r) for r in phase_features])
    cq = pd.DataFrame([asdict(r) for r in channel_qc])

    if not pf.empty:
        plot_df = pf[
            (pf["band"].isin(["theta", "alpha", "beta"]))
            & (pf["relative_power_mean"].notna())
            & (pf["qc_flag"].isin([QC_PASS, QC_WARNING]))
        ].copy()

        if not plot_df.empty:
            summary = (
                plot_df.groupby(["light_condition", "phase_order", "band"])["relative_power_mean"]
                .agg(["mean", "sem", "count"])
                .reset_index()
            )

            fig, ax = plt.subplots(figsize=(10, 5.5))
            for (condition, band), sub in summary.groupby(["light_condition", "band"]):
                ax.errorbar(
                    sub["phase_order"],
                    sub["mean"],
                    yerr=sub["sem"].fillna(0),
                    marker="o",
                    label=f"{condition}-{band}",
                )

            ax.set_title("EEG Relative Band Power by Phase and Light Condition")
            ax.set_xlabel("Protocol phase order")
            ax.set_ylabel("Relative power")
            ax.set_xticks(range(1, 9))
            ax.legend(fontsize=8)
            fig.tight_layout()

            path = outputs / "figures_svg" / "eeg" / "fig_eeg_phase_band_power.svg"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, format="svg")
            plt.close(fig)

    if not cq.empty:
        summary = (
            cq.groupby(["channel", "qc_flag"])
            .size()
            .reset_index(name="n")
        )
        pivot = summary.pivot_table(index="channel", columns="qc_flag", values="n", fill_value=0)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        bottom = np.zeros(len(pivot.index))
        for col in pivot.columns:
            ax.bar(pivot.index, pivot[col].values, bottom=bottom, label=col)
            bottom += pivot[col].values

        ax.set_title("EEG Channel QC Summary")
        ax.set_xlabel("Channel")
        ax.set_ylabel("Number of sessions")
        ax.legend()
        fig.tight_layout()

        path = outputs / "figures_svg" / "eeg" / "fig_eeg_channel_quality.svg"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="svg")
        plt.close(fig)


def create_report_fragment(validation_report: dict[str, Any], file_qc_rows: list[EEGFileQCRow], outputs: Path) -> None:
    df = pd.DataFrame([asdict(r) for r in file_qc_rows])
    if df.empty:
        table_html = "<p>No EEG file QC rows generated.</p>"
    else:
        cols = [
            "session_id", "light_condition", "time_cluster",
            "file_exists", "readable", "n_rows",
            "inferred_sampling_rate_hz", "timestamp_reconstruction_method",
            "n_channel_columns_present", "missing_channels", "qc_flag", "qc_reason",
        ]
        table_html = df[cols].to_html(index=False, escape=True)

    status = "PASS" if validation_report["validation_passed"] else "FAIL"

    html = f"""
<section id="eeg">
  <h2>EEG Processing and QC</h2>
  <p><strong>Validation status:</strong> {status}</p>
  <p><strong>Inventory rows:</strong> {validation_report["n_inventory_rows"]}</p>
  <p><strong>File QC pass:</strong> {validation_report["n_file_qc_pass"]}</p>
  <p><strong>File QC warning:</strong> {validation_report["n_file_qc_warning"]}</p>
  <p><strong>File QC excluded:</strong> {validation_report["n_file_qc_excluded"]}</p>
  <p><strong>File QC fail:</strong> {validation_report["n_file_qc_fail"]}</p>
  <p><strong>Epoch feature rows:</strong> {validation_report["n_epoch_feature_rows"]}</p>
  <p><strong>Phase feature rows:</strong> {validation_report["n_phase_feature_rows"]}</p>
  <h3>EEG File QC</h3>
  {table_html}
</section>
""".strip()

    path = outputs / "report_fragments" / "eeg_fragment.html"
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
            "script": "code/process/eeg.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": validation_report["validation_passed"],
            "outputs": {
                "eeg_raw_inventory": "outputs/inventory/eeg_raw_inventory.csv",
                "eeg_file_qc": "outputs/qc/eeg/eeg_file_qc.csv",
                "eeg_channel_qc": "outputs/qc/eeg/eeg_channel_qc.csv",
                "eeg_epoch_qc": "outputs/qc/eeg/eeg_epoch_qc.csv",
                "eeg_phase_coverage": "outputs/qc/eeg/eeg_phase_coverage.csv",
                "eeg_epoch_features": "outputs/matrices/eeg/eeg_epoch_features.csv",
                "eeg_phase_features": "outputs/matrices/eeg/eeg_phase_features.csv",
                "eeg_validation_report": "outputs/validation/eeg_validation_report.json",
                "eeg_report_fragment": "outputs/report_fragments/eeg_fragment.html",
            },
        }
    )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NEUROSYNC EEG pipeline.")
    parser.add_argument("--sessions", type=Path, default=Path("dataset/sessions"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--metadata-matrix", type=Path, default=Path("outputs/matrices/metadata/session_metadata_matrix.csv"))
    parser.add_argument("--timeline-matrix", type=Path, default=Path("outputs/matrices/timeline/timeline_phase_matrix.csv"))
    parser.add_argument("--epoch-sec", type=float, default=DEFAULT_EPOCH_SEC)
    parser.add_argument("--epoch-step-sec", type=float, default=DEFAULT_EPOCH_STEP_SEC)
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

    required_meta = {"session_id", "participant_id", "light_condition", "time_cluster"}
    required_timeline = {
        "session_id", "participant_id", "light_condition", "time_cluster",
        "phase_order", "phase_name", "phase_type", "start_time_local", "end_time_local", "duration_min"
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
        file_qc_rows,
        channel_qc_rows,
        epoch_qc_rows,
        phase_coverage_rows,
        epoch_feature_rows,
        phase_feature_rows,
    ) = process_all_sessions(
        sessions_root=sessions_root,
        metadata_df=metadata_df,
        timeline_df=timeline_df,
        epoch_sec=args.epoch_sec,
        epoch_step_sec=args.epoch_step_sec,
        warnings=warnings,
    )

    validation_report = validate_outputs(
        metadata_df=metadata_df,
        timeline_df=timeline_df,
        inventory_rows=inventory_rows,
        file_qc_rows=file_qc_rows,
        channel_qc_rows=channel_qc_rows,
        epoch_qc_rows=epoch_qc_rows,
        phase_coverage_rows=phase_coverage_rows,
        epoch_feature_rows=epoch_feature_rows,
        phase_feature_rows=phase_feature_rows,
    )

    inventory_path = outputs / "inventory" / "eeg_raw_inventory.csv"
    file_qc_path = outputs / "qc" / "eeg" / "eeg_file_qc.csv"
    channel_qc_path = outputs / "qc" / "eeg" / "eeg_channel_qc.csv"
    epoch_qc_path = outputs / "qc" / "eeg" / "eeg_epoch_qc.csv"
    phase_cov_path = outputs / "qc" / "eeg" / "eeg_phase_coverage.csv"
    epoch_features_path = outputs / "matrices" / "eeg" / "eeg_epoch_features.csv"
    phase_features_path = outputs / "matrices" / "eeg" / "eeg_phase_features.csv"
    validation_path = outputs / "validation" / "eeg_validation_report.json"

    write_csv_dataclass(inventory_path, inventory_rows)
    write_csv_dataclass(file_qc_path, file_qc_rows)
    write_csv_dataclass(channel_qc_path, channel_qc_rows)
    write_csv_dataclass(epoch_qc_path, epoch_qc_rows)
    write_csv_dataclass(phase_cov_path, phase_coverage_rows)
    write_csv_dataclass(epoch_features_path, epoch_feature_rows)
    write_csv_dataclass(phase_features_path, phase_feature_rows)

    validation_path.write_text(json.dumps(validation_report, indent=2, ensure_ascii=False), encoding="utf-8")

    create_figures(phase_feature_rows, channel_qc_rows, outputs)
    create_report_fragment(validation_report, file_qc_rows, outputs)
    append_warnings(outputs, warnings)
    update_manifest(outputs, validation_report)

    print("\nNEUROSYNC EEG pipeline completed.")
    print(f"Inventory rows: {validation_report['n_inventory_rows']}")
    print(f"File QC rows: {validation_report['n_file_qc_rows']}")
    print(f"Channel QC rows: {validation_report['n_channel_qc_rows']}")
    print(f"Epoch QC rows: {validation_report['n_epoch_qc_rows']}")
    print(f"Phase coverage rows: {validation_report['n_phase_coverage_rows']}")
    print(f"Epoch feature rows: {validation_report['n_epoch_feature_rows']}")
    print(f"Phase feature rows: {validation_report['n_phase_feature_rows']}")
    print(f"File QC pass: {validation_report['n_file_qc_pass']}")
    print(f"File QC fail: {validation_report['n_file_qc_fail']}")
    print(f"Validation passed: {validation_report['validation_passed']}")

    print("\nCreated:")
    for p in [
        inventory_path, file_qc_path, channel_qc_path, epoch_qc_path,
        phase_cov_path, epoch_features_path, phase_features_path,
        validation_path,
        outputs / "figures_svg" / "eeg" / "fig_eeg_phase_band_power.svg",
        outputs / "figures_svg" / "eeg" / "fig_eeg_channel_quality.svg",
        outputs / "report_fragments" / "eeg_fragment.html",
    ]:
        print(f"  - {p}")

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
