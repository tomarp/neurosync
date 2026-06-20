#!/usr/bin/env python3
"""
Clean duplicated Muse EEG CSV files.

This script preserves the raw EEG folders and writes corrected files to a new
output directory. It removes exact duplicate data rows while preserving the
first occurrence order, then reports effective sampling rates before and after
cleaning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path


EXPECTED_COLUMNS = ["Timestamp", "TP9", "AF7", "AF8", "TP10"]


@dataclass
class FileStats:
    participant_id: str
    source_path: Path
    output_path: Path
    source_rows: int = 0
    clean_rows: int = 0
    duplicate_rows_removed: int = 0
    first_timestamp: float | None = None
    last_timestamp: float | None = None
    clean_first_timestamp: float | None = None
    clean_last_timestamp: float | None = None
    min_positive_dt: float | None = None
    median_dt: float | None = None
    max_positive_dt: float | None = None
    non_increasing_timestamps: int = 0
    bad_rows: int = 0
    header_status: str = "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("eeg/eeg"),
        help="Canonical source CSV directory. Default: eeg/eeg",
    )
    parser.add_argument(
        "--comparison-dir",
        type=Path,
        default=Path("eeg/eeg_full"),
        help="Optional directory used only for manifest comparison. Default: eeg/eeg_full",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eeg/eeg_clean"),
        help="Cleaned CSV output directory. Default: eeg/eeg_clean",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("eeg/eeg_clean_manifest.csv"),
        help="Manifest CSV path. Default: eeg/eeg_clean_manifest.csv",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing cleaned CSV files.",
    )
    return parser.parse_args()


def participant_id_from_source(path: Path) -> str:
    return path.name.removesuffix("_eeg_data.csv").strip()


def full_session_path(comparison_dir: Path, participant_id: str) -> Path | None:
    candidates = sorted(comparison_dir.glob(f"{participant_id}_eeg_data_full_session*.csv"))
    if candidates:
        return candidates[0]
    spaced = sorted(comparison_dir.glob(f"{participant_id} *_eeg_data_full_session*.csv"))
    if spaced:
        return spaced[0]
    return None


def row_hash(row: list[str]) -> bytes:
    return hashlib.blake2b("\x1f".join(row).encode("utf-8"), digest_size=16).digest()


def estimate_rate(row_count: int, first_ts: float | None, last_ts: float | None) -> float | None:
    if row_count < 2 or first_ts is None or last_ts is None:
        return None
    duration = last_ts - first_ts
    if duration <= 0:
        return None
    return (row_count - 1) / duration


def median(values: list[float]) -> float | None:
    if not values:
        return None
    values.sort()
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def clean_file(source_path: Path, output_path: Path, overwrite: bool) -> FileStats:
    stats = FileStats(
        participant_id=participant_id_from_source(source_path),
        source_path=source_path,
        output_path=output_path,
    )
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} already exists; pass --overwrite to replace it")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[bytes] = set()
    positive_dts: list[float] = []
    previous_ts: float | None = None
    clean_previous_ts: float | None = None

    with source_path.open(newline="") as src, output_path.open("w", newline="") as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst)
        header = next(reader, None)
        if header == EXPECTED_COLUMNS:
            stats.header_status = "ok"
        else:
            stats.header_status = f"unexpected:{header}"
        writer.writerow(EXPECTED_COLUMNS)

        for row in reader:
            stats.source_rows += 1
            if len(row) != len(EXPECTED_COLUMNS):
                stats.bad_rows += 1
                continue
            try:
                ts = float(row[0])
            except ValueError:
                stats.bad_rows += 1
                continue

            if stats.first_timestamp is None:
                stats.first_timestamp = ts
            stats.last_timestamp = ts
            if previous_ts is not None:
                dt = ts - previous_ts
                if dt > 0:
                    positive_dts.append(dt)
                else:
                    stats.non_increasing_timestamps += 1
            previous_ts = ts

            fingerprint = row_hash(row)
            if fingerprint in seen:
                stats.duplicate_rows_removed += 1
                continue
            seen.add(fingerprint)

            writer.writerow(row)
            stats.clean_rows += 1
            if stats.clean_first_timestamp is None:
                stats.clean_first_timestamp = ts
            stats.clean_last_timestamp = ts
            if clean_previous_ts is not None and ts <= clean_previous_ts:
                stats.non_increasing_timestamps += 1
            clean_previous_ts = ts

    if positive_dts:
        stats.min_positive_dt = min(positive_dts)
        stats.median_dt = median(positive_dts)
        stats.max_positive_dt = max(positive_dts)

    return stats


def write_manifest(
    manifest_path: Path,
    stats_rows: list[FileStats],
    comparison_dir: Path,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "participant_id",
        "source_path",
        "comparison_full_path",
        "comparison_full_size_bytes",
        "output_path",
        "source_rows",
        "clean_rows",
        "duplicate_rows_removed",
        "duplicate_row_pct",
        "source_duration_sec",
        "clean_duration_sec",
        "source_estimated_hz",
        "clean_estimated_hz",
        "min_positive_dt_sec",
        "median_dt_sec",
        "max_positive_dt_sec",
        "non_increasing_timestamps",
        "bad_rows_skipped",
        "header_status",
    ]
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for stats in stats_rows:
            comparison_path = full_session_path(comparison_dir, stats.participant_id)
            source_duration = (
                stats.last_timestamp - stats.first_timestamp
                if stats.first_timestamp is not None and stats.last_timestamp is not None
                else None
            )
            clean_duration = (
                stats.clean_last_timestamp - stats.clean_first_timestamp
                if stats.clean_first_timestamp is not None and stats.clean_last_timestamp is not None
                else None
            )
            duplicate_pct = (
                stats.duplicate_rows_removed / stats.source_rows * 100.0
                if stats.source_rows
                else None
            )
            writer.writerow(
                {
                    "participant_id": stats.participant_id,
                    "source_path": str(stats.source_path),
                    "comparison_full_path": str(comparison_path) if comparison_path else "",
                    "comparison_full_size_bytes": comparison_path.stat().st_size if comparison_path else "",
                    "output_path": str(stats.output_path),
                    "source_rows": stats.source_rows,
                    "clean_rows": stats.clean_rows,
                    "duplicate_rows_removed": stats.duplicate_rows_removed,
                    "duplicate_row_pct": round(duplicate_pct, 6) if duplicate_pct is not None else "",
                    "source_duration_sec": round(source_duration, 6) if source_duration is not None else "",
                    "clean_duration_sec": round(clean_duration, 6) if clean_duration is not None else "",
                    "source_estimated_hz": round(estimate_rate(stats.source_rows, stats.first_timestamp, stats.last_timestamp) or math.nan, 6),
                    "clean_estimated_hz": round(estimate_rate(stats.clean_rows, stats.clean_first_timestamp, stats.clean_last_timestamp) or math.nan, 6),
                    "min_positive_dt_sec": round(stats.min_positive_dt, 9) if stats.min_positive_dt is not None else "",
                    "median_dt_sec": round(stats.median_dt, 9) if stats.median_dt is not None else "",
                    "max_positive_dt_sec": round(stats.max_positive_dt, 9) if stats.max_positive_dt is not None else "",
                    "non_increasing_timestamps": stats.non_increasing_timestamps,
                    "bad_rows_skipped": stats.bad_rows,
                    "header_status": stats.header_status,
                }
            )


def main() -> int:
    args = parse_args()
    source_files = sorted(args.source_dir.glob("P*_eeg_data.csv"))
    if not source_files:
        raise SystemExit(f"No EEG CSV files found in {args.source_dir}")

    stats_rows: list[FileStats] = []
    for index, source_path in enumerate(source_files, start=1):
        participant_id = participant_id_from_source(source_path)
        output_path = args.output_dir / f"{participant_id}_eeg_data_clean.csv"
        print(f"[{index:02d}/{len(source_files):02d}] cleaning {source_path} -> {output_path}", flush=True)
        stats = clean_file(source_path, output_path, args.overwrite)
        stats_rows.append(stats)
        clean_hz = estimate_rate(stats.clean_rows, stats.clean_first_timestamp, stats.clean_last_timestamp)
        print(
            f"    rows {stats.source_rows:,} -> {stats.clean_rows:,}; "
            f"removed {stats.duplicate_rows_removed:,}; clean_hz={clean_hz:.3f}" if clean_hz else
            f"    rows {stats.source_rows:,} -> {stats.clean_rows:,}; removed {stats.duplicate_rows_removed:,}",
            flush=True,
        )

    write_manifest(args.manifest, stats_rows, args.comparison_dir)
    print(f"Wrote manifest: {args.manifest}", flush=True)
    print(f"Wrote cleaned EEG CSVs: {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
