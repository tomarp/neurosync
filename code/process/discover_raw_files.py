#!/usr/bin/env python3
"""
NEUROSYNC processing step raw_inventory: raw data discovery and modality profiling

Purpose
-------
This script inspects the raw NEUROSYNC sessions directory without assuming
final schemas, sampling rates, timestamp formats, or device synchronization.

It generates:
1. outputs/inventory/raw_file_inventory.csv
2. outputs/inventory/session_stream_inventory.csv
3. outputs/inventory/missing_file_inventory.csv
4. outputs/inventory/csv_profile_inventory.csv
5. outputs/inventory/discovery_summary.json
6. outputs/logs/warnings.csv

Use this stage first. Review the generated CSV and JSON inventories before
running stream-specific metadata, timeline, Empatica, EEG, survey, and video
stages.

Example
-------
python pipeline/00_discover_raw_data.py --sessions dataset/sessions --outputs outputs
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import mimetypes
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: pandas\n"
        "Install with:\n"
        "  python -m pip install pandas\n"
    ) from exc


# -----------------------------
# Configuration
# -----------------------------

# Files expected in every session folder of the curated dataset (see docs/data_dictionary.md).
EXPECTED_STREAMS: dict[str, list[str]] = {
    "metadata": [
        "metadata/session_manifest.json",
        "metadata/timeline_anchors.csv",
        "metadata/modality_inventory.csv",
    ],
    "empatica": [
        "physiology/acc.csv",
        "physiology/bvp.csv",
        "physiology/eda.csv",
        "physiology/temp.csv",
    ],
    "eeg": [
        "physiology/eeg.csv",
    ],
    "surveys": [
        "surveys/survey_pre_experiment.csv",
        "surveys/survey_post_task1.csv",
        "surveys/survey_post_task2.csv",
    ],
    "video": [
        "video/session_video.mkv",
    ],
}

STREAM_HINTS: dict[str, list[str]] = {
    "metadata": [
        "metadata",
        "session_metadata",
        "participant",
    ],
    "timeline": [
        "timeline",
        "phase",
        "protocol",
        "anchor",
    ],
    "empatica": [
        "empatica",
        "eda",
        "bvp",
        "ibi",
        "hr",
        "acc",
        "temp",
        "tags",
    ],
    "eeg": [
        "eeg",
        "muse",
        "tp9",
        "af7",
        "af8",
        "tp10",
        "alpha",
        "beta",
        "theta",
        "delta",
        "gamma",
    ],
    "surveys": [
        "survey",
        "forms",
        "baseline",
        "post_task",
        "questionnaire",
        "responses",
    ],
    "video": [
        "video",
        "webcam",
        "camera",
        "mkv",
        "mp4",
        "mov",
        "avi",
    ],
    "task": [
        "task",
        "browser",
        "log",
        "trial",
        "response",
        "reaction",
        "rt",
    ],
}

CSV_EXTENSIONS = {".csv", ".tsv", ".txt"}
TABLE_EXTENSIONS = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".jsonl"}
VIDEO_EXTENSIONS = {".mkv", ".mp4", ".mov", ".avi", ".webm"}
EEG_EXTENSIONS = {".edf", ".bdf", ".set", ".fif", ".vhdr", ".eeg"}
IGNORE_DIRS = {
    ".git",
    ".idea",
    ".vscode",
    "__pycache__",
    ".DS_Store",
    "outputs",
    "processed",
}


SESSION_ID_PATTERN = re.compile(
    r"(?P<session_id>P\d{1,3}_(?:red|blue)_t[1-4])",
    flags=re.IGNORECASE,
)


TIMESTAMP_COLUMN_HINTS = [
    "timestamp",
    "time",
    "datetime",
    "date",
    "created",
    "start",
    "end",
    "submission",
    "unix",
]


@dataclass
class WarningRow:
    timestamp_utc: str
    level: str
    category: str
    session_id: str | None
    file_path: str | None
    message: str


@dataclass
class RawFileRow:
    session_id: str | None
    inferred_stream: str
    file_path: str
    relative_path: str
    parent_dir: str
    file_name: str
    extension: str
    file_size_bytes: int
    modified_time_local: str
    mime_type: str | None
    sha256_16: str
    is_table_like: bool
    is_csv_like: bool
    is_video_like: bool
    is_eeg_like: bool


@dataclass
class CSVProfileRow:
    session_id: str | None
    inferred_stream: str
    file_path: str
    relative_path: str
    delimiter: str | None
    encoding: str
    readable: bool
    n_rows_sampled: int | None
    n_columns: int | None
    columns: str | None
    timestamp_candidate_columns: str | None
    numeric_candidate_columns: str | None
    missing_pct_by_column_json: str | None
    first_data_row_json: str | None
    read_error: str | None


@dataclass
class SessionStreamRow:
    session_id: str
    metadata_file_count: int
    timeline_file_count: int
    empatica_file_count: int
    eeg_file_count: int
    surveys_file_count: int
    video_file_count: int
    task_file_count: int
    unknown_file_count: int
    total_file_count: int
    detected_streams: str
    session_folder: str


@dataclass
class MissingFileRow:
    session_id: str
    stream: str
    expected_relative_path: str
    exists: bool
    matched_existing_files: str
    status: str


# -----------------------------
# Utility functions
# -----------------------------

def utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def ensure_output_dirs(outputs: Path) -> None:
    for subdir in [
        "inventory",
        "logs",
        "validation",
        "matrices",
        "qc",
        "figures_svg",
        "report_fragments",
        "reports",
    ]:
        (outputs / subdir).mkdir(parents=True, exist_ok=True)


def stable_sha256_16(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """
    Computes a short stable hash for file identity.
    Reads the whole file in chunks. For very large videos this can take time,
    but it is scientifically useful for reproducibility.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()[:16]


def infer_session_id(path: Path, sessions_root: Path) -> str | None:
    """
    Priority:
    1. First folder under sessions root.
    2. Regex anywhere in relative path.
    """
    try:
        rel = path.relative_to(sessions_root)
    except ValueError:
        rel = path

    parts = rel.parts
    if parts:
        first = parts[0]
        if SESSION_ID_PATTERN.fullmatch(first):
            return first

    match = SESSION_ID_PATTERN.search(str(rel))
    if match:
        return match.group("session_id")

    return None


def infer_stream(path: Path) -> str:
    """
    Heuristic stream inference using path/name tokens.
    This is only discovery-level inference, not final schema validation.
    """
    text = str(path).lower().replace("-", "_")
    scores: dict[str, int] = {}

    for stream, hints in STREAM_HINTS.items():
        scores[stream] = sum(1 for hint in hints if hint.lower() in text)

    suffix = path.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        scores["video"] = scores.get("video", 0) + 3
    if suffix in EEG_EXTENSIONS:
        scores["eeg"] = scores.get("eeg", 0) + 3

    # Specific Empatica filenames
    fname = path.name.lower()
    if fname in {"eda.csv", "bvp.csv", "acc.csv", "temp.csv", "ibi.csv", "hr.csv"}:
        scores["empatica"] = scores.get("empatica", 0) + 5

    best_stream = max(scores, key=scores.get)
    if scores[best_stream] <= 0:
        return "unknown"

    return best_stream


def should_skip_dir(path: Path) -> bool:
    return any(part in IGNORE_DIRS for part in path.parts)


def safe_mime_type(path: Path) -> str | None:
    mime, _ = mimetypes.guess_type(path.name)
    return mime


def detect_delimiter(path: Path, encoding: str = "utf-8") -> str | None:
    try:
        with path.open("r", encoding=encoding, errors="replace", newline="") as f:
            sample = f.read(4096)
        if not sample.strip():
            return None

        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(sample, delimiters=[",", "\t", ";", "|"])
        return dialect.delimiter
    except Exception:
        # Fallback based on extension
        if path.suffix.lower() == ".tsv":
            return "\t"
        return ","


def read_table_sample(path: Path, max_rows: int) -> tuple[pd.DataFrame | None, str | None, str | None]:
    """
    Returns dataframe sample, delimiter, error.
    Supports CSV/TSV/TXT conservatively.
    """
    suffix = path.suffix.lower()

    if suffix not in CSV_EXTENSIONS:
        return None, None, f"Skipping non-CSV-like file with extension {suffix}"

    delimiter = detect_delimiter(path)

    try:
        df = pd.read_csv(
            path,
            sep=delimiter if delimiter is not None else ",",
            nrows=max_rows,
            engine="python",
            encoding="utf-8",
            on_bad_lines="skip",
        )
        return df, delimiter, None
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(
                path,
                sep=delimiter if delimiter is not None else ",",
                nrows=max_rows,
                engine="python",
                encoding="latin-1",
                on_bad_lines="skip",
            )
            return df, delimiter, None
        except Exception as exc:
            return None, delimiter, repr(exc)
    except Exception as exc:
        return None, delimiter, repr(exc)


def find_timestamp_candidate_columns(columns: Iterable[str]) -> list[str]:
    candidates = []
    for col in columns:
        c = str(col).lower()
        if any(hint in c for hint in TIMESTAMP_COLUMN_HINTS):
            candidates.append(str(col))
    return candidates


def find_numeric_candidate_columns(df: pd.DataFrame) -> list[str]:
    candidates = []
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        valid_numeric_pct = float(s.notna().mean()) if len(s) else 0.0
        if valid_numeric_pct >= 0.80:
            candidates.append(str(col))
    return candidates


def json_dumps_safe(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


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


# -----------------------------
# Discovery logic
# -----------------------------

def discover_files(
    sessions_root: Path,
    outputs: Path,
    max_csv_sample_rows: int,
    hash_files: bool,
) -> tuple[list[RawFileRow], list[CSVProfileRow], list[WarningRow]]:
    raw_rows: list[RawFileRow] = []
    csv_profile_rows: list[CSVProfileRow] = []
    warnings: list[WarningRow] = []

    all_files = []
    for root, dirs, files in os.walk(sessions_root):
        root_path = Path(root)

        # Modify dirs in-place to skip ignored subdirs
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

        if should_skip_dir(root_path):
            continue

        for file_name in files:
            path = root_path / file_name
            if path.name.startswith("."):
                continue
            all_files.append(path)

    for path in sorted(all_files):
        try:
            stat = path.stat()
        except OSError as exc:
            warnings.append(
                WarningRow(
                    timestamp_utc=utc_now_iso(),
                    level="warning",
                    category="file_stat_failed",
                    session_id=None,
                    file_path=str(path),
                    message=repr(exc),
                )
            )
            continue

        try:
            rel = path.relative_to(sessions_root)
        except ValueError:
            rel = path

        session_id = infer_session_id(path, sessions_root)
        stream = infer_stream(path)
        suffix = path.suffix.lower()

        sha = ""
        if hash_files:
            try:
                sha = stable_sha256_16(path)
            except Exception as exc:
                sha = ""
                warnings.append(
                    WarningRow(
                        timestamp_utc=utc_now_iso(),
                        level="warning",
                        category="hash_failed",
                        session_id=session_id,
                        file_path=str(path),
                        message=repr(exc),
                    )
                )

        raw_rows.append(
            RawFileRow(
                session_id=session_id,
                inferred_stream=stream,
                file_path=str(path),
                relative_path=str(rel),
                parent_dir=str(path.parent),
                file_name=path.name,
                extension=suffix,
                file_size_bytes=stat.st_size,
                modified_time_local=datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                mime_type=safe_mime_type(path),
                sha256_16=sha,
                is_table_like=suffix in TABLE_EXTENSIONS,
                is_csv_like=suffix in CSV_EXTENSIONS,
                is_video_like=suffix in VIDEO_EXTENSIONS,
                is_eeg_like=suffix in EEG_EXTENSIONS,
            )
        )

        if suffix in CSV_EXTENSIONS:
            df, delimiter, error = read_table_sample(path, max_csv_sample_rows)

            if df is None:
                csv_profile_rows.append(
                    CSVProfileRow(
                        session_id=session_id,
                        inferred_stream=stream,
                        file_path=str(path),
                        relative_path=str(rel),
                        delimiter=delimiter,
                        encoding="utf-8_or_latin1_attempted",
                        readable=False,
                        n_rows_sampled=None,
                        n_columns=None,
                        columns=None,
                        timestamp_candidate_columns=None,
                        numeric_candidate_columns=None,
                        missing_pct_by_column_json=None,
                        first_data_row_json=None,
                        read_error=error,
                    )
                )
                warnings.append(
                    WarningRow(
                        timestamp_utc=utc_now_iso(),
                        level="warning",
                        category="csv_read_failed",
                        session_id=session_id,
                        file_path=str(path),
                        message=error or "Unknown CSV read error",
                    )
                )
                continue

            columns = [str(c) for c in df.columns]
            timestamp_candidates = find_timestamp_candidate_columns(columns)
            numeric_candidates = find_numeric_candidate_columns(df)

            missing_pct = {
                str(col): round(float(df[col].isna().mean() * 100), 3)
                for col in df.columns
            }

            first_row = {}
            if len(df) > 0:
                first_row = {
                    str(k): v for k, v in df.iloc[0].to_dict().items()
                }

            csv_profile_rows.append(
                CSVProfileRow(
                    session_id=session_id,
                    inferred_stream=stream,
                    file_path=str(path),
                    relative_path=str(rel),
                    delimiter=repr(delimiter),
                    encoding="utf-8_or_latin1",
                    readable=True,
                    n_rows_sampled=int(len(df)),
                    n_columns=int(len(df.columns)),
                    columns=json_dumps_safe(columns),
                    timestamp_candidate_columns=json_dumps_safe(timestamp_candidates),
                    numeric_candidate_columns=json_dumps_safe(numeric_candidates),
                    missing_pct_by_column_json=json_dumps_safe(missing_pct),
                    first_data_row_json=json_dumps_safe(first_row),
                    read_error=None,
                )
            )

    return raw_rows, csv_profile_rows, warnings


def build_session_stream_inventory(
    raw_rows: list[RawFileRow],
    sessions_root: Path,
) -> list[SessionStreamRow]:
    session_folders = [
        p for p in sessions_root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name not in IGNORE_DIRS
    ]

    session_ids = sorted(
        {
            p.name for p in session_folders
        }.union(
            {
                row.session_id for row in raw_rows if row.session_id
            }
        )
    )

    rows: list[SessionStreamRow] = []

    for session_id in session_ids:
        files = [row for row in raw_rows if row.session_id == session_id]
        counts = {
            stream: sum(1 for row in files if row.inferred_stream == stream)
            for stream in [
                "metadata",
                "timeline",
                "empatica",
                "eeg",
                "surveys",
                "video",
                "task",
                "unknown",
            ]
        }

        detected_streams = sorted(
            stream for stream, count in counts.items()
            if count > 0 and stream != "unknown"
        )

        rows.append(
            SessionStreamRow(
                session_id=session_id,
                metadata_file_count=counts["metadata"],
                timeline_file_count=counts["timeline"],
                empatica_file_count=counts["empatica"],
                eeg_file_count=counts["eeg"],
                surveys_file_count=counts["surveys"],
                video_file_count=counts["video"],
                task_file_count=counts["task"],
                unknown_file_count=counts["unknown"],
                total_file_count=len(files),
                detected_streams=";".join(detected_streams),
                session_folder=str(sessions_root / session_id),
            )
        )

    return rows


def build_missing_file_inventory(
    session_rows: list[SessionStreamRow],
    raw_rows: list[RawFileRow],
    sessions_root: Path,
) -> list[MissingFileRow]:
    rows: list[MissingFileRow] = []

    by_session_paths: dict[str, set[str]] = {}
    by_session_files: dict[str, list[RawFileRow]] = {}

    for raw in raw_rows:
        if not raw.session_id:
            continue
        by_session_paths.setdefault(raw.session_id, set()).add(raw.relative_path.replace("\\", "/"))
        by_session_files.setdefault(raw.session_id, []).append(raw)

    for session in session_rows:
        session_id = session.session_id
        existing_relative_paths = by_session_paths.get(session_id, set())
        existing_files = by_session_files.get(session_id, [])

        for stream, expected_paths in EXPECTED_STREAMS.items():
            for expected_subpath in expected_paths:
                expected_full_rel = f"{session_id}/{expected_subpath}".replace("\\", "/")
                exists = expected_full_rel in existing_relative_paths

                # Match by basename for cases with slightly different folder layout
                expected_name = Path(expected_subpath).name.lower()
                fuzzy_matches = [
                    row.relative_path
                    for row in existing_files
                    if Path(row.relative_path).name.lower() == expected_name
                    or expected_name.replace(".csv", "") in Path(row.relative_path).name.lower()
                ]

                if exists:
                    status = "present_exact"
                elif fuzzy_matches:
                    status = "missing_expected_path_but_similar_file_found"
                else:
                    status = "missing"

                rows.append(
                    MissingFileRow(
                        session_id=session_id,
                        stream=stream,
                        expected_relative_path=expected_full_rel,
                        exists=exists,
                        matched_existing_files=";".join(sorted(fuzzy_matches)),
                        status=status,
                    )
                )

    return rows


def build_summary(
    raw_rows: list[RawFileRow],
    csv_profile_rows: list[CSVProfileRow],
    session_rows: list[SessionStreamRow],
    missing_rows: list[MissingFileRow],
    sessions_root: Path,
    outputs: Path,
) -> dict[str, Any]:
    stream_counts: dict[str, int] = {}
    extension_counts: dict[str, int] = {}

    for row in raw_rows:
        stream_counts[row.inferred_stream] = stream_counts.get(row.inferred_stream, 0) + 1
        extension_counts[row.extension or "<no_extension>"] = extension_counts.get(row.extension or "<no_extension>", 0) + 1

    missing_status_counts: dict[str, int] = {}
    for row in missing_rows:
        missing_status_counts[row.status] = missing_status_counts.get(row.status, 0) + 1

    readable_csv = sum(1 for row in csv_profile_rows if row.readable)
    unreadable_csv = sum(1 for row in csv_profile_rows if not row.readable)

    return {
        "script": "00_discover_raw_data.py",
        "run_timestamp_utc": utc_now_iso(),
        "sessions_root": str(sessions_root),
        "outputs_root": str(outputs),
        "n_sessions_detected": len(session_rows),
        "n_files_detected": len(raw_rows),
        "n_csv_like_files_profiled": len(csv_profile_rows),
        "n_readable_csv_like_files": readable_csv,
        "n_unreadable_csv_like_files": unreadable_csv,
        "file_counts_by_inferred_stream": dict(sorted(stream_counts.items())),
        "file_counts_by_extension": dict(sorted(extension_counts.items())),
        "expected_file_status_counts": dict(sorted(missing_status_counts.items())),
        "outputs_created": {
            "raw_file_inventory": str(outputs / "inventory/raw_file_inventory.csv"),
            "session_stream_inventory": str(outputs / "inventory/session_stream_inventory.csv"),
            "missing_file_inventory": str(outputs / "inventory/missing_file_inventory.csv"),
            "csv_profile_inventory": str(outputs / "inventory/csv_profile_inventory.csv"),
            "warnings": str(outputs / "logs/warnings.csv"),
            "discovery_summary": str(outputs / "inventory/discovery_summary.json"),
        },
    }


def append_or_write_warnings(outputs: Path, warnings: list[WarningRow]) -> None:
    warnings_path = outputs / "logs" / "warnings.csv"
    warnings_path.parent.mkdir(parents=True, exist_ok=True)

    if not warnings:
        warnings = [
            WarningRow(
                timestamp_utc=utc_now_iso(),
                level="info",
                category="discovery_completed",
                session_id=None,
                file_path=None,
                message="Raw discovery completed without parser-level warnings.",
            )
        ]

    write_csv_dataclass(warnings_path, warnings)


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Discover and profile NEUROSYNC raw data modalities."
    )
    parser.add_argument(
        "--sessions",
        type=Path,
        default=Path("sessions"),
        help="Path to the raw sessions directory.",
    )
    parser.add_argument(
        "--outputs",
        type=Path,
        default=Path("outputs"),
        help="Path to output directory.",
    )
    parser.add_argument(
        "--max-csv-sample-rows",
        type=int,
        default=5000,
        help="Maximum number of rows sampled per CSV-like file.",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="Disable SHA256 hashing. Useful if video files are very large.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    sessions_root: Path = args.sessions.resolve()
    outputs: Path = args.outputs.resolve()

    if not sessions_root.exists():
        print(f"ERROR: sessions directory does not exist: {sessions_root}", file=sys.stderr)
        return 2

    if not sessions_root.is_dir():
        print(f"ERROR: sessions path is not a directory: {sessions_root}", file=sys.stderr)
        return 2

    ensure_output_dirs(outputs)

    raw_rows, csv_profile_rows, warnings = discover_files(
        sessions_root=sessions_root,
        outputs=outputs,
        max_csv_sample_rows=args.max_csv_sample_rows,
        hash_files=not args.no_hash,
    )

    session_rows = build_session_stream_inventory(
        raw_rows=raw_rows,
        sessions_root=sessions_root,
    )

    missing_rows = build_missing_file_inventory(
        session_rows=session_rows,
        raw_rows=raw_rows,
        sessions_root=sessions_root,
    )

    summary = build_summary(
        raw_rows=raw_rows,
        csv_profile_rows=csv_profile_rows,
        session_rows=session_rows,
        missing_rows=missing_rows,
        sessions_root=sessions_root,
        outputs=outputs,
    )

    write_csv_dataclass(outputs / "inventory" / "raw_file_inventory.csv", raw_rows)
    write_csv_dataclass(outputs / "inventory" / "csv_profile_inventory.csv", csv_profile_rows)
    write_csv_dataclass(outputs / "inventory" / "session_stream_inventory.csv", session_rows)
    write_csv_dataclass(outputs / "inventory" / "missing_file_inventory.csv", missing_rows)
    append_or_write_warnings(outputs, warnings)

    summary_path = outputs / "inventory" / "discovery_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nNEUROSYNC raw discovery completed.")
    print(f"Sessions detected: {summary['n_sessions_detected']}")
    print(f"Files detected: {summary['n_files_detected']}")
    print(f"CSV-like files profiled: {summary['n_csv_like_files_profiled']}")
    print("\nCreated:")
    for _, path in summary["outputs_created"].items():
        print(f"  - {path}")

    print("\nNext step:")
    print("  Review these files before continuing:")
    print("  1. outputs/inventory/discovery_summary.json")
    print("  2. outputs/inventory/session_stream_inventory.csv")
    print("  3. outputs/inventory/csv_profile_inventory.csv")
    print("  4. outputs/inventory/missing_file_inventory.csv")
    print("  5. outputs/inventory/raw_file_inventory.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
