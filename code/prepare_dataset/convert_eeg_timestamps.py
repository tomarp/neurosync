#!/usr/bin/env python3
"""
Convert dataset session EEG Timestamp columns from Unix seconds to local time.

The conversion is done in place with a temporary file per CSV. Timestamp values
are written as ISO 8601 strings with microseconds and timezone offset.
"""

from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sessions-dir",
        type=Path,
        default=Path("dataset/sessions"),
        help="Dataset sessions directory. Default: dataset/sessions",
    )
    parser.add_argument(
        "--timezone",
        default="Europe/Berlin",
        help="IANA local timezone. Default: Europe/Berlin",
    )
    parser.add_argument(
        "--timestamp-column",
        default="Timestamp",
        help="Timestamp column name. Default: Timestamp",
    )
    return parser.parse_args()


def is_unix_seconds(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def unix_to_local_iso(value: str, timezone: ZoneInfo) -> str:
    timestamp = float(value)
    return datetime.fromtimestamp(timestamp, tz=timezone).isoformat(timespec="microseconds")


def convert_file(path: Path, timezone: ZoneInfo, timestamp_column: str) -> tuple[int, int, str, str]:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    converted = 0
    skipped = 0
    first_converted = ""
    last_converted = ""

    with path.open(newline="") as src, tmp_path.open("w", newline="") as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst)
        header = next(reader, None)
        if header is None:
            os.replace(tmp_path, path)
            return converted, skipped, first_converted, last_converted
        writer.writerow(header)

        try:
            timestamp_index = header.index(timestamp_column)
        except ValueError as exc:
            tmp_path.unlink(missing_ok=True)
            raise ValueError(f"{path} has no {timestamp_column!r} column") from exc

        for row in reader:
            if len(row) <= timestamp_index or not is_unix_seconds(row[timestamp_index]):
                skipped += 1
                writer.writerow(row)
                continue
            row[timestamp_index] = unix_to_local_iso(row[timestamp_index], timezone)
            if not first_converted:
                first_converted = row[timestamp_index]
            last_converted = row[timestamp_index]
            converted += 1
            writer.writerow(row)

    os.replace(tmp_path, path)
    return converted, skipped, first_converted, last_converted


def main() -> int:
    args = parse_args()
    timezone = ZoneInfo(args.timezone)
    eeg_files = sorted(args.sessions_dir.glob("*/physiology/eeg.csv"))
    if not eeg_files:
        raise SystemExit(f"No session EEG files found under {args.sessions_dir}")

    total_converted = 0
    total_skipped = 0
    for index, path in enumerate(eeg_files, start=1):
        converted, skipped, first_ts, last_ts = convert_file(path, timezone, args.timestamp_column)
        total_converted += converted
        total_skipped += skipped
        print(
            f"[{index:02d}/{len(eeg_files):02d}] {path}: converted={converted:,} "
            f"skipped={skipped:,} first={first_ts} last={last_ts}",
            flush=True,
        )

    print(
        f"Converted {total_converted:,} EEG timestamps across {len(eeg_files)} files "
        f"to {args.timezone}; skipped {total_skipped:,} rows.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
