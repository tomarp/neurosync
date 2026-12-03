#!/usr/bin/env python3
"""Verify the curated NEUROSYNC session dataset against the raw build stages.

The script that originally assembled `dataset/sessions` from the raw stages
was not preserved. This check establishes, file by file, that the dataset is
what that step should have produced:

- physiology (acc, bvp, eda, temp): byte-identical to the arranged
  per-participant CSVs;
- EEG: the de-duplicated Muse EEG, with the same rows and channel values and
  timestamps converted from Unix seconds to Europe/Rome local time;
- surveys: the participant's row in each arranged survey table, without the
  participant column (raw IDs S01..S40 correspond to P01..P40);
- video: single-segment sessions byte-identical to the raw segment;
  multi-segment sessions with a duration equal to the sum of their segments;
- session start: equal to the first survey timestamp in the raw session list.

A survey whose answers are identical but whose timestamp was set to the
session start is reported as "corrected". This applies to P03 and P05, who
filled in the pre-experiment survey after the session; the experiment log
records the adjustment.

Usage:

    python verify_dataset_against_raw.py --raw 3_data/raw --dataset 3_data/dataset \
        --report-dir 3_data/provenance
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

LOCAL_TZ = ZoneInfo("Europe/Rome")
PHYSIOLOGY = ["acc", "bvp", "eda", "temp"]
SURVEY_STAGES = ["survey_pre_experiment", "survey_post_task1", "survey_post_task2"]
VIDEO_DURATION_TOLERANCE_SEC = 2.0


@dataclass
class Check:
    session_id: str
    item: str
    status: str  # pass | corrected | fail | absent
    detail: str


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def find_one(folder: Path, pattern: str) -> Path | None:
    hits = sorted(folder.glob(pattern))
    return hits[0] if hits else None


def check_physiology(sid: str, pid: str, ds: Path, arranged: Path) -> list[Check]:
    out = []
    for mod in PHYSIOLOGY:
        d = ds / "physiology" / f"{mod}.csv"
        r = find_one(arranged / pid, f"{pid}*_{mod}.csv")
        if not d.exists() and r is None:
            out.append(Check(sid, f"physiology/{mod}", "absent", "absent in dataset and raw"))
        elif not d.exists() or r is None:
            out.append(Check(sid, f"physiology/{mod}", "fail", f"dataset={d.exists()} raw={r is not None}"))
        else:
            same = d.stat().st_size == r.stat().st_size and sha256(d) == sha256(r)
            out.append(Check(sid, f"physiology/{mod}", "pass" if same else "fail",
                             f"byte-identical to {r.relative_to(arranged.parent)}" if same else "content differs"))
    return out


def check_eeg(sid: str, pid: str, ds: Path, eeg_clean: Path) -> Check:
    d = ds / "physiology" / "eeg.csv"
    r = find_one(eeg_clean, f"{pid}*_eeg_data_clean.csv")
    if not d.exists() and r is None:
        return Check(sid, "physiology/eeg", "absent", "absent in dataset and raw")
    if not d.exists() or r is None:
        return Check(sid, "physiology/eeg", "fail", f"dataset={d.exists()} raw={r is not None}")
    a = pd.read_csv(d)
    b = pd.read_csv(r)
    if len(a) != len(b) or list(a.columns) != list(b.columns):
        return Check(sid, "physiology/eeg", "fail", f"rows {len(a)} vs {len(b)}; columns {list(a.columns)} vs {list(b.columns)}")
    channels = [c for c in a.columns if c != "Timestamp"]
    if not np.allclose(a[channels].to_numpy(float), b[channels].to_numpy(float), rtol=0, atol=0, equal_nan=True):
        return Check(sid, "physiology/eeg", "fail", "channel values differ")
    local = pd.to_datetime(a["Timestamp"], format="ISO8601", utc=True)
    epoch = (local - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    max_dt = float(np.nanmax(np.abs(epoch - b["Timestamp"].to_numpy(float))))
    offsets = {str(t.utcoffset()) for t in pd.to_datetime(a["Timestamp"].iloc[[0, -1]], format="ISO8601")}
    ok = max_dt < 1e-5
    return Check(sid, "physiology/eeg", "pass" if ok else "fail",
                 f"{len(a)} rows equal to {r.name}; timestamps = Unix seconds in local time "
                 f"(max |difference| {max_dt:.1e} s, UTC offsets {sorted(offsets)})")


def check_surveys(sid: str, pid: str, ds: Path, arranged_surveys: Path, session_start: pd.Timestamp) -> list[Check]:
    out = []
    raw_id = "S" + pid[1:]
    for stage in SURVEY_STAGES:
        d = ds / "surveys" / f"{stage}.csv"
        r = arranged_surveys / f"{stage}.csv"
        if not d.exists():
            out.append(Check(sid, f"surveys/{stage}", "absent", "no dataset file"))
            continue
        a = pd.read_csv(d, dtype=str, keep_default_na=False)
        t = pd.read_csv(r, dtype=str, keep_default_na=False)
        rows = t[t["participant_id"].isin([raw_id, pid])].drop(columns=["participant_id"]).reset_index(drop=True)
        same = list(a.columns) == list(rows.columns) and a.equals(rows)
        if same:
            out.append(Check(sid, f"surveys/{stage}", "pass", f"equals the participant's row of {r.name}"))
            continue
        if a.shape == rows.shape and list(a.columns) == list(rows.columns):
            differing = [c for c in a.columns if not a[c].equals(rows[c])]
            if differing == ["timestamp"]:
                ds_time = pd.to_datetime(a["timestamp"].iloc[0], format="%m/%d/%Y %H:%M:%S").tz_localize(LOCAL_TZ)
                if ds_time == session_start:
                    out.append(Check(sid, f"surveys/{stage}", "corrected",
                                     f"answers identical; timestamp {rows['timestamp'].iloc[0]} set to session start {a['timestamp'].iloc[0]}"))
                    continue
            out.append(Check(sid, f"surveys/{stage}", "fail", f"columns differ: {differing}"))
        else:
            out.append(Check(sid, f"surveys/{stage}", "fail", f"dataset {a.shape} vs raw rows {rows.shape}"))
    return out


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    return float(out.stdout.strip())


def check_video(sid: str, ds: Path, videos: Path, segments: list[str]) -> Check:
    d = ds / "video" / "session_video.mkv"
    if not d.exists():
        return Check(sid, "video", "absent", "no session video")
    seg_paths = [videos / s for s in segments]
    missing = [s for s, p in zip(segments, seg_paths) if not p.exists()]
    if missing:
        return Check(sid, "video", "fail", f"raw segments missing: {missing}")
    if len(seg_paths) == 1:
        same = d.stat().st_size == seg_paths[0].stat().st_size and sha256(d) == sha256(seg_paths[0])
        return Check(sid, "video", "pass" if same else "fail",
                     f"byte-identical to {segments[0]}" if same else "differs from its single segment")
    total = sum(duration(p) for p in seg_paths)
    merged = duration(d)
    ok = abs(merged - total) <= VIDEO_DURATION_TOLERANCE_SEC
    return Check(sid, "video", "pass" if ok else "fail",
                 f"merged {len(segments)} segments: {merged:.1f} s vs sum {total:.1f} s")


def check_start(sid: str, pid: str, manifest: dict, datetimes: pd.DataFrame) -> Check:
    row = datetimes[datetimes["id"] == pid]
    if row.empty:
        return Check(sid, "session_start", "fail", "participant missing from raw datetime.csv")
    raw_start = pd.Timestamp(row["datetime_start"].iloc[0]).tz_convert(LOCAL_TZ)
    ds_start = pd.Timestamp(manifest["session_start_local"])
    ok = raw_start == ds_start
    return Check(sid, "session_start", "pass" if ok else "fail",
                 f"{ds_start.isoformat()} (raw {raw_start.isoformat()})")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, required=True, help="Raw data root (with 00_source_exports, 01_arranged_by_participant, 02_eeg_deduplicated).")
    p.add_argument("--dataset", type=Path, required=True, help="Curated dataset root (with sessions/ and metadata/).")
    p.add_argument("--report-dir", type=Path, required=True)
    p.add_argument("--skip-video-hash", action="store_true", help="Compare single-segment videos by size only.")
    args = p.parse_args()

    arranged = args.raw / "01_arranged_by_participant"
    eeg_clean = args.raw / "02_eeg_deduplicated" / "eeg_clean"
    datetimes = pd.read_csv(args.raw / "00_source_exports" / "datetime.csv")
    merges = pd.read_csv(args.dataset / "metadata" / "video_merge_manifest.csv")
    segments = {r.session_id: r.source_segments.split(";") for r in merges.itertuples()}

    checks: list[Check] = []
    sessions = sorted(d for d in (args.dataset / "sessions").iterdir() if d.is_dir())
    for ds in sessions:
        sid = ds.name
        manifest = json.loads((ds / "metadata" / "session_manifest.json").read_text())
        pid = manifest["participant_id"]
        print(f"checking {sid}", flush=True)
        checks += check_physiology(sid, pid, ds, arranged)
        checks.append(check_eeg(sid, pid, ds, eeg_clean))
        checks += check_surveys(sid, pid, ds, arranged / "surveys", pd.Timestamp(manifest["session_start_local"]))
        if args.skip_video_hash and len(segments.get(sid, [])) == 1:
            d, r = ds / "video" / "session_video.mkv", arranged / "videos" / segments[sid][0]
            same = d.exists() and r.exists() and d.stat().st_size == r.stat().st_size
            checks.append(Check(sid, "video", "pass" if same else "fail", "same size as its single segment (hash skipped)"))
        else:
            checks.append(check_video(sid, ds, arranged / "videos", segments.get(sid, [])))
        checks.append(check_start(sid, pid, manifest, datetimes))

    combined = args.dataset / "survey_pre_experiment.csv"
    same = sha256(combined) == sha256(arranged / "surveys" / "survey_pre_experiment.csv")
    checks.append(Check("(all)", "survey_pre_experiment.csv", "pass" if same else "fail",
                        "byte-identical to the arranged table" if same else "differs"))

    args.report_dir.mkdir(parents=True, exist_ok=True)
    with (args.report_dir / "dataset_verification_checks.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session_id", "item", "status", "detail"])
        for c in checks:
            w.writerow([c.session_id, c.item, c.status, c.detail])

    counts = pd.Series([c.status for c in checks]).value_counts().to_dict()
    by_item = pd.DataFrame([c.__dict__ for c in checks]).assign(item=lambda d: d["item"].str.split("/").str[0])
    table = by_item.groupby(["item", "status"]).size().unstack(fill_value=0)
    failures = [c for c in checks if c.status == "fail"]
    lines = [
        "# Dataset verification against raw stages",
        "",
        f"Run: {datetime.now(timezone.utc).replace(microsecond=0).isoformat()} with "
        f"`verify_dataset_against_raw.py`. Sessions checked: {len(sessions)}.",
        "",
        f"Result: {counts.get('pass', 0)} pass, {counts.get('corrected', 0)} documented corrections, {counts.get('fail', 0)} fail, "
        f"{counts.get('absent', 0)} absent in both dataset and raw.",
        "",
        table.to_markdown(),
        "",
        "Per-file details are in `dataset_verification_checks.csv`.",
    ]
    corrected = [c for c in checks if c.status == "corrected"]
    if corrected:
        lines += ["", "## Documented corrections", ""] + [f"- {c.session_id} {c.item}: {c.detail}" for c in corrected]
    if failures:
        lines += ["", "## Failures", ""] + [f"- {c.session_id} {c.item}: {c.detail}" for c in failures]
    (args.report_dir / "dataset_verification_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
