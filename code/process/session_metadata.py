#!/usr/bin/env python3
"""
NEUROSYNC processing step session_metadata: metadata validation and session matrix

Purpose
-------
Build a validated session-level metadata matrix from the actual discovered
NEUROSYNC folder structure.

This script does not assume that `session_metadata.csv` exists. It supports the
following per-session metadata inputs:

    metadata/modality_inventory.csv
    metadata/session_manifest.json
    metadata/timeline_anchors.csv

This script uses:
1. session folder names
2. modality_inventory.csv
3. session_manifest.json, if parseable
4. optional raw discovery inventory from the raw_inventory step

Outputs
-------
1. outputs/matrices/metadata/session_metadata_matrix.csv
2. outputs/qc/metadata/metadata_qc_matrix.csv
3. outputs/validation/metadata_validation_report.json
4. outputs/figures_svg/metadata/fig_metadata_session_balance.svg
5. outputs/report_fragments/metadata_fragment.html
6. appends to outputs/logs/warnings.csv
7. updates outputs/logs/pipeline_run_manifest.json

Example
-------
Usually run as a pipeline step: python code/run_pipeline.py --step session_metadata
Direct call (here `outputs` is a working folder):
python code/process/session_metadata.py --sessions data/dataset/sessions --outputs outputs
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

import pandas as pd


SESSION_PATTERN = re.compile(
    r"^(?P<participant_id>P\d{1,3})_(?P<light_condition>red|blue)_(?P<time_cluster>t[1-4])$",
    flags=re.IGNORECASE,
)

VALID_LIGHT_CONDITIONS = {"red", "blue"}
VALID_TIME_CLUSTERS = {"t1", "t2", "t3", "t4"}
VALID_QC_FLAGS = {
    "pass",
    "warning",
    "corrected",
    "low_confidence",
    "exclude_from_specific_analysis",
    "fail",
}


EXPECTED_MODALITIES = [
    "acc",
    "bvp",
    "eda",
    "temp",
    "eeg",
    "video",
    "survey_baseline",
    "survey_post_task1",
    "survey_post_task2",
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
class SessionMetadataRow:
    session_id: str
    participant_id: str
    light_condition: str
    time_cluster: str
    session_folder: str

    metadata_source: str
    modality_inventory_path: str | None
    session_manifest_path: str | None

    has_modality_inventory: bool
    has_session_manifest: bool

    n_modalities_listed: int
    n_modalities_present: int

    has_acc: bool
    has_bvp: bool
    has_eda: bool
    has_temp: bool
    has_eeg: bool
    has_video: bool
    has_survey_baseline: bool
    has_survey_post_task1: bool
    has_survey_post_task2: bool

    manifest_keys_json: str | None
    manifest_json_parse_status: str

    qc_flag: str
    qc_reason: str


@dataclass
class MetadataQCRow:
    session_id: str
    participant_id: str | None
    light_condition: str | None
    time_cluster: str | None

    valid_session_id_pattern: bool
    valid_light_condition: bool
    valid_time_cluster: bool

    has_modality_inventory: bool
    has_session_manifest: bool
    modality_inventory_readable: bool
    session_manifest_readable: bool

    missing_expected_modalities: str
    n_missing_expected_modalities: int

    duplicate_session_id: bool
    duplicate_participant_id: bool

    qc_flag: str
    qc_reason: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    required = [
        "matrices/metadata",
        "qc/metadata",
        "validation",
        "figures_svg/metadata",
        "report_fragments",
        "logs",
    ]
    for sub in required:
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

    with path.open("a", newline="", encoding="utf-8") as f:
        fieldnames = list(asdict(WarningRow("", "", "", None, None, "")).keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not existing:
            writer.writeheader()

        for row in warnings:
            writer.writerow(asdict(row))


def parse_session_id(session_folder_name: str) -> dict[str, str] | None:
    match = SESSION_PATTERN.match(session_folder_name)
    if not match:
        return None

    return {
        "session_id": session_folder_name,
        "participant_id": match.group("participant_id").upper(),
        "light_condition": match.group("light_condition").lower(),
        "time_cluster": match.group("time_cluster").lower(),
    }


def read_modality_inventory(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    if not path.exists():
        return None, "missing"

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return None, f"read_error: {repr(exc)}"

    required = {"session_id", "participant_id", "light_condition", "modality", "present"}
    missing = required.difference(df.columns)

    if missing:
        return df, f"schema_warning_missing_columns: {sorted(missing)}"

    return df, "readable"


def read_json_manifest(path: Path) -> tuple[dict[str, Any] | None, str]:
    if not path.exists():
        return None, "missing"

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None, "parse_error: manifest is not a JSON object"
        return data, "readable"
    except Exception as exc:
        return None, f"parse_error: {repr(exc)}"


def normalize_modality_name(value: Any) -> str:
    text = str(value).strip().lower()
    text = text.replace("-", "_").replace(" ", "_")

    aliases = {
        "baseline": "survey_baseline",
        "post_task_1": "survey_post_task1",
        "posttask1": "survey_post_task1",
        "post_task1": "survey_post_task1",
        "post_task_2": "survey_post_task2",
        "posttask2": "survey_post_task2",
        "post_task2": "survey_post_task2",
        "survey1": "survey_baseline",
        "survey2": "survey_post_task1",
        "survey3": "survey_post_task2",
        "acc.csv": "acc",
        "bvp.csv": "bvp",
        "eda.csv": "eda",
        "temp.csv": "temp",
        "eeg.csv": "eeg",
        "session_video.mkv": "video",
    }

    return aliases.get(text, text)


def present_bool(value: Any) -> bool:
    if pd.isna(value):
        return False

    if isinstance(value, bool):
        return value

    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "present", "available"}


def extract_modality_presence(df: pd.DataFrame | None) -> dict[str, bool]:
    presence = {m: False for m in EXPECTED_MODALITIES}

    if df is None or "modality" not in df.columns:
        return presence

    present_col = "present" if "present" in df.columns else None

    for _, row in df.iterrows():
        modality = normalize_modality_name(row.get("modality", ""))
        is_present = True if present_col is None else present_bool(row.get(present_col))

        if modality in presence:
            presence[modality] = bool(is_present)

    return presence


def infer_metadata_from_modality_inventory(
    df: pd.DataFrame | None,
) -> dict[str, str | None]:
    result = {
        "session_id": None,
        "participant_id": None,
        "light_condition": None,
    }

    if df is None or df.empty:
        return result

    for col in result:
        if col in df.columns:
            values = df[col].dropna().astype(str).str.strip().unique().tolist()
            if len(values) == 1:
                result[col] = values[0]

    return result


def choose_metadata_value(
    key: str,
    folder_value: str | None,
    inventory_value: str | None,
    warnings: list[WarningRow],
    session_id: str,
    inventory_path: Path,
) -> str | None:
    """
    Folder name is used as the stable source because it defines the session path.
    Inventory is used for cross-checking.
    """
    if folder_value and inventory_value:
        folder_norm = folder_value.strip().lower()
        inventory_norm = inventory_value.strip().lower()

        if key == "participant_id":
            folder_norm = folder_value.strip().upper()
            inventory_norm = inventory_value.strip().upper()

        if folder_norm != inventory_norm:
            warnings.append(
                WarningRow(
                    timestamp_utc=utc_now_iso(),
                    level="warning",
                    category="metadata_mismatch",
                    session_id=session_id,
                    file_path=str(inventory_path),
                    message=(
                        f"Mismatch for {key}: folder-derived={folder_value}, "
                        f"inventory-derived={inventory_value}. Using folder-derived value."
                    ),
                )
            )

    return folder_value or inventory_value


def qc_from_conditions(
    valid_session_id_pattern: bool,
    valid_light_condition: bool,
    valid_time_cluster: bool,
    has_modality_inventory: bool,
    modality_inventory_readable: bool,
    n_missing_expected_modalities: int,
    duplicate_session_id: bool,
) -> tuple[str, str]:
    reasons = []

    if not valid_session_id_pattern:
        reasons.append("invalid_session_id_pattern")
    if not valid_light_condition:
        reasons.append("invalid_light_condition")
    if not valid_time_cluster:
        reasons.append("invalid_time_cluster")
    if not has_modality_inventory:
        reasons.append("missing_modality_inventory")
    if has_modality_inventory and not modality_inventory_readable:
        reasons.append("unreadable_or_schema_warning_modality_inventory")
    if duplicate_session_id:
        reasons.append("duplicate_session_id")
    if n_missing_expected_modalities > 0:
        reasons.append("missing_expected_modalities")

    if any(
        r in reasons
        for r in [
            "invalid_session_id_pattern",
            "invalid_light_condition",
            "invalid_time_cluster",
            "missing_modality_inventory",
            "duplicate_session_id",
        ]
    ):
        return "fail", ";".join(reasons)

    if reasons:
        return "warning", ";".join(reasons)

    return "pass", "metadata_valid"


def discover_session_folders(sessions_root: Path) -> list[Path]:
    return sorted(
        [
            p for p in sessions_root.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        ],
        key=lambda p: p.name,
    )


def build_metadata(
    sessions_root: Path,
    expected_sessions: int | None,
) -> tuple[list[SessionMetadataRow], list[MetadataQCRow], list[WarningRow], dict[str, Any]]:
    warnings: list[WarningRow] = []
    metadata_rows: list[SessionMetadataRow] = []
    qc_rows: list[MetadataQCRow] = []

    session_folders = discover_session_folders(sessions_root)
    session_ids_seen: list[str] = []
    participant_ids_seen: list[str] = []

    intermediate: list[dict[str, Any]] = []

    for folder in session_folders:
        folder_name = folder.name
        parsed = parse_session_id(folder_name)

        valid_session_id_pattern = parsed is not None

        if parsed is None:
            session_id = folder_name
            folder_participant_id = None
            folder_light_condition = None
            folder_time_cluster = None

            warnings.append(
                WarningRow(
                    timestamp_utc=utc_now_iso(),
                    level="error",
                    category="invalid_session_folder_name",
                    session_id=folder_name,
                    file_path=str(folder),
                    message=(
                        "Session folder does not match expected pattern "
                        "Pxx_red_t1 / Pxx_blue_t4."
                    ),
                )
            )
        else:
            session_id = parsed["session_id"]
            folder_participant_id = parsed["participant_id"]
            folder_light_condition = parsed["light_condition"]
            folder_time_cluster = parsed["time_cluster"]

        modality_inventory_path = folder / "metadata" / "modality_inventory.csv"
        session_manifest_path = folder / "metadata" / "session_manifest.json"

        modality_df, modality_status = read_modality_inventory(modality_inventory_path)
        manifest_json, manifest_status = read_json_manifest(session_manifest_path)

        has_modality_inventory = modality_inventory_path.exists()
        has_session_manifest = session_manifest_path.exists()
        modality_inventory_readable = modality_status == "readable"
        session_manifest_readable = manifest_status == "readable"

        if has_modality_inventory and not modality_inventory_readable:
            warnings.append(
                WarningRow(
                    timestamp_utc=utc_now_iso(),
                    level="warning",
                    category="modality_inventory_schema_or_read_warning",
                    session_id=session_id,
                    file_path=str(modality_inventory_path),
                    message=str(modality_status),
                )
            )

        if has_session_manifest and not session_manifest_readable:
            warnings.append(
                WarningRow(
                    timestamp_utc=utc_now_iso(),
                    level="warning",
                    category="session_manifest_parse_warning",
                    session_id=session_id,
                    file_path=str(session_manifest_path),
                    message=str(manifest_status),
                )
            )

        inventory_meta = infer_metadata_from_modality_inventory(modality_df)

        participant_id = choose_metadata_value(
            key="participant_id",
            folder_value=folder_participant_id,
            inventory_value=inventory_meta["participant_id"],
            warnings=warnings,
            session_id=session_id,
            inventory_path=modality_inventory_path,
        )

        light_condition = choose_metadata_value(
            key="light_condition",
            folder_value=folder_light_condition,
            inventory_value=inventory_meta["light_condition"],
            warnings=warnings,
            session_id=session_id,
            inventory_path=modality_inventory_path,
        )

        time_cluster = folder_time_cluster

        if participant_id is not None:
            participant_id = participant_id.strip().upper()
        if light_condition is not None:
            light_condition = light_condition.strip().lower()
        if time_cluster is not None:
            time_cluster = time_cluster.strip().lower()

        modality_presence = extract_modality_presence(modality_df)

        n_modalities_listed = 0
        n_modalities_present = 0

        if modality_df is not None and "modality" in modality_df.columns:
            n_modalities_listed = int(len(modality_df))
            if "present" in modality_df.columns:
                n_modalities_present = int(modality_df["present"].map(present_bool).sum())
            else:
                n_modalities_present = n_modalities_listed

        missing_expected = [
            m for m in EXPECTED_MODALITIES
            if not modality_presence.get(m, False)
        ]

        manifest_keys = sorted(manifest_json.keys()) if manifest_json else None

        intermediate.append(
            {
                "session_id": session_id,
                "participant_id": participant_id,
                "light_condition": light_condition,
                "time_cluster": time_cluster,
                "session_folder": str(folder),
                "metadata_source": "folder_name+modality_inventory+session_manifest",
                "modality_inventory_path": str(modality_inventory_path) if has_modality_inventory else None,
                "session_manifest_path": str(session_manifest_path) if has_session_manifest else None,
                "has_modality_inventory": has_modality_inventory,
                "has_session_manifest": has_session_manifest,
                "modality_inventory_readable": modality_inventory_readable,
                "session_manifest_readable": session_manifest_readable,
                "n_modalities_listed": n_modalities_listed,
                "n_modalities_present": n_modalities_present,
                "modality_presence": modality_presence,
                "missing_expected_modalities": missing_expected,
                "manifest_keys_json": json.dumps(manifest_keys, ensure_ascii=False) if manifest_keys else None,
                "manifest_json_parse_status": manifest_status,
                "valid_session_id_pattern": valid_session_id_pattern,
                "valid_light_condition": light_condition in VALID_LIGHT_CONDITIONS if light_condition else False,
                "valid_time_cluster": time_cluster in VALID_TIME_CLUSTERS if time_cluster else False,
            }
        )

        session_ids_seen.append(session_id)
        if participant_id:
            participant_ids_seen.append(participant_id)

    duplicate_session_ids = {
        sid for sid in session_ids_seen
        if session_ids_seen.count(sid) > 1
    }

    duplicate_participant_ids = {
        pid for pid in participant_ids_seen
        if participant_ids_seen.count(pid) > 1
    }

    for item in intermediate:
        session_id = item["session_id"]
        participant_id = item["participant_id"]
        light_condition = item["light_condition"]
        time_cluster = item["time_cluster"]

        duplicate_session_id = session_id in duplicate_session_ids
        duplicate_participant_id = participant_id in duplicate_participant_ids if participant_id else False

        missing_expected = item["missing_expected_modalities"]
        n_missing_expected = len(missing_expected)

        qc_flag, qc_reason = qc_from_conditions(
            valid_session_id_pattern=item["valid_session_id_pattern"],
            valid_light_condition=item["valid_light_condition"],
            valid_time_cluster=item["valid_time_cluster"],
            has_modality_inventory=item["has_modality_inventory"],
            modality_inventory_readable=item["modality_inventory_readable"],
            n_missing_expected_modalities=n_missing_expected,
            duplicate_session_id=duplicate_session_id,
        )

        modality_presence = item["modality_presence"]

        metadata_rows.append(
            SessionMetadataRow(
                session_id=session_id,
                participant_id=participant_id or "",
                light_condition=light_condition or "",
                time_cluster=time_cluster or "",
                session_folder=item["session_folder"],

                metadata_source=item["metadata_source"],
                modality_inventory_path=item["modality_inventory_path"],
                session_manifest_path=item["session_manifest_path"],

                has_modality_inventory=item["has_modality_inventory"],
                has_session_manifest=item["has_session_manifest"],

                n_modalities_listed=item["n_modalities_listed"],
                n_modalities_present=item["n_modalities_present"],

                has_acc=modality_presence["acc"],
                has_bvp=modality_presence["bvp"],
                has_eda=modality_presence["eda"],
                has_temp=modality_presence["temp"],
                has_eeg=modality_presence["eeg"],
                has_video=modality_presence["video"],
                has_survey_baseline=modality_presence["survey_baseline"],
                has_survey_post_task1=modality_presence["survey_post_task1"],
                has_survey_post_task2=modality_presence["survey_post_task2"],

                manifest_keys_json=item["manifest_keys_json"],
                manifest_json_parse_status=item["manifest_json_parse_status"],

                qc_flag=qc_flag,
                qc_reason=qc_reason,
            )
        )

        qc_rows.append(
            MetadataQCRow(
                session_id=session_id,
                participant_id=participant_id,
                light_condition=light_condition,
                time_cluster=time_cluster,

                valid_session_id_pattern=item["valid_session_id_pattern"],
                valid_light_condition=item["valid_light_condition"],
                valid_time_cluster=item["valid_time_cluster"],

                has_modality_inventory=item["has_modality_inventory"],
                has_session_manifest=item["has_session_manifest"],
                modality_inventory_readable=item["modality_inventory_readable"],
                session_manifest_readable=item["session_manifest_readable"],

                missing_expected_modalities=";".join(missing_expected),
                n_missing_expected_modalities=n_missing_expected,

                duplicate_session_id=duplicate_session_id,
                duplicate_participant_id=duplicate_participant_id,

                qc_flag=qc_flag,
                qc_reason=qc_reason,
            )
        )

    validation_errors = []
    validation_warnings = []

    if expected_sessions is not None and len(metadata_rows) != expected_sessions:
        validation_errors.append(
            f"Expected {expected_sessions} sessions, found {len(metadata_rows)}."
        )

    if any(row.qc_flag == "fail" for row in metadata_rows):
        validation_errors.append("One or more metadata rows failed QC.")

    if any(row.qc_flag == "warning" for row in metadata_rows):
        validation_warnings.append("One or more metadata rows has warning-level QC.")

    balance = {}
    if metadata_rows:
        df = pd.DataFrame([asdict(row) for row in metadata_rows])
        balance = {
            "light_condition_counts": df["light_condition"].value_counts(dropna=False).to_dict(),
            "time_cluster_counts": df["time_cluster"].value_counts(dropna=False).to_dict(),
            "light_condition_by_time_cluster": (
                df.groupby(["light_condition", "time_cluster"])
                .size()
                .reset_index(name="n")
                .to_dict(orient="records")
            ),
            "stream_presence_counts": {
                "acc": int(df["has_acc"].sum()),
                "bvp": int(df["has_bvp"].sum()),
                "eda": int(df["has_eda"].sum()),
                "temp": int(df["has_temp"].sum()),
                "eeg": int(df["has_eeg"].sum()),
                "video": int(df["has_video"].sum()),
                "survey_baseline": int(df["has_survey_baseline"].sum()),
                "survey_post_task1": int(df["has_survey_post_task1"].sum()),
                "survey_post_task2": int(df["has_survey_post_task2"].sum()),
            },
        }

    validation_report = {
        "script": "code/process/session_metadata.py",
        "run_timestamp_utc": utc_now_iso(),
        "sessions_root": str(sessions_root),
        "expected_sessions": expected_sessions,
        "n_sessions_found": len(metadata_rows),
        "n_qc_pass": sum(row.qc_flag == "pass" for row in metadata_rows),
        "n_qc_warning": sum(row.qc_flag == "warning" for row in metadata_rows),
        "n_qc_fail": sum(row.qc_flag == "fail" for row in metadata_rows),
        "validation_passed": len(validation_errors) == 0,
        "validation_errors": validation_errors,
        "validation_warnings": validation_warnings,
        "balance": balance,
    }

    return metadata_rows, qc_rows, warnings, validation_report


def create_balance_figure(metadata_rows: list[SessionMetadataRow], output_path: Path) -> None:
    """
    Saves a manuscript-ready SVG session balance figure.
    """
    import matplotlib.pyplot as plt

    df = pd.DataFrame([asdict(row) for row in metadata_rows])

    if df.empty:
        return

    counts = (
        df.groupby(["light_condition", "time_cluster"])
        .size()
        .reset_index(name="n")
        .sort_values(["light_condition", "time_cluster"])
    )

    counts["group"] = counts["light_condition"] + "_" + counts["time_cluster"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(counts["group"], counts["n"])

    ax.set_title("NEUROSYNC Metadata: Session Balance by Light Condition and Time Cluster")
    ax.set_xlabel("Condition × time cluster")
    ax.set_ylabel("Number of sessions")
    ax.tick_params(axis="x", rotation=45)

    for i, n in enumerate(counts["n"]):
        ax.text(i, n + 0.05, str(n), ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="svg")
    plt.close(fig)


def create_metadata_fragment(
    metadata_rows: list[SessionMetadataRow],
    validation_report: dict[str, Any],
    output_path: Path,
) -> None:
    df = pd.DataFrame([asdict(row) for row in metadata_rows])

    if df.empty:
        html_table = "<p>No metadata rows generated.</p>"
    else:
        summary_cols = [
            "session_id",
            "participant_id",
            "light_condition",
            "time_cluster",
            "has_acc",
            "has_bvp",
            "has_eda",
            "has_temp",
            "has_eeg",
            "has_video",
            "qc_flag",
            "qc_reason",
        ]
        html_table = df[summary_cols].to_html(index=False, escape=True)

    status = "PASS" if validation_report["validation_passed"] else "FAIL"

    html = f"""
<section id="metadata">
  <h2>Metadata Validation</h2>
  <p><strong>Validation status:</strong> {status}</p>
  <p><strong>Sessions found:</strong> {validation_report["n_sessions_found"]}</p>
  <p><strong>QC pass:</strong> {validation_report["n_qc_pass"]}</p>
  <p><strong>QC warning:</strong> {validation_report["n_qc_warning"]}</p>
  <p><strong>QC fail:</strong> {validation_report["n_qc_fail"]}</p>

  <h3>Metadata Session Matrix Preview</h3>
  {html_table}
</section>
""".strip()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")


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
            "script": "code/process/session_metadata.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": validation_report["validation_passed"],
            "outputs": {
                "session_metadata_matrix": "outputs/matrices/metadata/session_metadata_matrix.csv",
                "metadata_qc_matrix": "outputs/qc/metadata/metadata_qc_matrix.csv",
                "metadata_validation_report": "outputs/validation/metadata_validation_report.json",
                "metadata_balance_figure": "outputs/figures_svg/metadata/fig_metadata_session_balance.svg",
                "metadata_report_fragment": "outputs/report_fragments/metadata_fragment.html",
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
        description="Build and validate NEUROSYNC session metadata matrix."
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
        "--expected-sessions",
        type=int,
        default=40,
        help="Expected number of NEUROSYNC sessions.",
    )
    parser.add_argument(
        "--allow-validation-warning-exit-zero",
        action="store_true",
        help="Keep exit code zero when validation passes but warning rows exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    sessions_root = args.sessions.resolve()
    outputs = args.outputs.resolve()

    if not sessions_root.exists():
        print(f"ERROR: sessions directory does not exist: {sessions_root}", file=sys.stderr)
        return 2

    if not sessions_root.is_dir():
        print(f"ERROR: sessions path is not a directory: {sessions_root}", file=sys.stderr)
        return 2

    ensure_dirs(outputs)

    metadata_rows, qc_rows, warnings, validation_report = build_metadata(
        sessions_root=sessions_root,
        expected_sessions=args.expected_sessions,
    )

    session_matrix_path = outputs / "matrices" / "metadata" / "session_metadata_matrix.csv"
    qc_matrix_path = outputs / "qc" / "metadata" / "metadata_qc_matrix.csv"
    validation_path = outputs / "validation" / "metadata_validation_report.json"
    figure_path = outputs / "figures_svg" / "metadata" / "fig_metadata_session_balance.svg"
    fragment_path = outputs / "report_fragments" / "metadata_fragment.html"

    write_csv_dataclass(session_matrix_path, metadata_rows)
    write_csv_dataclass(qc_matrix_path, qc_rows)

    validation_path.write_text(
        json.dumps(validation_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    create_balance_figure(metadata_rows, figure_path)
    create_metadata_fragment(metadata_rows, validation_report, fragment_path)
    append_warnings(outputs, warnings)
    update_manifest(outputs, validation_report)

    print("\nNEUROSYNC metadata validation completed.")
    print(f"Sessions found: {validation_report['n_sessions_found']}")
    print(f"QC pass: {validation_report['n_qc_pass']}")
    print(f"QC warning: {validation_report['n_qc_warning']}")
    print(f"QC fail: {validation_report['n_qc_fail']}")
    print(f"Validation passed: {validation_report['validation_passed']}")

    print("\nCreated:")
    print(f"  - {session_matrix_path}")
    print(f"  - {qc_matrix_path}")
    print(f"  - {validation_path}")
    print(f"  - {figure_path}")
    print(f"  - {fragment_path}")

    if not validation_report["validation_passed"]:
        print("\nValidation errors:")
        for err in validation_report["validation_errors"]:
            print(f"  - {err}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
