#!/usr/bin/env python3
"""
NEUROSYNC processing step multimodal_checks: independent validation of the integrated multimodal outputs

Purpose
-------
Validate the outputs of the multimodal step (code/integrate/multimodal.py) before any
statistical modelling, manuscript figures, or combined report generation.

This script does not recompute features and does not modify the integrated
matrices. It audits schema, row counts, merge safety, inclusion logic, QC flag
presence, stream availability, missingness, and condition balance.

Inputs
------
outputs/matrices/multimodal/multimodal_phase_features.csv
outputs/matrices/multimodal/multimodal_session_features.csv
outputs/matrices/multimodal/multimodal_feature_dictionary.csv
outputs/qc/multimodal/multimodal_phase_qc_matrix.csv
outputs/qc/multimodal/multimodal_session_qc_matrix.csv
outputs/qc/multimodal/multimodal_stream_availability.csv

Outputs
-------
outputs/validation/integrated_output_validation_report.json
outputs/qc/multimodal/integrated_output_validation_checks.csv
outputs/report_fragments/integrated_validation_fragment.html
outputs/figures_svg/multimodal/fig_integrated_missingness_by_stream.svg
outputs/figures_svg/multimodal/fig_integrated_inclusion_counts.svg

Recommended run
---------------
python pipeline/10_validate_integrated_outputs.py --outputs outputs
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

QC_PASS = "pass"
QC_WARNING = "warning"
QC_CORRECTED = "corrected"
QC_LOW_CONFIDENCE = "low_confidence"
QC_EXCLUDE = "exclude_from_specific_analysis"
QC_FAIL = "fail"

VALID_QC_FLAGS = {
    QC_PASS,
    QC_WARNING,
    QC_CORRECTED,
    QC_LOW_CONFIDENCE,
    QC_EXCLUDE,
    QC_FAIL,
}

ID_COLS = ["session_id", "participant_id", "light_condition", "time_cluster"]
PHASE_META_COLS = [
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
]
EXPECTED_PHASES = list(range(1, 9))


@dataclass
class CheckRow:
    check_id: str
    category: str
    severity: str
    passed: bool
    observed: str
    expected: str
    message: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for sub in ["validation", "qc/multimodal", "report_fragments", "figures_svg/multimodal", "logs"]:
        (outputs / sub).mkdir(parents=True, exist_ok=True)


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file does not exist: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required file is empty: {path}")
    return pd.read_csv(path)


def as_yes_no(value: bool) -> str:
    return "yes" if bool(value) else "no"


def add_check(
    checks: list[CheckRow],
    check_id: str,
    category: str,
    severity: str,
    passed: bool,
    observed: Any,
    expected: Any,
    message: str,
) -> None:
    checks.append(
        CheckRow(
            check_id=check_id,
            category=category,
            severity=severity,
            passed=bool(passed),
            observed=str(observed),
            expected=str(expected),
            message=message,
        )
    )


def normalize_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def normalize_qc_flag(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "null"}:
        return None
    aliases = {
        "ok": QC_PASS,
        "valid": QC_PASS,
        "passed": QC_PASS,
        "warn": QC_WARNING,
        "low": QC_LOW_CONFIDENCE,
        "low_conf": QC_LOW_CONFIDENCE,
        "exclude": QC_EXCLUDE,
        "excluded": QC_EXCLUDE,
        "excluded_from_specific_analysis": QC_EXCLUDE,
        "fail": QC_FAIL,
        "failed": QC_FAIL,
    }
    return aliases.get(text, text)


def find_columns_containing(df: pd.DataFrame, patterns: list[str]) -> list[str]:
    cols = []
    for c in df.columns:
        lc = c.lower()
        if any(p.lower() in lc for p in patterns):
            cols.append(c)
    return cols


def stream_feature_cols(df: pd.DataFrame, stream_prefix: str) -> list[str]:
    return [c for c in df.columns if c.startswith(stream_prefix)]


def qc_flag_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "qc_flag" in c.lower()]


def coverage_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if any(tok in c.lower() for tok in ["coverage", "valid_pct", "available_phase_pct", "parse_pct", "presence_pct"])]


def has_accidental_suffix_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if re.search(r"_(x|y)$", str(c))]


def expected_balance(series: pd.Series, expected: dict[str, int]) -> tuple[bool, dict[str, int]]:
    observed = series.astype(str).value_counts(dropna=False).to_dict()
    observed_clean = {str(k): int(v) for k, v in observed.items()}
    return observed_clean == expected, observed_clean


def compute_missingness_by_stream(phase: pd.DataFrame) -> pd.DataFrame:
    streams = {
        "empatica": "empatica_",
        "eeg": "eeg_",
        "video_behavior": "video_behavior_",
        "video_qc": "video_qc_",
        "survey": "survey_",
    }
    rows = []
    for stream, prefix in streams.items():
        cols = [c for c in phase.columns if c.startswith(prefix)]
        if not cols:
            rows.append({"stream": stream, "n_columns": 0, "non_missing_cell_pct": 0.0, "rows_with_any_feature_pct": 0.0})
            continue
        non_missing_cell_pct = float(phase[cols].notna().mean().mean() * 100)
        rows_with_any_feature_pct = float(phase[cols].notna().any(axis=1).mean() * 100)
        rows.append({
            "stream": stream,
            "n_columns": len(cols),
            "non_missing_cell_pct": round(non_missing_cell_pct, 6),
            "rows_with_any_feature_pct": round(rows_with_any_feature_pct, 6),
        })
    return pd.DataFrame(rows)


def create_figures(phase: pd.DataFrame, missingness: pd.DataFrame, outputs: Path) -> None:
    import matplotlib.pyplot as plt

    # Figure 1: missingness by stream.
    if not missingness.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(missingness["stream"], missingness["rows_with_any_feature_pct"])
        ax.set_title("Integrated Feature Presence by Stream")
        ax.set_xlabel("Stream")
        ax.set_ylabel("Rows with any stream feature (%)")
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(outputs / "figures_svg" / "multimodal" / "fig_integrated_missingness_by_stream.svg", format="svg")
        plt.close(fig)

    # Figure 2: inclusion counts.
    include_cols = [
        "analysis_include_core_phase",
        "analysis_include_multimodal_strict",
        "analysis_include_multimodal_relaxed",
    ]
    existing = [c for c in include_cols if c in phase.columns]
    if existing:
        counts = [int(normalize_bool_series(phase[c]).sum()) for c in existing]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(existing, counts)
        ax.set_title("Integrated Analysis Inclusion Counts")
        ax.set_xlabel("Inclusion rule")
        ax.set_ylabel("Phase rows")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(outputs / "figures_svg" / "multimodal" / "fig_integrated_inclusion_counts.svg", format="svg")
        plt.close(fig)


def create_report_fragment(report: dict[str, Any], checks_df: pd.DataFrame, missingness: pd.DataFrame, outputs: Path) -> None:
    status = "PASS" if report["validation_passed"] else "FAIL"
    failed = checks_df[~checks_df["passed"]].copy() if not checks_df.empty else pd.DataFrame()
    failed_html = "<p>No failed checks.</p>" if failed.empty else failed.to_html(index=False, escape=True)
    missing_html = missingness.to_html(index=False, escape=True) if not missingness.empty else "<p>No missingness table generated.</p>"

    html = f"""
<section id="integrated-output-validation">
  <h2>Integrated Output Validation</h2>
  <p><strong>Validation status:</strong> {status}</p>
  <p><strong>Phase rows:</strong> {report['n_multimodal_phase_rows']} / expected {report['expected_phase_rows']}</p>
  <p><strong>Session rows:</strong> {report['n_multimodal_session_rows']} / expected {report['expected_sessions']}</p>
  <p><strong>Core analysis phase rows:</strong> {report['n_core_analysis_phase_rows']}</p>
  <p><strong>Strict multimodal rows:</strong> {report['n_multimodal_strict_phase_rows']}</p>
  <p><strong>Relaxed multimodal rows:</strong> {report['n_multimodal_relaxed_phase_rows']}</p>
  <p><strong>Failed error checks:</strong> {report['n_failed_error_checks']}</p>
  <p><strong>Failed warning checks:</strong> {report['n_failed_warning_checks']}</p>

  <h3>Stream Missingness Summary</h3>
  {missing_html}

  <h3>Failed Checks</h3>
  {failed_html}
</section>
""".strip()
    path = outputs / "report_fragments" / "integrated_validation_fragment.html"
    path.write_text(html, encoding="utf-8")


def update_manifest(outputs: Path, report: dict[str, Any]) -> None:
    manifest_path = outputs / "logs" / "pipeline_run_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    except Exception:
        manifest = {}
    manifest.setdefault("project", "NEUROSYNC")
    manifest.setdefault("runs", [])
    manifest["runs"].append({
        "script": "10_validate_integrated_outputs.py",
        "run_timestamp_utc": utc_now_iso(),
        "validation_passed": report["validation_passed"],
        "outputs": {
            "integrated_output_validation_report": "outputs/validation/integrated_output_validation_report.json",
            "integrated_output_validation_checks": "outputs/qc/multimodal/integrated_output_validation_checks.csv",
            "integrated_validation_fragment": "outputs/report_fragments/integrated_validation_fragment.html",
        },
    })
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate NEUROSYNC integrated multimodal outputs.")
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--phase-features", type=Path, default=None)
    p.add_argument("--session-features", type=Path, default=None)
    p.add_argument("--feature-dictionary", type=Path, default=None)
    p.add_argument("--phase-qc", type=Path, default=None)
    p.add_argument("--session-qc", type=Path, default=None)
    p.add_argument("--stream-availability", type=Path, default=None)
    p.add_argument("--analysis-start-phase-order", type=int, default=3)
    p.add_argument("--expected-sessions", type=int, default=40)
    p.add_argument("--expected-phases", type=int, default=8)
    p.add_argument("--fail-on-warning-checks", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    outputs = args.outputs.resolve()
    ensure_dirs(outputs)

    phase_path = args.phase_features or outputs / "matrices" / "multimodal" / "multimodal_phase_features.csv"
    session_path = args.session_features or outputs / "matrices" / "multimodal" / "multimodal_session_features.csv"
    feature_dict_path = args.feature_dictionary or outputs / "matrices" / "multimodal" / "multimodal_feature_dictionary.csv"
    phase_qc_path = args.phase_qc or outputs / "qc" / "multimodal" / "multimodal_phase_qc_matrix.csv"
    session_qc_path = args.session_qc or outputs / "qc" / "multimodal" / "multimodal_session_qc_matrix.csv"
    availability_path = args.stream_availability or outputs / "qc" / "multimodal" / "multimodal_stream_availability.csv"

    checks: list[CheckRow] = []
    try:
        phase = read_required_csv(phase_path)
        session = read_required_csv(session_path)
        feature_dict = read_required_csv(feature_dict_path)
        phase_qc = read_required_csv(phase_qc_path)
        session_qc = read_required_csv(session_qc_path)
        availability = read_required_csv(availability_path)
    except Exception as exc:
        report = {
            "script": "10_validate_integrated_outputs.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": False,
            "fatal_error": str(exc),
        }
        report_path = outputs / "validation" / "integrated_output_validation_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    expected_phase_rows = args.expected_sessions * args.expected_phases
    expected_core_rows = args.expected_sessions * (args.expected_phases - args.analysis_start_phase_order + 1)

    # 1. Row counts.
    add_check(checks, "row_count_phase", "schema", "error", len(phase) == expected_phase_rows, len(phase), expected_phase_rows, "Multimodal phase matrix row count must equal sessions × 8 phases.")
    add_check(checks, "row_count_session", "schema", "error", len(session) == args.expected_sessions, len(session), args.expected_sessions, "Multimodal session matrix row count must equal expected sessions.")
    add_check(checks, "row_count_phase_qc", "schema", "error", len(phase_qc) == expected_phase_rows, len(phase_qc), expected_phase_rows, "Phase QC matrix should match phase matrix row count.")
    add_check(checks, "row_count_session_qc", "schema", "error", len(session_qc) == args.expected_sessions, len(session_qc), args.expected_sessions, "Session QC matrix should match session matrix row count.")
    add_check(checks, "row_count_stream_availability", "schema", "error", len(availability) == args.expected_sessions, len(availability), args.expected_sessions, "Stream availability table should have one row per session.")

    # 2. Required columns.
    missing_phase_cols = sorted(set(PHASE_META_COLS).difference(phase.columns))
    missing_session_cols = sorted(set(ID_COLS).difference(session.columns))
    add_check(checks, "required_phase_columns", "schema", "error", not missing_phase_cols, missing_phase_cols, "none", "Phase matrix must contain required identifier and timeline columns.")
    add_check(checks, "required_session_columns", "schema", "error", not missing_session_cols, missing_session_cols, "none", "Session matrix must contain required identifier columns.")

    # 3. Duplicate keys.
    phase_dups = int(phase.duplicated(["session_id", "phase_order"]).sum()) if {"session_id", "phase_order"}.issubset(phase.columns) else -1
    session_dups = int(session.duplicated(["session_id"]).sum()) if "session_id" in session.columns else -1
    add_check(checks, "duplicate_phase_keys", "merge_safety", "error", phase_dups == 0, phase_dups, 0, "No duplicate session_id × phase_order rows allowed.")
    add_check(checks, "duplicate_session_keys", "merge_safety", "error", session_dups == 0, session_dups, 0, "No duplicate session_id rows allowed.")

    # 4. Accidental suffix columns.
    suffix_cols = has_accidental_suffix_cols(phase) + has_accidental_suffix_cols(session)
    add_check(checks, "no_pandas_suffix_columns", "merge_safety", "error", len(suffix_cols) == 0, suffix_cols, "none", "No accidental *_x or *_y merge columns should remain.")

    # 5. Phase completeness.
    if {"session_id", "phase_order"}.issubset(phase.columns):
        phase_order_numeric = pd.to_numeric(phase["phase_order"], errors="coerce")
        complete_bad = []
        for sid, g in phase.assign(_phase_order=phase_order_numeric).groupby("session_id"):
            observed = sorted([int(x) for x in g["_phase_order"].dropna().unique()])
            if observed != EXPECTED_PHASES:
                complete_bad.append({"session_id": sid, "observed": observed})
        add_check(checks, "phase_order_complete", "schema", "error", len(complete_bad) == 0, complete_bad[:10], "1..8 for every session", "Every session must retain all 8 phase rows.")
    else:
        add_check(checks, "phase_order_complete", "schema", "error", False, "missing columns", "session_id and phase_order", "Cannot validate phase completeness without keys.")

    # 6. Condition balance.
    if "light_condition" in session.columns:
        ok, observed = expected_balance(session["light_condition"], {"red": 20, "blue": 20})
        add_check(checks, "light_condition_balance", "design_balance", "warning", ok, observed, {"red": 20, "blue": 20}, "Red/blue balance should remain 20/20.")
    if "time_cluster" in session.columns:
        ok, observed = expected_balance(session["time_cluster"], {"t1": 10, "t2": 10, "t3": 10, "t4": 10})
        add_check(checks, "time_cluster_balance", "design_balance", "warning", ok, observed, {"t1": 10, "t2": 10, "t3": 10, "t4": 10}, "Time-cluster balance should remain 10 per cluster.")

    # 7. Inclusion columns.
    required_inclusion = [
        "analysis_include_core_phase",
        "analysis_include_empatica_strict",
        "analysis_include_empatica_relaxed",
        "analysis_include_eeg_strict",
        "analysis_include_eeg_relaxed",
        "analysis_include_video_behavior_strict",
        "analysis_include_video_behavior_relaxed",
        "analysis_include_multimodal_strict",
        "analysis_include_multimodal_relaxed",
    ]
    missing_inclusion = sorted(set(required_inclusion).difference(phase.columns))
    add_check(checks, "required_inclusion_columns", "analysis_readiness", "error", not missing_inclusion, missing_inclusion, "none", "All analysis inclusion columns must exist.")

    n_core = 0
    n_strict = 0
    n_relaxed = 0
    if "analysis_include_core_phase" in phase.columns:
        core = normalize_bool_series(phase["analysis_include_core_phase"])
        n_core = int(core.sum())
        add_check(checks, "core_phase_row_count", "analysis_readiness", "error", n_core == expected_core_rows, n_core, expected_core_rows, "Core analysis rows should equal sessions × phases 3–8.")
        if "phase_order" in phase.columns:
            phase_num = pd.to_numeric(phase["phase_order"], errors="coerce")
            phase_1_2_included = int((core & (phase_num < args.analysis_start_phase_order)).sum())
            add_check(checks, "phases_1_2_excluded_core", "analysis_readiness", "error", phase_1_2_included == 0, phase_1_2_included, 0, "Phases 1–2 must be retained but excluded from core analysis.")

    if {"analysis_include_multimodal_strict", "analysis_include_multimodal_relaxed"}.issubset(phase.columns):
        strict = normalize_bool_series(phase["analysis_include_multimodal_strict"])
        relaxed = normalize_bool_series(phase["analysis_include_multimodal_relaxed"])
        n_strict = int(strict.sum())
        n_relaxed = int(relaxed.sum())
        strict_not_relaxed = int((strict & ~relaxed).sum())
        add_check(checks, "strict_subset_relaxed", "analysis_readiness", "error", strict_not_relaxed == 0, strict_not_relaxed, 0, "Strict multimodal rows must be a subset of relaxed rows.")
        add_check(checks, "nonzero_relaxed_multimodal", "analysis_readiness", "error", n_relaxed > 0, n_relaxed, ">0", "There must be at least one relaxed multimodal row.")
        add_check(checks, "nonzero_strict_multimodal", "analysis_readiness", "warning", n_strict > 0, n_strict, ">0", "There should be strict multimodal rows for primary analysis.")

    # 8. Included rows should have QC columns from streams.
    qc_cols = qc_flag_cols(phase)
    add_check(checks, "phase_qc_flag_columns_present", "qc", "error", len(qc_cols) >= 3, qc_cols, ">=3 QC flag columns", "Integrated phase matrix should retain stream QC flag columns.")
    if qc_cols and "analysis_include_multimodal_relaxed" in phase.columns:
        relaxed = normalize_bool_series(phase["analysis_include_multimodal_relaxed"])
        missing_qc_on_relaxed = int(phase.loc[relaxed, qc_cols].isna().all(axis=1).sum())
        add_check(checks, "relaxed_rows_have_qc", "qc", "error", missing_qc_on_relaxed == 0, missing_qc_on_relaxed, 0, "Relaxed included rows should not lack all phase QC flags.")

    # 9. QC flags are known enum where present.
    bad_qc: dict[str, list[str]] = {}
    for c in qc_cols:
        vals = sorted({normalize_qc_flag(v) for v in phase[c].dropna().unique()})
        bad = [v for v in vals if v is not None and v not in VALID_QC_FLAGS]
        if bad:
            bad_qc[c] = bad
    add_check(checks, "qc_flag_enum_valid", "qc", "warning", not bad_qc, bad_qc, sorted(VALID_QC_FLAGS), "QC flag columns should use known enum values.")

    # 10. Feature dictionary coverage.
    if "column_name" in feature_dict.columns:
        dict_cols = set(feature_dict["column_name"].astype(str))
        phase_cols = set(map(str, phase.columns))
        missing_from_dict = sorted(phase_cols.difference(dict_cols))
        add_check(checks, "feature_dictionary_covers_phase_columns", "documentation", "warning", len(missing_from_dict) == 0, missing_from_dict[:25], "none", "Feature dictionary should cover all phase matrix columns.")
    else:
        add_check(checks, "feature_dictionary_covers_phase_columns", "documentation", "warning", False, "column_name missing", "column_name column", "Cannot verify feature dictionary coverage.")

    # 11. Coverage columns present.
    cov_cols = coverage_cols(phase)
    add_check(checks, "coverage_columns_present", "qc", "warning", len(cov_cols) > 0, cov_cols[:30], ">0 coverage/valid_pct columns", "Integrated outputs should retain coverage/validity percentage columns.")

    # 12. No all-empty stream merge for core streams.
    for stream, prefix in [("empatica", "empatica_"), ("eeg", "eeg_"), ("video_behavior", "video_behavior_")]:
        cols = stream_feature_cols(phase, prefix)
        non_missing = int(phase[cols].notna().any(axis=1).sum()) if cols else 0
        add_check(checks, f"{stream}_features_present", "stream_presence", "error", non_missing > 0, f"cols={len(cols)}, rows_any={non_missing}", ">0", f"{stream} features should be present in integrated phase matrix.")

    # 13. Stream availability required columns.
    availability_required = ["session_id", "n_analysis_phases"]
    missing_avail = sorted(set(availability_required).difference(availability.columns))
    add_check(checks, "stream_availability_schema", "schema", "error", not missing_avail, missing_avail, "none", "Stream availability must contain session_id and n_analysis_phases.")

    missingness = compute_missingness_by_stream(phase)

    checks_df = pd.DataFrame([asdict(c) for c in checks])
    n_failed_error = int(((checks_df["severity"] == "error") & (~checks_df["passed"])).sum())
    n_failed_warning = int(((checks_df["severity"] == "warning") & (~checks_df["passed"])).sum())
    validation_passed = n_failed_error == 0 and (not args.fail_on_warning_checks or n_failed_warning == 0)

    report = {
        "script": "10_validate_integrated_outputs.py",
        "run_timestamp_utc": utc_now_iso(),
        "expected_sessions": int(args.expected_sessions),
        "expected_phase_rows": int(expected_phase_rows),
        "expected_core_analysis_phase_rows": int(expected_core_rows),
        "n_multimodal_phase_rows": int(len(phase)),
        "n_multimodal_session_rows": int(len(session)),
        "n_phase_qc_rows": int(len(phase_qc)),
        "n_session_qc_rows": int(len(session_qc)),
        "n_stream_availability_rows": int(len(availability)),
        "n_feature_dictionary_rows": int(len(feature_dict)),
        "analysis_start_phase_order": int(args.analysis_start_phase_order),
        "n_core_analysis_phase_rows": int(n_core),
        "n_multimodal_strict_phase_rows": int(n_strict),
        "n_multimodal_relaxed_phase_rows": int(n_relaxed),
        "n_checks": int(len(checks_df)),
        "n_failed_error_checks": n_failed_error,
        "n_failed_warning_checks": n_failed_warning,
        "validation_passed": bool(validation_passed),
        "validation_errors": checks_df[(checks_df["severity"] == "error") & (~checks_df["passed"])] ["message"].tolist(),
        "validation_warnings": checks_df[(checks_df["severity"] == "warning") & (~checks_df["passed"])] ["message"].tolist(),
        "missingness_by_stream": missingness.to_dict(orient="records"),
    }

    checks_path = outputs / "qc" / "multimodal" / "integrated_output_validation_checks.csv"
    report_path = outputs / "validation" / "integrated_output_validation_report.json"
    missingness_path = outputs / "qc" / "multimodal" / "integrated_stream_missingness_summary.csv"

    checks_df.to_csv(checks_path, index=False)
    missingness.to_csv(missingness_path, index=False)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    create_figures(phase, missingness, outputs)
    create_report_fragment(report, checks_df, missingness, outputs)
    update_manifest(outputs, report)

    print("\nNEUROSYNC integrated output validation completed.")
    print(f"Phase rows: {len(phase)} / expected {expected_phase_rows}")
    print(f"Session rows: {len(session)} / expected {args.expected_sessions}")
    print(f"Core analysis phase rows: {n_core} / expected {expected_core_rows}")
    print(f"Strict multimodal phase rows: {n_strict}")
    print(f"Relaxed multimodal phase rows: {n_relaxed}")
    print(f"Failed error checks: {n_failed_error}")
    print(f"Failed warning checks: {n_failed_warning}")
    print(f"Validation passed: {validation_passed}")

    print("\nCreated:")
    for p in [
        report_path,
        checks_path,
        missingness_path,
        outputs / "report_fragments" / "integrated_validation_fragment.html",
        outputs / "figures_svg" / "multimodal" / "fig_integrated_missingness_by_stream.svg",
        outputs / "figures_svg" / "multimodal" / "fig_integrated_inclusion_counts.svg",
    ]:
        print(f"  - {p}")

    if n_failed_error or n_failed_warning:
        print("\nFailed checks:")
        failed = checks_df[~checks_df["passed"]]
        for _, row in failed.iterrows():
            print(f"  - [{row['severity']}] {row['check_id']}: {row['message']} | observed={row['observed']} expected={row['expected']}")

    return 0 if validation_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
