#!/usr/bin/env python3
"""
NEUROSYNC processing step multimodal: QC-aware multimodal integration

Purpose
-------
Build analysis-ready multimodal phase/session matrices from already-validated
stream outputs. This script does not recompute raw features. It merges stream
matrices, preserves QC flags, creates inclusion columns, and writes validation,
QC, SVG, and HTML-report artifacts.

Design rules
------------
1. Timeline phase matrix is the backbone: one row per session × phase.
2. Missing values remain missing; no imputation and no zero-filling.
3. Stream-specific QC flags are preserved and used to create inclusion tiers.
4. Features are namespaced by stream to prevent ambiguous columns.
5. Duplicate phase-level stream rows are resolved by pivoting when possible;
   otherwise numeric summaries and worst QC flags are used.
6. Phases 1–2 are retained but marked outside the primary multimodal analysis
   window by default. Main multimodal analysis starts at phase 3.

Expected inputs
---------------
outputs/matrices/metadata/session_metadata_matrix.csv
outputs/matrices/timeline/timeline_phase_matrix.csv
outputs/matrices/surveys/survey_numeric_scores.csv
outputs/matrices/surveys/survey_change_scores.csv
outputs/matrices/empatica/empatica_phase_features.csv
outputs/matrices/eeg/eeg_phase_features.csv
outputs/matrices/video/video_behavior_phase_features.csv
outputs/qc/... stream QC files

Outputs
-------
outputs/matrices/multimodal/multimodal_phase_features.csv
outputs/matrices/multimodal/multimodal_session_features.csv
outputs/matrices/multimodal/multimodal_feature_dictionary.csv
outputs/qc/multimodal/multimodal_phase_qc_matrix.csv
outputs/qc/multimodal/multimodal_session_qc_matrix.csv
outputs/qc/multimodal/multimodal_stream_availability.csv
outputs/validation/multimodal_integration_validation_report.json
outputs/figures_svg/multimodal/fig_multimodal_stream_availability.svg
outputs/figures_svg/multimodal/fig_multimodal_phase_missingness.svg
outputs/report_fragments/multimodal_fragment.html
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LOCAL_TIMEZONE = "Europe/Rome"

QC_PASS = "pass"
QC_WARNING = "warning"
QC_CORRECTED = "corrected"
QC_LOW_CONFIDENCE = "low_confidence"
QC_EXCLUDE = "exclude_from_specific_analysis"
QC_FAIL = "fail"

QC_SEVERITY = {
    QC_PASS: 0,
    QC_CORRECTED: 0.5,
    QC_WARNING: 1,
    QC_LOW_CONFIDENCE: 2,
    QC_EXCLUDE: 3,
    QC_FAIL: 4,
}

STRICT_ALLOWED = {QC_PASS, QC_CORRECTED, QC_WARNING}
RELAXED_ALLOWED = {QC_PASS, QC_CORRECTED, QC_WARNING, QC_LOW_CONFIDENCE}

ID_COLS = ["session_id", "participant_id", "light_condition", "time_cluster"]
PHASE_COLS = ID_COLS + ["phase_order", "phase_name", "phase_type", "start_time_local", "end_time_local", "duration_min"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for sub in [
        "matrices/multimodal",
        "qc/multimodal",
        "validation",
        "figures_svg/multimodal",
        "report_fragments",
        "logs",
    ]:
        (outputs / sub).mkdir(parents=True, exist_ok=True)


def snake(value: Any) -> str:
    text = str(value)
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unknown"


def read_csv_optional(path: Path, required: bool = False) -> pd.DataFrame | None:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required input does not exist: {path}")
        return None
    if path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def normalize_bool_like(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    s = series.astype(str).str.strip().str.lower()
    return s.isin(["true", "1", "yes", "y"])


def normalize_qc_flag(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in {"", "nan", "none"}:
        return None
    aliases = {
        "ok": QC_PASS,
        "valid": QC_PASS,
        "passed": QC_PASS,
        "warn": QC_WARNING,
        "warning": QC_WARNING,
        "low": QC_LOW_CONFIDENCE,
        "low_conf": QC_LOW_CONFIDENCE,
        "low_confidence": QC_LOW_CONFIDENCE,
        "exclude": QC_EXCLUDE,
        "excluded": QC_EXCLUDE,
        "excluded_from_specific_analysis": QC_EXCLUDE,
        "fail": QC_FAIL,
        "failed": QC_FAIL,
    }
    return aliases.get(text, text)


def worst_qc(values: pd.Series) -> str | None:
    flags = [normalize_qc_flag(v) for v in values if normalize_qc_flag(v) is not None]
    if not flags:
        return None
    return max(flags, key=lambda f: QC_SEVERITY.get(f, 9))


def acceptable_flag(value: Any, allowed: set[str]) -> bool:
    flag = normalize_qc_flag(value)
    if flag is None:
        return False
    return flag in allowed


def prefix_non_keys(df: pd.DataFrame, prefix: str, keys: list[str]) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        if c not in keys:
            clean = snake(c)
            if not clean.startswith(prefix + "_"):
                rename[c] = f"{prefix}_{clean}"
            else:
                rename[c] = clean
    return df.rename(columns=rename)


def deduplicate_by_key(df: pd.DataFrame, keys: list[str], prefix: str) -> pd.DataFrame:
    """
    Return one row per key. If duplicate keys exist, aggregate numeric columns,
    summarize QC flags, and concatenate short categorical metadata.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=keys)
    keys_present = [k for k in keys if k in df.columns]
    if not keys_present:
        return pd.DataFrame()

    if not df.duplicated(keys_present).any():
        return df

    agg_spec: dict[str, Any] = {}
    for c in df.columns:
        if c in keys_present:
            continue
        lc = c.lower()
        if "qc_flag" in lc or lc.endswith("_flag"):
            agg_spec[c] = worst_qc
        elif pd.api.types.is_numeric_dtype(df[c]):
            agg_spec[c] = "mean"
        else:
            # Keep compact categorical provenance.
            def join_unique(x: pd.Series) -> str | float:
                vals = [str(v) for v in x.dropna().unique()[:5]]
                return ";".join(vals) if vals else np.nan
            agg_spec[c] = join_unique

    out = df.groupby(keys_present, dropna=False).agg(agg_spec).reset_index()
    return out


def pivot_or_collapse_phase(df: pd.DataFrame | None, prefix: str, phase_keys: list[str]) -> pd.DataFrame:
    """
    Convert a stream feature table to one row per session × phase.

    If channel/band/feature-like dimensions are present, numeric columns are
    pivoted into wide names. Otherwise duplicate rows are summarized.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=phase_keys)

    df = df.copy()
    # Normalize phase_order if present.
    if "phase_order" in df.columns:
        df["phase_order"] = pd.to_numeric(df["phase_order"], errors="coerce").astype("Int64")

    keys = [k for k in phase_keys if k in df.columns]
    if not {"session_id", "phase_order"}.issubset(set(keys)):
        return pd.DataFrame(columns=phase_keys)

    # Candidate dimension columns for long-format matrices.
    dim_candidates = [
        "channel", "eeg_channel", "band", "frequency_band", "feature_name",
        "metric", "measure", "scale_name", "item_id", "variable", "modality",
    ]
    dims = [c for c in dim_candidates if c in df.columns]

    # Do not use identifier-ish columns as dimensions.
    dims = [c for c in dims if c not in keys]

    duplicate = df.duplicated(keys).any()
    numeric_cols = [
        c for c in df.columns
        if c not in keys + dims
        and pd.api.types.is_numeric_dtype(df[c])
        and not c.lower().endswith(("order", "_id"))
    ]

    qc_cols = [c for c in df.columns if "qc_flag" in c.lower()]
    provenance_cols = [c for c in df.columns if c not in keys + dims + numeric_cols]

    if duplicate and dims and numeric_cols:
        index = keys
        work = df[index + dims + numeric_cols + qc_cols].copy()
        work["_dim"] = work[dims].astype(str).agg("_".join, axis=1).map(snake)

        wide_parts = []
        for val_col in numeric_cols:
            tmp = work.pivot_table(
                index=index,
                columns="_dim",
                values=val_col,
                aggfunc="mean",
            )
            tmp.columns = [f"{prefix}_{col}_{snake(val_col)}" for col in tmp.columns]
            wide_parts.append(tmp.reset_index())

        if qc_cols:
            qc_group = work.groupby(index, dropna=False)[qc_cols].agg(worst_qc).reset_index()
            qc_group = prefix_non_keys(qc_group, f"{prefix}_qc", index)
            wide_parts.append(qc_group)

        if not wide_parts:
            return pd.DataFrame(columns=phase_keys)

        out = wide_parts[0]
        for part in wide_parts[1:]:
            out = out.merge(part, on=index, how="outer")
        return out

    collapsed = deduplicate_by_key(df, keys, prefix)
    return prefix_non_keys(collapsed, prefix, keys)


def reshape_survey_scores_to_phase(df: pd.DataFrame | None, phase_keys: list[str]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=phase_keys)

    df = df.copy()
    stage_col = next((c for c in ["survey_stage", "stage", "survey_timepoint"] if c in df.columns), None)
    scale_col = next((c for c in ["scale_name", "score_name", "item_id", "variable", "measure"] if c in df.columns), None)
    value_col = next((c for c in ["numeric_value", "score_value", "score", "value", "response_numeric"] if c in df.columns), None)

    if stage_col is None or scale_col is None or value_col is None:
        # Fallback: aggregate numeric survey variables by mapped phase when stage exists.
        return pd.DataFrame(columns=phase_keys)

    stage_to_phase = {
        "pre_experiment_context": 2,
        "baseline": 2,
        "post_task1": 6,
        "post_task2": 8,
    }
    df["_stage_norm"] = df[stage_col].astype(str).map(snake)
    df["phase_order"] = df["_stage_norm"].map(stage_to_phase)
    df = df[df["phase_order"].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=phase_keys)
    df["phase_order"] = df["phase_order"].astype(int)
    df["_feature"] = "survey_" + df[stage_col].astype(str).map(snake) + "_" + df[scale_col].astype(str).map(snake)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

    wide = df.pivot_table(
        index=["session_id", "phase_order"],
        columns="_feature",
        values=value_col,
        aggfunc="mean",
    ).reset_index()
    wide.columns = [str(c) for c in wide.columns]
    return wide


def reshape_survey_scores_to_session(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["session_id"])

    df = df.copy()
    stage_col = next((c for c in ["survey_stage", "stage", "survey_timepoint"] if c in df.columns), None)
    scale_col = next((c for c in ["scale_name", "score_name", "item_id", "variable", "measure"] if c in df.columns), None)
    value_col = next((c for c in ["numeric_value", "score_value", "score", "value", "response_numeric"] if c in df.columns), None)

    if stage_col and scale_col and value_col:
        df["_feature"] = "survey_" + df[stage_col].astype(str).map(snake) + "_" + df[scale_col].astype(str).map(snake)
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        wide = df.pivot_table(index=["session_id"], columns="_feature", values=value_col, aggfunc="mean").reset_index()
        wide.columns = [str(c) for c in wide.columns]
        return wide

    numeric_cols = [c for c in df.columns if c != "session_id" and pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        return pd.DataFrame(columns=["session_id"])
    out = df.groupby("session_id", dropna=False)[numeric_cols].mean().reset_index()
    return prefix_non_keys(out, "survey", ["session_id"])


def reshape_survey_changes_to_session(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["session_id"])

    df = df.copy()
    comp_col = next((c for c in ["comparison", "change_comparison", "contrast"] if c in df.columns), None)
    scale_col = next((c for c in ["scale_name", "score_name", "item_id", "variable", "measure"] if c in df.columns), None)
    value_col = next((c for c in ["change_value", "numeric_change", "delta", "value", "score"] if c in df.columns), None)

    if comp_col and scale_col and value_col:
        df["_feature"] = "survey_change_" + df[comp_col].astype(str).map(snake) + "_" + df[scale_col].astype(str).map(snake)
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        wide = df.pivot_table(index=["session_id"], columns="_feature", values=value_col, aggfunc="mean").reset_index()
        wide.columns = [str(c) for c in wide.columns]
        return wide

    numeric_cols = [c for c in df.columns if c != "session_id" and pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        return pd.DataFrame(columns=["session_id"])
    out = df.groupby("session_id", dropna=False)[numeric_cols].mean().reset_index()
    return prefix_non_keys(out, "survey_change", ["session_id"])


def merge_safely(left: pd.DataFrame, right: pd.DataFrame | None, keys: list[str], name: str, warnings: list[str]) -> pd.DataFrame:
    """
    Left-join a stream matrix into the integration backbone without creating
    ambiguous _x/_y columns or row multiplication.

    The timeline backbone is authoritative for:
      participant_id, light_condition, time_cluster,
      phase_name, phase_type, start_time_local, end_time_local, duration_min.

    Stream tables may repeat these columns as provenance. During integration,
    duplicated non-key metadata columns from the stream table are dropped.
    """
    if right is None or right.empty:
        warnings.append(f"{name}: input empty or unavailable; merge skipped.")
        return left

    left = left.copy()
    right = right.copy()

    # Drop duplicated column labels inside each dataframe.
    if left.columns.duplicated().any():
        dup = left.columns[left.columns.duplicated()].tolist()
        warnings.append(f"{name}: duplicate columns in left backbone dropped: {dup}.")
        left = left.loc[:, ~left.columns.duplicated()].copy()

    if right.columns.duplicated().any():
        dup = right.columns[right.columns.duplicated()].tolist()
        warnings.append(f"{name}: duplicate columns in right stream dropped: {dup}.")
        right = right.loc[:, ~right.columns.duplicated()].copy()

    merge_keys = [k for k in keys if k in left.columns and k in right.columns]
    if not merge_keys:
        warnings.append(f"{name}: no common merge keys found; merge skipped.")
        return left

    # Harmonize key dtypes.
    if "phase_order" in merge_keys:
        left["phase_order"] = pd.to_numeric(left["phase_order"], errors="coerce").astype("Int64")
        right["phase_order"] = pd.to_numeric(right["phase_order"], errors="coerce").astype("Int64")

    for k in merge_keys:
        if k != "phase_order":
            left[k] = left[k].astype(str)
            right[k] = right[k].astype(str)

    # Drop stream-side metadata/provenance columns that are already present in
    # the timeline backbone. This prevents participant_id_x/y, phase_name_x/y, etc.
    overlapping_nonkeys = [c for c in right.columns if c in left.columns and c not in merge_keys]
    if overlapping_nonkeys:
        warnings.append(
            f"{name}: dropped overlapping non-key stream columns before merge: {overlapping_nonkeys}."
        )
        right = right.drop(columns=overlapping_nonkeys)

    # Final safety: if any non-key right column still collides, prefix it.
    rename = {}
    for c in right.columns:
        if c in merge_keys:
            continue
        if c in left.columns:
            rename[c] = f"{snake(name)}_{snake(c)}"
    if rename:
        warnings.append(f"{name}: renamed colliding stream columns before merge: {rename}.")
        right = right.rename(columns=rename)

    # Collapse duplicate stream rows at the merge key level to prevent row multiplication.
    if right.duplicated(merge_keys).any():
        n_dup = int(right.duplicated(merge_keys).sum())
        warnings.append(
            f"{name}: {n_dup} duplicate merge-key rows found; deduplicating by first row."
        )
        right = right.drop_duplicates(merge_keys, keep="first")

    before = len(left)
    try:
        out = left.merge(right, on=merge_keys, how="left", validate="m:1", suffixes=("", f"_{snake(name)}"))
    except Exception as exc:
        raise RuntimeError(
            f"Safe merge failed for {name}. "
            f"merge_keys={merge_keys}; "
            f"left_overlap={sorted(set(left.columns).intersection(set(right.columns)))}"
        ) from exc

    after = len(out)
    if after != before:
        warnings.append(f"{name}: row count changed during merge from {before} to {after}.")

    # Remove any accidental pandas suffix columns if they appeared despite safety checks.
    bad_suffix_cols = [c for c in out.columns if c.endswith("_x") or c.endswith("_y")]
    if bad_suffix_cols:
        warnings.append(f"{name}: dropping accidental pandas suffix columns: {bad_suffix_cols}.")
        out = out.drop(columns=bad_suffix_cols)

    return out


def stream_flag_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    # Fuzzy fallback: match by the words in each candidate name rather than
    # requiring the exact generated prefix. This handles columns such as
    # empatica_phase_qc_flag and empatica_qc_qc_qc_flag.
    qc_cols = [c for c in df.columns if "qc_flag" in c.lower()]
    for candidate in candidates:
        tokens = [t for t in snake(candidate).split("_") if t and t != "qc"]
        for c in qc_cols:
            lc = snake(c)
            if all(t in lc.split("_") for t in tokens):
                return c
    return None


def add_inclusion_columns(phase_df: pd.DataFrame, analysis_start_phase_order: int) -> pd.DataFrame:
    out = phase_df.copy()
    out["analysis_include_core_phase"] = pd.to_numeric(out["phase_order"], errors="coerce") >= analysis_start_phase_order

    emp_flag = stream_flag_column(
        out,
        [
            "empatica_phase_qc_flag",
            "empatica_qc_qc_qc_flag",
            "empatica_qc_qc_flag",
            "empatica_qc_flag",
        ],
    )
    eeg_flag = stream_flag_column(out, ["eeg_qc_qc_flag", "eeg_qc_flag"])
    video_flag = stream_flag_column(out, ["video_behavior_qc_flag", "video_qc_qc_flag", "video_qc_flag"])

    def include_from_flag(flag_col: str | None, allowed: set[str]) -> pd.Series:
        if flag_col is None:
            return pd.Series(False, index=out.index)
        return out[flag_col].apply(lambda x: acceptable_flag(x, allowed))

    out["analysis_include_empatica_strict"] = out["analysis_include_core_phase"] & include_from_flag(emp_flag, STRICT_ALLOWED)
    out["analysis_include_empatica_relaxed"] = out["analysis_include_core_phase"] & include_from_flag(emp_flag, RELAXED_ALLOWED)

    out["analysis_include_eeg_strict"] = out["analysis_include_core_phase"] & include_from_flag(eeg_flag, STRICT_ALLOWED)
    out["analysis_include_eeg_relaxed"] = out["analysis_include_core_phase"] & include_from_flag(eeg_flag, RELAXED_ALLOWED)

    out["analysis_include_video_behavior_strict"] = out["analysis_include_core_phase"] & include_from_flag(video_flag, STRICT_ALLOWED)
    out["analysis_include_video_behavior_relaxed"] = out["analysis_include_core_phase"] & include_from_flag(video_flag, RELAXED_ALLOWED)

    out["analysis_include_multimodal_strict"] = (
        out["analysis_include_core_phase"]
        & out["analysis_include_empatica_strict"]
        & out["analysis_include_eeg_strict"]
        & out["analysis_include_video_behavior_strict"]
    )
    out["analysis_include_multimodal_relaxed"] = (
        out["analysis_include_core_phase"]
        & out["analysis_include_empatica_relaxed"]
        & out["analysis_include_eeg_relaxed"]
        & out["analysis_include_video_behavior_relaxed"]
    )
    return out


def build_phase_qc_matrix(phase_df: pd.DataFrame) -> pd.DataFrame:
    keys = [c for c in PHASE_COLS if c in phase_df.columns]
    qc_cols = [c for c in phase_df.columns if "qc_flag" in c.lower() or c.startswith("analysis_include_")]
    coverage_cols = [c for c in phase_df.columns if "coverage" in c.lower() or "valid_pct" in c.lower()]
    keep = keys + sorted(set(qc_cols + coverage_cols))
    return phase_df[keep].copy()


def build_stream_availability(phase_df: pd.DataFrame, session_df: pd.DataFrame, analysis_start_phase_order: int) -> pd.DataFrame:
    sessions = session_df[ID_COLS].drop_duplicates("session_id").copy()

    stream_prefixes = {
        "empatica": "empatica_",
        "eeg": "eeg_",
        "video_behavior": "video_behavior_",
        "survey": "survey_",
    }

    rows = []
    for _, s in sessions.iterrows():
        sid = s["session_id"]
        sess_phase = phase_df[(phase_df["session_id"] == sid) & (pd.to_numeric(phase_df["phase_order"], errors="coerce") >= analysis_start_phase_order)]
        row = {c: s[c] for c in ID_COLS if c in s.index}
        row["n_analysis_phases"] = int(sess_phase["phase_order"].nunique()) if not sess_phase.empty else 0
        for stream, prefix in stream_prefixes.items():
            cols = [c for c in phase_df.columns if c.startswith(prefix) and not c.endswith("qc_reason")]
            non_missing = int(sess_phase[cols].notna().any(axis=1).sum()) if cols and not sess_phase.empty else 0
            row[f"{stream}_available_phase_count"] = non_missing
            row[f"{stream}_available_phase_pct"] = round(100 * non_missing / row["n_analysis_phases"], 6) if row["n_analysis_phases"] else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_session_features(phase_df: pd.DataFrame, metadata_df: pd.DataFrame, analysis_start_phase_order: int) -> pd.DataFrame:
    base = metadata_df[ID_COLS].drop_duplicates("session_id").copy()
    analysis = phase_df[pd.to_numeric(phase_df["phase_order"], errors="coerce") >= analysis_start_phase_order].copy()

    # Aggregate selected numeric feature columns. Avoid identifiers, raw phase duration, and inclusion booleans.
    numeric_cols = []
    for c in analysis.columns:
        if c in PHASE_COLS:
            continue
        if c.startswith("analysis_include_"):
            continue
        if pd.api.types.is_bool_dtype(analysis[c]):
            continue
        if pd.api.types.is_numeric_dtype(analysis[c]):
            numeric_cols.append(c)

    if numeric_cols:
        means = analysis.groupby("session_id", dropna=False)[numeric_cols].mean().reset_index()
        means = means.rename(columns={c: f"session_mean_{c}" for c in numeric_cols})
        base = base.merge(means, on="session_id", how="left")

    include_cols = [c for c in analysis.columns if c.startswith("analysis_include_")]
    if include_cols:
        inc = analysis.groupby("session_id", dropna=False)[include_cols].sum().reset_index()
        inc = inc.rename(columns={c: f"{c}_phase_count" for c in include_cols})
        base = base.merge(inc, on="session_id", how="left")

    return base


def build_feature_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        if c in PHASE_COLS:
            level = "identifier_or_timeline"
            stream = "core"
        elif c.startswith("empatica"):
            stream, level = "empatica", "phase_feature_or_qc"
        elif c.startswith("eeg"):
            stream, level = "eeg", "phase_feature_or_qc"
        elif c.startswith("video_behavior"):
            stream, level = "video_behavior", "phase_feature_or_qc"
        elif c.startswith("video_qc"):
            stream, level = "video_qc", "phase_qc"
        elif c.startswith("survey"):
            stream, level = "survey", "survey_feature"
        elif c.startswith("analysis_include"):
            stream, level = "integration", "inclusion_flag"
        else:
            stream, level = "integration", "other"
        rows.append({
            "column_name": c,
            "stream": stream,
            "level": level,
            "dtype": str(df[c].dtype),
            "non_missing_count": int(df[c].notna().sum()),
            "missing_count": int(df[c].isna().sum()),
            "missing_pct": round(float(df[c].isna().mean() * 100), 6),
        })
    return pd.DataFrame(rows)


def create_figures(phase_df: pd.DataFrame, stream_availability: pd.DataFrame, outputs: Path) -> None:
    import matplotlib.pyplot as plt

    # Stream availability by session
    avail_cols = [c for c in stream_availability.columns if c.endswith("_available_phase_pct")]
    if avail_cols:
        plot_df = stream_availability.set_index("session_id")[avail_cols].copy()
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(plot_df.values, aspect="auto", vmin=0, vmax=100)
        ax.set_title("Multimodal Stream Availability Across Analysis Phases")
        ax.set_xlabel("Stream")
        ax.set_ylabel("Session")
        ax.set_xticks(range(len(plot_df.columns)))
        ax.set_xticklabels([c.replace("_available_phase_pct", "") for c in plot_df.columns], rotation=30, ha="right")
        ax.set_yticks(range(len(plot_df.index)))
        ax.set_yticklabels(plot_df.index, fontsize=7)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Available analysis phases (%)")
        fig.tight_layout()
        fig.savefig(outputs / "figures_svg" / "multimodal" / "fig_multimodal_stream_availability.svg", format="svg")
        plt.close(fig)

    # Missingness by phase for main streams
    prefixes = {
        "empatica": "empatica_",
        "eeg": "eeg_",
        "video_behavior": "video_behavior_",
        "survey": "survey_",
    }
    rows = []
    for phase_order, g in phase_df.groupby("phase_order"):
        row = {"phase_order": phase_order}
        for stream, prefix in prefixes.items():
            cols = [c for c in phase_df.columns if c.startswith(prefix)]
            if cols:
                row[stream] = round(float(g[cols].notna().any(axis=1).mean() * 100), 6)
            else:
                row[stream] = 0.0
        rows.append(row)
    miss = pd.DataFrame(rows).sort_values("phase_order")
    if not miss.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        data = miss[[c for c in miss.columns if c != "phase_order"]].values
        im = ax.imshow(data, aspect="auto", vmin=0, vmax=100)
        ax.set_title("Multimodal Feature Presence by Phase")
        ax.set_xlabel("Stream")
        ax.set_ylabel("Phase order")
        ax.set_xticks(range(data.shape[1]))
        ax.set_xticklabels([c for c in miss.columns if c != "phase_order"], rotation=30, ha="right")
        ax.set_yticks(range(len(miss)))
        ax.set_yticklabels(miss["phase_order"].astype(str))
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Rows with any stream feature (%)")
        fig.tight_layout()
        fig.savefig(outputs / "figures_svg" / "multimodal" / "fig_multimodal_phase_missingness.svg", format="svg")
        plt.close(fig)


def create_report_fragment(validation: dict[str, Any], stream_availability: pd.DataFrame, outputs: Path) -> None:
    if stream_availability.empty:
        table = "<p>No stream availability table generated.</p>"
    else:
        table = stream_availability.to_html(index=False, escape=True)

    html = f"""
<section id="multimodal-integration">
  <h2>Multimodal Integration</h2>
  <p><strong>Validation status:</strong> {'PASS' if validation['validation_passed'] else 'FAIL'}</p>
  <p><strong>Phase matrix rows:</strong> {validation['n_multimodal_phase_rows']}</p>
  <p><strong>Session matrix rows:</strong> {validation['n_multimodal_session_rows']}</p>
  <p><strong>Core analysis phases start at:</strong> phase {validation['analysis_start_phase_order']}</p>
  <p><strong>Strict multimodal phase rows:</strong> {validation['n_multimodal_strict_phase_rows']}</p>
  <p><strong>Relaxed multimodal phase rows:</strong> {validation['n_multimodal_relaxed_phase_rows']}</p>
  <h3>Stream Availability</h3>
  {table}
</section>
""".strip()
    path = outputs / "report_fragments" / "multimodal_fragment.html"
    path.write_text(html, encoding="utf-8")


def update_manifest(outputs: Path, validation: dict[str, Any]) -> None:
    manifest_path = outputs / "logs" / "pipeline_run_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    except Exception:
        manifest = {}
    manifest.setdefault("project", "NEUROSYNC")
    manifest.setdefault("runs", [])
    manifest["runs"].append({
        "script": "code/integrate/multimodal.py",
        "run_timestamp_utc": utc_now_iso(),
        "validation_passed": validation["validation_passed"],
        "outputs": {
            "multimodal_phase_features": "outputs/matrices/multimodal/multimodal_phase_features.csv",
            "multimodal_session_features": "outputs/matrices/multimodal/multimodal_session_features.csv",
            "multimodal_feature_dictionary": "outputs/matrices/multimodal/multimodal_feature_dictionary.csv",
            "multimodal_phase_qc_matrix": "outputs/qc/multimodal/multimodal_phase_qc_matrix.csv",
            "multimodal_session_qc_matrix": "outputs/qc/multimodal/multimodal_session_qc_matrix.csv",
            "multimodal_stream_availability": "outputs/qc/multimodal/multimodal_stream_availability.csv",
            "multimodal_validation_report": "outputs/validation/multimodal_integration_validation_report.json",
        },
    })
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run NEUROSYNC QC-aware multimodal integration.")
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--metadata-matrix", type=Path, default=Path("outputs/matrices/metadata/session_metadata_matrix.csv"))
    p.add_argument("--timeline-matrix", type=Path, default=Path("outputs/matrices/timeline/timeline_phase_matrix.csv"))
    p.add_argument("--survey-numeric-scores", type=Path, default=Path("outputs/matrices/surveys/survey_numeric_scores.csv"))
    p.add_argument("--survey-change-scores", type=Path, default=Path("outputs/matrices/surveys/survey_change_scores.csv"))
    p.add_argument("--survey-qc", type=Path, default=Path("outputs/qc/surveys/survey_qc_matrix.csv"))

    p.add_argument("--empatica-phase-features", type=Path, default=Path("outputs/matrices/empatica/empatica_phase_features.csv"))
    p.add_argument("--empatica-phase-coverage", type=Path, default=Path("outputs/qc/empatica/empatica_phase_coverage.csv"))
    p.add_argument("--empatica-qc", type=Path, default=Path("outputs/qc/empatica/empatica_qc_matrix.csv"))

    p.add_argument("--eeg-phase-features", type=Path, default=Path("outputs/matrices/eeg/eeg_phase_features.csv"))
    p.add_argument("--eeg-phase-coverage", type=Path, default=Path("outputs/qc/eeg/eeg_phase_coverage.csv"))
    p.add_argument("--eeg-file-qc", type=Path, default=Path("outputs/qc/eeg/eeg_file_qc.csv"))

    p.add_argument("--video-behavior-phase-features", type=Path, default=Path("outputs/matrices/video/video_behavior_phase_features.csv"))
    p.add_argument("--video-behavior-model-qc", type=Path, default=Path("outputs/qc/video/video_behavior_model_qc.csv"))
    p.add_argument("--video-qc-matrix", type=Path, default=Path("outputs/qc/video/video_qc_matrix.csv"))
    p.add_argument("--video-phase-coverage", type=Path, default=Path("outputs/qc/video/video_phase_coverage.csv"))
    p.add_argument("--video-timecode-qc", type=Path, default=Path("outputs/qc/video/video_timecode_qc.csv"))

    p.add_argument("--analysis-start-phase-order", type=int, default=3)
    p.add_argument("--fail-on-warnings", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    outputs = args.outputs.resolve()
    ensure_dirs(outputs)

    warnings: list[str] = []
    errors: list[str] = []

    try:
        metadata = read_csv_optional(args.metadata_matrix, required=True)
        timeline = read_csv_optional(args.timeline_matrix, required=True)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    assert metadata is not None
    assert timeline is not None

    missing_meta = set(ID_COLS).difference(metadata.columns)
    missing_timeline = set(PHASE_COLS).difference(timeline.columns)
    if missing_meta:
        errors.append(f"Metadata matrix missing required columns: {sorted(missing_meta)}")
    if missing_timeline:
        errors.append(f"Timeline matrix missing required columns: {sorted(missing_timeline)}")
    if errors:
        validation = {
            "script": "code/integrate/multimodal.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": False,
            "validation_errors": errors,
            "validation_warnings": warnings,
        }
        (outputs / "validation" / "multimodal_integration_validation_report.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
        print("Validation failed:", errors, file=sys.stderr)
        return 1

    # Backbone: timeline is the phase-level spine.
    timeline = timeline.copy()
    timeline["phase_order"] = pd.to_numeric(timeline["phase_order"], errors="coerce").astype(int)
    phase_df = timeline[PHASE_COLS].drop_duplicates(["session_id", "phase_order"]).copy()

    # Load all optional streams.
    survey_scores = read_csv_optional(args.survey_numeric_scores)
    survey_changes = read_csv_optional(args.survey_change_scores)
    survey_qc = read_csv_optional(args.survey_qc)

    emp_features = read_csv_optional(args.empatica_phase_features)
    emp_cov = read_csv_optional(args.empatica_phase_coverage)
    emp_qc = read_csv_optional(args.empatica_qc)

    eeg_features = read_csv_optional(args.eeg_phase_features)
    eeg_cov = read_csv_optional(args.eeg_phase_coverage)
    eeg_file_qc = read_csv_optional(args.eeg_file_qc)

    video_beh = read_csv_optional(args.video_behavior_phase_features)
    video_model_qc = read_csv_optional(args.video_behavior_model_qc)
    video_qc = read_csv_optional(args.video_qc_matrix)
    video_cov = read_csv_optional(args.video_phase_coverage)
    video_tc = read_csv_optional(args.video_timecode_qc)

    phase_keys = PHASE_COLS

    # Phase-level feature merges.
    emp_phase = pivot_or_collapse_phase(emp_features, "empatica", phase_keys)
    phase_df = merge_safely(phase_df, emp_phase, ["session_id", "phase_order"], "empatica_phase_features", warnings)

    emp_cov_phase = pivot_or_collapse_phase(emp_cov, "empatica_qc", phase_keys)
    phase_df = merge_safely(phase_df, emp_cov_phase, ["session_id", "phase_order"], "empatica_phase_coverage", warnings)

    eeg_phase = pivot_or_collapse_phase(eeg_features, "eeg", phase_keys)
    phase_df = merge_safely(phase_df, eeg_phase, ["session_id", "phase_order"], "eeg_phase_features", warnings)

    eeg_cov_phase = pivot_or_collapse_phase(eeg_cov, "eeg_qc", phase_keys)
    phase_df = merge_safely(phase_df, eeg_cov_phase, ["session_id", "phase_order"], "eeg_phase_coverage", warnings)

    video_beh_phase = pivot_or_collapse_phase(video_beh, "video_behavior", phase_keys)
    phase_df = merge_safely(phase_df, video_beh_phase, ["session_id", "phase_order"], "video_behavior_phase_features", warnings)

    video_cov_phase = pivot_or_collapse_phase(video_cov, "video_qc", phase_keys)
    phase_df = merge_safely(phase_df, video_cov_phase, ["session_id", "phase_order"], "video_phase_coverage", warnings)

    survey_phase = reshape_survey_scores_to_phase(survey_scores, phase_keys)
    phase_df = merge_safely(phase_df, survey_phase, ["session_id", "phase_order"], "survey_numeric_scores_phase_mapped", warnings)

    # Session-level QC/features.
    session_df = metadata[ID_COLS].drop_duplicates("session_id").copy()
    session_df = merge_safely(session_df, reshape_survey_scores_to_session(survey_scores), ["session_id"], "survey_numeric_scores_session", warnings)
    session_df = merge_safely(session_df, reshape_survey_changes_to_session(survey_changes), ["session_id"], "survey_change_scores_session", warnings)

    for name, df, prefix in [
        ("survey_qc", survey_qc, "survey_qc"),
        ("empatica_qc", emp_qc, "empatica_qc"),
        ("eeg_file_qc", eeg_file_qc, "eeg_file_qc"),
        ("video_behavior_model_qc", video_model_qc, "video_behavior_model_qc"),
        ("video_qc_matrix", video_qc, "video_qc"),
        ("video_timecode_qc", video_tc, "video_timecode_qc"),
    ]:
        if df is not None and not df.empty and "session_id" in df.columns:
            dedup = deduplicate_by_key(df, ["session_id"], prefix)
            dedup = prefix_non_keys(dedup, prefix, ["session_id"])
            session_df = merge_safely(session_df, dedup, ["session_id"], name, warnings)
        else:
            warnings.append(f"{name}: unavailable or missing session_id; session merge skipped.")

    # Inclusion flags.
    phase_df = add_inclusion_columns(phase_df, int(args.analysis_start_phase_order))

    # QC and session summary.
    phase_qc = build_phase_qc_matrix(phase_df)
    stream_availability = build_stream_availability(phase_df, metadata, int(args.analysis_start_phase_order))

    # Merge aggregated session features after phase inclusion is available.
    session_features_from_phase = aggregate_session_features(phase_df, metadata, int(args.analysis_start_phase_order))
    session_df = merge_safely(session_df, session_features_from_phase, ["session_id"], "aggregated_phase_session_features", warnings)
    session_qc = session_df[[c for c in session_df.columns if c in ID_COLS or "qc" in c.lower() or c.startswith("analysis_include_")]].copy()

    feature_dict = build_feature_dictionary(phase_df)

    # Validation.
    expected_phase_rows = int(timeline[["session_id", "phase_order"]].drop_duplicates().shape[0])
    expected_sessions = int(metadata["session_id"].nunique())
    if len(phase_df) != expected_phase_rows:
        errors.append(f"Expected {expected_phase_rows} multimodal phase rows; found {len(phase_df)}.")
    if phase_df.duplicated(["session_id", "phase_order"]).any():
        errors.append("Duplicate session_id × phase_order rows found in multimodal_phase_features.")
    if len(session_df) != expected_sessions:
        errors.append(f"Expected {expected_sessions} multimodal session rows; found {len(session_df)}.")
    if session_df.duplicated(["session_id"]).any():
        errors.append("Duplicate session_id rows found in multimodal_session_features.")

    n_core_phase = int(phase_df["analysis_include_core_phase"].sum()) if "analysis_include_core_phase" in phase_df else 0
    n_strict = int(phase_df["analysis_include_multimodal_strict"].sum()) if "analysis_include_multimodal_strict" in phase_df else 0
    n_relaxed = int(phase_df["analysis_include_multimodal_relaxed"].sum()) if "analysis_include_multimodal_relaxed" in phase_df else 0

    if n_relaxed == 0:
        warnings.append("No relaxed multimodal phase rows found. Check stream QC flag column mapping.")
    if n_strict == 0:
        warnings.append("No strict multimodal phase rows found. This may be acceptable if EEG/video/Empatica strict QC is sparse.")

    validation = {
        "script": "code/integrate/multimodal.py",
        "run_timestamp_utc": utc_now_iso(),
        "expected_sessions": expected_sessions,
        "expected_phase_rows": expected_phase_rows,
        "n_multimodal_phase_rows": int(len(phase_df)),
        "n_multimodal_session_rows": int(len(session_df)),
        "n_phase_qc_rows": int(len(phase_qc)),
        "n_session_qc_rows": int(len(session_qc)),
        "n_stream_availability_rows": int(len(stream_availability)),
        "n_feature_dictionary_rows": int(len(feature_dict)),
        "analysis_start_phase_order": int(args.analysis_start_phase_order),
        "n_core_analysis_phase_rows": n_core_phase,
        "n_multimodal_strict_phase_rows": n_strict,
        "n_multimodal_relaxed_phase_rows": n_relaxed,
        "validation_passed": len(errors) == 0 and (not args.fail_on_warnings or len(warnings) == 0),
        "validation_errors": errors,
        "validation_warnings": warnings,
    }

    # Write outputs.
    phase_path = outputs / "matrices" / "multimodal" / "multimodal_phase_features.csv"
    session_path = outputs / "matrices" / "multimodal" / "multimodal_session_features.csv"
    feature_dict_path = outputs / "matrices" / "multimodal" / "multimodal_feature_dictionary.csv"
    phase_qc_path = outputs / "qc" / "multimodal" / "multimodal_phase_qc_matrix.csv"
    session_qc_path = outputs / "qc" / "multimodal" / "multimodal_session_qc_matrix.csv"
    availability_path = outputs / "qc" / "multimodal" / "multimodal_stream_availability.csv"
    validation_path = outputs / "validation" / "multimodal_integration_validation_report.json"

    phase_df.to_csv(phase_path, index=False)
    session_df.to_csv(session_path, index=False)
    feature_dict.to_csv(feature_dict_path, index=False)
    phase_qc.to_csv(phase_qc_path, index=False)
    session_qc.to_csv(session_qc_path, index=False)
    stream_availability.to_csv(availability_path, index=False)
    validation_path.write_text(json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8")

    create_figures(phase_df, stream_availability, outputs)
    create_report_fragment(validation, stream_availability, outputs)
    update_manifest(outputs, validation)

    print("\nNEUROSYNC multimodal integration completed.")
    print(f"Phase rows: {validation['n_multimodal_phase_rows']} / expected {validation['expected_phase_rows']}")
    print(f"Session rows: {validation['n_multimodal_session_rows']} / expected {validation['expected_sessions']}")
    print(f"Core analysis phase rows: {validation['n_core_analysis_phase_rows']}")
    print(f"Strict multimodal phase rows: {validation['n_multimodal_strict_phase_rows']}")
    print(f"Relaxed multimodal phase rows: {validation['n_multimodal_relaxed_phase_rows']}")
    print(f"Validation passed: {validation['validation_passed']}")

    print("\nCreated:")
    for pth in [
        phase_path,
        session_path,
        feature_dict_path,
        phase_qc_path,
        session_qc_path,
        availability_path,
        validation_path,
        outputs / "figures_svg" / "multimodal" / "fig_multimodal_stream_availability.svg",
        outputs / "figures_svg" / "multimodal" / "fig_multimodal_phase_missingness.svg",
        outputs / "report_fragments" / "multimodal_fragment.html",
    ]:
        print(f"  - {pth}")

    if warnings:
        print("\nValidation warnings:")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print("\nValidation errors:")
        for e in errors:
            print(f"  - {e}")
        return 1

    if args.fail_on_warnings and warnings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
