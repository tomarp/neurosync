#!/usr/bin/env python3
"""
NEUROSYNC PBC study: manuscript results pack

Purpose
-------
Convert the finalized Layer-2 research outputs and Script-12 figure inventory
into a manuscript-facing results package.

This script does not rerun statistical analysis. It organizes the validated
results into:
1. manuscript-ready results narrative
2. figure captions
3. main claims and evidence table
4. supplementary results table
5. interpretation guardrails
6. an HTML index for quick review

Inputs
------
outputs/results/research_dataset_evidence_table.csv
outputs/results/research_key_findings_summary.csv
outputs/results/research_manuscript_candidate_findings.csv
outputs/results/research_robust_findings_table.csv
outputs/results/research_phase_contrasts.csv
outputs/results/research_baseline_relative_changes.csv
outputs/results/research_multimodal_correlations.csv
outputs/results/research_multimodal_repeated_measures_correlations.csv
outputs/results/research_condition_contrasts.csv
outputs/results/research_qc_sensitivity.csv
outputs/inventory/manuscript_final_candidate_figure_inventory.csv
outputs/validation/research_analysis_validation_report.json
outputs/validation/manuscript_final_candidate_figures_validation_report.json

Outputs
-------
outputs/manuscript/
  results_narrative.md
  figure_captions.md
  main_claims_and_evidence_table.csv
  supplementary_results_table.csv
  interpretation_guardrails.md
  results_pack_index.html
  manuscript_results_pack_validation_report.json
  top_protocol_stage_findings.csv
  top_baseline_relative_findings.csv
  top_cross_modal_findings.csv
  top_condition_contrasts.csv
  top_qc_sensitive_results.csv

Scientific policy
-----------------
- Do not overclaim condition effects.
- Treat phase/task differences as protocol-stage effects, not pure frequency
  effects.
- Treat camera-derived face/gesture variables as observable behavioral proxies,
  not emotion/attention/stress labels.
- Treat multimodal correlations as associations unless experimental causal
  assumptions are explicitly justified elsewhere.
- Separate main claims from supplementary or exploratory findings.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PHASE_NAMES = {
    1: "pre-session/setup",
    2: "pre-analysis period",
    3: "acclimation",
    4: "resting baseline",
    5: "Task 1",
    6: "post-task 1",
    7: "Task 2",
    8: "close/post-task 2",
}

RESULT_TYPE_LABELS = {
    "condition_contrast": "condition contrast",
    "phase_contrast": "protocol-stage contrast",
    "baseline_relative_change": "baseline-relative change",
    "multimodal_correlation": "cross-modal association",
}

FIGURE_TITLE_BY_FILE = {
    "fig_01_validated_multimodal_evidence_base.svg": "Validated multimodal evidence base",
    "fig_02_protocol_stage_response_atlas.svg": "Protocol-stage response atlas",
    "fig_03_camera_observed_behavioral_phenotyping.svg": "Camera-observed facial and gesture phenotyping",
    "fig_04_baseline_relative_deviation_map.svg": "Baseline-relative deviation map",
    "fig_05_cross_modal_behavioral_convergence.svg": "Cross-modal behavioral convergence",
    "fig_s01_condition_effect_landscape.svg": "Supplementary condition-effect landscape",
    "fig_s02_qc_sensitivity_robustness.svg": "Supplementary quality-control robustness",
    "fig_s03_extended_response_profiles.svg": "Supplementary extended response profiles",
}


@dataclass
class PackPaths:
    manuscript: Path
    results: Path
    inventory: Path
    validation: Path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def read_csv(path: Path, required: bool = False) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        if required:
            raise FileNotFoundError(f"Required table is missing or empty: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ensure_dirs(outputs: Path) -> PackPaths:
    manuscript = outputs / "manuscript"
    manuscript.mkdir(parents=True, exist_ok=True)
    return PackPaths(
        manuscript=manuscript,
        results=outputs / "results",
        inventory=outputs / "inventory",
        validation=outputs / "validation",
    )


def load_tables(outputs: Path) -> dict[str, Any]:
    paths = ensure_dirs(outputs)
    r = paths.results
    return {
        "dataset": read_csv(r / "research_dataset_evidence_table.csv", required=True),
        "key": read_csv(r / "research_key_findings_summary.csv"),
        "candidates": read_csv(r / "research_manuscript_candidate_findings.csv"),
        "robust": read_csv(r / "research_robust_findings_table.csv"),
        "phase": read_csv(r / "research_phase_contrasts.csv"),
        "baseline": read_csv(r / "research_baseline_relative_changes.csv"),
        "corr": read_csv(r / "research_multimodal_correlations.csv"),
        "rmcorr": read_csv(r / "research_multimodal_repeated_measures_correlations.csv"),
        "condition": read_csv(r / "research_condition_contrasts.csv"),
        "qcsens": read_csv(r / "research_qc_sensitivity.csv"),
        "fig_inventory": read_csv(paths.inventory / "manuscript_final_candidate_figure_inventory.csv"),
        "research_validation": read_json(paths.validation / "research_analysis_validation_report.json"),
        "figure_validation": read_json(paths.validation / "manuscript_final_candidate_figures_validation_report.json"),
    }


def clean_text(s: Any) -> str:
    if pd.isna(s):
        return ""
    return re.sub(r"\s+", " ", str(s)).strip()


def feature_label(x: Any) -> str:
    s = clean_text(x)
    if "__vs__" in s:
        a, b = s.split("__vs__", 1)
        return f"{feature_label(a)} ↔ {feature_label(b)}"

    mapping = {
        "empatica_eda_mean": "skin conductance level",
        "empatica_eda_slope_per_min": "skin conductance trend",
        "empatica_temp_mean": "skin temperature",
        "empatica_temp_slope_per_min": "skin-temperature trend",
        "empatica_acc_enmo_mean": "wearable movement",
        "empatica_acc_high_motion_pct": "high-movement burden",
        "empatica_bvp_abs_mean": "pulse-wave amplitude proxy",
        "eeg_delta_relative_power_mean_all_channels": "EEG delta power",
        "eeg_theta_relative_power_mean_all_channels": "EEG theta power",
        "eeg_alpha_relative_power_mean_all_channels": "EEG alpha power",
        "eeg_beta_relative_power_mean_all_channels": "EEG beta power",
        "eeg_gamma_relative_power_mean_all_channels": "EEG gamma power",
        "eeg_alpha_beta_ratio_relative_power_all_channels": "EEG alpha/beta ratio",
        "eeg_theta_beta_ratio_relative_power_all_channels": "EEG theta/beta ratio",
        "video_behavior_face_presence_pct": "face tracking",
        "video_behavior_pose_presence_pct": "body-pose tracking",
        "video_behavior_hand_presence_pct": "hand tracking",
        "video_behavior_both_hands_presence_pct": "both-hand tracking",
        "video_behavior_mouth_openness_mean": "mouth-opening proxy",
        "video_behavior_eye_openness_mean": "eye-opening proxy",
        "video_behavior_face_motion_mean": "facial movement",
        "video_behavior_upper_body_motion_mean": "upper-body movement",
        "video_behavior_hand_motion_mean": "hand movement",
        "video_behavior_gesture_activity_mean": "gesture activity",
    }
    if s in mapping:
        return mapping[s]

    s = re.sub(r"^empatica_", "", s)
    s = re.sub(r"^video_behavior_", "", s)
    s = re.sub(r"^eeg_", "EEG ", s)
    s = s.replace("relative_power_mean_all_channels", "power")
    s = s.replace("absolute_power_mean_all_channels", "absolute power")
    s = s.replace("relative_power_mean", "power")
    s = s.replace("_", " ")
    return s.strip().replace("Eeg", "EEG")


def domain_from_feature(feature: Any, family: Any = "") -> str:
    f = clean_text(feature)
    fam = clean_text(family)
    if "face" in f or "mouth" in f or "eye" in f:
        return "facial behavior"
    if "hand" in f or "gesture" in f or "upper_body" in f or "pose" in f:
        return "gesture/body behavior"
    if f.startswith("empatica") or fam.startswith("empatica"):
        return "autonomic physiology"
    if f.startswith("eeg") or fam.startswith("eeg"):
        return "EEG"
    if "__vs__" in f or "__x__" in fam:
        return "cross-modal"
    if "survey" in f or fam.startswith("survey"):
        return "survey"
    return "other"


def comparison_label(x: Any) -> str:
    s = clean_text(x)
    mapping = {
        "acclimation_vs_resting_baseline": "acclimation versus resting baseline",
        "resting_baseline_vs_task1_protocol_stage": "resting baseline versus Task 1",
        "resting_baseline_vs_task2_protocol_stage": "resting baseline versus Task 2",
        "task1_vs_task2_protocol_stage": "Task 1 versus Task 2",
        "task1_vs_post_task1_survey_period": "Task 1 versus post-task 1",
        "task2_vs_post_task2_close_period": "Task 2 versus close/post-task 2",
        "all_core_phases": "all core phases",
    }
    if s in mapping:
        return mapping[s]
    m = re.match(r"phase_(\d+)", s)
    if m:
        return f"phase {m.group(1)}"
    return s.replace("_", " ")


def fmt_num(x: Any, digits: int = 2) -> str:
    try:
        val = float(x)
    except Exception:
        return ""
    if not np.isfinite(val):
        return ""
    if abs(val) < 0.001 and val != 0:
        return f"{val:.2e}"
    return f"{val:.{digits}f}"


def fmt_p(x: Any) -> str:
    try:
        val = float(x)
    except Exception:
        return ""
    if not np.isfinite(val):
        return ""
    if val < 0.001:
        return f"{val:.2e}"
    return f"{val:.3f}"


def ci_text(row: pd.Series) -> str:
    lo = row.get("ci95_low", row.get("difference_ci95_low", row.get("delta_ci95_low", row.get("within_session_pearson_ci95_low", np.nan))))
    hi = row.get("ci95_high", row.get("difference_ci95_high", row.get("delta_ci95_high", row.get("within_session_pearson_ci95_high", np.nan))))
    if pd.isna(lo) or pd.isna(hi):
        return ""
    return f"[{fmt_num(lo)}, {fmt_num(hi)}]"


def dataset_value(dataset: pd.DataFrame, unit: str, col: str = "count") -> Any:
    if dataset.empty or "evidence_unit" not in dataset.columns:
        return ""
    sub = dataset[dataset["evidence_unit"].eq(unit)]
    if sub.empty or col not in sub.columns:
        return ""
    return sub.iloc[0][col]


def top_rows(df: pd.DataFrame, n: int, effect_col: str = "abs_effect_size") -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    if effect_col in out.columns:
        out[effect_col] = pd.to_numeric(out[effect_col], errors="coerce")
        out = out.sort_values(effect_col, ascending=False)
    return out.head(n).copy()


def candidate_subset(candidates: pd.DataFrame, result_type: str | None = None, role: str | None = None) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame()
    out = candidates.copy()
    if result_type is not None:
        out = out[out["result_type"].eq(result_type)]
    if role is not None and "analysis_role" in out.columns and out["analysis_role"].eq(role).any():
        out = out[out["analysis_role"].eq(role)]
    if "abs_effect_size" in out.columns:
        out["abs_effect_size"] = pd.to_numeric(out["abs_effect_size"], errors="coerce")
        out = out.sort_values("abs_effect_size", ascending=False)
    return out


def row_summary(row: pd.Series) -> str:
    rt = clean_text(row.get("result_type", ""))
    feat = feature_label(row.get("feature", ""))
    comp = comparison_label(row.get("comparison", ""))
    metric = clean_text(row.get("effect_metric", "effect"))
    effect = fmt_num(row.get("effect_size", row.get("effect_estimate", np.nan)))
    ci = ci_text(row)
    fdr = fmt_p(row.get("fdr_p_value", np.nan))
    n = clean_text(row.get("sample_n", ""))
    parts = [feat]
    if comp:
        parts.append(comp)
    if effect:
        parts.append(f"{metric}={effect}")
    if ci:
        parts.append(f"95% CI {ci}")
    if fdr:
        parts.append(f"FDR p={fdr}")
    if n:
        parts.append(f"n={n}")
    return "; ".join(parts)


def make_claims(t: dict[str, Any], top_n: int) -> pd.DataFrame:
    dataset = t["dataset"]
    candidates = t["candidates"]
    key = t["key"]

    rows: list[dict[str, Any]] = []

    n_sessions = dataset_value(dataset, "sessions")
    n_core = dataset_value(dataset, "core_analysis_phase_rows")
    n_strict = dataset_value(dataset, "strict_multimodal_phase_rows")
    rows.append({
        "claim_id": "C01",
        "manuscript_section": "Dataset evidence",
        "claim": f"The retained analysis base comprised {n_sessions} sessions, {n_core} core analysis phase rows, and {n_strict} strict multimodal phase rows.",
        "evidence_type": "dataset inclusion",
        "primary_table": "research_dataset_evidence_table.csv",
        "key_result": f"sessions={n_sessions}; core phase rows={n_core}; strict multimodal rows={n_strict}",
        "effect_metric": "",
        "effect_size": "",
        "ci95": "",
        "fdr_p_value": "",
        "sample_n": n_sessions,
        "qc_sensitivity": "",
        "repeated_measures_support": "",
        "recommended_status": "main",
        "figure_refs": "Figure 1",
        "interpretation_boundary": "This is an inclusion/readiness claim, not an outcome effect.",
    })

    condition_candidates = candidate_subset(candidates, "condition_contrast")
    if condition_candidates.empty:
        rows.append({
            "claim_id": "C02",
            "manuscript_section": "Condition contrasts",
            "claim": "No red-versus-blue condition-associated effect survived the final high-confidence evidence filter.",
            "evidence_type": "negative/absence after filter",
            "primary_table": "research_manuscript_candidate_findings.csv; research_condition_contrasts.csv",
            "key_result": "0 condition-contrast manuscript-candidate rows",
            "effect_metric": "",
            "effect_size": "",
            "ci95": "",
            "fdr_p_value": "",
            "sample_n": "",
            "qc_sensitivity": "",
            "repeated_measures_support": "",
            "recommended_status": "main caveat / supplementary figure",
            "figure_refs": "Supplementary Figure S1",
            "interpretation_boundary": "Do not state that there was no condition effect; state that no robust condition-associated effect was detected under this analysis specification.",
        })
    else:
        top = condition_candidates.iloc[0]
        rows.append({
            "claim_id": "C02",
            "manuscript_section": "Condition contrasts",
            "claim": "At least one condition-associated contrast passed the high-confidence evidence filter.",
            "evidence_type": "condition association",
            "primary_table": "research_manuscript_candidate_findings.csv",
            "key_result": row_summary(top),
            "effect_metric": top.get("effect_metric", ""),
            "effect_size": fmt_num(top.get("effect_size")),
            "ci95": ci_text(top),
            "fdr_p_value": fmt_p(top.get("fdr_p_value")),
            "sample_n": top.get("sample_n", ""),
            "qc_sensitivity": top.get("qc_sensitivity_ok", ""),
            "repeated_measures_support": "",
            "recommended_status": "main only if conceptually central",
            "figure_refs": "Supplementary Figure S1",
            "interpretation_boundary": "Condition effects are condition-associated differences within phase and should not be overinterpreted causally.",
        })

    phase_candidates = candidate_subset(candidates, "phase_contrast", "primary")
    for idx, (_, r) in enumerate(phase_candidates.head(max(1, min(3, top_n))).iterrows(), start=3):
        rows.append({
            "claim_id": f"C{idx:02d}",
            "manuscript_section": "Protocol-stage effects",
            "claim": f"{feature_label(r['feature'])} differed across {comparison_label(r['comparison'])}.",
            "evidence_type": "within-session protocol-stage contrast",
            "primary_table": "research_manuscript_candidate_findings.csv; research_phase_contrasts.csv",
            "key_result": row_summary(r),
            "effect_metric": r.get("effect_metric", ""),
            "effect_size": fmt_num(r.get("effect_size")),
            "ci95": ci_text(r),
            "fdr_p_value": fmt_p(r.get("fdr_p_value")),
            "sample_n": r.get("sample_n", ""),
            "qc_sensitivity": r.get("qc_sensitivity_ok", ""),
            "repeated_measures_support": "",
            "recommended_status": "main",
            "figure_refs": "Figure 2",
            "interpretation_boundary": "This is a protocol-stage contrast; it is not a pure stimulation-frequency or causal effect.",
        })

    baseline_candidates = candidate_subset(candidates, "baseline_relative_change", "primary")
    next_id = 3 + min(3, len(phase_candidates))
    for j, (_, r) in enumerate(baseline_candidates.head(max(1, min(2, top_n))).iterrows(), start=next_id):
        rows.append({
            "claim_id": f"C{j:02d}",
            "manuscript_section": "Baseline-relative effects",
            "claim": f"{feature_label(r['feature'])} changed relative to resting baseline in {comparison_label(r.get('comparison', 'phase_' + str(r.get('phase_order', ''))))}.",
            "evidence_type": "within-session change relative to phase 4 baseline",
            "primary_table": "research_manuscript_candidate_findings.csv; research_baseline_relative_changes.csv",
            "key_result": row_summary(r),
            "effect_metric": r.get("effect_metric", ""),
            "effect_size": fmt_num(r.get("effect_size")),
            "ci95": ci_text(r),
            "fdr_p_value": fmt_p(r.get("fdr_p_value")),
            "sample_n": r.get("sample_n", ""),
            "qc_sensitivity": r.get("qc_sensitivity_ok", ""),
            "repeated_measures_support": "",
            "recommended_status": "main",
            "figure_refs": "Figure 4",
            "interpretation_boundary": "P4 is the resting-baseline anchor; baseline-relative changes are not independent from phase-contrast findings.",
        })

    behavior_candidates = candidates.copy() if not candidates.empty else pd.DataFrame()
    if not behavior_candidates.empty:
        behavior_candidates["domain"] = [domain_from_feature(f, fam) for f, fam in zip(behavior_candidates["feature"], behavior_candidates.get("feature_family", ""))]
        behavior_candidates = behavior_candidates[behavior_candidates["domain"].isin(["facial behavior", "gesture/body behavior"])]
        if "abs_effect_size" in behavior_candidates.columns:
            behavior_candidates["abs_effect_size"] = pd.to_numeric(behavior_candidates["abs_effect_size"], errors="coerce")
            behavior_candidates = behavior_candidates.sort_values("abs_effect_size", ascending=False)
    if not behavior_candidates.empty:
        r = behavior_candidates.iloc[0]
        rows.append({
            "claim_id": f"C{len(rows)+1:02d}",
            "manuscript_section": "Observed behavior",
            "claim": f"Camera-observed {feature_label(r['feature'])} showed a high-confidence protocol-associated pattern.",
            "evidence_type": RESULT_TYPE_LABELS.get(r.get("result_type", ""), r.get("result_type", "")),
            "primary_table": "research_manuscript_candidate_findings.csv; research_phase_descriptives.csv; research_phase_contrasts.csv",
            "key_result": row_summary(r),
            "effect_metric": r.get("effect_metric", ""),
            "effect_size": fmt_num(r.get("effect_size")),
            "ci95": ci_text(r),
            "fdr_p_value": fmt_p(r.get("fdr_p_value")),
            "sample_n": r.get("sample_n", ""),
            "qc_sensitivity": r.get("qc_sensitivity_ok", ""),
            "repeated_measures_support": r.get("repeated_measures_supported", ""),
            "recommended_status": "main",
            "figure_refs": "Figure 3",
            "interpretation_boundary": "Interpret as observable facial/gesture/body behavior, not as emotion, attention, stress, or cognitive-load recognition.",
        })

    cross_candidates = candidate_subset(candidates, "multimodal_correlation")
    if not cross_candidates.empty:
        r = cross_candidates.iloc[0]
        rows.append({
            "claim_id": f"C{len(rows)+1:02d}",
            "manuscript_section": "Cross-modal convergence",
            "claim": f"{feature_label(r['feature'])} showed cross-modal convergence across valid session-phase rows.",
            "evidence_type": "cross-modal association",
            "primary_table": "research_manuscript_candidate_findings.csv; research_multimodal_correlations.csv; research_multimodal_repeated_measures_correlations.csv",
            "key_result": row_summary(r),
            "effect_metric": r.get("effect_metric", ""),
            "effect_size": fmt_num(r.get("effect_size")),
            "ci95": ci_text(r),
            "fdr_p_value": fmt_p(r.get("fdr_p_value")),
            "sample_n": r.get("sample_n", ""),
            "qc_sensitivity": r.get("qc_sensitivity_ok", ""),
            "repeated_measures_support": r.get("repeated_measures_supported", ""),
            "recommended_status": "main",
            "figure_refs": "Figure 5",
            "interpretation_boundary": "Associational result; within-session repeated-measures support should be emphasized where available.",
        })

    return pd.DataFrame(rows)


def build_supplementary_table(t: dict[str, Any], max_rows: int) -> pd.DataFrame:
    candidates = t["candidates"].copy()
    robust = t["robust"].copy()

    frames = []
    if not candidates.empty:
        a = candidates.copy()
        a["table_source"] = "manuscript_candidate_findings"
        a["result_priority"] = "high-confidence"
        frames.append(a)
    if not robust.empty:
        b = robust.copy()
        b["table_source"] = "robust_findings_table"
        b["result_priority"] = "robust"
        frames.append(b)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True, sort=False)
    if "abs_effect_size" in out.columns:
        out["abs_effect_size"] = pd.to_numeric(out["abs_effect_size"], errors="coerce")
        out = out.sort_values(["result_priority", "result_type", "abs_effect_size"], ascending=[True, True, False])
    cols = [
        "table_source", "result_priority", "result_type", "analysis_role", "feature",
        "feature_family", "comparison", "phase_order", "effect_metric", "effect_size",
        "ci95_low", "ci95_high", "p_value", "fdr_p_value", "sample_n",
        "qc_sensitivity_ok", "robust_finding", "repeated_measures_supported",
        "within_session_pearson_r", "within_session_fdr_p_value",
        "interpretation_scope", "evidence_independence_level",
    ]
    cols = [c for c in cols if c in out.columns]
    return out[cols].head(max_rows)


def export_top_tables(t: dict[str, Any], out_dir: Path, top_n: int) -> dict[str, Path]:
    paths = {}

    candidates = t["candidates"]
    top_phase = top_rows(candidate_subset(candidates, "phase_contrast", "primary"), top_n)
    top_baseline = top_rows(candidate_subset(candidates, "baseline_relative_change", "primary"), top_n)
    top_cross = top_rows(candidate_subset(candidates, "multimodal_correlation"), top_n)
    top_condition = top_rows(t["condition"].copy(), top_n, "hedges_g_red_minus_blue") if not t["condition"].empty else pd.DataFrame()
    qcs = t["qcsens"].copy()
    if not qcs.empty:
        qcs["absolute_difference"] = pd.to_numeric(qcs["absolute_difference"], errors="coerce")
        qcs = qcs.sort_values("absolute_difference", ascending=False).head(top_n)

    items = {
        "top_protocol_stage_findings.csv": top_phase,
        "top_baseline_relative_findings.csv": top_baseline,
        "top_cross_modal_findings.csv": top_cross,
        "top_condition_contrasts.csv": top_condition,
        "top_qc_sensitive_results.csv": qcs,
    }

    for name, df in items.items():
        p = out_dir / name
        df.to_csv(p, index=False)
        paths[name] = p
    return paths


def md_table(df: pd.DataFrame, max_rows: int = 10, cols: list[str] | None = None) -> str:
    if df.empty:
        return "_No rows available._"
    out = df.copy().head(max_rows)
    if cols:
        out = out[[c for c in cols if c in out.columns]]
    # Keep markdown readable.
    for c in out.columns:
        out[c] = out[c].map(lambda x: clean_text(x))
    return out.to_markdown(index=False)


def compose_results_narrative(t: dict[str, Any], claims: pd.DataFrame, top_n: int) -> str:
    dataset = t["dataset"]
    candidates = t["candidates"]
    key = t["key"]

    n_sessions = dataset_value(dataset, "sessions")
    n_all = dataset_value(dataset, "all_phase_rows")
    n_core = dataset_value(dataset, "core_analysis_phase_rows")
    n_strict = dataset_value(dataset, "strict_multimodal_phase_rows")
    n_relaxed = dataset_value(dataset, "relaxed_multimodal_phase_rows")

    phase_c = candidate_subset(candidates, "phase_contrast", "primary")
    base_c = candidate_subset(candidates, "baseline_relative_change", "primary")
    cross_c = candidate_subset(candidates, "multimodal_correlation")
    cond_c = candidate_subset(candidates, "condition_contrast")

    lines = []
    lines.append("# NEUROSYNC Results Narrative\n")
    lines.append(f"_Generated: {utc_now_iso()}_\n")
    lines.append("## Overview\n")
    lines.append(
        f"The final analysis retained **{n_sessions} sessions**, **{n_all} total phase rows**, "
        f"**{n_core} core analysis phase rows**, **{n_strict} strict multimodal phase rows**, "
        f"and **{n_relaxed} relaxed multimodal phase rows**. The results package is built from the "
        "Layer-2 research tables and the final manuscript figure inventory.\n"
    )

    lines.append("## Main result pattern\n")
    lines.append(
        "The strongest evidence class is the within-session **protocol-stage response pattern**. "
        f"The high-confidence table contains **{len(phase_c)} primary protocol-stage findings**, "
        f"compared with **{len(base_c)} primary baseline-relative findings**, **{len(cross_c)} cross-modal association findings**, "
        f"and **{len(cond_c)} condition-contrast findings**.\n"
    )

    if cond_c.empty:
        lines.append(
            "No red-versus-blue condition-associated contrast survived the final high-confidence evidence filter. "
            "This should be reported as an absence of robust detected condition-associated effects under the present "
            "analysis specification, not as proof that the condition manipulation had no effect.\n"
        )

    if not phase_c.empty:
        lines.append("## Protocol-stage effects\n")
        lines.append(
            "The protocol-stage findings are within-session contrasts across task/rest/survey periods. "
            "They should not be described as pure stimulation-frequency effects. The strongest candidate findings were:\n"
        )
        for _, r in phase_c.head(top_n).iterrows():
            lines.append(f"- {row_summary(r)}.")
        lines.append("")

    if not base_c.empty:
        lines.append("## Baseline-relative changes\n")
        lines.append(
            "Baseline-relative analyses use phase 4 as the resting-baseline anchor. These findings describe phase-specific "
            "deviations from that anchor and should be interpreted as complementary to, not independent from, the phase-contrast results.\n"
        )
        for _, r in base_c.head(top_n).iterrows():
            lines.append(f"- {row_summary(r)}.")
        lines.append("")

    behavior_c = candidates.copy() if not candidates.empty else pd.DataFrame()
    if not behavior_c.empty:
        behavior_c["domain"] = [domain_from_feature(f, fam) for f, fam in zip(behavior_c["feature"], behavior_c.get("feature_family", ""))]
        behavior_c = behavior_c[behavior_c["domain"].isin(["facial behavior", "gesture/body behavior"])]
        if "abs_effect_size" in behavior_c.columns:
            behavior_c["abs_effect_size"] = pd.to_numeric(behavior_c["abs_effect_size"], errors="coerce")
            behavior_c = behavior_c.sort_values("abs_effect_size", ascending=False)
    if not behavior_c.empty:
        lines.append("## Camera-observed facial and gesture behavior\n")
        lines.append(
            "Camera-observed measures contributed interpretable behavioral proxies, including facial movement, "
            "mouth-opening, eye-opening, hand tracking, upper-body movement, and gesture activity. These variables "
            "should be interpreted as observable behavior, not emotion, attention, stress, or cognitive-load labels.\n"
        )
        for _, r in behavior_c.head(top_n).iterrows():
            lines.append(f"- {row_summary(r)}.")
        lines.append("")

    if not cross_c.empty:
        lines.append("## Cross-modal convergence\n")
        lines.append(
            "Cross-modal results were selective rather than global. The strongest associations involved convergence between "
            "wearable movement and camera-observed behavioral measures, with repeated-measures support where available.\n"
        )
        for _, r in cross_c.head(top_n).iterrows():
            rm = ""
            if "repeated_measures_supported" in r and not pd.isna(r["repeated_measures_supported"]):
                rm = f" Repeated-measures supported: {r['repeated_measures_supported']}."
            lines.append(f"- {row_summary(r)}.{rm}")
        lines.append("")

    lines.append("## Recommended claim hierarchy\n")
    lines.append(md_table(claims, max_rows=50, cols=["claim_id", "manuscript_section", "claim", "recommended_status", "figure_refs"]))
    lines.append("")

    lines.append("## Main interpretation boundaries\n")
    lines.append(
        "- Treat protocol-stage contrasts as task/rest/survey-stage differences, not pure frequency effects.\n"
        "- Treat camera-observed facial and gesture measures as behavioral proxies, not psychological state classifiers.\n"
        "- Treat cross-modal correlations as associations; emphasize repeated-measures-supported findings when available.\n"
        "- Treat the condition result as no robust detected condition-associated effect under this specification, not proof of no effect.\n"
        "- Treat baseline-relative results as anchored to phase 4 and not fully independent from the phase-contrast layer.\n"
    )

    return "\n".join(lines)


def caption_for_file(filename: str, t: dict[str, Any]) -> str:
    dataset = t["dataset"]
    candidates = t["candidates"]
    title = FIGURE_TITLE_BY_FILE.get(filename, filename.replace("_", " ").replace(".svg", ""))

    n_sessions = dataset_value(dataset, "sessions")
    n_core = dataset_value(dataset, "core_analysis_phase_rows")
    n_strict = dataset_value(dataset, "strict_multimodal_phase_rows")

    if filename == "fig_01_validated_multimodal_evidence_base.svg":
        return (
            f"**Figure 1. {title}.** Validated analysis flow from session-level inclusion to high-confidence "
            f"findings. The dataset retained {n_sessions} sessions, {n_core} core analysis phase rows, and "
            f"{n_strict} strict multimodal phase rows. The stacked bar summarizes where high-confidence findings "
            "are concentrated across neural, autonomic, observed behavioral, and cross-modal result classes."
        )

    if filename == "fig_02_protocol_stage_response_atlas.svg":
        return (
            f"**Figure 2. {title}.** Heatmap of within-session protocol-stage effects across selected high-priority "
            "features. Cell colors encode signed standardized within-session effect sizes, numbers show the corresponding "
            "effect estimate, and small dots mark cells that passed the final high-confidence manuscript-candidate filter. "
            "Contrasts are interpreted as protocol-stage differences rather than isolated frequency or causal effects."
        )

    if filename == "fig_03_camera_observed_behavioral_phenotyping.svg":
        return (
            f"**Figure 3. {title}.** Camera-observed facial and gesture/body behavior across protocol stages. "
            "The trajectory panel shows standardized phase profiles for selected observable behaviors, while the heatmap "
            "summarizes within-session effect sizes for observed behavioral contrasts. These measures are behavioral proxies "
            "and should not be interpreted as emotion, attention, stress, or cognitive-load labels."
        )

    if filename == "fig_04_baseline_relative_deviation_map.svg":
        return (
            f"**Figure 4. {title}.** Feature deviations relative to the phase 4 resting-baseline anchor. P4 is shown "
            "as the zero-reference column, and other phases represent baseline-relative change. Cell colors and values "
            "encode effect size; dots indicate high-confidence manuscript-candidate cells."
        )

    if filename == "fig_05_cross_modal_behavioral_convergence.svg":
        return (
            f"**Figure 5. {title}.** Repeated-measures-aware cross-modal convergence involving observed behavior and "
            "other physiological streams. The exemplar panel shows within-session centered deviations for the strongest "
            "association, while the ranked panel summarizes video-linked within-session associations. These findings are "
            "associational and not causal."
        )

    if filename == "fig_s01_condition_effect_landscape.svg":
        return (
            f"**Supplementary Figure S1. {title}.** Red-versus-blue condition-associated effect landscape by phase and "
            "feature. Cell values show Hedges g for red minus blue contrasts. This figure supports the conclusion that no "
            "condition contrast survived the final high-confidence filter under the present specification."
        )

    if filename == "fig_s02_qc_sensitivity_robustness.svg":
        return (
            f"**Supplementary Figure S2. {title}.** Robustness of results across quality-control tiers. Panel A summarizes "
            "the fraction of estimates stable across QC tiers by result class; Panel B lists the largest QC-sensitive estimates."
        )

    if filename == "fig_s03_extended_response_profiles.svg":
        return (
            f"**Supplementary Figure S3. {title}.** Extended standardized response profiles separated into EEG, autonomic "
            "physiology, facial behavior, and gesture/body behavior. The figure provides descriptive phase trajectories "
            "complementing the effect-size maps in the main figures."
        )

    return f"**{title}.** Caption requires manual review."


def compose_figure_captions(t: dict[str, Any]) -> str:
    inv = t["fig_inventory"].copy()
    if inv.empty:
        files = list(FIGURE_TITLE_BY_FILE.keys())
    elif "filename" in inv.columns:
        files = inv["filename"].dropna().tolist()
    else:
        files = list(FIGURE_TITLE_BY_FILE.keys())

    # Keep canonical order.
    order = {fn: i for i, fn in enumerate(FIGURE_TITLE_BY_FILE.keys())}
    files = sorted(files, key=lambda f: order.get(f, 999))

    lines = ["# Figure Captions\n", f"_Generated: {utc_now_iso()}_\n"]
    for fn in files:
        lines.append(caption_for_file(fn, t))
        lines.append("")
    lines.append("## Heatmap marker key\n")
    lines.append(
        "- Cell color encodes signed effect size.\n"
        "- Cell number is the corresponding effect-size estimate.\n"
        "- A small dot marks a cell retained by the final high-confidence manuscript-candidate filter.\n"
    )
    return "\n".join(lines)


def compose_guardrails(t: dict[str, Any]) -> str:
    lines = ["# Interpretation Guardrails\n", f"_Generated: {utc_now_iso()}_\n"]
    lines.append("## Required wording constraints\n")
    lines.append(
        "1. **Condition effects:** report no robust detected red-versus-blue condition-associated effects under the present "
        "analysis specification; do not state that condition had no effect.\n"
        "2. **Protocol-stage effects:** describe task/rest/survey period contrasts as protocol-stage differences; do not call "
        "Task 1 versus Task 2 a pure frequency effect unless the design and analysis isolate frequency from all other stage properties.\n"
        "3. **Camera-observed behavior:** describe face, mouth, eye, hand, and body measures as observed behavioral proxies; do not infer "
        "emotion, attention, fatigue, stress, cognitive load, or engagement without validated labels or a dedicated model.\n"
        "4. **Cross-modal associations:** describe associations and convergence; do not claim causality from correlations.\n"
        "5. **Baseline-relative effects:** state that P4 is the resting-baseline anchor; do not double-count baseline-relative results as independent discoveries when they mirror phase contrasts.\n"
        "6. **Quality control:** when a finding is used as a main claim, verify that it is robust to the relevant QC tier and that its interpretation scope is preserved.\n"
    )

    lines.append("## Recommended manuscript language\n")
    lines.append(
        "- Use: “camera-observed facial and gesture behavior.”\n"
        "- Use: “within-session protocol-stage differences.”\n"
        "- Use: “baseline-relative deviation from resting baseline.”\n"
        "- Use: “cross-modal convergence” or “cross-modal association.”\n"
        "- Avoid: “emotion recognition,” “attention detection,” “stress detection,” “video-based diagnosis,” or “causal effect” unless separately validated.\n"
    )

    lines.append("## Figure-specific cautions\n")
    lines.append(
        "- **Figure 2:** dots indicate final high-confidence cells, not a separate measurement.\n"
        "- **Figure 3:** behavior trajectories are descriptive proxies; avoid psychological-state labels.\n"
        "- **Figure 4:** P4 is zero by definition; it is included to show the baseline anchor.\n"
        "- **Figure 5:** repeated-measures centering reduces dependence but does not make associations causal.\n"
        "- **Supplementary S1:** condition-effect heatmap is supplementary because condition evidence is not the dominant result class.\n"
    )
    return "\n".join(lines)


def compose_html_index(outputs: Path, claims: pd.DataFrame, t: dict[str, Any]) -> str:
    inv = t["fig_inventory"].copy()
    fig_rows = ""
    if not inv.empty and "filename" in inv.columns:
        for _, r in inv.iterrows():
            fn = clean_text(r.get("filename", ""))
            rel = clean_text(r.get("relative_path", f"figures_svg/manuscript_final_candidates/{fn}"))
            title = FIGURE_TITLE_BY_FILE.get(fn, clean_text(r.get("title", fn)))
            fig_rows += f"<tr><td>{html.escape(title)}</td><td><code>{html.escape(rel)}</code></td></tr>\n"

    claim_rows = ""
    for _, r in claims.iterrows():
        claim_rows += (
            "<tr>"
            f"<td>{html.escape(clean_text(r.get('claim_id', '')))}</td>"
            f"<td>{html.escape(clean_text(r.get('manuscript_section', '')))}</td>"
            f"<td>{html.escape(clean_text(r.get('claim', '')))}</td>"
            f"<td>{html.escape(clean_text(r.get('figure_refs', '')))}</td>"
            "</tr>\n"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NEUROSYNC manuscript results pack</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #111827; }}
h1, h2 {{ letter-spacing: -0.02em; }}
table {{ border-collapse: collapse; width: 100%; margin: 16px 0 32px; }}
th, td {{ border-bottom: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; vertical-align: top; }}
th {{ background: #f8fafc; }}
code {{ background: #f3f4f6; padding: 2px 4px; border-radius: 4px; }}
.card {{ border: 1px solid #e5e7eb; border-radius: 12px; padding: 16px; margin: 16px 0; }}
</style>
</head>
<body>
<h1>NEUROSYNC manuscript results pack</h1>
<p>Generated: {html.escape(utc_now_iso())}</p>
<div class="card">
<h2>Core files</h2>
<ul>
<li><code>results_narrative.md</code></li>
<li><code>figure_captions.md</code></li>
<li><code>main_claims_and_evidence_table.csv</code></li>
<li><code>supplementary_results_table.csv</code></li>
<li><code>interpretation_guardrails.md</code></li>
</ul>
</div>
<h2>Main claims</h2>
<table>
<thead><tr><th>ID</th><th>Section</th><th>Claim</th><th>Figure</th></tr></thead>
<tbody>
{claim_rows}
</tbody>
</table>
<h2>Figures</h2>
<table>
<thead><tr><th>Figure</th><th>Path</th></tr></thead>
<tbody>
{fig_rows}
</tbody>
</table>
</body>
</html>
"""


def validate_pack(outputs: Path, written: list[Path], t: dict[str, Any]) -> dict[str, Any]:
    missing = [str(p) for p in written if not p.exists()]
    empty = [str(p) for p in written if p.exists() and p.stat().st_size == 0]
    warnings = []

    if t["candidates"].empty:
        warnings.append("research_manuscript_candidate_findings.csv is missing or empty.")
    if t["fig_inventory"].empty:
        warnings.append("Figure inventory is missing or empty; captions were generated from canonical expected filenames.")
    if t["figure_validation"] and not t["figure_validation"].get("validation_passed", True):
        warnings.append("Figure validation (figures step) did not pass according to manuscript_final_candidate_figures_validation_report.json.")
    if t["research_validation"] and not t["research_validation"].get("validation_passed", True):
        warnings.append("Research validation (analysis_matrix step) did not pass according to research_analysis_validation_report.json.")

    return {
        "script": "13_build_manuscript_results_pack.py",
        "run_timestamp_utc": utc_now_iso(),
        "validation_passed": len(missing) == 0 and len(empty) == 0,
        "missing_outputs": missing,
        "empty_outputs": empty,
        "warnings": warnings,
        "n_written_files": len(written),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build NEUROSYNC manuscript results pack from research outputs.")
    p.add_argument("--outputs", type=Path, default=Path("outputs"), help="Root outputs directory.")
    p.add_argument("--top-n", type=int, default=8, help="Number of top findings to include in narrative/top tables.")
    p.add_argument("--max-supplementary-rows", type=int, default=300, help="Maximum rows for supplementary_results_table.csv.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    outputs = args.outputs.resolve()
    paths = ensure_dirs(outputs)

    try:
        tables = load_tables(outputs)
    except Exception as exc:
        paths.manuscript.mkdir(parents=True, exist_ok=True)
        report = {
            "script": "13_build_manuscript_results_pack.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": False,
            "error": str(exc),
        }
        p = paths.manuscript / "manuscript_results_pack_validation_report.json"
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"ERROR: {exc}")
        return 1

    claims = make_claims(tables, args.top_n)
    supplementary = build_supplementary_table(tables, args.max_supplementary_rows)

    written: list[Path] = []

    claims_path = paths.manuscript / "main_claims_and_evidence_table.csv"
    claims.to_csv(claims_path, index=False)
    written.append(claims_path)

    supp_path = paths.manuscript / "supplementary_results_table.csv"
    supplementary.to_csv(supp_path, index=False)
    written.append(supp_path)

    top_paths = export_top_tables(tables, paths.manuscript, args.top_n)
    written.extend(top_paths.values())

    narrative_path = paths.manuscript / "results_narrative.md"
    narrative_path.write_text(compose_results_narrative(tables, claims, args.top_n), encoding="utf-8")
    written.append(narrative_path)

    captions_path = paths.manuscript / "figure_captions.md"
    captions_path.write_text(compose_figure_captions(tables), encoding="utf-8")
    written.append(captions_path)

    guardrails_path = paths.manuscript / "interpretation_guardrails.md"
    guardrails_path.write_text(compose_guardrails(tables), encoding="utf-8")
    written.append(guardrails_path)

    html_path = paths.manuscript / "results_pack_index.html"
    html_path.write_text(compose_html_index(outputs, claims, tables), encoding="utf-8")
    written.append(html_path)

    report = validate_pack(outputs, written, tables)
    report_path = paths.manuscript / "manuscript_results_pack_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    written.append(report_path)

    print("\nNEUROSYNC manuscript results pack completed.")
    print(f"Output directory: {paths.manuscript}")
    print("Created:")
    for p in written:
        print(f"  - {p}")
    if report["warnings"]:
        print("\nWarnings:")
        for w in report["warnings"]:
            print(f"  - {w}")
    return 0 if report["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
