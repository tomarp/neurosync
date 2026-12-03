#!/usr/bin/env python3
"""
NEUROSYNC PBC study: curated analysis matrix and research analysis layer

Purpose
-------
Convert the validated multimodal matrices into scientifically constrained
research-result tables.

This analysis layer is deliberately strict. It does not treat every
numeric integrated column as an outcome. It first constructs a curated analysis
matrix with interpretable outcome families, then runs statistics on those
curated features only.

Core scientific policy
----------------------
1. Unit of analysis is session × phase.
2. Core analysis starts at phase 3.
3. Phase 4 is the resting baseline for baseline-relative changes.
4. Task1 vs Task2 is a protocol-stage contrast, not a pure 10 Hz vs 40 Hz effect.
5. EEG is phase/block-level only; no ERP/ASSR/stimulus-locked claims.
6. Video features are behavioral proxies only, not stress/emotion/attention labels.
7. QC/duration/coverage/count fields are not tested as outcomes, except explicit
   video detection presence variables that are behavior/model-availability proxies.
8. Primary outcomes are curated and family-balanced.
9. Exploratory outcomes are allowed but labelled.
10. Strict and relaxed QC tiers are both produced for sensitivity.

Inputs
------
outputs/matrices/multimodal/multimodal_phase_features.csv
outputs/matrices/multimodal/multimodal_session_features.csv
outputs/matrices/multimodal/multimodal_feature_dictionary.csv
outputs/validation/integrated_output_validation_report.json

Outputs
-------
outputs/results/research_curated_analysis_matrix.csv
outputs/results/research_dataset_evidence_table.csv
outputs/results/research_phase_descriptives.csv
outputs/results/research_condition_contrasts.csv
outputs/results/research_phase_contrasts.csv
outputs/results/research_baseline_relative_changes.csv
outputs/results/research_multimodal_correlations.csv
outputs/results/research_qc_sensitivity.csv
outputs/results/research_feature_selection_summary.csv
outputs/results/research_key_findings_summary.csv
outputs/results/research_robust_findings_table.csv
outputs/results/research_multimodal_repeated_measures_correlations.csv
outputs/results/research_manuscript_candidate_findings.csv
outputs/validation/research_analysis_validation_report.json
outputs/report_fragments/research_results_fragment.html
outputs/figures_svg/research/fig_research_condition_effect_map.svg
outputs/figures_svg/research/fig_research_phase_contrast_map.svg
outputs/figures_svg/research/fig_research_multimodal_correlation_map.svg
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except Exception:
    stats = None
    SCIPY_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    plt = None
    MATPLOTLIB_AVAILABLE = False


ID_COLS = ["session_id", "participant_id", "light_condition", "time_cluster"]
PHASE_COLS = [
    "phase_order",
    "phase_name",
    "phase_type",
    "start_time_local",
    "end_time_local",
    "duration_min",
]
CORE_COL = "analysis_include_core_phase"
STRICT_COL = "analysis_include_multimodal_strict"
RELAXED_COL = "analysis_include_multimodal_relaxed"

PHASE_CONTRASTS = [
    (3, 4, "acclimation_vs_resting_baseline"),
    (4, 5, "resting_baseline_vs_task1_protocol_stage"),
    (4, 7, "resting_baseline_vs_task2_protocol_stage"),
    (5, 7, "task1_vs_task2_protocol_stage"),
    (5, 6, "task1_vs_post_task1_survey_period"),
    (7, 8, "task2_vs_post_task2_close_period"),
]

PRIMARY_OUTCOME_ORDER = [
    "empatica_eda_mean",
    "empatica_eda_slope_per_min",
    "empatica_temp_mean",
    "empatica_temp_slope_per_min",
    "empatica_acc_enmo_mean",
    "empatica_acc_high_motion_pct",
    "empatica_bvp_abs_mean",
    "eeg_delta_relative_power_mean_all_channels",
    "eeg_theta_relative_power_mean_all_channels",
    "eeg_alpha_relative_power_mean_all_channels",
    "eeg_beta_relative_power_mean_all_channels",
    "eeg_gamma_relative_power_mean_all_channels",
    "eeg_alpha_beta_ratio_relative_power_all_channels",
    "eeg_theta_beta_ratio_relative_power_all_channels",
    "eeg_frontal_alpha_relative_power_mean",
    "eeg_temporal_alpha_relative_power_mean",
    "video_behavior_face_presence_pct",
    "video_behavior_pose_presence_pct",
    "video_behavior_hand_presence_pct",
    "video_behavior_both_hands_presence_pct",
    "video_behavior_mouth_openness_mean",
    "video_behavior_eye_openness_mean",
    "video_behavior_upper_body_motion_mean",
    "video_behavior_hand_motion_mean",
    "video_behavior_gesture_activity_mean",
]

# Survey columns are included if they exist and are numeric, but marked exploratory
# unless explicitly whitelisted later.
SURVEY_PREFIX = "survey_"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for rel in ["results", "validation", "report_fragments", "figures_svg/research", "logs"]:
        (outputs / rel).mkdir(parents=True, exist_ok=True)


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required input empty: {path}")
    return pd.read_csv(path)


def read_json_optional(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def values(x: Any) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def iqr(arr: np.ndarray) -> float:
    arr = values(arr)
    if len(arr) == 0:
        return np.nan
    q75, q25 = np.percentile(arr, [75, 25])
    return float(q75 - q25)


def fdr_bh(pvals: Iterable[float]) -> np.ndarray:
    p = np.asarray([np.nan if v is None else v for v in pvals], dtype=float)
    out = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    if mask.sum() == 0:
        return out
    pv = p[mask]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.minimum(adj, 1.0)
    tmp = np.empty_like(adj)
    tmp[order] = adj
    out[mask] = tmp
    return out


def bootstrap_mean_ci(arr: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    arr = values(arr)
    if len(arr) < 2:
        return np.nan, np.nan
    vals = np.empty(n_boot)
    for i in range(n_boot):
        vals[i] = rng.choice(arr, len(arr), replace=True).mean()
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    a = values(a)
    b = values(b)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    vals = np.empty(n_boot)
    for i in range(n_boot):
        vals[i] = rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_paired_ci(diff: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    diff = values(diff)
    if len(diff) < 2:
        return np.nan, np.nan
    vals = np.empty(n_boot)
    for i in range(n_boot):
        vals[i] = rng.choice(diff, len(diff), replace=True).mean()
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_rho_ci(x: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 5:
        return np.nan, np.nan
    vals = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r, _ = spearman(x[idx], y[idx])
        if np.isfinite(r):
            vals.append(r)
    if len(vals) < 10:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    a = values(a)
    b = values(b)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan
    v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    if pooled <= 0 or not np.isfinite(pooled):
        return np.nan
    d = (np.mean(a) - np.mean(b)) / math.sqrt(pooled)
    correction = 1 - 3 / (4 * (n1 + n2) - 9)
    return float(d * correction)


def paired_dz(diff: np.ndarray) -> float:
    diff = values(diff)
    if len(diff) < 2:
        return np.nan
    sd = np.std(diff, ddof=1)
    if sd <= 0 or not np.isfinite(sd):
        return np.nan
    return float(np.mean(diff) / sd)


def mann_whitney_p(a: np.ndarray, b: np.ndarray) -> float:
    a = values(a)
    b = values(b)
    if len(a) < 2 or len(b) < 2 or not SCIPY_AVAILABLE:
        return np.nan
    try:
        return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def paired_p(diff: np.ndarray) -> float:
    diff = values(diff)
    diff = diff[diff != 0]
    if len(diff) < 2:
        return np.nan
    if SCIPY_AVAILABLE:
        try:
            return float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        except Exception:
            pass
    n = len(diff)
    n_pos = int((diff > 0).sum())
    k = min(n_pos, n - n_pos)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, p))


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xx = pd.to_numeric(pd.Series(x), errors="coerce")
    yy = pd.to_numeric(pd.Series(y), errors="coerce")
    mask = xx.notna() & yy.notna()
    xx = xx[mask].to_numpy(float)
    yy = yy[mask].to_numpy(float)
    if len(xx) < 3 or np.std(xx) == 0 or np.std(yy) == 0:
        return np.nan, np.nan
    if SCIPY_AVAILABLE:
        try:
            res = stats.spearmanr(xx, yy)
            return float(res.correlation), float(res.pvalue)
        except Exception:
            pass
    rx = pd.Series(xx).rank().to_numpy(float)
    ry = pd.Series(yy).rank().to_numpy(float)
    return float(np.corrcoef(rx, ry)[0, 1]), np.nan


def source_feature_exists(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and pd.api.types.is_numeric_dtype(df[col])


def find_eeg_cols(df: pd.DataFrame, band: str, metric: str = "relative_power_mean") -> list[str]:
    # 09 integration creates names such as eeg_af7_alpha_relative_power_mean
    # and may also contain absolute power names.
    pattern = re.compile(rf"^eeg_.*_{re.escape(band)}_{re.escape(metric)}$")
    return [c for c in df.columns if pattern.search(c) and pd.api.types.is_numeric_dtype(df[c])]


def build_curated_matrix(phase: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a curated research matrix. This prevents QC/coverage/duration columns from
    entering the inferential result layer as outcomes.

    Returns:
        curated_df: identifier + inclusion columns + curated outcome features
        feature_map: provenance/definition table
    """
    keep_ids = [c for c in ID_COLS + PHASE_COLS + [CORE_COL, STRICT_COL, RELAXED_COL] if c in phase.columns]
    cur = phase[keep_ids].copy()
    rows = []

    def add_feature(new_col: str, source_cols: list[str], family: str, analysis_role: str, description: str) -> None:
        existing = [c for c in source_cols if c in phase.columns and pd.api.types.is_numeric_dtype(phase[c])]
        if not existing:
            rows.append({
                "research_feature": new_col,
                "source_columns": "",
                "family": family,
                "analysis_role": analysis_role,
                "included": False,
                "reason": "source_columns_missing",
                "description": description,
            })
            return
        if len(existing) == 1:
            cur[new_col] = safe_numeric(phase[existing[0]])
            transform = "copy"
        else:
            cur[new_col] = phase[existing].apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=True)
            transform = "row_mean_across_sources"
        rows.append({
            "research_feature": new_col,
            "source_columns": ";".join(existing),
            "family": family,
            "analysis_role": analysis_role,
            "included": True,
            "reason": transform,
            "description": description,
        })

    # Empatica curated outcomes.
    add_feature("empatica_eda_mean", ["empatica_eda_mean"], "empatica_eda", "primary", "Mean electrodermal activity within phase.")
    add_feature("empatica_eda_slope_per_min", ["empatica_eda_slope_per_min"], "empatica_eda", "primary", "EDA linear trend per minute within phase.")
    add_feature("empatica_temp_mean", ["empatica_temp_mean"], "empatica_temperature", "primary", "Mean skin temperature within phase.")
    add_feature("empatica_temp_slope_per_min", ["empatica_temp_slope_per_min"], "empatica_temperature", "primary", "Skin-temperature trend per minute within phase.")
    add_feature("empatica_acc_enmo_mean", ["empatica_acc_enmo_mean"], "empatica_motion", "primary", "Mean accelerometer ENMO/motion burden within phase.")
    add_feature("empatica_acc_high_motion_pct", ["empatica_acc_high_motion_pct"], "empatica_motion", "primary", "Percentage of high-motion samples/windows within phase.")
    add_feature("empatica_bvp_abs_mean", ["empatica_bvp_abs_mean"], "empatica_bvp", "primary", "Mean absolute BVP amplitude proxy within phase.")

    # EEG band summaries across channels.
    for band in ["delta", "theta", "alpha", "beta", "gamma"]:
        rel_cols = find_eeg_cols(phase, band, "relative_power_mean")
        abs_cols = find_eeg_cols(phase, band, "absolute_power_mean")
        add_feature(
            f"eeg_{band}_relative_power_mean_all_channels",
            rel_cols,
            "eeg_bandpower",
            "primary",
            f"Mean {band} relative power across available EEG channels.",
        )
        # Absolute power is exploratory to reduce dominance.
        add_feature(
            f"eeg_{band}_absolute_power_mean_all_channels",
            abs_cols,
            "eeg_bandpower",
            "exploratory",
            f"Mean {band} absolute power across available EEG channels.",
        )

    # EEG regional summaries if channel-specific columns exist.
    frontal_channels = ["af7", "af8"]
    temporal_channels = ["tp9", "tp10"]
    for band in ["theta", "alpha", "beta"]:
        frontal = []
        temporal = []
        for ch in frontal_channels:
            c = f"eeg_{ch}_{band}_relative_power_mean"
            if c in phase.columns:
                frontal.append(c)
        for ch in temporal_channels:
            c = f"eeg_{ch}_{band}_relative_power_mean"
            if c in phase.columns:
                temporal.append(c)
        add_feature(
            f"eeg_frontal_{band}_relative_power_mean",
            frontal,
            "eeg_regional_bandpower",
            "exploratory",
            f"Mean frontal {band} relative power from AF7/AF8.",
        )
        add_feature(
            f"eeg_temporal_{band}_relative_power_mean",
            temporal,
            "eeg_regional_bandpower",
            "exploratory",
            f"Mean temporal {band} relative power from TP9/TP10.",
        )

    # EEG ratios from curated all-channel relative power.
    if "eeg_alpha_relative_power_mean_all_channels" in cur.columns and "eeg_beta_relative_power_mean_all_channels" in cur.columns:
        beta = cur["eeg_beta_relative_power_mean_all_channels"].replace(0, np.nan)
        cur["eeg_alpha_beta_ratio_relative_power_all_channels"] = cur["eeg_alpha_relative_power_mean_all_channels"] / beta
        rows.append({
            "research_feature": "eeg_alpha_beta_ratio_relative_power_all_channels",
            "source_columns": "eeg_alpha_relative_power_mean_all_channels;eeg_beta_relative_power_mean_all_channels",
            "family": "eeg_band_ratio",
            "analysis_role": "exploratory",
            "included": True,
            "reason": "derived_ratio",
            "description": "Alpha/beta relative-power ratio across all channels.",
        })
    if "eeg_theta_relative_power_mean_all_channels" in cur.columns and "eeg_beta_relative_power_mean_all_channels" in cur.columns:
        beta = cur["eeg_beta_relative_power_mean_all_channels"].replace(0, np.nan)
        cur["eeg_theta_beta_ratio_relative_power_all_channels"] = cur["eeg_theta_relative_power_mean_all_channels"] / beta
        rows.append({
            "research_feature": "eeg_theta_beta_ratio_relative_power_all_channels",
            "source_columns": "eeg_theta_relative_power_mean_all_channels;eeg_beta_relative_power_mean_all_channels",
            "family": "eeg_band_ratio",
            "analysis_role": "exploratory",
            "included": True,
            "reason": "derived_ratio",
            "description": "Theta/beta relative-power ratio across all channels.",
        })

    # Video behavior proxies.
    video_cols = [
        ("video_behavior_face_presence_pct", "Face landmark/model availability within phase."),
        ("video_behavior_pose_presence_pct", "Pose landmark/model availability within phase."),
        ("video_behavior_hand_presence_pct", "Any-hand detection availability within phase."),
        ("video_behavior_both_hands_presence_pct", "Both-hand detection availability within phase."),
        ("video_behavior_mouth_openness_mean", "Mouth openness geometry proxy."),
        ("video_behavior_eye_openness_mean", "Eye openness geometry proxy."),
        ("video_behavior_face_motion_mean", "Face landmark motion proxy."),
        ("video_behavior_upper_body_motion_mean", "Upper-body pose motion proxy."),
        ("video_behavior_hand_motion_mean", "Hand landmark motion proxy."),
        ("video_behavior_gesture_activity_mean", "Composite hand/gesture activity proxy."),
    ]
    for col, desc in video_cols:
        add_feature(col, [col], "video_behavior", "primary", desc)

    # Survey numeric columns: include as exploratory only. These are sparse by phase.
    for col in phase.columns:
        if col.startswith(SURVEY_PREFIX) and pd.api.types.is_numeric_dtype(phase[col]) and col not in cur.columns:
            lc = col.lower()
            if any(x in lc for x in ["qc", "coverage", "valid_pct", "n_samples"]):
                continue
            add_feature(col, [col], "survey", "exploratory", "Survey-derived numeric score mapped to phase when available.")

    fmap = pd.DataFrame(rows)
    if not fmap.empty:
        # Final inclusion check: feature must exist, numeric, have enough non-missing values, and non-zero variance.
        included = []
        reasons = []
        non_missing = []
        stds = []
        for _, r in fmap.iterrows():
            feat = r["research_feature"]
            ok = bool(r["included"]) and feat in cur.columns and pd.api.types.is_numeric_dtype(cur[feat])
            n = int(cur[feat].notna().sum()) if ok else 0
            sd = float(cur[feat].std(skipna=True)) if ok and n > 1 else np.nan
            if not ok:
                included.append(False)
                reasons.append(r["reason"])
            elif n < 8:
                included.append(False)
                reasons.append("insufficient_non_missing_values")
            elif np.isfinite(sd) and sd <= 0:
                included.append(False)
                reasons.append("zero_variance")
            else:
                included.append(True)
                reasons.append(r["reason"])
            non_missing.append(n)
            stds.append(sd)
        fmap["included_final"] = included
        fmap["final_reason"] = reasons
        fmap["non_missing_n"] = non_missing
        fmap["std"] = stds

    # Drop curated columns that failed final inclusion.
    good_features = fmap.loc[fmap["included_final"], "research_feature"].tolist() if not fmap.empty else []
    cur = cur[keep_ids + good_features].copy()
    return cur, fmap


def feature_family_from_map(feature_map: pd.DataFrame) -> dict[str, str]:
    if feature_map.empty:
        return {}
    return dict(zip(feature_map["research_feature"], feature_map["family"]))


def feature_role_from_map(feature_map: pd.DataFrame) -> dict[str, str]:
    if feature_map.empty:
        return {}
    return dict(zip(feature_map["research_feature"], feature_map["analysis_role"]))


def subset_tier(df: pd.DataFrame, tier: str, start_phase: int) -> pd.DataFrame:
    core = bool_series(df[CORE_COL]) if CORE_COL in df else df["phase_order"] >= start_phase
    if tier == "strict":
        include = bool_series(df[STRICT_COL]) if STRICT_COL in df else core
    elif tier == "relaxed":
        include = bool_series(df[RELAXED_COL]) if RELAXED_COL in df else core
    elif tier == "core":
        include = core
    else:
        raise ValueError(f"Unknown QC tier: {tier}")
    return df[core & include].copy()


def build_dataset_evidence(curated: pd.DataFrame, session_df: pd.DataFrame, start_phase: int) -> pd.DataFrame:
    core = bool_series(curated[CORE_COL]) if CORE_COL in curated else curated["phase_order"] >= start_phase
    strict = bool_series(curated[STRICT_COL]) if STRICT_COL in curated else pd.Series(False, index=curated.index)
    relaxed = bool_series(curated[RELAXED_COL]) if RELAXED_COL in curated else pd.Series(False, index=curated.index)
    rows = [
        ("sessions", int(session_df["session_id"].nunique()), 40, "validated session-level backbone"),
        ("all_phase_rows", int(len(curated)), 320, "all timeline phases retained"),
        ("core_analysis_phase_rows", int(core.sum()), 240, "phases 3-8 only"),
        ("strict_multimodal_phase_rows", int(strict.sum()), int(core.sum()), "strict QC multimodal inclusion"),
        ("relaxed_multimodal_phase_rows", int(relaxed.sum()), int(core.sum()), "relaxed QC multimodal inclusion"),
    ]
    out = []
    for name, count, ref, interp in rows:
        out.append({
            "evidence_unit": name,
            "count": count,
            "reference_count": ref,
            "pct_of_reference": round(100 * count / ref, 6) if ref else np.nan,
            "interpretation": interp,
        })
    return pd.DataFrame(out)


def compute_phase_descriptives(curated: pd.DataFrame, features: list[str], feature_map: pd.DataFrame, tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    fam = feature_family_from_map(feature_map)
    role = feature_role_from_map(feature_map)
    rng = np.random.default_rng(args.random_seed + 1)
    rows = []
    for tier in tiers:
        df = subset_tier(curated, tier, args.analysis_start_phase_order)
        for feat in features:
            for phase_order, g in df.groupby("phase_order"):
                arr = values(g[feat])
                lo, hi = bootstrap_mean_ci(arr, args.bootstrap_iters, rng)
                rows.append({
                    "qc_tier": tier,
                    "analysis_role": role.get(feat, "unknown"),
                    "feature": feat,
                    "feature_family": fam.get(feat, "unknown"),
                    "phase_order": int(phase_order),
                    "phase_name": g["phase_name"].dropna().iloc[0] if "phase_name" in g and g["phase_name"].notna().any() else None,
                    "n": int(len(arr)),
                    "mean": float(np.mean(arr)) if len(arr) else np.nan,
                    "median": float(np.median(arr)) if len(arr) else np.nan,
                    "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else np.nan,
                    "iqr": iqr(arr),
                    "mean_ci95_low": lo,
                    "mean_ci95_high": hi,
                })
    return pd.DataFrame(rows)


def compute_condition_contrasts(curated: pd.DataFrame, features: list[str], feature_map: pd.DataFrame, tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    fam = feature_family_from_map(feature_map)
    role = feature_role_from_map(feature_map)
    rng = np.random.default_rng(args.random_seed + 2)
    rows = []
    for tier in tiers:
        df = subset_tier(curated, tier, args.analysis_start_phase_order)
        for feat in features:
            for phase_order, g in df.groupby("phase_order"):
                red = values(g.loc[g["light_condition"].astype(str).str.lower() == "red", feat])
                blue = values(g.loc[g["light_condition"].astype(str).str.lower() == "blue", feat])
                if len(red) < args.min_n_per_group or len(blue) < args.min_n_per_group:
                    continue
                lo, hi = bootstrap_diff_ci(red, blue, args.bootstrap_iters, rng)
                rows.append({
                    "qc_tier": tier,
                    "analysis_role": role.get(feat, "unknown"),
                    "feature": feat,
                    "feature_family": fam.get(feat, "unknown"),
                    "phase_order": int(phase_order),
                    "phase_name": g["phase_name"].dropna().iloc[0] if "phase_name" in g and g["phase_name"].notna().any() else None,
                    "n_red": int(len(red)),
                    "n_blue": int(len(blue)),
                    "mean_red": float(np.mean(red)),
                    "mean_blue": float(np.mean(blue)),
                    "median_red": float(np.median(red)),
                    "median_blue": float(np.median(blue)),
                    "difference_red_minus_blue": float(np.mean(red) - np.mean(blue)),
                    "difference_ci95_low": lo,
                    "difference_ci95_high": hi,
                    "hedges_g_red_minus_blue": hedges_g(red, blue),
                    "p_value_mann_whitney": mann_whitney_p(red, blue),
                    "interpretation_scope": "condition-associated difference within phase; non-causal association",
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value_within_qc_tier_and_role"] = np.nan
        for (tier, analysis_role), idx in out.groupby(["qc_tier", "analysis_role"]).groups.items():
            out.loc[idx, "fdr_p_value_within_qc_tier_and_role"] = fdr_bh(out.loc[idx, "p_value_mann_whitney"])
    return out


def compute_phase_contrasts(curated: pd.DataFrame, features: list[str], feature_map: pd.DataFrame, tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    fam = feature_family_from_map(feature_map)
    role = feature_role_from_map(feature_map)
    rng = np.random.default_rng(args.random_seed + 3)
    rows = []
    for tier in tiers:
        df = subset_tier(curated, tier, args.analysis_start_phase_order)
        for feat in features:
            for p0, p1, label in PHASE_CONTRASTS:
                wide = df[df["phase_order"].isin([p0, p1])].pivot_table(index="session_id", columns="phase_order", values=feat, aggfunc="mean")
                if p0 not in wide.columns or p1 not in wide.columns:
                    continue
                pair = wide[[p0, p1]].dropna()
                if len(pair) < args.min_paired_n:
                    continue
                diff = values(pair[p1] - pair[p0])
                lo, hi = bootstrap_paired_ci(diff, args.bootstrap_iters, rng)
                rows.append({
                    "qc_tier": tier,
                    "analysis_role": role.get(feat, "unknown"),
                    "feature": feat,
                    "feature_family": fam.get(feat, "unknown"),
                    "contrast": label,
                    "reference_phase_order": int(p0),
                    "comparison_phase_order": int(p1),
                    "n_paired_sessions": int(len(diff)),
                    "mean_reference": float(pair[p0].mean()),
                    "mean_comparison": float(pair[p1].mean()),
                    "mean_difference_comparison_minus_reference": float(np.mean(diff)),
                    "difference_ci95_low": lo,
                    "difference_ci95_high": hi,
                    "paired_dz": paired_dz(diff),
                    "p_value_paired": paired_p(diff),
                    "interpretation_scope": "within-session protocol-stage contrast; not pure frequency or causal effect",
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value_within_qc_tier_and_role"] = np.nan
        for (tier, analysis_role), idx in out.groupby(["qc_tier", "analysis_role"]).groups.items():
            out.loc[idx, "fdr_p_value_within_qc_tier_and_role"] = fdr_bh(out.loc[idx, "p_value_paired"])
    return out


def compute_baseline_relative(curated: pd.DataFrame, features: list[str], feature_map: pd.DataFrame, tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    fam = feature_family_from_map(feature_map)
    role = feature_role_from_map(feature_map)
    rng = np.random.default_rng(args.random_seed + 4)
    rows = []
    for tier in tiers:
        df = subset_tier(curated, tier, args.analysis_start_phase_order)
        for feat in features:
            wide = df.pivot_table(index=["session_id", "light_condition", "time_cluster"], columns="phase_order", values=feat, aggfunc="mean").reset_index()
            if args.baseline_phase_order not in wide.columns:
                continue
            phases = [c for c in wide.columns if isinstance(c, (int, np.integer)) and c != args.baseline_phase_order]
            for p in sorted(phases):
                diff = values(pd.to_numeric(wide[p], errors="coerce") - pd.to_numeric(wide[args.baseline_phase_order], errors="coerce"))
                if len(diff) < args.min_paired_n:
                    continue
                lo, hi = bootstrap_paired_ci(diff, args.bootstrap_iters, rng)
                rows.append({
                    "qc_tier": tier,
                    "analysis_role": role.get(feat, "unknown"),
                    "feature": feat,
                    "feature_family": fam.get(feat, "unknown"),
                    "baseline_phase_order": int(args.baseline_phase_order),
                    "comparison_phase_order": int(p),
                    "n_sessions": int(len(diff)),
                    "mean_delta_vs_baseline": float(np.mean(diff)),
                    "median_delta_vs_baseline": float(np.median(diff)),
                    "sd_delta_vs_baseline": float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan,
                    "delta_ci95_low": lo,
                    "delta_ci95_high": hi,
                    "paired_dz_delta_vs_baseline": paired_dz(diff),
                    "p_value_delta_nonzero": paired_p(diff),
                    "interpretation_scope": "phase change relative to phase 4 resting baseline",
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value_within_qc_tier_and_role"] = np.nan
        for (tier, analysis_role), idx in out.groupby(["qc_tier", "analysis_role"]).groups.items():
            out.loc[idx, "fdr_p_value_within_qc_tier_and_role"] = fdr_bh(out.loc[idx, "p_value_delta_nonzero"])
    return out


def select_corr_features(features: list[str], feature_map: pd.DataFrame, max_per_family: int) -> list[str]:
    if feature_map.empty:
        return features[:max_per_family]
    included = feature_map[feature_map["included_final"]].copy()
    included = included[included["research_feature"].isin(features)]
    out = []
    for fam in [
        "empatica_eda",
        "empatica_temperature",
        "empatica_motion",
        "empatica_bvp",
        "eeg_bandpower",
        "eeg_band_ratio",
        "eeg_regional_bandpower",
        "video_behavior",
        "survey",
    ]:
        sub = included[included["family"] == fam].copy()
        sub["role_rank"] = sub["analysis_role"].map({"primary": 0, "exploratory": 1}).fillna(9)
        sub = sub.sort_values(["role_rank", "non_missing_n"], ascending=[True, False])
        out.extend(sub["research_feature"].head(max_per_family).tolist())
    return out


def compute_correlations(curated: pd.DataFrame, features: list[str], feature_map: pd.DataFrame, tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    fam = feature_family_from_map(feature_map)
    role = feature_role_from_map(feature_map)
    rng = np.random.default_rng(args.random_seed + 5)
    corr_features = select_corr_features(features, feature_map, args.max_corr_features_per_family)
    allowed = {
        ("empatica_eda", "eeg_bandpower"),
        ("empatica_eda", "eeg_band_ratio"),
        ("empatica_eda", "eeg_regional_bandpower"),
        ("empatica_eda", "video_behavior"),
        ("empatica_temperature", "video_behavior"),
        ("empatica_motion", "video_behavior"),
        ("empatica_bvp", "eeg_bandpower"),
        ("eeg_bandpower", "video_behavior"),
        ("eeg_band_ratio", "video_behavior"),
        ("eeg_regional_bandpower", "video_behavior"),
        ("survey", "empatica_eda"),
        ("survey", "eeg_bandpower"),
        ("survey", "eeg_band_ratio"),
        ("survey", "video_behavior"),
    }
    rows = []
    for tier in tiers:
        df = subset_tier(curated, tier, args.analysis_start_phase_order)
        for i, f1 in enumerate(corr_features):
            for f2 in corr_features[i + 1:]:
                fam1, fam2 = fam.get(f1, "unknown"), fam.get(f2, "unknown")
                if fam1 == fam2:
                    continue
                if (fam1, fam2) not in allowed and (fam2, fam1) not in allowed:
                    continue
                sub = df[["session_id", "phase_order", f1, f2]].copy()
                sub[f1] = safe_numeric(sub[f1])
                sub[f2] = safe_numeric(sub[f2])
                sub = sub.dropna(subset=[f1, f2])
                if len(sub) < args.min_corr_n:
                    continue
                x, y = sub[f1].to_numpy(float), sub[f2].to_numpy(float)
                if np.std(x) == 0 or np.std(y) == 0:
                    continue
                rho, p = spearman(x, y)
                lo, hi = bootstrap_rho_ci(x, y, args.bootstrap_iters, rng)
                rows.append({
                    "qc_tier": tier,
                    "feature_x": f1,
                    "feature_x_family": fam1,
                    "feature_x_role": role.get(f1, "unknown"),
                    "feature_y": f2,
                    "feature_y_family": fam2,
                    "feature_y_role": role.get(f2, "unknown"),
                    "n_session_phase_rows": int(len(sub)),
                    "n_sessions": int(sub["session_id"].nunique()),
                    "spearman_rho": rho,
                    "rho_ci95_low": lo,
                    "rho_ci95_high": hi,
                    "p_value_spearman": p,
                    "interpretation_scope": "cross-modal association across valid session-phase rows; not causal",
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value_within_qc_tier"] = np.nan
        for tier, idx in out.groupby("qc_tier").groups.items():
            out.loc[idx, "fdr_p_value_within_qc_tier"] = fdr_bh(out.loc[idx, "p_value_spearman"])
        out = out.sort_values(["qc_tier", "fdr_p_value_within_qc_tier", "spearman_rho"], ascending=[True, True, False])
    return out



def pearson_r(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")
    mask = x.notna() & y.notna()
    x = x[mask].to_numpy(float)
    y = y[mask].to_numpy(float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    if SCIPY_AVAILABLE:
        try:
            res = stats.pearsonr(x, y)
            return float(res.statistic), float(res.pvalue)
        except Exception:
            pass
    return float(np.corrcoef(x, y)[0, 1]), np.nan


def repeated_measures_corr_features(features: list[str], feature_map: pd.DataFrame, max_per_family: int) -> list[str]:
    """
    Use the same family-balanced feature logic as the ordinary correlation table,
    but keep it compact for repeated-measures-aware association analysis.
    """
    return select_corr_features(features, feature_map, max_per_family)


def cluster_bootstrap_corr_ci(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    session_col: str,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """
    Cluster bootstrap over sessions. The centered residual values are assumed to
    have already been computed. This respects the fact that rows from the same
    session are not independent.
    """
    if df.empty or df[session_col].nunique() < 4:
        return np.nan, np.nan
    sessions = df[session_col].dropna().unique()
    vals = []
    for _ in range(n_boot):
        sampled_sessions = rng.choice(sessions, size=len(sessions), replace=True)
        pieces = []
        for sid in sampled_sessions:
            pieces.append(df[df[session_col] == sid])
        boot = pd.concat(pieces, ignore_index=True)
        r, _ = pearson_r(boot[x_col], boot[y_col])
        if np.isfinite(r):
            vals.append(r)
    if len(vals) < 10:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def compute_repeated_measures_correlations(
    curated: pd.DataFrame,
    features: list[str],
    feature_map: pd.DataFrame,
    tiers: list[str],
    args: argparse.Namespace,
) -> pd.DataFrame:
    """
    Conservative repeated-measures-aware association analysis.

    Method:
    1. Restrict to valid core phase rows by QC tier.
    2. For each feature pair, center each feature within session:
          x_centered = x - mean(x within session)
          y_centered = y - mean(y within session)
    3. Correlate centered residuals. This estimates within-session covariation
       and avoids treating raw session × phase rows as fully independent.
    4. Use cluster bootstrap over sessions for uncertainty.

    This is not a full mixed-effects model, but it is a stricter and more
    scientifically defensible check than ordinary pooled Spearman correlation.
    """
    fam = feature_family_from_map(feature_map)
    role = feature_role_from_map(feature_map)
    rng = np.random.default_rng(args.random_seed + 6)
    corr_features = repeated_measures_corr_features(features, feature_map, args.max_corr_features_per_family)

    allowed = {
        ("empatica_eda", "eeg_bandpower"),
        ("empatica_eda", "eeg_band_ratio"),
        ("empatica_eda", "eeg_regional_bandpower"),
        ("empatica_eda", "video_behavior"),
        ("empatica_temperature", "video_behavior"),
        ("empatica_motion", "video_behavior"),
        ("empatica_bvp", "eeg_bandpower"),
        ("eeg_bandpower", "video_behavior"),
        ("eeg_band_ratio", "video_behavior"),
        ("eeg_regional_bandpower", "video_behavior"),
        ("survey", "empatica_eda"),
        ("survey", "eeg_bandpower"),
        ("survey", "eeg_band_ratio"),
        ("survey", "video_behavior"),
    }

    rows = []
    for tier in tiers:
        df0 = subset_tier(curated, tier, args.analysis_start_phase_order)
        for i, f1 in enumerate(corr_features):
            for f2 in corr_features[i + 1:]:
                fam1, fam2 = fam.get(f1, "unknown"), fam.get(f2, "unknown")
                if fam1 == fam2:
                    continue
                if (fam1, fam2) not in allowed and (fam2, fam1) not in allowed:
                    continue

                sub = df0[["session_id", "phase_order", f1, f2]].copy()
                sub[f1] = safe_numeric(sub[f1])
                sub[f2] = safe_numeric(sub[f2])
                sub = sub.dropna(subset=[f1, f2])
                if len(sub) < args.min_corr_n or sub["session_id"].nunique() < 6:
                    continue

                # Need at least two valid rows in a session to estimate within-session deviations.
                counts = sub.groupby("session_id").size()
                valid_sessions = counts[counts >= 2].index
                sub = sub[sub["session_id"].isin(valid_sessions)].copy()
                if len(sub) < args.min_corr_n or sub["session_id"].nunique() < 6:
                    continue

                sub["x_centered"] = sub[f1] - sub.groupby("session_id")[f1].transform("mean")
                sub["y_centered"] = sub[f2] - sub.groupby("session_id")[f2].transform("mean")
                sub = sub.dropna(subset=["x_centered", "y_centered"])
                if len(sub) < args.min_corr_n:
                    continue
                if sub["x_centered"].std() == 0 or sub["y_centered"].std() == 0:
                    continue

                r, p = pearson_r(sub["x_centered"], sub["y_centered"])
                rho, sp = spearman(sub["x_centered"], sub["y_centered"])
                lo, hi = cluster_bootstrap_corr_ci(
                    sub,
                    "x_centered",
                    "y_centered",
                    "session_id",
                    args.bootstrap_iters,
                    rng,
                )
                rows.append({
                    "qc_tier": tier,
                    "feature_x": f1,
                    "feature_x_family": fam1,
                    "feature_x_role": role.get(f1, "unknown"),
                    "feature_y": f2,
                    "feature_y_family": fam2,
                    "feature_y_role": role.get(f2, "unknown"),
                    "n_centered_session_phase_rows": int(len(sub)),
                    "n_sessions": int(sub["session_id"].nunique()),
                    "within_session_pearson_r": r,
                    "within_session_pearson_ci95_low": lo,
                    "within_session_pearson_ci95_high": hi,
                    "p_value_within_session_pearson": p,
                    "within_session_spearman_rho": rho,
                    "p_value_within_session_spearman": sp,
                    "interpretation_scope": "within-session centered cross-modal association; repeated-measures-aware exploratory check",
                })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value_within_qc_tier"] = np.nan
        for tier, idx in out.groupby("qc_tier").groups.items():
            out.loc[idx, "fdr_p_value_within_qc_tier"] = fdr_bh(out.loc[idx, "p_value_within_session_pearson"])
        out = out.sort_values(["qc_tier", "fdr_p_value_within_qc_tier", "within_session_pearson_r"], ascending=[True, True, False])
    return out



def compute_qc_sensitivity(condition: pd.DataFrame, phase_contrasts: pd.DataFrame, correlations: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """
    Compare strict and relaxed estimates.

    Rule:
    - Condition and phase contrasts are considered QC-stable when strict and
      relaxed estimates have the same direction. The robust-finding layer already
      imposes FDR, CI, and effect-size thresholds, so raw-unit tolerance is not
      imposed here.
    - Correlations are considered QC-stable when they have the same direction and
      the strict-relaxed rho difference is small:
          abs(diff) <= max(corr_qc_abs_tolerance, corr_qc_rel_tolerance * abs(strict_rho))
      This fixes the earlier median-zero problem that falsely rejected nearly
      identical strict/relaxed correlations.
    """
    rows = []

    if not condition.empty:
        wide = condition.pivot_table(
            index=["analysis_role", "feature", "phase_order"],
            columns="qc_tier",
            values="difference_red_minus_blue",
            aggfunc="first",
        ).reset_index()
        if {"strict", "relaxed"}.issubset(wide.columns):
            for _, r in wide.dropna(subset=["strict", "relaxed"]).iterrows():
                strict = float(r["strict"])
                relaxed = float(r["relaxed"])
                same_direction = bool(np.sign(strict) == np.sign(relaxed) or strict == 0 or relaxed == 0)
                rows.append({
                    "analysis_type": "condition_contrast",
                    "analysis_role": r["analysis_role"],
                    "feature": r["feature"],
                    "comparison": f"phase_{r['phase_order']}",
                    "strict_estimate": strict,
                    "relaxed_estimate": relaxed,
                    "absolute_difference": abs(strict - relaxed),
                    "same_direction": same_direction,
                    "qc_tolerance": np.nan,
                    "robust_to_qc_tier": same_direction,
                    "robustness_rule": "same_direction_only_after_FDR_CI_effect_filter",
                })

    if not phase_contrasts.empty:
        wide = phase_contrasts.pivot_table(
            index=["analysis_role", "feature", "contrast"],
            columns="qc_tier",
            values="mean_difference_comparison_minus_reference",
            aggfunc="first",
        ).reset_index()
        if {"strict", "relaxed"}.issubset(wide.columns):
            for _, r in wide.dropna(subset=["strict", "relaxed"]).iterrows():
                strict = float(r["strict"])
                relaxed = float(r["relaxed"])
                same_direction = bool(np.sign(strict) == np.sign(relaxed) or strict == 0 or relaxed == 0)
                rows.append({
                    "analysis_type": "phase_contrast",
                    "analysis_role": r["analysis_role"],
                    "feature": r["feature"],
                    "comparison": r["contrast"],
                    "strict_estimate": strict,
                    "relaxed_estimate": relaxed,
                    "absolute_difference": abs(strict - relaxed),
                    "same_direction": same_direction,
                    "qc_tolerance": np.nan,
                    "robust_to_qc_tier": same_direction,
                    "robustness_rule": "same_direction_only_after_FDR_CI_effect_filter",
                })

    if not correlations.empty:
        wide = correlations.pivot_table(
            index=["feature_x", "feature_y"],
            columns="qc_tier",
            values="spearman_rho",
            aggfunc="first",
        ).reset_index()
        if {"strict", "relaxed"}.issubset(wide.columns):
            for _, r in wide.dropna(subset=["strict", "relaxed"]).iterrows():
                strict = float(r["strict"])
                relaxed = float(r["relaxed"])
                same_direction = bool(np.sign(strict) == np.sign(relaxed) or strict == 0 or relaxed == 0)
                diff = abs(strict - relaxed)
                tol = max(args.corr_qc_abs_tolerance, args.corr_qc_rel_tolerance * abs(strict))
                rows.append({
                    "analysis_type": "multimodal_correlation",
                    "analysis_role": "association",
                    "feature": f"{r['feature_x']}__vs__{r['feature_y']}",
                    "comparison": "all_core_phases",
                    "strict_estimate": strict,
                    "relaxed_estimate": relaxed,
                    "absolute_difference": diff,
                    "same_direction": same_direction,
                    "qc_tolerance": tol,
                    "robust_to_qc_tier": bool(same_direction and diff <= tol),
                    "robustness_rule": "same_direction_and_abs_diff_within_correlation_tolerance",
                })

    return pd.DataFrame(rows)


def ci_excludes_zero(low: Any, high: Any) -> bool:
    try:
        low = float(low)
        high = float(high)
    except Exception:
        return False
    if not np.isfinite(low) or not np.isfinite(high):
        return False
    return (low > 0 and high > 0) or (low < 0 and high < 0)


def get_sensitivity_lookup(sensitivity: pd.DataFrame) -> dict[tuple[str, str, str], bool]:
    """
    Maps (analysis_type, feature, comparison) -> robust_to_qc_tier.
    """
    lookup: dict[tuple[str, str, str], bool] = {}
    if sensitivity.empty or "robust_to_qc_tier" not in sensitivity.columns:
        return lookup
    for _, r in sensitivity.iterrows():
        lookup[(str(r.get("analysis_type")), str(r.get("feature")), str(r.get("comparison")))] = bool(r.get("robust_to_qc_tier"))
    return lookup


def baseline_qc_same_direction_lookup(baseline: pd.DataFrame) -> dict[tuple[str, str], bool]:
    """
    Baseline-relative robustness is checked by matching strict and relaxed estimates.
    Key is (feature, comparison_phase_order).
    """
    lookup: dict[tuple[str, str], bool] = {}
    if baseline.empty or "qc_tier" not in baseline.columns:
        return lookup
    wide = baseline.pivot_table(
        index=["feature", "comparison_phase_order"],
        columns="qc_tier",
        values="mean_delta_vs_baseline",
        aggfunc="first",
    ).reset_index()
    if {"strict", "relaxed"}.issubset(wide.columns):
        for _, r in wide.dropna(subset=["strict", "relaxed"]).iterrows():
            same = bool(np.sign(r["strict"]) == np.sign(r["relaxed"]) or r["strict"] == 0 or r["relaxed"] == 0)
            lookup[(str(r["feature"]), str(int(r["comparison_phase_order"])))] = same
    return lookup


def build_robust_findings(
    condition: pd.DataFrame,
    phase_contrasts: pd.DataFrame,
    baseline: pd.DataFrame,
    correlations: pd.DataFrame,
    sensitivity: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """
    Final manuscript-candidate findings.

    A finding is marked robust only if it satisfies:
      1. strict QC tier
      2. FDR < --robust-alpha
      3. bootstrap CI excludes zero
      4. effect size threshold is met
      5. strict/relaxed QC sensitivity is same-direction/robust where available

    This table is the correct source for manuscript-level figure selection.
    """
    rows = []
    sens = get_sensitivity_lookup(sensitivity)
    base_sens = baseline_qc_same_direction_lookup(baseline)

    # Condition contrasts
    if not condition.empty:
        df = condition[condition["qc_tier"] == "strict"].copy()
        for _, r in df.iterrows():
            fdr = r.get("fdr_p_value_within_qc_tier_and_role", np.nan)
            eff = r.get("hedges_g_red_minus_blue", np.nan)
            ci_ok = ci_excludes_zero(r.get("difference_ci95_low"), r.get("difference_ci95_high"))
            comparison = f"phase_{int(r['phase_order'])}" if pd.notna(r.get("phase_order")) else "unknown_phase"
            qc_ok = sens.get(("condition_contrast", str(r.get("feature")), comparison), True)
            robust = (
                pd.notna(fdr) and float(fdr) < args.robust_alpha
                and ci_ok
                and pd.notna(eff) and abs(float(eff)) >= args.min_condition_abs_g
                and qc_ok
            )
            rows.append({
                "result_type": "condition_contrast",
                "analysis_role": r.get("analysis_role"),
                "feature": r.get("feature"),
                "feature_family": r.get("feature_family"),
                "comparison": comparison,
                "phase_order": r.get("phase_order"),
                "effect_estimate": r.get("difference_red_minus_blue"),
                "effect_metric": "Hedges_g_red_minus_blue",
                "effect_size": eff,
                "ci95_low": r.get("difference_ci95_low"),
                "ci95_high": r.get("difference_ci95_high"),
                "ci_excludes_zero": ci_ok,
                "p_value": r.get("p_value_mann_whitney"),
                "fdr_p_value": fdr,
                "sample_n": int(r.get("n_red", 0)) + int(r.get("n_blue", 0)) if pd.notna(r.get("n_red", np.nan)) else np.nan,
                "qc_sensitivity_ok": qc_ok,
                "robust_finding": robust,
                "interpretation_scope": r.get("interpretation_scope"),
            })

    # Phase contrasts
    if not phase_contrasts.empty:
        df = phase_contrasts[phase_contrasts["qc_tier"] == "strict"].copy()
        for _, r in df.iterrows():
            fdr = r.get("fdr_p_value_within_qc_tier_and_role", np.nan)
            eff = r.get("paired_dz", np.nan)
            ci_ok = ci_excludes_zero(r.get("difference_ci95_low"), r.get("difference_ci95_high"))
            comparison = str(r.get("contrast"))
            qc_ok = sens.get(("phase_contrast", str(r.get("feature")), comparison), True)
            robust = (
                pd.notna(fdr) and float(fdr) < args.robust_alpha
                and ci_ok
                and pd.notna(eff) and abs(float(eff)) >= args.min_phase_abs_dz
                and qc_ok
            )
            rows.append({
                "result_type": "phase_contrast",
                "analysis_role": r.get("analysis_role"),
                "feature": r.get("feature"),
                "feature_family": r.get("feature_family"),
                "comparison": comparison,
                "phase_order": f"{r.get('reference_phase_order')}→{r.get('comparison_phase_order')}",
                "effect_estimate": r.get("mean_difference_comparison_minus_reference"),
                "effect_metric": "paired_dz",
                "effect_size": eff,
                "ci95_low": r.get("difference_ci95_low"),
                "ci95_high": r.get("difference_ci95_high"),
                "ci_excludes_zero": ci_ok,
                "p_value": r.get("p_value_paired"),
                "fdr_p_value": fdr,
                "sample_n": r.get("n_paired_sessions"),
                "qc_sensitivity_ok": qc_ok,
                "robust_finding": robust,
                "interpretation_scope": r.get("interpretation_scope"),
            })

    # Baseline-relative changes
    if not baseline.empty:
        df = baseline[baseline["qc_tier"] == "strict"].copy()
        for _, r in df.iterrows():
            fdr = r.get("fdr_p_value_within_qc_tier_and_role", np.nan)
            eff = r.get("paired_dz_delta_vs_baseline", np.nan)
            ci_ok = ci_excludes_zero(r.get("delta_ci95_low"), r.get("delta_ci95_high"))
            comparison = f"phase_{int(r['comparison_phase_order'])}_minus_phase_{int(r['baseline_phase_order'])}" if pd.notna(r.get("comparison_phase_order")) else "unknown_baseline_delta"
            qc_ok = base_sens.get((str(r.get("feature")), str(int(r["comparison_phase_order"])) if pd.notna(r.get("comparison_phase_order")) else "nan"), True)
            robust = (
                pd.notna(fdr) and float(fdr) < args.robust_alpha
                and ci_ok
                and pd.notna(eff) and abs(float(eff)) >= args.min_phase_abs_dz
                and qc_ok
            )
            rows.append({
                "result_type": "baseline_relative_change",
                "analysis_role": r.get("analysis_role"),
                "feature": r.get("feature"),
                "feature_family": r.get("feature_family"),
                "comparison": comparison,
                "phase_order": r.get("comparison_phase_order"),
                "effect_estimate": r.get("mean_delta_vs_baseline"),
                "effect_metric": "paired_dz_delta_vs_baseline",
                "effect_size": eff,
                "ci95_low": r.get("delta_ci95_low"),
                "ci95_high": r.get("delta_ci95_high"),
                "ci_excludes_zero": ci_ok,
                "p_value": r.get("p_value_delta_nonzero"),
                "fdr_p_value": fdr,
                "sample_n": r.get("n_sessions"),
                "qc_sensitivity_ok": qc_ok,
                "robust_finding": robust,
                "interpretation_scope": r.get("interpretation_scope"),
            })

    # Multimodal correlations
    if not correlations.empty:
        df = correlations[correlations["qc_tier"] == "strict"].copy()
        for _, r in df.iterrows():
            fdr = r.get("fdr_p_value_within_qc_tier", np.nan)
            eff = r.get("spearman_rho", np.nan)
            ci_ok = ci_excludes_zero(r.get("rho_ci95_low"), r.get("rho_ci95_high"))
            feature_pair = f"{r.get('feature_x')}__vs__{r.get('feature_y')}"
            qc_ok = sens.get(("multimodal_correlation", feature_pair, "all_core_phases"), True)
            robust = (
                pd.notna(fdr) and float(fdr) < args.robust_alpha
                and ci_ok
                and pd.notna(eff) and abs(float(eff)) >= args.min_corr_abs_rho
                and qc_ok
            )
            rows.append({
                "result_type": "multimodal_correlation",
                "analysis_role": "association",
                "feature": feature_pair,
                "feature_family": f"{r.get('feature_x_family')}__x__{r.get('feature_y_family')}",
                "comparison": "all_core_phases",
                "phase_order": "core_phases_3_to_8",
                "effect_estimate": eff,
                "effect_metric": "spearman_rho",
                "effect_size": eff,
                "ci95_low": r.get("rho_ci95_low"),
                "ci95_high": r.get("rho_ci95_high"),
                "ci_excludes_zero": ci_ok,
                "p_value": r.get("p_value_spearman"),
                "fdr_p_value": fdr,
                "sample_n": r.get("n_session_phase_rows"),
                "qc_sensitivity_ok": qc_ok,
                "robust_finding": robust,
                "interpretation_scope": r.get("interpretation_scope"),
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["abs_effect_size"] = pd.to_numeric(out["effect_size"], errors="coerce").abs()
        out = out.sort_values(["robust_finding", "analysis_role", "result_type", "abs_effect_size"], ascending=[False, True, True, False])
    return out


def key_findings_from_robust(robust: pd.DataFrame) -> pd.DataFrame:
    """
    Summary table based on the final robust-finding rule, not FDR alone.
    """
    rows = []
    if robust.empty:
        return pd.DataFrame(columns=["finding_block", "n_results", "n_robust_findings", "top_finding", "interpretation"])

    for result_type, interpretation in [
        ("condition_contrast", "Red-vs-blue condition-associated differences within phases; non-causal."),
        ("phase_contrast", "Within-session protocol-stage differences; not pure frequency effects."),
        ("baseline_relative_change", "Changes relative to phase 4 resting baseline."),
        ("multimodal_correlation", "Cross-modal associations across valid session-phase rows; not causal."),
    ]:
        sub = robust[robust["result_type"] == result_type].copy()
        if sub.empty:
            continue
        primary = sub[sub["analysis_role"].astype(str).eq("primary")] if "analysis_role" in sub else sub
        pool = primary if not primary.empty else sub
        hit = pool[pool["robust_finding"] == True].copy()
        top = None
        if not hit.empty:
            top_row = hit.sort_values("abs_effect_size", ascending=False).iloc[0]
            top = f"{top_row['feature']} | {top_row['comparison']} | {top_row['effect_metric']}={top_row['effect_size']:.3g}"
        rows.append({
            "finding_block": result_type,
            "n_results": int(len(pool)),
            "n_robust_findings": int(len(hit)),
            "top_finding": top,
            "interpretation": interpretation,
        })
    return pd.DataFrame(rows)




def add_evidence_independence(robust: pd.DataFrame) -> pd.DataFrame:
    """
    Label whether a finding is independent evidence or partly redundant with
    another result class. This helps prevent double-counting phase contrasts and
    baseline-relative changes in manuscript claims.
    """
    if robust.empty:
        return robust
    out = robust.copy()
    levels = []
    for _, r in out.iterrows():
        rt = str(r.get("result_type"))
        comp = str(r.get("comparison"))
        if rt == "baseline_relative_change":
            # Baseline-relative P3/P5/P7 vs P4 overlaps with phase contrast logic.
            if "phase_3_minus_phase_4" in comp or "phase_5_minus_phase_4" in comp or "phase_7_minus_phase_4" in comp:
                levels.append("partly_redundant_with_phase_contrast")
            else:
                levels.append("secondary_baseline_evidence")
        elif rt == "multimodal_correlation":
            levels.append("exploratory_association")
        else:
            levels.append("independent")
    out["evidence_independence_level"] = levels
    return out


def repeated_measure_support_lookup(rm_corr: pd.DataFrame, args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """
    Maps ordinary correlation feature pair string to repeated-measures support.
    """
    lookup: dict[str, dict[str, Any]] = {}
    if rm_corr.empty:
        return lookup
    strict = rm_corr[rm_corr["qc_tier"] == "strict"].copy() if "qc_tier" in rm_corr else rm_corr.copy()
    for _, r in strict.iterrows():
        pair = f"{r.get('feature_x')}__vs__{r.get('feature_y')}"
        fdr = r.get("fdr_p_value_within_qc_tier", np.nan)
        rr = r.get("within_session_pearson_r", np.nan)
        ci_ok = ci_excludes_zero(r.get("within_session_pearson_ci95_low"), r.get("within_session_pearson_ci95_high"))
        supported = (
            pd.notna(fdr) and float(fdr) < args.robust_alpha
            and pd.notna(rr) and abs(float(rr)) >= args.min_rm_corr_abs_r
            and ci_ok
        )
        lookup[pair] = {
            "repeated_measures_supported": bool(supported),
            "within_session_pearson_r": rr,
            "within_session_fdr_p_value": fdr,
            "within_session_ci_excludes_zero": ci_ok,
        }
    return lookup


def build_manuscript_candidate_findings(
    robust: pd.DataFrame,
    rm_corr: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """
    Manuscript-candidate table.

    This is stricter than research_robust_findings_table:
    - condition, phase, and baseline candidates must be primary outcomes and robust.
    - baseline-relative findings that duplicate a stronger phase contrast are removed.
    - multimodal correlations must be robust in pooled association analysis AND
      supported by the repeated-measures centered correlation check.
    """
    if robust.empty:
        return pd.DataFrame()

    robust = add_evidence_independence(robust)
    rm_lookup = repeated_measure_support_lookup(rm_corr, args)
    rows = []

    for _, r in robust.iterrows():
        if not bool(r.get("robust_finding")):
            continue

        rt = str(r.get("result_type"))
        role = str(r.get("analysis_role"))

        if rt in {"condition_contrast", "phase_contrast"}:
            if role != "primary":
                continue
            candidate = True
            tier = "main_primary_result"
            rm_supported = np.nan

        elif rt == "baseline_relative_change":
            if role != "primary":
                continue
            if r.get("evidence_independence_level") == "partly_redundant_with_phase_contrast":
                continue
            candidate = True
            tier = "secondary_baseline_result"
            rm_supported = np.nan

        elif rt == "multimodal_correlation":
            pair = str(r.get("feature"))
            support = rm_lookup.get(pair)
            if support is None:
                # Check reversed pair.
                if "__vs__" in pair:
                    a, b = pair.split("__vs__", 1)
                    support = rm_lookup.get(f"{b}__vs__{a}")
            rm_supported = bool(support.get("repeated_measures_supported")) if support else False
            if not rm_supported:
                continue
            candidate = True
            tier = "main_association_result"

        else:
            candidate = False
            tier = "not_candidate"
            rm_supported = np.nan

        if candidate:
            row = r.to_dict()
            row["manuscript_candidate_tier"] = tier
            row["repeated_measures_supported"] = rm_supported
            if rt == "multimodal_correlation" and support:
                row["within_session_pearson_r"] = support.get("within_session_pearson_r")
                row["within_session_fdr_p_value"] = support.get("within_session_fdr_p_value")
                row["within_session_ci_excludes_zero"] = support.get("within_session_ci_excludes_zero")
            rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["manuscript_candidate_tier", "abs_effect_size"], ascending=[True, False])
    return out



def make_figures(outputs: Path, condition: pd.DataFrame, phase_contrasts: pd.DataFrame, correlations: pd.DataFrame) -> list[str]:
    if not MATPLOTLIB_AVAILABLE:
        return []
    fig_dir = outputs / "figures_svg" / "research"
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []

    # Main condition effect map: primary strict only.
    df = condition[(condition["qc_tier"] == "strict") & (condition["analysis_role"] == "primary")].copy() if not condition.empty else pd.DataFrame()
    if not df.empty and "hedges_g_red_minus_blue" in df:
        df = df.dropna(subset=["hedges_g_red_minus_blue"])
        if not df.empty:
            mat = df.pivot_table(index="feature", columns="phase_order", values="hedges_g_red_minus_blue", aggfunc="first")
            mat = mat.loc[mat.abs().max(axis=1).sort_values(ascending=False).index]
            vmax = np.nanmax(np.abs(mat.values)) or 1
            fig, ax = plt.subplots(figsize=(10.5, max(5, 0.32 * len(mat))))
            im = ax.imshow(mat.values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax.set_title("Primary red-vs-blue effects by phase (strict QC)")
            ax.set_xticks(np.arange(len(mat.columns)))
            ax.set_xticklabels([f"P{int(c)}" for c in mat.columns])
            ax.set_yticks(np.arange(len(mat.index)))
            ax.set_yticklabels(mat.index, fontsize=7)
            fig.colorbar(im, ax=ax, label="Hedges g, red minus blue")
            fig.tight_layout()
            path = fig_dir / "fig_research_condition_effect_map.svg"
            fig.savefig(path, format="svg")
            plt.close(fig)
            made.append(str(path.relative_to(outputs)))

    # Phase contrast map: primary strict only.
    df = phase_contrasts[(phase_contrasts["qc_tier"] == "strict") & (phase_contrasts["analysis_role"] == "primary")].copy() if not phase_contrasts.empty else pd.DataFrame()
    if not df.empty and "paired_dz" in df:
        df = df.dropna(subset=["paired_dz"])
        if not df.empty:
            mat = df.pivot_table(index="feature", columns="contrast", values="paired_dz", aggfunc="first")
            mat = mat.loc[mat.abs().max(axis=1).sort_values(ascending=False).index]
            vmax = np.nanmax(np.abs(mat.values)) or 1
            fig, ax = plt.subplots(figsize=(12, max(5, 0.32 * len(mat))))
            im = ax.imshow(mat.values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax.set_title("Primary protocol-stage effects (strict QC)")
            ax.set_xticks(np.arange(len(mat.columns)))
            ax.set_xticklabels(mat.columns, rotation=35, ha="right", fontsize=8)
            ax.set_yticks(np.arange(len(mat.index)))
            ax.set_yticklabels(mat.index, fontsize=7)
            fig.colorbar(im, ax=ax, label="Paired dz")
            fig.tight_layout()
            path = fig_dir / "fig_research_phase_contrast_map.svg"
            fig.savefig(path, format="svg")
            plt.close(fig)
            made.append(str(path.relative_to(outputs)))

    # Correlation figure: top strict associations.
    df = correlations[correlations["qc_tier"] == "strict"].copy() if not correlations.empty else pd.DataFrame()
    if not df.empty and "spearman_rho" in df:
        df = df.dropna(subset=["spearman_rho"])
        if not df.empty:
            df = df.sort_values("spearman_rho", key=lambda s: np.abs(s), ascending=False).head(30)
            labels = [f"{a}\n↔\n{b}" for a, b in zip(df["feature_x"], df["feature_y"])]
            fig, ax = plt.subplots(figsize=(10.5, max(5, 0.35 * len(df))))
            y = np.arange(len(df))
            ax.barh(y, df["spearman_rho"])
            ax.axvline(0, linewidth=1)
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=6)
            ax.invert_yaxis()
            ax.set_xlabel("Spearman rho")
            ax.set_title("Top cross-modal associations (strict QC)")
            fig.tight_layout()
            path = fig_dir / "fig_research_multimodal_correlation_map.svg"
            fig.savefig(path, format="svg")
            plt.close(fig)
            made.append(str(path.relative_to(outputs)))

    return made


def write_report_fragment(outputs: Path, validation: dict[str, Any]) -> None:
    html = f"""
<section id="research-results">
  <h2>Research Analysis Layer</h2>
  <p><strong>Validation status:</strong> {'PASS' if validation['validation_passed'] else 'FAIL'}</p>
  <p><strong>Curated features:</strong> {validation['n_curated_research_features']} ({validation['n_primary_features']} primary, {validation['n_exploratory_features']} exploratory)</p>
  <p><strong>Phase descriptive rows:</strong> {validation['n_phase_descriptive_rows']}</p>
  <p><strong>Condition contrast rows:</strong> {validation['n_condition_contrast_rows']}</p>
  <p><strong>Phase contrast rows:</strong> {validation['n_phase_contrast_rows']}</p>
  <p><strong>Baseline-relative rows:</strong> {validation['n_baseline_relative_rows']}</p>
  <p><strong>Multimodal correlation rows:</strong> {validation['n_multimodal_correlation_rows']}</p>
  <p><em>Interpretation constraint:</em> task-block contrasts are protocol-stage contrasts, EEG results are phase/block summaries, and video features are behavioral proxies.</p>
</section>
""".strip()
    (outputs / "report_fragments" / "research_results_fragment.html").write_text(html, encoding="utf-8")


def update_manifest(outputs: Path, validation: dict[str, Any]) -> None:
    path = outputs / "logs" / "pipeline_run_manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except Exception:
        manifest = {}
    manifest.setdefault("project", "NEUROSYNC")
    manifest.setdefault("runs", [])
    manifest["runs"].append({
        "script": "11_run_research_analysis.py",
        "run_timestamp_utc": utc_now_iso(),
        "validation_passed": validation["validation_passed"],
        "outputs": {
            "research_curated_analysis_matrix": "outputs/results/research_curated_analysis_matrix.csv",
            "research_dataset_evidence_table": "outputs/results/research_dataset_evidence_table.csv",
            "research_phase_descriptives": "outputs/results/research_phase_descriptives.csv",
            "research_condition_contrasts": "outputs/results/research_condition_contrasts.csv",
            "research_phase_contrasts": "outputs/results/research_phase_contrasts.csv",
            "research_baseline_relative_changes": "outputs/results/research_baseline_relative_changes.csv",
            "research_multimodal_correlations": "outputs/results/research_multimodal_correlations.csv",
            "research_multimodal_repeated_measures_correlations": "outputs/results/research_multimodal_repeated_measures_correlations.csv",
            "research_qc_sensitivity": "outputs/results/research_qc_sensitivity.csv",
            "research_key_findings_summary": "outputs/results/research_key_findings_summary.csv",
            "research_robust_findings_table": "outputs/results/research_robust_findings_table.csv",
            "research_manuscript_candidate_findings": "outputs/results/research_manuscript_candidate_findings.csv",
            "research_validation_report": "outputs/validation/research_analysis_validation_report.json",
        },
    })
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run NEUROSYNC scientifically constrained research analysis.")
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--analysis-start-phase-order", type=int, default=3)
    p.add_argument("--baseline-phase-order", type=int, default=4)
    p.add_argument("--bootstrap-iters", type=int, default=1000)
    p.add_argument("--random-seed", type=int, default=20260510)
    p.add_argument("--min-n-per-group", type=int, default=6)
    p.add_argument("--min-paired-n", type=int, default=8)
    p.add_argument("--min-corr-n", type=int, default=20)
    p.add_argument("--max-corr-features-per-family", type=int, default=6)
    p.add_argument("--corr-qc-abs-tolerance", type=float, default=0.03)
    p.add_argument("--corr-qc-rel-tolerance", type=float, default=0.10)
    p.add_argument("--min-rm-corr-abs-r", type=float, default=0.20)
    p.add_argument("--robust-alpha", type=float, default=0.05)
    p.add_argument("--min-condition-abs-g", type=float, default=0.30)
    p.add_argument("--min-phase-abs-dz", type=float, default=0.30)
    p.add_argument("--min-corr-abs-rho", type=float, default=0.25)
    p.add_argument("--strict-only", action="store_true")
    p.add_argument("--primary-only", action="store_true", help="Run tests only on primary curated outcomes.")
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    outputs = args.outputs.resolve()
    ensure_dirs(outputs)
    errors: list[str] = []
    warnings: list[str] = []

    try:
        phase = read_csv_required(outputs / "matrices" / "multimodal" / "multimodal_phase_features.csv")
        session = read_csv_required(outputs / "matrices" / "multimodal" / "multimodal_session_features.csv")
        feature_dictionary = read_csv_required(outputs / "matrices" / "multimodal" / "multimodal_feature_dictionary.csv")
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 2

    integrated_validation = read_json_optional(outputs / "validation" / "integrated_output_validation_report.json")
    if integrated_validation and not integrated_validation.get("validation_passed", False):
        warnings.append("Integrated validation report exists but did not pass.")

    required = {"session_id", "light_condition", "time_cluster", "phase_order", CORE_COL, STRICT_COL, RELAXED_COL}
    missing = sorted(required.difference(phase.columns))
    if missing:
        errors.append(f"multimodal_phase_features.csv missing required columns: {missing}")

    if errors:
        validation = {
            "script": "11_run_research_analysis.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": False,
            "validation_errors": errors,
            "validation_warnings": warnings,
        }
        (outputs / "validation" / "research_analysis_validation_report.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
        print("Research analysis failed before computation.")
        for e in errors:
            print("ERROR:", e)
        return 1

    phase = phase.copy()
    phase["phase_order"] = pd.to_numeric(phase["phase_order"], errors="coerce").astype("Int64")
    phase = phase[phase["phase_order"].notna()].copy()
    phase["phase_order"] = phase["phase_order"].astype(int)

    curated, feature_map = build_curated_matrix(phase)
    if args.primary_only:
        features = feature_map.loc[(feature_map["included_final"]) & (feature_map["analysis_role"] == "primary"), "research_feature"].tolist()
    else:
        features = feature_map.loc[feature_map["included_final"], "research_feature"].tolist()

    if not features:
        errors.append("No curated research features available after final inclusion filtering.")

    tiers = ["strict"] + ([] if args.strict_only else ["relaxed"])

    evidence = build_dataset_evidence(curated, session, args.analysis_start_phase_order)
    descriptives = compute_phase_descriptives(curated, features, feature_map, tiers, args) if features else pd.DataFrame()
    condition = compute_condition_contrasts(curated, features, feature_map, tiers, args) if features else pd.DataFrame()
    phases = compute_phase_contrasts(curated, features, feature_map, tiers, args) if features else pd.DataFrame()
    baseline = compute_baseline_relative(curated, features, feature_map, tiers, args) if features else pd.DataFrame()
    corr = compute_correlations(curated, features, feature_map, tiers, args) if features else pd.DataFrame()
    rm_corr = compute_repeated_measures_correlations(curated, features, feature_map, tiers, args) if features else pd.DataFrame()
    sensitivity = compute_qc_sensitivity(condition, phases, corr, args)
    robust = build_robust_findings(condition, phases, baseline, corr, sensitivity, args)
    robust = add_evidence_independence(robust)
    manuscript_candidates = build_manuscript_candidate_findings(robust, rm_corr, args)
    findings = key_findings_from_robust(robust)

    result_paths = {
        "curated_matrix": outputs / "results" / "research_curated_analysis_matrix.csv",
        "dataset_evidence": outputs / "results" / "research_dataset_evidence_table.csv",
        "phase_descriptives": outputs / "results" / "research_phase_descriptives.csv",
        "condition_contrasts": outputs / "results" / "research_condition_contrasts.csv",
        "phase_contrasts": outputs / "results" / "research_phase_contrasts.csv",
        "baseline_relative": outputs / "results" / "research_baseline_relative_changes.csv",
        "correlations": outputs / "results" / "research_multimodal_correlations.csv",
        "repeated_measures_correlations": outputs / "results" / "research_multimodal_repeated_measures_correlations.csv",
        "qc_sensitivity": outputs / "results" / "research_qc_sensitivity.csv",
        "feature_selection": outputs / "results" / "research_feature_selection_summary.csv",
        "key_findings": outputs / "results" / "research_key_findings_summary.csv",
        "robust_findings": outputs / "results" / "research_robust_findings_table.csv",
        "manuscript_candidates": outputs / "results" / "research_manuscript_candidate_findings.csv",
    }

    curated.to_csv(result_paths["curated_matrix"], index=False)
    evidence.to_csv(result_paths["dataset_evidence"], index=False)
    descriptives.to_csv(result_paths["phase_descriptives"], index=False)
    condition.to_csv(result_paths["condition_contrasts"], index=False)
    phases.to_csv(result_paths["phase_contrasts"], index=False)
    baseline.to_csv(result_paths["baseline_relative"], index=False)
    corr.to_csv(result_paths["correlations"], index=False)
    rm_corr.to_csv(result_paths["repeated_measures_correlations"], index=False)
    sensitivity.to_csv(result_paths["qc_sensitivity"], index=False)
    robust.to_csv(result_paths["robust_findings"], index=False)
    manuscript_candidates.to_csv(result_paths["manuscript_candidates"], index=False)
    feature_map.to_csv(result_paths["feature_selection"], index=False)
    findings.to_csv(result_paths["key_findings"], index=False)

    figs = [] if args.no_figures else make_figures(outputs, condition, phases, corr)

    if descriptives.empty:
        warnings.append("Phase descriptives table is empty.")
    if condition.empty:
        warnings.append("Condition contrast table is empty.")
    if phases.empty:
        warnings.append("Phase contrast table is empty.")
    if corr.empty:
        warnings.append("Multimodal correlation table is empty.")

    n_primary = int(((feature_map["included_final"]) & (feature_map["analysis_role"] == "primary")).sum()) if not feature_map.empty else 0
    n_exploratory = int(((feature_map["included_final"]) & (feature_map["analysis_role"] == "exploratory")).sum()) if not feature_map.empty else 0

    validation = {
        "script": "11_run_research_analysis.py",
        "version": "v4_repeated_measures_and_manuscript_candidates",
        "run_timestamp_utc": utc_now_iso(),
        "scipy_available": SCIPY_AVAILABLE,
        "matplotlib_available": MATPLOTLIB_AVAILABLE,
        "analysis_start_phase_order": args.analysis_start_phase_order,
        "baseline_phase_order": args.baseline_phase_order,
        "bootstrap_iters": args.bootstrap_iters,
        "random_seed": args.random_seed,
        "n_phase_rows": int(len(phase)),
        "n_session_rows": int(session["session_id"].nunique()) if "session_id" in session else int(len(session)),
        "n_curated_research_features": int(len(features)),
        "n_primary_features": n_primary,
        "n_exploratory_features": n_exploratory,
        "feature_families": feature_map.loc[feature_map["included_final"], "family"].value_counts().to_dict() if not feature_map.empty else {},
        "n_dataset_evidence_rows": int(len(evidence)),
        "n_phase_descriptive_rows": int(len(descriptives)),
        "n_condition_contrast_rows": int(len(condition)),
        "n_phase_contrast_rows": int(len(phases)),
        "n_baseline_relative_rows": int(len(baseline)),
        "n_multimodal_correlation_rows": int(len(corr)),
        "n_repeated_measures_correlation_rows": int(len(rm_corr)),
        "n_qc_sensitivity_rows": int(len(sensitivity)),
        "n_robust_findings_rows": int(len(robust)),
        "n_robust_findings_true": int(robust["robust_finding"].sum()) if not robust.empty and "robust_finding" in robust else 0,
        "n_manuscript_candidate_findings": int(len(manuscript_candidates)),
        "robust_thresholds": {
            "alpha": args.robust_alpha,
            "min_condition_abs_g": args.min_condition_abs_g,
            "min_phase_abs_dz": args.min_phase_abs_dz,
            "min_corr_abs_rho": args.min_corr_abs_rho,
            "min_rm_corr_abs_r": args.min_rm_corr_abs_r,
            "corr_qc_abs_tolerance": args.corr_qc_abs_tolerance,
            "corr_qc_rel_tolerance": args.corr_qc_rel_tolerance
        },
        "n_key_findings_rows": int(len(findings)),
        "generated_figures": figs,
        "interpretation_constraints": [
            "Task1 vs Task2 is a protocol-stage contrast, not a pure 10 Hz vs 40 Hz causal contrast.",
            "EEG outputs are phase/block summaries, not stimulus-locked ERP or ASSR claims.",
            "Video outputs are behavioral proxies, not emotion/stress/attention ground truth.",
            "Condition contrasts are associative and should not be overinterpreted causally.",
            "Primary outcomes are curated; exploratory outcomes must be labelled as exploratory.",
        ],
        "validation_passed": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }

    validation_path = outputs / "validation" / "research_analysis_validation_report.json"
    validation_path.write_text(json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report_fragment(outputs, validation)
    update_manifest(outputs, validation)

    print("\nNEUROSYNC research analysis completed.")
    print("Layer: repeated-measures and manuscript-candidate analyses")
    print(f"Curated features: {validation['n_curated_research_features']} ({n_primary} primary, {n_exploratory} exploratory)")
    print(f"Phase descriptives rows: {validation['n_phase_descriptive_rows']}")
    print(f"Condition contrast rows: {validation['n_condition_contrast_rows']}")
    print(f"Phase contrast rows: {validation['n_phase_contrast_rows']}")
    print(f"Baseline-relative rows: {validation['n_baseline_relative_rows']}")
    print(f"Multimodal correlation rows: {validation['n_multimodal_correlation_rows']}")
    print(f"Repeated-measures correlation rows: {validation['n_repeated_measures_correlation_rows']}")
    print(f"QC sensitivity rows: {validation['n_qc_sensitivity_rows']}")
    print(f"Robust findings rows: {validation['n_robust_findings_rows']} total; {validation['n_robust_findings_true']} passed robust rule")
    print(f"Manuscript-candidate findings: {validation['n_manuscript_candidate_findings']}")
    print(f"Validation passed: {validation['validation_passed']}")

    print("\nCreated:")
    for p in list(result_paths.values()) + [validation_path, outputs / "report_fragments" / "research_results_fragment.html"]:
        print(f"  - {p}")
    for fig in figs:
        print(f"  - {outputs / fig}")

    if warnings:
        print("\nResearch analysis warnings:")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print("\nResearch analysis errors:")
        for e in errors:
            print(f"  - {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
