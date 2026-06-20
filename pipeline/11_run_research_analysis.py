#!/usr/bin/env python3
"""
NEUROSYNC Script 11: Research Analysis Layer

This script converts the validated multimodal matrices from scripts 09/10 into
research-result tables. It does not recompute raw features.

Main outputs:
  outputs/results/research_dataset_evidence_table.csv
  outputs/results/research_phase_descriptives.csv
  outputs/results/research_condition_contrasts.csv
  outputs/results/research_phase_contrasts.csv
  outputs/results/research_baseline_relative_changes.csv
  outputs/results/research_multimodal_correlations.csv
  outputs/results/research_qc_sensitivity.csv
  outputs/results/research_feature_selection_summary.csv
  outputs/validation/research_analysis_validation_report.json
  outputs/report_fragments/research_results_fragment.html

Scientific rules:
  - Primary unit is session × phase.
  - Core analysis begins at phase 3 by default.
  - Phase 4 is treated as the resting baseline for baseline-relative summaries.
  - Task1 vs Task2 is interpreted as a protocol-stage contrast, not a pure
    10 Hz vs 40 Hz frequency effect.
  - EEG results are phase/block summaries, not stimulus-locked ERP/ASSR claims.
  - Video features are behavioral proxies, not affective ground truth.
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
PHASE_ID_COLS = ID_COLS + [
    "phase_order", "phase_name", "phase_type", "start_time_local", "end_time_local", "duration_min"
]

STRICT_COL = "analysis_include_multimodal_strict"
RELAXED_COL = "analysis_include_multimodal_relaxed"
CORE_COL = "analysis_include_core_phase"

PHASE_CONTRASTS = [
    (3, 4, "acclimation_vs_resting_baseline"),
    (4, 5, "resting_baseline_vs_task1_protocol_stage"),
    (4, 7, "resting_baseline_vs_task2_protocol_stage"),
    (5, 7, "task1_vs_task2_protocol_stage"),
    (5, 6, "task1_vs_post_task1_survey_period"),
    (7, 8, "task2_vs_post_task2_close_period"),
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> None:
    for rel in ["results", "validation", "report_fragments", "figures_svg/research", "logs"]:
        (outputs / rel).mkdir(parents=True, exist_ok=True)


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required input is empty: {path}")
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


def snake(x: Any) -> str:
    s = str(x).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def feature_family(col: str) -> str:
    if col.startswith("empatica_eda"):
        return "empatica_eda"
    if col.startswith("empatica_temp"):
        return "empatica_temperature"
    if col.startswith("empatica_acc"):
        return "empatica_motion"
    if col.startswith("empatica_bvp"):
        return "empatica_bvp"
    if col.startswith("eeg_"):
        return "eeg"
    if col.startswith("video_behavior_"):
        return "video_behavior"
    if col.startswith("survey_"):
        return "survey"
    return "other"


def is_outcome_feature(col: str) -> bool:
    if col in PHASE_ID_COLS:
        return False
    if col.startswith("analysis_include_"):
        return False
    lc = col.lower()
    bad = [
        "qc_flag", "qc_reason", "coverage_pct", "valid_pct", "n_samples",
        "n_epochs", "frames_n", "processed_frames_n", "detected_frames_n",
        "band_low_hz", "band_high_hz",
    ]
    # Keep video behavioral percentages because they are interpretable detection/behavior proxies.
    keep_video_pct = col.startswith("video_behavior_") and (
        "presence_pct" in lc or "openness" in lc or "motion" in lc or "gesture" in lc
    )
    if not keep_video_pct and any(b in lc for b in bad):
        return False
    return col.startswith(("empatica_", "eeg_", "video_behavior_", "survey_"))


def preferred_score(col: str) -> int:
    # Lower score = higher priority.
    patterns = [
        r"^empatica_eda_mean$", r"^empatica_eda_slope_per_min$", r"^empatica_temp_mean$",
        r"^empatica_temp_slope_per_min$", r"^empatica_acc_enmo_mean$", r"^empatica_acc_high_motion_pct$",
        r"^empatica_bvp_abs_mean$", r"^video_behavior_face_presence_pct$",
        r"^video_behavior_pose_presence_pct$", r"^video_behavior_hand_presence_pct$",
        r"^video_behavior_mouth_openness_mean$", r"^video_behavior_eye_openness_mean$",
        r"^video_behavior_upper_body_motion_mean$", r"^video_behavior_hand_motion_mean$",
        r"^video_behavior_gesture_activity_mean$", r"^eeg_.*_alpha_relative_power_mean$",
        r"^eeg_.*_theta_relative_power_mean$", r"^eeg_.*_beta_relative_power_mean$",
        r"^survey_",
    ]
    for i, p in enumerate(patterns):
        if re.search(p, col):
            return i
    return 999


def select_features(df: pd.DataFrame, max_features: int) -> tuple[list[str], pd.DataFrame]:
    rows = []
    selected = []
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        include = False
        reason = ""
        if is_outcome_feature(col):
            n = int(df[col].notna().sum())
            sd = float(df[col].std(skipna=True)) if n > 1 else np.nan
            include = n >= 8 and (not np.isfinite(sd) or sd > 0)
            reason = "selected_research_feature" if include else "insufficient_non_missing_or_zero_variance"
        else:
            n = int(df[col].notna().sum())
            sd = np.nan
            reason = "excluded_identifier_qc_coverage_or_non_research_column"
        rows.append({
            "feature": col,
            "family": feature_family(col),
            "non_missing_n": n,
            "non_missing_pct": round(float(df[col].notna().mean() * 100), 6),
            "std": sd,
            "priority_score": preferred_score(col),
            "selected_for_research_analysis": include,
            "selection_reason": reason,
        })
        if include:
            selected.append(col)

    summary = pd.DataFrame(rows)
    if len(selected) > max_features:
        cand = summary[summary["selected_for_research_analysis"]].copy()
        family_order = {
            "empatica_eda": 1, "empatica_temperature": 2, "empatica_motion": 3,
            "empatica_bvp": 4, "eeg": 5, "video_behavior": 6, "survey": 7, "other": 99,
        }
        cand["family_rank"] = cand["family"].map(family_order).fillna(99)
        cand = cand.sort_values(["priority_score", "family_rank", "non_missing_pct"], ascending=[True, True, False])
        selected = cand["feature"].head(max_features).tolist()
        summary["selected_for_research_analysis"] = summary["feature"].isin(selected)
        summary.loc[
            (~summary["feature"].isin(selected)) & (summary["selection_reason"] == "selected_research_feature"),
            "selection_reason",
        ] = "not_selected_due_to_max_features_limit"
    return selected, summary


def values(x: Any) -> np.ndarray:
    a = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(dtype=float)
    return a[np.isfinite(a)]


def iqr(a: np.ndarray) -> float:
    if len(a) == 0:
        return np.nan
    q75, q25 = np.percentile(a, [75, 25])
    return float(q75 - q25)


def bootstrap_mean_ci(a: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    a = values(a)
    if len(a) < 2:
        return np.nan, np.nan
    out = np.empty(n_boot)
    for i in range(n_boot):
        out[i] = rng.choice(a, size=len(a), replace=True).mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    a = values(a)
    b = values(b)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    out = np.empty(n_boot)
    for i in range(n_boot):
        out[i] = rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def bootstrap_paired_ci(d: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    d = values(d)
    if len(d) < 2:
        return np.nan, np.nan
    out = np.empty(n_boot)
    for i in range(n_boot):
        out[i] = rng.choice(d, len(d), replace=True).mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    a = values(a)
    b = values(b)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = ((len(a)-1)*v1 + (len(b)-1)*v2) / (len(a)+len(b)-2)
    if pooled <= 0 or not np.isfinite(pooled):
        return np.nan
    d = (np.mean(a) - np.mean(b)) / math.sqrt(pooled)
    correction = 1 - 3 / (4 * (len(a) + len(b)) - 9)
    return float(d * correction)


def paired_dz(d: np.ndarray) -> float:
    d = values(d)
    if len(d) < 2:
        return np.nan
    sd = np.std(d, ddof=1)
    if sd <= 0 or not np.isfinite(sd):
        return np.nan
    return float(np.mean(d) / sd)


def mann_whitney_p(a: np.ndarray, b: np.ndarray) -> float:
    a = values(a)
    b = values(b)
    if len(a) < 2 or len(b) < 2 or not SCIPY_AVAILABLE:
        return np.nan
    try:
        return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def paired_p(d: np.ndarray) -> float:
    d = values(d)
    d = d[d != 0]
    if len(d) < 2:
        return np.nan
    if SCIPY_AVAILABLE:
        try:
            return float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)
        except Exception:
            pass
    # sign-test fallback
    n_pos = int((d > 0).sum())
    n = len(d)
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
            r = stats.spearmanr(xx, yy)
            return float(r.correlation), float(r.pvalue)
        except Exception:
            pass
    rx = pd.Series(xx).rank().to_numpy(float)
    ry = pd.Series(yy).rank().to_numpy(float)
    return float(np.corrcoef(rx, ry)[0, 1]), np.nan


def bootstrap_rho_ci(x: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 5 or len(x) != len(y):
        return np.nan, np.nan
    out = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        r, _ = spearman(x[idx], y[idx])
        if np.isfinite(r):
            out.append(r)
    if len(out) < 10:
        return np.nan, np.nan
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def fdr_bh(pvals: Iterable[float]) -> np.ndarray:
    p = np.asarray([np.nan if v is None else v for v in pvals], float)
    out = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    if valid.sum() == 0:
        return out
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.minimum(adj, 1.0)
    tmp = np.empty_like(adj)
    tmp[order] = adj
    out[valid] = tmp
    return out


def subset(df: pd.DataFrame, tier: str, start_phase: int) -> pd.DataFrame:
    core = bool_series(df[CORE_COL]) if CORE_COL in df else df["phase_order"] >= start_phase
    if tier == "strict":
        inc = bool_series(df[STRICT_COL]) if STRICT_COL in df else core
    elif tier == "relaxed":
        inc = bool_series(df[RELAXED_COL]) if RELAXED_COL in df else core
    else:
        inc = core
    return df[core & inc].copy()


def dataset_evidence(phase: pd.DataFrame, session: pd.DataFrame, start_phase: int) -> pd.DataFrame:
    core = bool_series(phase[CORE_COL]) if CORE_COL in phase else phase["phase_order"] >= start_phase
    strict = bool_series(phase[STRICT_COL]) if STRICT_COL in phase else pd.Series(False, index=phase.index)
    relaxed = bool_series(phase[RELAXED_COL]) if RELAXED_COL in phase else pd.Series(False, index=phase.index)
    rows = [
        ("sessions", session["session_id"].nunique(), 40, "validated session-level backbone"),
        ("all_phase_rows", len(phase), 320, "all timeline phases retained"),
        ("core_analysis_phase_rows", int(core.sum()), 240, "phases 3-8 only"),
        ("strict_multimodal_phase_rows", int(strict.sum()), int(core.sum()), "strict QC multimodal inclusion"),
        ("relaxed_multimodal_phase_rows", int(relaxed.sum()), int(core.sum()), "relaxed QC multimodal inclusion"),
    ]
    out = []
    for name, count, ref, interp in rows:
        out.append({
            "evidence_unit": name,
            "count": int(count),
            "reference_count": int(ref),
            "pct_of_reference": round(100 * count / ref, 6) if ref else np.nan,
            "interpretation": interp,
        })
    for stream in ["empatica", "eeg", "video_behavior"]:
        for tier in ["strict", "relaxed"]:
            c = f"analysis_include_{stream}_{tier}"
            if c in phase:
                ok = bool_series(phase[c]) & core
                out.append({
                    "evidence_unit": f"{stream}_{tier}_phase_rows",
                    "count": int(ok.sum()),
                    "reference_count": int(core.sum()),
                    "pct_of_reference": round(100 * ok.sum() / max(1, core.sum()), 6),
                    "interpretation": f"{stream} {tier} QC inclusion",
                })
    return pd.DataFrame(out)


def phase_descriptives(phase: pd.DataFrame, features: list[str], tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    rng = np.random.default_rng(args.random_seed)
    rows = []
    for tier in tiers:
        df = subset(phase, tier, args.analysis_start_phase_order)
        for feat in features:
            for p, g in df.groupby("phase_order"):
                a = values(g[feat])
                lo, hi = bootstrap_mean_ci(a, args.bootstrap_iters, rng)
                rows.append({
                    "qc_tier": tier, "feature": feat, "feature_family": feature_family(feat),
                    "phase_order": int(p),
                    "phase_name": g["phase_name"].dropna().iloc[0] if "phase_name" in g and g["phase_name"].notna().any() else None,
                    "n": int(len(a)), "mean": np.mean(a) if len(a) else np.nan,
                    "median": np.median(a) if len(a) else np.nan,
                    "sd": np.std(a, ddof=1) if len(a) > 1 else np.nan,
                    "iqr": iqr(a), "mean_ci95_low": lo, "mean_ci95_high": hi,
                })
    return pd.DataFrame(rows)


def condition_contrasts(phase: pd.DataFrame, features: list[str], tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    rng = np.random.default_rng(args.random_seed + 1)
    rows = []
    for tier in tiers:
        df = subset(phase, tier, args.analysis_start_phase_order)
        for feat in features:
            for p, g in df.groupby("phase_order"):
                red = values(g.loc[g["light_condition"].astype(str).str.lower() == "red", feat])
                blue = values(g.loc[g["light_condition"].astype(str).str.lower() == "blue", feat])
                if len(red) < args.min_n_per_group or len(blue) < args.min_n_per_group:
                    continue
                lo, hi = bootstrap_diff_ci(red, blue, args.bootstrap_iters, rng)
                rows.append({
                    "qc_tier": tier, "feature": feat, "feature_family": feature_family(feat),
                    "phase_order": int(p),
                    "phase_name": g["phase_name"].dropna().iloc[0] if "phase_name" in g and g["phase_name"].notna().any() else None,
                    "n_red": int(len(red)), "n_blue": int(len(blue)),
                    "mean_red": float(np.mean(red)), "mean_blue": float(np.mean(blue)),
                    "median_red": float(np.median(red)), "median_blue": float(np.median(blue)),
                    "difference_red_minus_blue": float(np.mean(red) - np.mean(blue)),
                    "difference_ci95_low": lo, "difference_ci95_high": hi,
                    "hedges_g_red_minus_blue": hedges_g(red, blue),
                    "p_value_mann_whitney": mann_whitney_p(red, blue),
                    "interpretation_scope": "condition-associated difference within phase; non-causal association",
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value_within_qc_tier"] = np.nan
        for tier, idx in out.groupby("qc_tier").groups.items():
            out.loc[idx, "fdr_p_value_within_qc_tier"] = fdr_bh(out.loc[idx, "p_value_mann_whitney"])
    return out


def phase_contrasts(phase: pd.DataFrame, features: list[str], tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    rng = np.random.default_rng(args.random_seed + 2)
    rows = []
    for tier in tiers:
        df = subset(phase, tier, args.analysis_start_phase_order)
        for feat in features:
            for p0, p1, label in PHASE_CONTRASTS:
                wide = df[df["phase_order"].isin([p0, p1])].pivot_table(
                    index="session_id", columns="phase_order", values=feat, aggfunc="mean"
                )
                if p0 not in wide.columns or p1 not in wide.columns:
                    continue
                paired = wide[[p0, p1]].dropna()
                if len(paired) < args.min_paired_n:
                    continue
                diff = values(paired[p1] - paired[p0])
                lo, hi = bootstrap_paired_ci(diff, args.bootstrap_iters, rng)
                rows.append({
                    "qc_tier": tier, "feature": feat, "feature_family": feature_family(feat),
                    "contrast": label, "reference_phase_order": int(p0), "comparison_phase_order": int(p1),
                    "n_paired_sessions": int(len(diff)),
                    "mean_reference": float(paired[p0].mean()),
                    "mean_comparison": float(paired[p1].mean()),
                    "mean_difference_comparison_minus_reference": float(np.mean(diff)),
                    "difference_ci95_low": lo, "difference_ci95_high": hi,
                    "paired_dz": paired_dz(diff), "p_value_paired": paired_p(diff),
                    "interpretation_scope": "within-session protocol-stage contrast; not pure frequency or causal effect",
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value_within_qc_tier"] = np.nan
        for tier, idx in out.groupby("qc_tier").groups.items():
            out.loc[idx, "fdr_p_value_within_qc_tier"] = fdr_bh(out.loc[idx, "p_value_paired"])
    return out


def baseline_relative(phase: pd.DataFrame, features: list[str], tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for tier in tiers:
        df = subset(phase, tier, args.analysis_start_phase_order)
        for feat in features:
            wide = df.pivot_table(index=["session_id", "light_condition", "time_cluster"], columns="phase_order", values=feat, aggfunc="mean").reset_index()
            if args.baseline_phase_order not in wide.columns:
                continue
            for p in [c for c in wide.columns if isinstance(c, (int, np.integer)) and c != args.baseline_phase_order]:
                d = values(pd.to_numeric(wide[p], errors="coerce") - pd.to_numeric(wide[args.baseline_phase_order], errors="coerce"))
                if len(d) < args.min_paired_n:
                    continue
                rows.append({
                    "qc_tier": tier, "feature": feat, "feature_family": feature_family(feat),
                    "baseline_phase_order": int(args.baseline_phase_order), "comparison_phase_order": int(p),
                    "n_sessions": int(len(d)), "mean_delta_vs_baseline": float(np.mean(d)),
                    "median_delta_vs_baseline": float(np.median(d)),
                    "sd_delta_vs_baseline": float(np.std(d, ddof=1)) if len(d) > 1 else np.nan,
                    "paired_dz_delta_vs_baseline": paired_dz(d),
                    "p_value_delta_nonzero": paired_p(d),
                    "interpretation_scope": "phase change relative to phase 4 resting baseline",
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value_within_qc_tier"] = np.nan
        for tier, idx in out.groupby("qc_tier").groups.items():
            out.loc[idx, "fdr_p_value_within_qc_tier"] = fdr_bh(out.loc[idx, "p_value_delta_nonzero"])
    return out


def corr_feature_subset(features: list[str], max_per_family: int) -> list[str]:
    out = []
    for fam in ["empatica_eda", "empatica_temperature", "empatica_motion", "empatica_bvp", "eeg", "video_behavior", "survey"]:
        fs = [f for f in features if feature_family(f) == fam]
        fs = sorted(fs, key=lambda x: (preferred_score(x), len(x), x))
        out.extend(fs[:max_per_family])
    return out


def multimodal_correlations(phase: pd.DataFrame, features: list[str], tiers: list[str], args: argparse.Namespace) -> pd.DataFrame:
    rng = np.random.default_rng(args.random_seed + 3)
    features = corr_feature_subset(features, args.max_corr_features_per_family)
    allowed = {
        ("empatica_eda", "eeg"), ("empatica_eda", "video_behavior"),
        ("empatica_temperature", "video_behavior"), ("empatica_motion", "video_behavior"),
        ("empatica_bvp", "eeg"), ("eeg", "video_behavior"),
        ("survey", "empatica_eda"), ("survey", "eeg"), ("survey", "video_behavior"),
    }
    rows = []
    for tier in tiers:
        df = subset(phase, tier, args.analysis_start_phase_order)
        for i, f1 in enumerate(features):
            for f2 in features[i+1:]:
                fam1, fam2 = feature_family(f1), feature_family(f2)
                if fam1 == fam2:
                    continue
                if (fam1, fam2) not in allowed and (fam2, fam1) not in allowed:
                    continue
                sub = df[["session_id", "phase_order", f1, f2]].copy()
                sub[f1] = pd.to_numeric(sub[f1], errors="coerce")
                sub[f2] = pd.to_numeric(sub[f2], errors="coerce")
                sub = sub.dropna(subset=[f1, f2])
                if len(sub) < args.min_corr_n:
                    continue
                x, y = sub[f1].to_numpy(float), sub[f2].to_numpy(float)
                if np.std(x) == 0 or np.std(y) == 0:
                    continue
                rho, p = spearman(x, y)
                lo, hi = bootstrap_rho_ci(x, y, args.bootstrap_iters, rng)
                rows.append({
                    "qc_tier": tier, "feature_x": f1, "feature_x_family": fam1,
                    "feature_y": f2, "feature_y_family": fam2,
                    "n_session_phase_rows": int(len(sub)),
                    "n_sessions": int(sub["session_id"].nunique()),
                    "spearman_rho": rho, "rho_ci95_low": lo, "rho_ci95_high": hi,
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


def qc_sensitivity(condition: pd.DataFrame, phases: pd.DataFrame, corr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not condition.empty:
        wide = condition.pivot_table(index=["feature", "phase_order"], columns="qc_tier", values="difference_red_minus_blue", aggfunc="first").reset_index()
        if {"strict", "relaxed"}.issubset(wide.columns):
            for _, r in wide.dropna(subset=["strict", "relaxed"]).iterrows():
                rows.append({
                    "analysis_type": "condition_contrast",
                    "feature": r["feature"], "comparison": f"phase_{r['phase_order']}",
                    "strict_estimate": r["strict"], "relaxed_estimate": r["relaxed"],
                    "absolute_difference": abs(r["strict"] - r["relaxed"]),
                    "same_direction": bool(np.sign(r["strict"]) == np.sign(r["relaxed"]) or r["strict"] == 0 or r["relaxed"] == 0),
                })
    if not phases.empty:
        wide = phases.pivot_table(index=["feature", "contrast"], columns="qc_tier", values="mean_difference_comparison_minus_reference", aggfunc="first").reset_index()
        if {"strict", "relaxed"}.issubset(wide.columns):
            for _, r in wide.dropna(subset=["strict", "relaxed"]).iterrows():
                rows.append({
                    "analysis_type": "phase_contrast",
                    "feature": r["feature"], "comparison": r["contrast"],
                    "strict_estimate": r["strict"], "relaxed_estimate": r["relaxed"],
                    "absolute_difference": abs(r["strict"] - r["relaxed"]),
                    "same_direction": bool(np.sign(r["strict"]) == np.sign(r["relaxed"]) or r["strict"] == 0 or r["relaxed"] == 0),
                })
    if not corr.empty:
        wide = corr.pivot_table(index=["feature_x", "feature_y"], columns="qc_tier", values="spearman_rho", aggfunc="first").reset_index()
        if {"strict", "relaxed"}.issubset(wide.columns):
            for _, r in wide.dropna(subset=["strict", "relaxed"]).iterrows():
                rows.append({
                    "analysis_type": "multimodal_correlation",
                    "feature": f"{r['feature_x']}__vs__{r['feature_y']}",
                    "comparison": "all_core_phases",
                    "strict_estimate": r["strict"], "relaxed_estimate": r["relaxed"],
                    "absolute_difference": abs(r["strict"] - r["relaxed"]),
                    "same_direction": bool(np.sign(r["strict"]) == np.sign(r["relaxed"]) or r["strict"] == 0 or r["relaxed"] == 0),
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        med = out["absolute_difference"].median(skipna=True)
        out["robust_to_qc_tier"] = out["same_direction"] & (out["absolute_difference"] <= 2 * med if np.isfinite(med) else True)
    return out


def make_figures(outputs: Path, condition: pd.DataFrame, phases: pd.DataFrame, corr: pd.DataFrame) -> list[str]:
    if not MATPLOTLIB_AVAILABLE:
        return []
    fig_dir = outputs / "figures_svg" / "research"
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []

    if not condition.empty:
        df = condition[condition["qc_tier"] == "strict"].dropna(subset=["hedges_g_red_minus_blue"]).copy()
        if not df.empty:
            top = df.groupby("feature")["hedges_g_red_minus_blue"].apply(lambda s: np.nanmax(np.abs(s))).sort_values(ascending=False).head(25).index
            mat = df[df["feature"].isin(top)].pivot_table(index="feature", columns="phase_order", values="hedges_g_red_minus_blue", aggfunc="first")
            if not mat.empty:
                vmax = np.nanmax(np.abs(mat.values)) or 1
                fig, ax = plt.subplots(figsize=(11, max(5, len(mat) * 0.28)))
                im = ax.imshow(mat.values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
                ax.set_title("Red vs blue standardized effects by phase (strict QC)")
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

    if not phases.empty:
        df = phases[phases["qc_tier"] == "strict"].dropna(subset=["paired_dz"]).copy()
        if not df.empty:
            top = df.groupby("feature")["paired_dz"].apply(lambda s: np.nanmax(np.abs(s))).sort_values(ascending=False).head(25).index
            mat = df[df["feature"].isin(top)].pivot_table(index="feature", columns="contrast", values="paired_dz", aggfunc="first")
            if not mat.empty:
                vmax = np.nanmax(np.abs(mat.values)) or 1
                fig, ax = plt.subplots(figsize=(12, max(5, len(mat) * 0.28)))
                im = ax.imshow(mat.values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
                ax.set_title("Protocol-stage contrast effects (strict QC)")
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

    if not corr.empty:
        df = corr[corr["qc_tier"] == "strict"].dropna(subset=["spearman_rho"]).copy()
        if not df.empty:
            df = df.sort_values("spearman_rho", key=lambda s: np.abs(s), ascending=False).head(30)
            labels = [f"{a}\n↔\n{b}" for a, b in zip(df["feature_x"], df["feature_y"])]
            fig, ax = plt.subplots(figsize=(10, max(5, len(df) * 0.34)))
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


def write_fragment(outputs: Path, val: dict[str, Any]) -> None:
    html = f"""
<section id="research-results">
  <h2>Research Analysis Layer</h2>
  <p><strong>Validation status:</strong> {'PASS' if val['validation_passed'] else 'FAIL'}</p>
  <p><strong>Selected research features:</strong> {val['n_selected_research_features']}</p>
  <p><strong>Phase descriptive rows:</strong> {val['n_phase_descriptive_rows']}</p>
  <p><strong>Condition contrast rows:</strong> {val['n_condition_contrast_rows']}</p>
  <p><strong>Phase contrast rows:</strong> {val['n_phase_contrast_rows']}</p>
  <p><strong>Baseline-relative rows:</strong> {val['n_baseline_relative_rows']}</p>
  <p><strong>Multimodal correlation rows:</strong> {val['n_multimodal_correlation_rows']}</p>
  <p><em>Interpretation constraint:</em> task-block contrasts are protocol-stage contrasts, not pure frequency effects.</p>
</section>
""".strip()
    (outputs / "report_fragments" / "research_results_fragment.html").write_text(html, encoding="utf-8")


def update_manifest(outputs: Path, val: dict[str, Any]) -> None:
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
        "validation_passed": val["validation_passed"],
        "outputs": {
            "research_dataset_evidence_table": "outputs/results/research_dataset_evidence_table.csv",
            "research_phase_descriptives": "outputs/results/research_phase_descriptives.csv",
            "research_condition_contrasts": "outputs/results/research_condition_contrasts.csv",
            "research_phase_contrasts": "outputs/results/research_phase_contrasts.csv",
            "research_baseline_relative_changes": "outputs/results/research_baseline_relative_changes.csv",
            "research_multimodal_correlations": "outputs/results/research_multimodal_correlations.csv",
            "research_qc_sensitivity": "outputs/results/research_qc_sensitivity.csv",
            "research_validation_report": "outputs/validation/research_analysis_validation_report.json",
        },
    })
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run NEUROSYNC research analysis from validated multimodal matrices.")
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--analysis-start-phase-order", type=int, default=3)
    p.add_argument("--baseline-phase-order", type=int, default=4)
    p.add_argument("--bootstrap-iters", type=int, default=1000)
    p.add_argument("--random-seed", type=int, default=20260510)
    p.add_argument("--min-n-per-group", type=int, default=6)
    p.add_argument("--min-paired-n", type=int, default=8)
    p.add_argument("--min-corr-n", type=int, default=20)
    p.add_argument("--max-features", type=int, default=140)
    p.add_argument("--max-corr-features-per-family", type=int, default=8)
    p.add_argument("--strict-only", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    outputs = args.outputs.resolve()
    ensure_dirs(outputs)

    warnings = []
    errors = []

    try:
        phase = read_csv_required(outputs / "matrices" / "multimodal" / "multimodal_phase_features.csv")
        session = read_csv_required(outputs / "matrices" / "multimodal" / "multimodal_session_features.csv")
        feature_dict = read_csv_required(outputs / "matrices" / "multimodal" / "multimodal_feature_dictionary.csv")
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 2

    integrated_val = read_json_optional(outputs / "validation" / "integrated_output_validation_report.json")
    if integrated_val and not integrated_val.get("validation_passed", False):
        warnings.append("Integrated output validation report exists but did not pass.")

    required = {"session_id", "light_condition", "time_cluster", "phase_order", CORE_COL, STRICT_COL, RELAXED_COL}
    missing = sorted(required.difference(phase.columns))
    if missing:
        errors.append(f"multimodal_phase_features.csv missing columns: {missing}")

    if errors:
        val = {
            "script": "11_run_research_analysis.py",
            "run_timestamp_utc": utc_now_iso(),
            "validation_passed": False,
            "validation_errors": errors,
            "validation_warnings": warnings,
        }
        (outputs / "validation" / "research_analysis_validation_report.json").write_text(json.dumps(val, indent=2), encoding="utf-8")
        print("Research analysis failed before computation.")
        for e in errors:
            print("ERROR:", e)
        return 1

    phase = phase.copy()
    phase["phase_order"] = pd.to_numeric(phase["phase_order"], errors="coerce").astype("Int64")
    phase = phase[phase["phase_order"].notna()].copy()
    phase["phase_order"] = phase["phase_order"].astype(int)

    tiers = ["strict"] + ([] if args.strict_only else ["relaxed"])
    features, feature_summary = select_features(phase, args.max_features)
    if not features:
        errors.append("No research features selected.")

    evidence = dataset_evidence(phase, session, args.analysis_start_phase_order)
    desc = phase_descriptives(phase, features, tiers, args) if features else pd.DataFrame()
    cond = condition_contrasts(phase, features, tiers, args) if features else pd.DataFrame()
    phc = phase_contrasts(phase, features, tiers, args) if features else pd.DataFrame()
    base = baseline_relative(phase, features, tiers, args) if features else pd.DataFrame()
    corr = multimodal_correlations(phase, features, tiers, args) if features else pd.DataFrame()
    sens = qc_sensitivity(cond, phc, corr)

    paths = {
        "dataset_evidence": outputs / "results" / "research_dataset_evidence_table.csv",
        "phase_descriptives": outputs / "results" / "research_phase_descriptives.csv",
        "condition_contrasts": outputs / "results" / "research_condition_contrasts.csv",
        "phase_contrasts": outputs / "results" / "research_phase_contrasts.csv",
        "baseline_relative": outputs / "results" / "research_baseline_relative_changes.csv",
        "correlations": outputs / "results" / "research_multimodal_correlations.csv",
        "sensitivity": outputs / "results" / "research_qc_sensitivity.csv",
        "feature_selection": outputs / "results" / "research_feature_selection_summary.csv",
    }

    evidence.to_csv(paths["dataset_evidence"], index=False)
    desc.to_csv(paths["phase_descriptives"], index=False)
    cond.to_csv(paths["condition_contrasts"], index=False)
    phc.to_csv(paths["phase_contrasts"], index=False)
    base.to_csv(paths["baseline_relative"], index=False)
    corr.to_csv(paths["correlations"], index=False)
    sens.to_csv(paths["sensitivity"], index=False)
    feature_summary.to_csv(paths["feature_selection"], index=False)

    figs = [] if args.no_figures else make_figures(outputs, cond, phc, corr)

    if desc.empty:
        warnings.append("Phase descriptive table is empty.")
    if cond.empty:
        warnings.append("Condition contrast table is empty.")
    if phc.empty:
        warnings.append("Phase contrast table is empty.")
    if corr.empty:
        warnings.append("Multimodal correlation table is empty.")

    val = {
        "script": "11_run_research_analysis.py",
        "run_timestamp_utc": utc_now_iso(),
        "scipy_available": SCIPY_AVAILABLE,
        "matplotlib_available": MATPLOTLIB_AVAILABLE,
        "analysis_start_phase_order": args.analysis_start_phase_order,
        "baseline_phase_order": args.baseline_phase_order,
        "bootstrap_iters": args.bootstrap_iters,
        "random_seed": args.random_seed,
        "n_phase_rows": int(len(phase)),
        "n_session_rows": int(session["session_id"].nunique()) if "session_id" in session else int(len(session)),
        "n_selected_research_features": int(len(features)),
        "selected_feature_families": feature_summary.loc[
            feature_summary["selected_for_research_analysis"], "family"
        ].value_counts().to_dict() if not feature_summary.empty else {},
        "n_dataset_evidence_rows": int(len(evidence)),
        "n_phase_descriptive_rows": int(len(desc)),
        "n_condition_contrast_rows": int(len(cond)),
        "n_phase_contrast_rows": int(len(phc)),
        "n_baseline_relative_rows": int(len(base)),
        "n_multimodal_correlation_rows": int(len(corr)),
        "n_qc_sensitivity_rows": int(len(sens)),
        "generated_figures": figs,
        "interpretation_constraints": [
            "Task1 vs Task2 is a protocol-stage contrast, not a pure 10 Hz vs 40 Hz causal contrast.",
            "EEG outputs are phase/block summaries, not stimulus-locked ERP or ASSR claims.",
            "Video outputs are behavioral proxies, not emotion/stress/attention ground truth.",
            "All results are associative unless a later model justifies stronger causal language.",
        ],
        "validation_passed": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }

    val_path = outputs / "validation" / "research_analysis_validation_report.json"
    val_path.write_text(json.dumps(val, indent=2, ensure_ascii=False), encoding="utf-8")
    write_fragment(outputs, val)
    update_manifest(outputs, val)

    print("\nNEUROSYNC research analysis completed.")
    print(f"Selected research features: {val['n_selected_research_features']}")
    print(f"Phase descriptives rows: {val['n_phase_descriptive_rows']}")
    print(f"Condition contrast rows: {val['n_condition_contrast_rows']}")
    print(f"Phase contrast rows: {val['n_phase_contrast_rows']}")
    print(f"Baseline-relative rows: {val['n_baseline_relative_rows']}")
    print(f"Multimodal correlation rows: {val['n_multimodal_correlation_rows']}")
    print(f"QC sensitivity rows: {val['n_qc_sensitivity_rows']}")
    print(f"Validation passed: {val['validation_passed']}")

    print("\nCreated:")
    for p in list(paths.values()) + [val_path, outputs / "report_fragments" / "research_results_fragment.html"]:
        print(f"  - {p}")
    for f in figs:
        print(f"  - {outputs / f}")

    if warnings:
        print("\nResearch analysis warnings:")
        for w in warnings:
            print(f"  - {w}")

    return 0 if val["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
