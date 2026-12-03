#!/usr/bin/env python3
"""
NEUROSYNC Script 14 v3: Build evidence-hierarchy revision assets

Purpose
-------
Create the additional tables and manuscript-support material requested by
the latest major-review cycle.

This script is intended to turn the paper from a case-study report into a
reusable methodological evidence-hierarchy contribution for multimodal
occupant-response experiments.

It generates:
  outputs/revision5/
    evidence_hierarchy_framework_table.csv
    evidence_hierarchy_framework_table.md
    condition_vs_phase_design_sensitivity_table.csv
    condition_balance_pre_experiment_table.csv
    environmental_reporting_table.csv
    lighting_metrology_reporting_table.csv
    high_confidence_filter_provenance_table.csv
    dominance_ols_aic_r2_table.csv
    dominance_cluster_bootstrap_table.csv
    dominance_gee_sensitivity_table.csv
    residualized_cross_modal_primary_results.csv
    revision5_assets_validation_report.json

Important scientific policy
---------------------------
- This script does not change raw features.
- It does not rescue condition effects.
- It makes the paper more rigorous by separating:
  environmental implementation,
  condition attribution,
  protocol-stage sensitivity,
  baseline-relative drift,
  cross-modal physiology-behavior convergence,
  and QC sensitivity.
- Camera-derived features remain observable behavior proxies, not
  psychological-state labels.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import zipfile
from dataclasses import dataclass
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
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    STATSMODELS_AVAILABLE = True
except Exception:
    sm = None
    smf = None
    STATSMODELS_AVAILABLE = False


CORE_PHASES = [3, 4, 5, 6, 7, 8]
PHASE_LABELS = {
    3: "acclimation",
    4: "resting baseline",
    5: "Task 1",
    6: "post-task 1",
    7: "Task 2",
    8: "close/post-task 2",
}

DEFAULT_PRIORITY_FEATURES = [
    "empatica_eda_mean",
    "empatica_eda_slope_per_min",
    "empatica_temp_mean",
    "empatica_temp_slope_per_min",
    "empatica_acc_enmo_mean",
    "empatica_acc_high_motion_pct",
    "eeg_delta_relative_power_mean_all_channels",
    "eeg_theta_relative_power_mean_all_channels",
    "eeg_alpha_relative_power_mean_all_channels",
    "eeg_beta_relative_power_mean_all_channels",
    "eeg_gamma_relative_power_mean_all_channels",
    "video_behavior_face_motion_mean",
    "video_behavior_mouth_openness_mean",
    "video_behavior_eye_openness_mean",
    "video_behavior_face_presence_pct",
    "video_behavior_hand_presence_pct",
    "video_behavior_both_hands_presence_pct",
    "video_behavior_hand_motion_mean",
    "video_behavior_upper_body_motion_mean",
    "video_behavior_gesture_activity_mean",
]

QC_EXCLUDE_PATTERNS = [
    "qc", "coverage", "duration", "overlap", "expected", "sample", "count",
    "parse", "valid_", "readable", "frame_sampling", "phase_coverage"
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def norm_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def clean_text(x: Any) -> str:
    if pd.isna(x):
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def safe_slug(x: Any) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", clean_text(x)).strip("_")


def read_csv_or_empty(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def find_file(outputs: Path, filename: str, extra_candidates: Iterable[Path] = ()) -> Path | None:
    candidates = [
        outputs / filename,
        outputs / "results" / filename,
        outputs / "matrices" / filename,
        outputs / "matrices" / "metadata" / filename,
        outputs / "matrices" / "timeline" / filename,
        outputs / "matrices" / "surveys" / filename,
        outputs / "matrices" / "integrated" / filename,
        outputs / "validation" / filename,
    ]
    candidates.extend(extra_candidates)
    for p in candidates:
        if p.exists() and p.stat().st_size > 0:
            return p
    return None



def find_file_recursive(search_roots: list[Path], filename: str) -> Path | None:
    """Find a file by exact filename under multiple roots, recursively."""
    seen: set[Path] = set()
    for root in search_roots:
        if root is None:
            continue
        root = Path(root).resolve()
        if root in seen:
            continue
        seen.add(root)
        if root.is_file() and root.name == filename and root.stat().st_size > 0:
            return root
        if root.is_dir():
            direct = root / filename
            if direct.exists() and direct.stat().st_size > 0:
                return direct
            hits = sorted(root.rglob(filename))
            hits = [p for p in hits if p.is_file() and p.stat().st_size > 0]
            if hits:
                return hits[0]
    return None


def find_light_measurement_path(outputs: Path, user_path: Path | None) -> Path | None:
    """Find a light-measurement ZIP, folder, or CSV export."""
    if user_path is not None and Path(user_path).exists():
        return Path(user_path)

    roots = [
        outputs,
        outputs.parent,
        Path.cwd(),
        Path.cwd() / "outputs",
        Path.cwd() / "dataset",
        Path.cwd() / "dataset" / "light_measurements",
    ]

    # Prefer folders named light_measurements because the user now wants a folder input.
    for root in roots:
        if root is None:
            continue
        root = Path(root)
        candidates = [
            root / "light_measurements",
            root / "light_measurements_unzipped" / "light_measurements",
            root / "light_measurements_unzipped",
        ]
        for c in candidates:
            if c.exists() and c.is_dir() and list(c.rglob("*.csv")):
                return c

    # Then direct ZIP/CSV files.
    for name in ["light_measurements.zip", "Testroom Lights.csv", "Testroom_Lights.csv"]:
        hit = find_file_recursive(roots, name)
        if hit is not None:
            return hit

    # Last resort: any CSV that resembles a light export.
    for root in roots:
        root = Path(root)
        if root.exists() and root.is_dir():
            for p in sorted(root.rglob("*.csv")):
                if "light" in p.name.lower() or "testroom" in p.name.lower():
                    return p
    return None


def load_table_flexible(
    outputs: Path,
    filename: str,
    user_path: Path | None = None,
    required: bool = False,
) -> pd.DataFrame:
    """Load a table using explicit path first, then exact/recursive discovery."""
    search_roots = [
        outputs,
        outputs / "results",
        outputs / "matrices",
        outputs / "matrices" / "metadata",
        outputs / "matrices" / "timeline",
        outputs / "matrices" / "surveys",
        outputs / "matrices" / "integrated",
        outputs / "validation",
        outputs.parent,
        Path.cwd(),
    ]
    if user_path is not None:
        p = Path(user_path)
        if p.exists() and p.is_file() and p.stat().st_size > 0:
            return pd.read_csv(p)
        if p.exists() and p.is_dir():
            hit = find_file_recursive([p], filename)
            if hit is not None:
                return pd.read_csv(hit)

    p = find_file_recursive(search_roots, filename)
    if p is None:
        if required:
            raise FileNotFoundError(
                f"Could not locate required file '{filename}'. Searched: "
                + ", ".join(str(r) for r in search_roots)
            )
        return pd.DataFrame()
    return pd.read_csv(p)


def load_table(outputs: Path, filename: str, required: bool = False) -> pd.DataFrame:
    p = find_file(outputs, filename)
    if p is None:
        if required:
            raise FileNotFoundError(f"Could not locate required file under {outputs}: {filename}")
        return pd.DataFrame()
    return pd.read_csv(p)


def load_json(outputs: Path, filename: str) -> dict[str, Any]:
    p = find_file(outputs, filename)
    if p is None:
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def feature_label(x: Any) -> str:
    s = clean_text(x)
    if "__vs__" in s:
        a, b = s.split("__vs__", 1)
        return f"{feature_label(a)} ↔ {feature_label(b)}"
    mapping = {
        "empatica_eda_mean": "skin conductance level",
        "empatica_eda_slope_per_min": "skin conductance trend",
        "empatica_temp_mean": "wrist skin temperature",
        "empatica_temp_slope_per_min": "wrist skin-temperature trend",
        "empatica_acc_enmo_mean": "wearable movement",
        "empatica_acc_high_motion_pct": "high-movement burden",
        "empatica_bvp_abs_mean": "pulse-wave amplitude proxy",
        "eeg_delta_relative_power_mean_all_channels": "EEG delta spectral feature",
        "eeg_theta_relative_power_mean_all_channels": "EEG theta spectral feature",
        "eeg_alpha_relative_power_mean_all_channels": "EEG alpha spectral feature",
        "eeg_beta_relative_power_mean_all_channels": "EEG beta spectral feature",
        "eeg_gamma_relative_power_mean_all_channels": "EEG gamma spectral feature",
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
    s = s.replace("relative_power_mean_all_channels", "spectral feature")
    s = s.replace("absolute_power_mean_all_channels", "absolute spectral feature")
    s = s.replace("_", " ")
    return s


def feature_family(feature: str) -> str:
    f = clean_text(feature)
    if f.startswith("empatica_eda"):
        return "wearable EDA"
    if f.startswith("empatica_temp"):
        return "wearable temperature"
    if f.startswith("empatica_acc"):
        return "wearable movement"
    if f.startswith("empatica_bvp") or "bvp" in f:
        return "wearable BVP"
    if f.startswith("eeg"):
        return "EEG spectral feature"
    if f.startswith("video_behavior"):
        if any(k in f for k in ["face", "eye", "mouth"]):
            return "camera-observed facial behavior"
        return "camera-observed gesture/body behavior"
    return "other"


def is_biological_or_behavioral_feature(feature: str) -> bool:
    f = feature.lower()
    if any(p in f for p in QC_EXCLUDE_PATTERNS):
        # Keep actual behavior "face_presence" or "hand_presence"; presence is a behavior tracking metric,
        # not QC, when it is in video_behavior namespace.
        if f.startswith("video_behavior") and ("presence" in f or "tracking" in f):
            return True
        return False
    return f.startswith(("empatica_", "eeg_", "video_behavior_"))


def fdr_bh(pvals: Iterable[float]) -> np.ndarray:
    vals = np.array([np.nan if p is None else float(p) for p in pvals], dtype=float)
    out = np.full_like(vals, np.nan, dtype=float)
    ok = np.isfinite(vals)
    if ok.sum() == 0:
        return out
    p = vals[ok]
    order = np.argsort(p)
    ranked = p[order]
    n = len(ranked)
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty_like(q)
    tmp[order] = q
    out[ok] = tmp
    return out


def numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def standardize(s: pd.Series) -> pd.Series:
    x = numeric_series(s)
    sd = x.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (x - x.mean()) / sd


def make_evidence_hierarchy_table() -> pd.DataFrame:
    rows = [
        {
            "evidence_layer": "Environmental metrology",
            "question_answered": "Were the intended room conditions implemented and documented?",
            "required_data": "Lighting, thermal, acoustic, air-quality and timing measurements or logs",
            "statistical_model_or_check": "Descriptive exposure/QC summary; no participant inference",
            "claim_allowed": "Implemented environmental conditions were characterized.",
            "claim_not_allowed": "Physiological, circadian, or causal effect of the exposure.",
            "main_manuscript_role": "Design validity and boundary condition reporting",
        },
        {
            "evidence_layer": "Condition contrast",
            "question_answered": "Do nominal red and blue sessions differ within comparable phases?",
            "required_data": "Condition label, phase-level features, condition balance descriptors",
            "statistical_model_or_check": "Between-session condition model or Mann-Whitney/Hedges g within phase; FDR correction",
            "claim_allowed": "Condition-associated difference under the implemented design.",
            "claim_not_allowed": "Mechanism, melanopic dose effect, circadian effect, or equivalence from a null result.",
            "main_manuscript_role": "Environmental attribution layer",
        },
        {
            "evidence_layer": "Protocol-stage contrast",
            "question_answered": "Do repeated phases differ within session?",
            "required_data": "Repeated phase rows per session; aligned timeline",
            "statistical_model_or_check": "Paired/stage model, Wilcoxon or cluster-aware phase model; FDR correction",
            "claim_allowed": "Stage-structured response under the protocol.",
            "claim_not_allowed": "Pure task-frequency or single-stimulus causal effect in a fixed-order protocol.",
            "main_manuscript_role": "Design-sensitivity and response-structure layer",
        },
        {
            "evidence_layer": "Baseline-relative change",
            "question_answered": "How does each phase deviate from P4 resting baseline?",
            "required_data": "Resting baseline phase and later/earlier comparable phase rows",
            "statistical_model_or_check": "Within-session deviation from P4; paired effect size and FDR",
            "claim_allowed": "Baseline-relative drift or deviation.",
            "claim_not_allowed": "Independent discovery if it duplicates a phase contrast.",
            "main_manuscript_role": "Temporal drift and baseline anchoring layer",
        },
        {
            "evidence_layer": "Cross-modal convergence",
            "question_answered": "Do physiology and observable behavior covary after accounting for design structure?",
            "required_data": "Multimodal phase rows; phase and condition descriptors",
            "statistical_model_or_check": "Repeated-measures/residualized association; cluster bootstrap CI",
            "claim_allowed": "Associational physiology-behavior convergence.",
            "claim_not_allowed": "Psychological labeling, emotion recognition, stress detection, or causality.",
            "main_manuscript_role": "Contextualization of physiology by observable behavior",
        },
        {
            "evidence_layer": "QC sensitivity",
            "question_answered": "Is the result stable to quality-control inclusion tier?",
            "required_data": "Strict and relaxed QC versions of the same estimate",
            "statistical_model_or_check": "Direction and tolerance agreement across QC tiers",
            "claim_allowed": "Estimate is robust or sensitive to QC choices.",
            "claim_not_allowed": "Substantive biological interpretation if the estimate is QC-fragile.",
            "main_manuscript_role": "Trustworthiness and reproducibility layer",
        },
    ]
    return pd.DataFrame(rows)


def parse_decimal_comma(x: str) -> float | str:
    s = clean_text(x)
    if s == "":
        return np.nan
    s = s.replace(",", ".")
    try:
        return float(s)
    except Exception:
        return clean_text(x)


def read_light_measurements_export(path: Path | None) -> tuple[str, str]:
    """Return (text, source_name) from a light-measurement ZIP, folder, or CSV file."""
    if path is None:
        return "", ""
    path = Path(path)
    if not path.exists():
        return "", ""

    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            csv_names = [name for name in z.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                return "", ""
            # Prefer the known export name but fall back to the first CSV.
            target = next((n for n in csv_names if "testroom lights" in n.lower()), csv_names[0])
            return z.read(target).decode("latin1"), f"{path.name}:{target}"

    if path.is_dir():
        csv_files = sorted(path.rglob("*.csv"))
        if not csv_files:
            return "", ""
        target = next((p for p in csv_files if "testroom lights" in p.name.lower()), csv_files[0])
        return target.read_text(encoding="latin1"), str(target)

    if path.is_file() and path.suffix.lower() == ".csv":
        return path.read_text(encoding="latin1"), str(path)

    return "", ""


def parse_light_measurements(light_path: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse light measurements from ZIP, folder, or direct CSV export."""
    text, source_name = read_light_measurements_export(light_path)
    if not text:
        return pd.DataFrame(), pd.DataFrame()

    lines = [line.split(";") for line in text.splitlines()]
    if len(lines) < 10:
        return pd.DataFrame(), pd.DataFrame()

    names = []
    for row in lines:
        if row and clean_text(row[0]).lower() == "name":
            names = [clean_text(x) for x in row[1:]]
            break
    if not names:
        names = [f"measurement_{i+1}" for i in range(max(len(r) for r in lines) - 1)]

    wanted = {
        "Ev [lx] (CIE1931 2°)": "vertical_photopic_illuminance_lx",
        "Ee [W/sqm] (230-1000nm)": "spectral_irradiance_230_1000_w_m2",
        "CCT [K]": "correlated_color_temperature_K",
        "DWl [nm] (CIE1931 2°)": "dominant_wavelength_nm",
        "x": "cie1931_x",
        "y": "cie1931_y",
        "Ra": "cri_Ra",
        "Re": "cri_Re",
        "X v,mel,D65 (MEDI) [lx]": "melanopic_edi_lx",
        "a mel,v": "melanopic_action_factor",
        "m v,mel,D65 (MDER)": "melanopic_daylight_efficacy_ratio_mder",
        "EML [lx]": "equivalent_melanopic_lux_eml",
    }

    measurement_meta = {name: {"measurement_name": name} for name in names}
    for row in lines:
        if not row:
            continue
        key = clean_text(row[0])
        if key in ["Date", "Time", "Device number: 2191324", "Measuring mode", "Correction", "Averages", "T_int [ms]"]:
            values = row[1:]
            for i, name in enumerate(names):
                if i < len(values):
                    measurement_meta[name][key] = clean_text(values[i])

    rows = []
    for row in lines:
        if not row:
            continue
        key = clean_text(row[0])
        if key not in wanted:
            continue
        metric = wanted[key]
        for i, name in enumerate(names):
            if i + 1 < len(row):
                val = parse_decimal_comma(row[i + 1])
                condition = "blue" if "blue" in name.lower() else "red" if "red" in name.lower() else "unknown"
                rows.append({
                    "condition": condition,
                    "measurement_name": name,
                    "source_metric": key,
                    "metric": metric,
                    "value": val,
                    "unit": metric.split("_")[-1] if metric.endswith(("_lx", "_K", "_nm")) else "",
                    "measurement_date": measurement_meta[name].get("Date", ""),
                    "measurement_time": measurement_meta[name].get("Time", ""),
                    "device_number": "2191324",
                    "measurement_mode": measurement_meta[name].get("Measuring mode", "Irradiance"),
                    "calibration_status": "not available in provided export",
                    "sensor_position": "vertical eye-level position according to measurement label",
                    "sensor_orientation": "vertical eye orientation; exact azimuth not available in provided export",
                    "repeated_across_sessions": "no; single measurement export provided",
                    "daylight_control": "not recorded in measurement export; manuscript should state whether blinds/daylight were controlled",
                    "spectral_power_distribution_available": "yes; wavelength-level irradiance is included in the CSV export",
                    "interpretation": "implemented room-lighting characterization; not a complete melanopic/circadian dose protocol",
                    "source_file": source_name,
                })
    raw = pd.DataFrame(rows)

    summary_rows = []
    if not raw.empty:
        pivot = raw.pivot_table(index=["condition", "metric"], values="value", aggfunc=["mean", "std", "min", "max", "count"])
        pivot.columns = ["mean", "sd", "min", "max", "n"]
        pivot = pivot.reset_index()
        for _, r in pivot.iterrows():
            summary_rows.append({
                "environment_variable": r["metric"],
                "condition": r["condition"],
                "mean": r["mean"],
                "sd": r["sd"],
                "min": r["min"],
                "max": r["max"],
                "n_measurements": int(r["n"]),
                "source": source_name,
                "used_in_analysis": "descriptive only",
                "interpretation_limit": "single exported vertical-eye measurement; not a session-varying exposure log",
            })
    return raw, pd.DataFrame(summary_rows)


def environmental_reporting_table(curated: pd.DataFrame, timeline: pd.DataFrame, survey_pre: pd.DataFrame, light_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    if not timeline.empty and "start_time_local" in timeline.columns:
        times = pd.to_datetime(timeline["start_time_local"], errors="coerce")
        if times.notna().any():
            # Exact session dates are not published; report the length of the collection window only.
            span_days = (times.max().normalize() - times.min().normalize()).days + 1
            rows.append({
                "variable": "experiment date range",
                "mean_sd": f"{span_days}-day collection window",
                "min": "not published",
                "max": "not published",
                "source": "timeline_phase_matrix.csv",
                "used_in_analysis": "design descriptor",
                "reporting_status": "available",
                "interpretation": "late winter/early spring session window; not a substitute for chamber thermal logs",
            })

    if not survey_pre.empty:
        thermal_cols = [c for c in survey_pre.columns if "therm" in c.lower()]
        if thermal_cols:
            col = thermal_cols[0]
            dist = survey_pre[col].astype(str).str.strip().value_counts(dropna=False)
            rows.append({
                "variable": "pre-experiment thermal sensation",
                "mean_sd": "",
                "min": "",
                "max": "",
                "source": "survey_pre_experiment.csv",
                "used_in_analysis": "descriptive only",
                "reporting_status": "available",
                "interpretation": "; ".join([f"{k}: {v}" for k, v in dist.items()]),
            })

    for var in ["air_temperature", "relative_humidity", "co2", "air_velocity", "operative_temperature", "globe_temperature"]:
        possible = [c for c in curated.columns if var in c.lower()]
        if possible:
            c = possible[0]
            x = pd.to_numeric(curated[c], errors="coerce")
            rows.append({
                "variable": c,
                "mean_sd": f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if x.notna().any() else "",
                "min": f"{x.min():.2f}" if x.notna().any() else "",
                "max": f"{x.max():.2f}" if x.notna().any() else "",
                "source": "research_curated_analysis_matrix.csv",
                "used_in_analysis": "available if explicitly modeled",
                "reporting_status": "available in curated matrix",
                "interpretation": "environmental descriptor",
            })
        else:
            rows.append({
                "variable": var.replace("_", " "),
                "mean_sd": "not available",
                "min": "not available",
                "max": "not available",
                "source": "NEXT.ROOM station can monitor this variable, but no session-level log was present in the final curated matrix",
                "used_in_analysis": "not used",
                "reporting_status": "missing from final analysis matrix",
                "interpretation": "unavailable in the analysis matrix; thermal or environmental confounding cannot be excluded",
            })

    if not light_summary.empty:
        for _, r in light_summary.iterrows():
            if r["environment_variable"] in [
                "vertical_photopic_illuminance_lx",
                "correlated_color_temperature_K",
                "melanopic_edi_lx",
                "melanopic_daylight_efficacy_ratio_mder",
                "equivalent_melanopic_lux_eml",
                "cri_Ra",
            ]:
                rows.append({
                    "variable": f"{r['environment_variable']} ({r['condition']})",
                    "mean_sd": f"{float(r['mean']):.2f}" if pd.notna(r["mean"]) else "",
                    "min": f"{float(r['min']):.2f}" if pd.notna(r["min"]) else "",
                    "max": f"{float(r['max']):.2f}" if pd.notna(r["max"]) else "",
                    "source": r["source"],
                    "used_in_analysis": "descriptive only",
                    "reporting_status": "available",
                    "interpretation": r["interpretation_limit"],
                })

    return pd.DataFrame(rows)


def summarize_condition_balance(survey_pre: pd.DataFrame, metadata: pd.DataFrame, timeline: pd.DataFrame) -> pd.DataFrame:
    if survey_pre.empty:
        return pd.DataFrame()

    df = survey_pre.copy()
    # Normalize condition typo from source.
    cond_col = "light_condiiton" if "light_condiiton" in df.columns else "light_condition" if "light_condition" in df.columns else None
    if cond_col is None:
        return pd.DataFrame()
    df["condition"] = df[cond_col].astype(str).str.strip().str.lower()

    if not metadata.empty and "participant_id" in metadata.columns:
        meta_cols = [c for c in ["participant_id", "session_id", "time_cluster"] if c in metadata.columns]
        df = df.merge(metadata[meta_cols].drop_duplicates("participant_id"), on="participant_id", how="left")

    if not timeline.empty and {"participant_id", "phase_order", "start_time_local"}.issubset(timeline.columns):
        start = timeline[timeline["phase_order"].eq(1)][["participant_id", "start_time_local"]].copy()
        start["start_time"] = pd.to_datetime(start["start_time_local"], errors="coerce")
        start["session_start_hour"] = start["start_time"].dt.hour + start["start_time"].dt.minute / 60
        df = df.merge(start[["participant_id", "session_start_hour"]], on="participant_id", how="left")

    rows = []
    numeric_keywords = ["fatigue", "mood", "arousal", "session_start_hour"]
    for col in df.columns:
        if col in ["timestamp", "participant_id", "condition", cond_col, "session_id", "start_time_local", "start_time"]:
            continue
        by = df.groupby("condition")[col]
        if any(k in col.lower() for k in numeric_keywords):
            x = pd.to_numeric(df[col], errors="coerce")
            if x.notna().sum() == 0:
                continue
            row = {
                "variable": col,
                "variable_type": "numeric/descriptive",
                "red_summary": "",
                "blue_summary": "",
                "balance_metric": "standardized mean difference",
                "balance_value": np.nan,
                "n_red": int((df["condition"] == "red").sum()),
                "n_blue": int((df["condition"] == "blue").sum()),
                "interpretation": "descriptive balance check; not a hypothesis test",
            }
            vals = {}
            for cond in ["red", "blue"]:
                s = pd.to_numeric(df.loc[df["condition"].eq(cond), col], errors="coerce").dropna()
                vals[cond] = s
                row[f"{cond}_summary"] = f"{s.mean():.2f} ± {s.std(ddof=1):.2f}" if len(s) else "missing"
            if len(vals["red"]) > 1 and len(vals["blue"]) > 1:
                pooled = math.sqrt(((len(vals["red"]) - 1) * vals["red"].var(ddof=1) + (len(vals["blue"]) - 1) * vals["blue"].var(ddof=1)) / max(len(vals["red"]) + len(vals["blue"]) - 2, 1))
                if pooled > 0:
                    row["balance_value"] = (vals["red"].mean() - vals["blue"].mean()) / pooled
            rows.append(row)
        else:
            counts = df.groupby(["condition", col]).size().reset_index(name="n")
            red_total = max((df["condition"] == "red").sum(), 1)
            blue_total = max((df["condition"] == "blue").sum(), 1)
            cats = sorted(df[col].dropna().astype(str).unique())
            red_parts, blue_parts = [], []
            max_abs_diff = 0.0
            for cat in cats:
                nr = int(((df["condition"] == "red") & (df[col].astype(str) == cat)).sum())
                nb = int(((df["condition"] == "blue") & (df[col].astype(str) == cat)).sum())
                pr = nr / red_total
                pb = nb / blue_total
                max_abs_diff = max(max_abs_diff, abs(pr - pb))
                red_parts.append(f"{cat}: {nr} ({100*pr:.1f}%)")
                blue_parts.append(f"{cat}: {nb} ({100*pb:.1f}%)")
            rows.append({
                "variable": col,
                "variable_type": "categorical/descriptive",
                "red_summary": "; ".join(red_parts),
                "blue_summary": "; ".join(blue_parts),
                "balance_metric": "maximum absolute proportion difference",
                "balance_value": max_abs_diff,
                "n_red": int((df["condition"] == "red").sum()),
                "n_blue": int((df["condition"] == "blue").sum()),
                "interpretation": "descriptive balance check; not a hypothesis test",
            })

    return pd.DataFrame(rows)


def select_priority_features(curated: pd.DataFrame, candidates: pd.DataFrame, feature_summary: pd.DataFrame, max_features: int) -> list[str]:
    selected: list[str] = []
    if not candidates.empty:
        c = candidates.copy()
        if "abs_effect_size" in c.columns:
            c["abs_effect_size"] = pd.to_numeric(c["abs_effect_size"], errors="coerce")
            c = c.sort_values("abs_effect_size", ascending=False)
        for f in c["feature"].dropna().astype(str):
            if "__vs__" in f:
                for part in f.split("__vs__"):
                    if part in curated.columns and is_biological_or_behavioral_feature(part):
                        selected.append(part)
            elif f in curated.columns and is_biological_or_behavioral_feature(f):
                selected.append(f)

    for f in DEFAULT_PRIORITY_FEATURES:
        if f in curated.columns and is_biological_or_behavioral_feature(f):
            selected.append(f)

    if not feature_summary.empty and "research_feature" in feature_summary.columns:
        fs = feature_summary.copy()
        if "included_final" in fs.columns:
            fs = fs[norm_bool(fs["included_final"])]
        if "analysis_role" in fs.columns:
            fs = fs[fs["analysis_role"].astype(str).str.lower().eq("primary")]
        if "std" in fs.columns:
            fs["std"] = pd.to_numeric(fs["std"], errors="coerce")
            fs = fs.sort_values("std", ascending=False)
        for f in fs["research_feature"].dropna().astype(str):
            if f in curated.columns and is_biological_or_behavioral_feature(f):
                selected.append(f)

    out = []
    seen = set()
    for f in selected:
        if f not in seen and f in curated.columns and curated[f].notna().sum() >= 20:
            out.append(f)
            seen.add(f)
        if len(out) >= max_features:
            break
    return out


def analysis_df(curated: pd.DataFrame, qc_tier: str = "strict") -> pd.DataFrame:
    if curated.empty:
        return pd.DataFrame()
    d = curated.copy()
    if "phase_order" in d.columns:
        d["phase_order"] = pd.to_numeric(d["phase_order"], errors="coerce")
        d = d[d["phase_order"].isin(CORE_PHASES)]
    if qc_tier == "strict" and "analysis_include_multimodal_strict" in d.columns:
        d = d[norm_bool(d["analysis_include_multimodal_strict"])]
    elif qc_tier == "relaxed" and "analysis_include_multimodal_relaxed" in d.columns:
        d = d[norm_bool(d["analysis_include_multimodal_relaxed"])]
    d["light_condition"] = d["light_condition"].astype(str).str.strip().str.lower()
    d = d[d["light_condition"].isin(["red", "blue"])]
    return d


def design_matrix(df: pd.DataFrame, model: str) -> tuple[np.ndarray, list[str]]:
    n = len(df)
    cols = [np.ones(n)]
    names = ["Intercept"]

    cond_red = (df["light_condition"].astype(str).str.lower() == "red").astype(float).to_numpy()
    if model in ["condition", "phase_condition", "interaction"]:
        cols.append(cond_red)
        names.append("condition_red")

    if model in ["phase", "phase_condition", "interaction"]:
        phase = pd.Categorical(df["phase_order"].astype(int), categories=CORE_PHASES)
        dum = pd.get_dummies(phase, prefix="P", drop_first=True, dtype=float)
        for c in dum.columns:
            cols.append(dum[c].to_numpy(dtype=float))
            names.append(str(c))

    if model == "interaction":
        phase = pd.Categorical(df["phase_order"].astype(int), categories=CORE_PHASES)
        dum = pd.get_dummies(phase, prefix="P", drop_first=True, dtype=float)
        for c in dum.columns:
            cols.append(dum[c].to_numpy(dtype=float) * cond_red)
            names.append(f"{c}:condition_red")

    return np.column_stack(cols), names


def fit_ols_r2_aic(y: np.ndarray, X: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y = y[ok]
    X = X[ok]
    n = len(y)
    k = X.shape[1]
    if n <= k + 1:
        return {"n": n, "k": k, "r2": np.nan, "aic": np.nan, "rss": np.nan}
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / tss if tss > 0 else np.nan
    aic = n * np.log(max(rss / n, 1e-12)) + 2 * k
    return {"n": n, "k": k, "r2": r2, "aic": aic, "rss": rss}


def dominance_for_feature(d: pd.DataFrame, feature: str) -> dict[str, Any]:
    sub = d[["session_id", "phase_order", "light_condition", feature]].dropna().copy()
    sub["y"] = standardize(sub[feature])
    sub = sub.dropna(subset=["y"])
    if sub["session_id"].nunique() < 8 or len(sub) < 30:
        return {"feature": feature, "n_rows": len(sub), "n_sessions": sub["session_id"].nunique(), "status": "insufficient_data"}

    models = ["null", "condition", "phase", "phase_condition", "interaction"]
    fits = {}
    for m in models:
        X, _ = design_matrix(sub, m)
        fits[m] = fit_ols_r2_aic(sub["y"].to_numpy(), X)

    aics = {m: fits[m]["aic"] for m in models}
    best_model = min([m for m in models if np.isfinite(aics[m])], key=lambda m: aics[m])

    delta_phase_vs_null = fits["phase"]["r2"] - fits["null"]["r2"]
    delta_condition_vs_null = fits["condition"]["r2"] - fits["null"]["r2"]
    delta_condition_added_to_phase = fits["phase_condition"]["r2"] - fits["phase"]["r2"]
    delta_interaction_added = fits["interaction"]["r2"] - fits["phase_condition"]["r2"]

    vals = {
        "phase": delta_phase_vs_null,
        "condition": delta_condition_vs_null,
        "condition_added_to_phase": delta_condition_added_to_phase,
        "interaction_added": delta_interaction_added,
    }
    dominant_component = max(vals, key=lambda k: vals[k] if np.isfinite(vals[k]) else -np.inf)

    return {
        "feature": feature,
        "feature_label": feature_label(feature),
        "feature_family": feature_family(feature),
        "n_rows": int(len(sub)),
        "n_sessions": int(sub["session_id"].nunique()),
        "r2_null": fits["null"]["r2"],
        "r2_condition": fits["condition"]["r2"],
        "r2_phase": fits["phase"]["r2"],
        "r2_phase_condition": fits["phase_condition"]["r2"],
        "r2_interaction": fits["interaction"]["r2"],
        "delta_r2_phase_vs_null": delta_phase_vs_null,
        "delta_r2_condition_vs_null": delta_condition_vs_null,
        "delta_r2_condition_added_to_phase": delta_condition_added_to_phase,
        "delta_r2_interaction_added": delta_interaction_added,
        "aic_null": fits["null"]["aic"],
        "aic_condition": fits["condition"]["aic"],
        "aic_phase": fits["phase"]["aic"],
        "aic_phase_condition": fits["phase_condition"]["aic"],
        "aic_interaction": fits["interaction"]["aic"],
        "aic_selected_model": best_model,
        "dominant_component_by_delta_r2": dominant_component,
        "status": "ok",
    }


def bootstrap_dominance(d: pd.DataFrame, feature: str, n_boot: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sub = d[["session_id", "phase_order", "light_condition", feature]].dropna().copy()
    sub["y"] = standardize(sub[feature])
    sub = sub.dropna(subset=["y"])
    sessions = np.array(sorted(sub["session_id"].dropna().unique()))
    if len(sessions) < 8 or len(sub) < 30:
        return {"feature": feature, "bootstrap_status": "insufficient_data"}

    obs = dominance_for_feature(sub.rename(columns={"y": feature}), feature) if False else dominance_for_feature(d, feature)
    vals = {k: [] for k in ["delta_r2_phase_vs_null", "delta_r2_condition_vs_null", "delta_r2_condition_added_to_phase", "delta_r2_interaction_added"]}
    best_models = []
    components = []
    for _ in range(n_boot):
        sampled = rng.choice(sessions, size=len(sessions), replace=True)
        parts = []
        for j, sid in enumerate(sampled):
            block = sub[sub["session_id"].eq(sid)].copy()
            # Keep bootstrap duplicates distinguishable as clusters.
            block["session_id"] = f"{sid}__boot{j}"
            parts.append(block)
        bd = pd.concat(parts, ignore_index=True)
        result = dominance_for_feature(bd, feature)
        if result.get("status") == "ok":
            for k in vals:
                vals[k].append(result.get(k, np.nan))
            best_models.append(result.get("aic_selected_model", ""))
            components.append(result.get("dominant_component_by_delta_r2", ""))

    row = {
        "feature": feature,
        "feature_label": feature_label(feature),
        "feature_family": feature_family(feature),
        "n_bootstrap_success": len(best_models),
        "bootstrap_status": "ok" if best_models else "failed",
    }
    for k, arr in vals.items():
        a = np.array(arr, dtype=float)
        row[f"{k}_median"] = np.nanmedian(a) if len(a) else np.nan
        row[f"{k}_ci95_low"] = np.nanpercentile(a, 2.5) if len(a) else np.nan
        row[f"{k}_ci95_high"] = np.nanpercentile(a, 97.5) if len(a) else np.nan
    if best_models:
        row["aic_selected_model_mode"] = pd.Series(best_models).mode().iloc[0]
        row["dominant_component_mode"] = pd.Series(components).mode().iloc[0]
        row["phase_dominance_bootstrap_pct"] = 100 * np.mean(np.array(components) == "phase")
    return row


def build_dominance_tables(curated: pd.DataFrame, priority_features: list[str], n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = analysis_df(curated, "strict")
    ols_rows = []
    boot_rows = []
    for i, f in enumerate(priority_features):
        if f not in d.columns:
            continue
        ols_rows.append(dominance_for_feature(d, f))
        boot_rows.append(bootstrap_dominance(d, f, n_boot=n_boot, seed=seed + i))
    return pd.DataFrame(ols_rows), pd.DataFrame(boot_rows)


def build_gee_sensitivity(curated: pd.DataFrame, priority_features: list[str]) -> pd.DataFrame:
    if not STATSMODELS_AVAILABLE:
        return pd.DataFrame([{"status": "statsmodels_not_available"}])

    d0 = analysis_df(curated, "strict")
    rows = []
    for f in priority_features:
        if f not in d0.columns:
            continue
        d = d0[["session_id", "phase_order", "light_condition", f]].dropna().copy()
        if len(d) < 30 or d["session_id"].nunique() < 8:
            rows.append({"feature": f, "status": "insufficient_data"})
            continue
        d["y"] = standardize(d[f])
        d = d.dropna(subset=["y"])
        d["phase"] = d["phase_order"].astype(int).astype("category")
        d["condition"] = d["light_condition"].astype(str).str.lower().astype("category")

        try:
            model = smf.gee(
                "y ~ C(phase) * C(condition)",
                groups="session_id",
                data=d,
                family=sm.families.Gaussian(),
                cov_struct=sm.cov_struct.Exchangeable(),
            )
            res = model.fit(maxiter=100)
            terms = res.wald_test_terms().summary_frame().reset_index().rename(columns={"index": "term"})
            term_map = {}
            for _, tr in terms.iterrows():
                term = str(tr["term"])
                chi = tr.get("chi2", np.nan)
                if isinstance(chi, (list, tuple, np.ndarray)):
                    try:
                        chi = float(np.array(chi).ravel()[0])
                    except Exception:
                        chi = np.nan
                pval = tr.get("P>chi2", tr.get("pvalue", np.nan))
                term_map[term] = {"wald_chi2": float(chi) if pd.notna(chi) else np.nan, "p_value": float(pval) if pd.notna(pval) else np.nan, "df": tr.get("df constraint", np.nan)}

            rows.append({
                "feature": f,
                "feature_label": feature_label(f),
                "feature_family": feature_family(f),
                "n_rows": int(len(d)),
                "n_sessions": int(d["session_id"].nunique()),
                "gee_scale": getattr(res, "scale", np.nan),
                "phase_wald_chi2": term_map.get("C(phase)", {}).get("wald_chi2", np.nan),
                "phase_df": term_map.get("C(phase)", {}).get("df", np.nan),
                "phase_p_value": term_map.get("C(phase)", {}).get("p_value", np.nan),
                "condition_wald_chi2": term_map.get("C(condition)", {}).get("wald_chi2", np.nan),
                "condition_df": term_map.get("C(condition)", {}).get("df", np.nan),
                "condition_p_value": term_map.get("C(condition)", {}).get("p_value", np.nan),
                "interaction_wald_chi2": term_map.get("C(phase):C(condition)", {}).get("wald_chi2", np.nan),
                "interaction_df": term_map.get("C(phase):C(condition)", {}).get("df", np.nan),
                "interaction_p_value": term_map.get("C(phase):C(condition)", {}).get("p_value", np.nan),
                "status": "ok",
            })
        except Exception as exc:
            rows.append({"feature": f, "feature_label": feature_label(f), "feature_family": feature_family(f), "status": f"gee_failed: {exc}"})

    out = pd.DataFrame(rows)
    if not out.empty and "status" in out.columns:
        ok = out["status"].eq("ok")
        for col in ["phase_p_value", "condition_p_value", "interaction_p_value"]:
            if col in out.columns:
                out[col.replace("_p_value", "_fdr_p_value")] = np.nan
                out.loc[ok, col.replace("_p_value", "_fdr_p_value")] = fdr_bh(out.loc[ok, col])
        if "phase_fdr_p_value" in out.columns:
            def dominant(row):
                ps = {
                    "phase": row.get("phase_fdr_p_value", np.nan),
                    "condition": row.get("condition_fdr_p_value", np.nan),
                    "interaction": row.get("interaction_fdr_p_value", np.nan),
                }
                sig = [k for k, p in ps.items() if pd.notna(p) and p < 0.05]
                if not sig:
                    return "none_fdr_significant"
                if "phase" in sig and "condition" not in sig and "interaction" not in sig:
                    return "phase"
                if "condition" in sig and "phase" not in sig and "interaction" not in sig:
                    return "condition"
                if "interaction" in sig:
                    return "phase_condition_interaction"
                return "+".join(sig)
            out["gee_dominant_term_by_fdr"] = out.apply(dominant, axis=1)
    return out


def residualize(y: pd.Series, design: pd.DataFrame) -> pd.Series:
    yy = pd.to_numeric(y, errors="coerce")
    X = design.astype(float)
    ok = yy.notna() & np.isfinite(X).all(axis=1)
    resid = pd.Series(np.nan, index=y.index, dtype=float)
    if ok.sum() < X.shape[1] + 3:
        return resid
    beta, *_ = np.linalg.lstsq(X.loc[ok].to_numpy(), yy.loc[ok].to_numpy(), rcond=None)
    pred = X.to_numpy() @ beta
    resid.loc[:] = yy.to_numpy() - pred
    return resid


def phase_condition_design(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({"intercept": 1.0}, index=df.index)
    phase = pd.Categorical(df["phase_order"].astype(int), categories=CORE_PHASES)
    phase_d = pd.get_dummies(phase, prefix="P", drop_first=True, dtype=float)
    cond = (df["light_condition"].astype(str).str.lower() == "red").astype(float).rename("condition_red")
    return pd.concat([X, phase_d.set_index(df.index), cond], axis=1)


def pearson_with_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return np.nan, np.nan
    if SCIPY_AVAILABLE:
        r, p = stats.pearsonr(x[ok], y[ok])
        return float(r), float(p)
    r = float(np.corrcoef(x[ok], y[ok])[0, 1])
    return r, np.nan


def cluster_bootstrap_corr(df: pd.DataFrame, xcol: str, ycol: str, n_boot: int, seed: int) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    sessions = np.array(sorted(df["session_id"].dropna().unique()))
    vals = []
    if len(sessions) < 5:
        return np.nan, np.nan, 0
    for _ in range(n_boot):
        sampled = rng.choice(sessions, size=len(sessions), replace=True)
        parts = []
        for sid in sampled:
            parts.append(df[df["session_id"].eq(sid)])
        b = pd.concat(parts, ignore_index=True)
        r, _ = pearson_with_p(b[xcol].to_numpy(), b[ycol].to_numpy())
        if np.isfinite(r):
            vals.append(r)
    if not vals:
        return np.nan, np.nan, 0
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals)


def build_residualized_cross_modal(curated: pd.DataFrame, rmcorr: pd.DataFrame, candidates: pd.DataFrame, n_boot: int, seed: int, max_pairs: int) -> pd.DataFrame:
    d = analysis_df(curated, "strict")
    if d.empty:
        d = analysis_df(curated, "relaxed")
    if d.empty:
        return pd.DataFrame()

    pairs = []
    if not candidates.empty:
        cc = candidates[candidates["result_type"].astype(str).eq("multimodal_correlation")].copy()
        if "abs_effect_size" in cc.columns:
            cc["abs_effect_size"] = pd.to_numeric(cc["abs_effect_size"], errors="coerce")
            cc = cc.sort_values("abs_effect_size", ascending=False)
        for f in cc["feature"].dropna().astype(str):
            if "__vs__" in f:
                a, b = f.split("__vs__", 1)
                if a in d.columns and b in d.columns:
                    pairs.append((a, b))
    if not rmcorr.empty:
        r = rmcorr.copy()
        if "fdr_p_value_within_qc_tier" in r.columns:
            r["fdr_p_value_within_qc_tier"] = pd.to_numeric(r["fdr_p_value_within_qc_tier"], errors="coerce")
            r = r.sort_values("fdr_p_value_within_qc_tier")
        elif "within_session_pearson_r" in r.columns:
            r["abs"] = pd.to_numeric(r["within_session_pearson_r"], errors="coerce").abs()
            r = r.sort_values("abs", ascending=False)
        for _, row in r.iterrows():
            a = row.get("feature_x")
            b = row.get("feature_y")
            if isinstance(a, str) and isinstance(b, str) and a in d.columns and b in d.columns:
                pairs.append((a, b))

    # De-duplicate and keep pairs involving camera behavior or physiology-behavior.
    dedup = []
    seen = set()
    for a, b in pairs:
        key = tuple(sorted([a, b]))
        if key in seen:
            continue
        seen.add(key)
        if ("video_behavior" in a or "video_behavior" in b) and is_biological_or_behavioral_feature(a) and is_biological_or_behavioral_feature(b):
            dedup.append((a, b))
        if len(dedup) >= max_pairs:
            break

    rows = []
    design = phase_condition_design(d)
    for i, (a, b) in enumerate(dedup):
        sub = d[["session_id", "phase_order", "light_condition", a, b]].dropna().copy()
        if len(sub) < 30 or sub["session_id"].nunique() < 8:
            continue
        X = phase_condition_design(sub)
        sub["x_residual"] = residualize(sub[a], X)
        sub["y_residual"] = residualize(sub[b], X)
        sub = sub.dropna(subset=["x_residual", "y_residual"])
        r, p = pearson_with_p(sub["x_residual"].to_numpy(), sub["y_residual"].to_numpy())
        lo, hi, nb = cluster_bootstrap_corr(sub, "x_residual", "y_residual", n_boot=n_boot, seed=seed + i)
        rows.append({
            "feature_x": a,
            "feature_x_label": feature_label(a),
            "feature_x_family": feature_family(a),
            "feature_y": b,
            "feature_y_label": feature_label(b),
            "feature_y_family": feature_family(b),
            "n_rows": int(len(sub)),
            "n_sessions": int(sub["session_id"].nunique()),
            "residualization_model": "feature ~ C(phase_order) + C(light_condition)",
            "residualized_pearson_r": r,
            "p_value": p,
            "cluster_bootstrap_ci95_low": lo,
            "cluster_bootstrap_ci95_high": hi,
            "n_bootstrap_success": nb,
            "interpretation": "phase/condition-residualized cross-modal association; not causal; not psychological-state labeling",
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value"] = fdr_bh(out["p_value"])
        out["abs_residualized_r"] = out["residualized_pearson_r"].abs()
        out = out.sort_values("abs_residualized_r", ascending=False)
    return out


def high_confidence_filter_provenance(candidates: pd.DataFrame, phase: pd.DataFrame, baseline: pd.DataFrame, condition: pd.DataFrame, corr: pd.DataFrame, rmcorr: pd.DataFrame, qcsens: pd.DataFrame, bootstrap_iters: int) -> pd.DataFrame:
    layers = [
        ("condition_contrast", condition, "fdr_p_value_within_qc_tier_and_role", "hedges_g_red_minus_blue", "condition-associated difference within phase"),
        ("phase_contrast", phase, "fdr_p_value_within_qc_tier_and_role", "paired_dz", "within-session protocol-stage contrast"),
        ("baseline_relative_change", baseline, "fdr_p_value_within_qc_tier_and_role", "paired_dz_delta_vs_baseline", "phase change relative to P4 resting baseline"),
        ("multimodal_correlation", corr, "fdr_p_value_within_qc_tier", "spearman_rho", "cross-modal association"),
        ("repeated_measures_cross_modal", rmcorr, "fdr_p_value_within_qc_tier", "within_session_pearson_r", "within-session centered cross-modal association"),
    ]
    rows = []
    for layer, df, fdr_col, effect_col, scope in layers:
        if df.empty:
            n_tests = 0
            fdr_sig = 0
            retained = 0
            min_abs = np.nan
        else:
            dd = df.copy()
            if "qc_tier" in dd.columns:
                dd = dd[dd["qc_tier"].astype(str).eq("strict")]
            if "analysis_role" in dd.columns and dd["analysis_role"].astype(str).eq("primary").any():
                dd = dd[dd["analysis_role"].astype(str).eq("primary")]
            n_tests = len(dd)
            effective_fdr_col = fdr_col
            if effective_fdr_col not in dd.columns and "fdr_p_value_within_qc_tier" in dd.columns:
                effective_fdr_col = "fdr_p_value_within_qc_tier"
            if effective_fdr_col not in dd.columns and "fdr_p_value" in dd.columns:
                effective_fdr_col = "fdr_p_value"
            if effective_fdr_col in dd.columns:
                fdr_sig = int((pd.to_numeric(dd[effective_fdr_col], errors="coerce") < 0.05).sum())
            else:
                fdr_sig = np.nan
            cc = candidates[candidates["result_type"].astype(str).eq(layer.replace("repeated_measures_cross_modal", "multimodal_correlation"))] if not candidates.empty else pd.DataFrame()
            retained = len(cc)
            if not cc.empty and "abs_effect_size" in cc.columns:
                min_abs = pd.to_numeric(cc["abs_effect_size"], errors="coerce").min()
            else:
                min_abs = np.nan

        rows.append({
            "evidence_layer": layer,
            "analysis_scope": scope,
            "n_tests_in_strict_primary_family": n_tests,
            "n_fdr_significant_at_0_05": fdr_sig,
            "n_final_manuscript_candidate_rows": retained,
            "observed_min_abs_effect_among_retained_rows": min_abs,
            "multiplicity_family": "FDR applied within QC tier and analysis role when available; cross-modal FDR within QC tier",
            "ci_rule": "candidate rows require CI excluding zero when ci_excludes_zero is available",
            "qc_sensitivity_rule": "candidate rows require qc_sensitivity_ok or robust_finding when available; qcsens compares strict and relaxed estimates",
            "bootstrap_ci_rule": f"bootstrap confidence intervals from upstream Script 11; recommended to report bootstrap_iters={bootstrap_iters}",
            "threshold_provenance": "analysis-derived final evidence filter; not originally preregistered; now formalized for reproducibility",
            "recommended_manuscript_wording": "Report as retained evidence under the specified filter, not as a preregistered confirmatory discovery.",
        })
    return pd.DataFrame(rows)


def condition_vs_phase_design_sensitivity(curated: pd.DataFrame, phase: pd.DataFrame, condition: pd.DataFrame, candidates: pd.DataFrame, dominance: pd.DataFrame) -> pd.DataFrame:
    d = analysis_df(curated, "strict")
    n_sessions = d["session_id"].nunique() if not d.empty else np.nan
    n_red = d[d["light_condition"].eq("red")]["session_id"].nunique() if not d.empty else np.nan
    n_blue = d[d["light_condition"].eq("blue")]["session_id"].nunique() if not d.empty else np.nan
    n_phase_rows = len(d)
    n_core_phases = d["phase_order"].nunique() if not d.empty else np.nan

    phase_candidates = len(candidates[candidates["result_type"].eq("phase_contrast")]) if not candidates.empty else 0
    condition_candidates = len(candidates[candidates["result_type"].eq("condition_contrast")]) if not candidates.empty else 0

    dom_phase_pct = np.nan
    if not dominance.empty and "dominant_component_by_delta_r2" in dominance.columns:
        ok = dominance[dominance["status"].eq("ok")] if "status" in dominance.columns else dominance
        if len(ok):
            dom_phase_pct = 100 * (ok["dominant_component_by_delta_r2"].eq("phase")).mean()

    return pd.DataFrame([
        {
            "comparison_dimension": "red-vs-blue condition",
            "design_type": "between-session",
            "nominal_units": f"{n_red} red sessions, {n_blue} blue sessions",
            "effective_repeated_structure": "one condition per session; condition not repeated within participant/session",
            "sensitivity_implication": "lower sensitivity to condition than paired phase comparisons, especially with n≈20 per condition",
            "high_confidence_findings": condition_candidates,
            "recommended_claim": "No robust condition-associated effect was retained under the final filter; do not claim equivalence.",
        },
        {
            "comparison_dimension": "protocol phase/stage",
            "design_type": "within-session repeated phases",
            "nominal_units": f"{n_phase_rows} strict phase rows across {n_sessions} sessions and {n_core_phases} core phases",
            "effective_repeated_structure": "same session contributes multiple phase rows",
            "sensitivity_implication": "higher sensitivity to phase/stage structure due to paired/repeated observations",
            "high_confidence_findings": phase_candidates,
            "recommended_claim": "The analysis was structurally more sensitive to protocol-stage effects than to condition effects.",
        },
        {
            "comparison_dimension": "dominance-model summary",
            "design_type": "model-based priority-feature comparison",
            "nominal_units": f"{len(dominance)} priority features",
            "effective_repeated_structure": "phase and condition predictors evaluated in common models",
            "sensitivity_implication": f"{dom_phase_pct:.1f}% of modeled priority features were phase-dominant by ΔR²" if np.isfinite(dom_phase_pct) else "not available",
            "high_confidence_findings": "",
            "recommended_claim": "Dominance analysis supports a design-sensitivity interpretation, not mechanistic proof.",
        },
    ])


def markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_No rows available._"
    return df.head(max_rows).to_markdown(index=False)


def write_md(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def validate_outputs(paths: list[Path], warnings: list[str]) -> dict[str, Any]:
    missing = [str(p) for p in paths if not p.exists()]
    empty = [str(p) for p in paths if p.exists() and p.stat().st_size == 0]
    return {
        "script": "14_build_evidence_hierarchy_revision_assets.py",
        "run_timestamp_utc": utc_now_iso(),
        "validation_passed": len(missing) == 0 and len(empty) == 0,
        "n_outputs_expected": len(paths),
        "missing_outputs": missing,
        "empty_outputs": empty,
        "warnings": warnings,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build revision-5 evidence-hierarchy assets for NEUROSYNC manuscript.")
    p.add_argument("--outputs", type=Path, default=Path("outputs"), help="Root outputs directory.")
    p.add_argument("--survey-pre-experiment", type=Path, default=None, help="Optional explicit path or folder containing survey_pre_experiment.csv.")
    p.add_argument("--light-measurements-path", type=Path, default=None, help="Optional light measurement ZIP, folder, or CSV path.")
    p.add_argument("--light-measurements-zip", type=Path, default=None, help="Backward-compatible alias; can also be a folder or CSV.")
    p.add_argument("--bootstrap-iters", type=int, default=500, help="Cluster bootstrap iterations for dominance/cross-modal sensitivity.")
    p.add_argument("--max-priority-features", type=int, default=24, help="Maximum priority features for dominance analysis.")
    p.add_argument("--max-cross-modal-pairs", type=int, default=25, help="Maximum cross-modal pairs for residualized association analysis.")
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    outputs = args.outputs.resolve()
    outdir = outputs / "revision5"
    outdir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    curated = load_table(outputs, "research_curated_analysis_matrix.csv", required=True)
    phase = load_table(outputs, "research_phase_contrasts.csv")
    baseline = load_table(outputs, "research_baseline_relative_changes.csv")
    condition = load_table(outputs, "research_condition_contrasts.csv")
    corr = load_table(outputs, "research_multimodal_correlations.csv")
    rmcorr = load_table(outputs, "research_multimodal_repeated_measures_correlations.csv")
    candidates = load_table(outputs, "research_manuscript_candidate_findings.csv")
    qcsens = load_table(outputs, "research_qc_sensitivity.csv")
    feature_summary = load_table(outputs, "research_feature_selection_summary.csv")
    survey_pre = load_table_flexible(outputs, "survey_pre_experiment.csv", user_path=args.survey_pre_experiment)
    metadata = load_table_flexible(outputs, "session_metadata_matrix.csv")
    timeline = load_table_flexible(outputs, "timeline_phase_matrix.csv")

    if survey_pre.empty:
        warnings.append(
            "survey_pre_experiment.csv not found; condition balance table will be incomplete. "
            "Place it at outputs/matrices/surveys/survey_pre_experiment.csv, pass "
            "--survey-pre-experiment /path/to/survey_pre_experiment.csv, or put it under the project root."
        )
    light_path = find_light_measurement_path(outputs, args.light_measurements_path or args.light_measurements_zip)

    if light_path is None or not Path(light_path).exists():
        warnings.append(
            "light measurement path not found; lighting metrology table will be incomplete. "
            "Pass --light-measurements-path /path/to/light_measurements, /path/to/light_measurements.zip, "
            "or /path/to/Testroom Lights.csv."
        )

    evidence = make_evidence_hierarchy_table()
    light_raw, light_summary = parse_light_measurements(Path(light_path) if light_path is not None else None)
    env = environmental_reporting_table(curated, timeline, survey_pre, light_summary)
    balance = summarize_condition_balance(survey_pre, metadata, timeline)

    priority = select_priority_features(curated, candidates, feature_summary, args.max_priority_features)
    if not priority:
        warnings.append("No priority features could be selected for dominance analysis.")
    dominance, dominance_boot = build_dominance_tables(curated, priority, n_boot=args.bootstrap_iters, seed=args.seed)
    gee = build_gee_sensitivity(curated, priority)
    residualized = build_residualized_cross_modal(curated, rmcorr, candidates, n_boot=args.bootstrap_iters, seed=args.seed + 10000, max_pairs=args.max_cross_modal_pairs)

    filter_table = high_confidence_filter_provenance(
        candidates=candidates,
        phase=phase,
        baseline=baseline,
        condition=condition,
        corr=corr,
        rmcorr=rmcorr,
        qcsens=qcsens,
        bootstrap_iters=args.bootstrap_iters,
    )
    design = condition_vs_phase_design_sensitivity(curated, phase, condition, candidates, dominance)

    outputs_written: list[Path] = []
    def save_csv(name: str, df: pd.DataFrame) -> None:
        p = outdir / name
        df.to_csv(p, index=False)
        outputs_written.append(p)

    save_csv("evidence_hierarchy_framework_table.csv", evidence)
    write_md(outdir / "evidence_hierarchy_framework_table.md", markdown_table(evidence, max_rows=50))
    outputs_written.append(outdir / "evidence_hierarchy_framework_table.md")

    save_csv("lighting_metrology_raw_export_table.csv", light_raw)
    save_csv("lighting_metrology_reporting_table.csv", light_summary)
    save_csv("environmental_reporting_table.csv", env)
    save_csv("condition_balance_pre_experiment_table.csv", balance)
    save_csv("high_confidence_filter_provenance_table.csv", filter_table)
    save_csv("condition_vs_phase_design_sensitivity_table.csv", design)
    save_csv("dominance_ols_aic_r2_table.csv", dominance)
    save_csv("dominance_cluster_bootstrap_table.csv", dominance_boot)
    save_csv("dominance_gee_sensitivity_table.csv", gee)
    save_csv("residualized_cross_modal_primary_results.csv", residualized)

    report = validate_outputs(outputs_written, warnings)
    report["n_priority_features"] = len(priority)
    report["priority_features"] = priority
    report["bootstrap_iters"] = args.bootstrap_iters
    report["light_measurements_path"] = str(light_path) if light_path is not None else ""
    p_report = outdir / "revision5_assets_validation_report.json"
    p_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    outputs_written.append(p_report)

    print("\nNEUROSYNC revision-5 evidence-hierarchy assets completed.")
    print(f"Output directory: {outdir}")
    print("Created:")
    for p in outputs_written:
        print(f"  - {p}")
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  - {w}")
    return 0 if report["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
