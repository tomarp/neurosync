#!/usr/bin/env python3
"""
NEUROSYNC Script 12 v14: redesigned manuscript research figures

Goal
----
Generate a tighter, manuscript-oriented result figure suite from Script 11 output
tables. This version restores Supplementary Figure S3 as a four-panel 2x2 domain-separated layout with legends kept inside their respective panels, while keeping the P4 baseline reference and simplified heatmaps rather than a cosmetic patch.

Figure architecture
-------------------
Main figures:
1. Validated evidence base
2. Protocol-stage response atlas
3. Camera-observed facial and gesture phenotyping
4. Baseline-relative deviation map
5. Cross-modal convergence map with repeated-measures exemplar

Supplementary figures:
S1. Condition-effect landscape
S2. Quality-control robustness
S3. Extended response profiles

Design policy
-------------
- No internal/pipeline wording in visible figure titles.
- Camera features are described as observed facial/gesture/body measures.
- Legends are placed in dedicated headroom/tailroom axes, never inside data panels.
- Legends are wrapped into compact multi-column rows when needed; no overlong single line.
- No bottom footnotes that overlap figure content.
- Use effect-size and confidence/evidence information from Script 11 results.
"""

from __future__ import annotations

import argparse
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.lines import Line2D


COL = {
    "ink": "#111827",
    "muted": "#667085",
    "grid": "#E5E7EB",
    "paper": "#FFFFFF",
    "blue": "#2563EB",
    "teal": "#0F766E",
    "green": "#059669",
    "orange": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "pink": "#C026D3",
    "grey": "#98A2B3",
    "soft": "#F8FAFC",
}

DOMAIN_COL = {
    "EEG": COL["purple"],
    "Autonomic physiology": COL["teal"],
    "Facial behavior": COL["pink"],
    "Gesture/body behavior": COL["green"],
    "Cross-modal": COL["blue"],
    "Condition": COL["red"],
    "Other": COL["grey"],
}

PHASE_LABEL = {
    3: "Acclimation",
    4: "Resting\nbaseline",
    5: "Task 1",
    6: "Post-task 1",
    7: "Task 2",
    8: "Close",
}
PHASE_SHORT = {3: "P3", 4: "P4", 5: "P5", 6: "P6", 7: "P7", 8: "P8"}


@dataclass
class FigureInfo:
    figure_id: str
    filename: str
    title: str
    source_tables: str
    message: str
    role: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 15.5,
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "axes.titleweight": "bold",
        "axes.edgecolor": COL["grid"],
        "axes.linewidth": 0.8,
        "axes.facecolor": COL["paper"],
        "figure.facecolor": COL["paper"],
        "xtick.color": COL["muted"],
        "ytick.color": COL["muted"],
        "legend.frameon": False,
        "svg.fonttype": "none",
    })


def ensure_dirs(outputs: Path) -> dict[str, Path]:
    dirs = {
        "fig": outputs / "figures_svg" / "manuscript_final_candidates",
        "inventory": outputs / "inventory",
        "validation": outputs / "validation",
        "fragment": outputs / "report_fragments",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def read_csv(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing required table: {path}")
        return pd.DataFrame()
    if path.stat().st_size == 0:
        if required:
            raise ValueError(f"Empty required table: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_tables(outputs: Path) -> dict[str, Any]:
    r = outputs / "results"
    return {
        "validation": read_json(outputs / "validation" / "research_analysis_validation_report.json"),
        "evidence": read_csv(r / "research_dataset_evidence_table.csv"),
        "candidates": read_csv(r / "research_manuscript_candidate_findings.csv", required=False),
        "robust": read_csv(r / "research_robust_findings_table.csv", required=False),
        "desc": read_csv(r / "research_phase_descriptives.csv", required=False),
        "condition": read_csv(r / "research_condition_contrasts.csv", required=False),
        "phase": read_csv(r / "research_phase_contrasts.csv", required=False),
        "rmcorr": read_csv(r / "research_multimodal_repeated_measures_correlations.csv", required=False),
        "curated": read_csv(r / "research_curated_analysis_matrix.csv", required=False),
        "baseline": read_csv(r / "research_baseline_relative_changes.csv", required=False),
        "qcsens": read_csv(r / "research_qc_sensitivity.csv", required=False),
        "key": read_csv(r / "research_key_findings_summary.csv", required=False),
    }


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.015, facecolor="white")
    plt.close(fig)


def wrap(s: Any, width: int = 28) -> str:
    s = str(s).replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return "\n".join(textwrap.wrap(s, width=width, break_long_words=False))


def feature_label(x: Any) -> str:
    s = str(x)
    if "__vs__" in s:
        a, b = s.split("__vs__", 1)
        return f"{feature_label(a)} ↔ {feature_label(b)}"

    mapping = {
        "empatica_eda_mean": "Skin conductance level",
        "empatica_eda_slope_per_min": "Skin conductance trend",
        "empatica_temp_mean": "Skin temperature",
        "empatica_temp_slope_per_min": "Skin-temperature trend",
        "empatica_acc_enmo_mean": "Wearable movement",
        "empatica_acc_high_motion_pct": "High-movement burden",
        "empatica_bvp_abs_mean": "Pulse-wave amplitude proxy",
        "eeg_delta_relative_power_mean_all_channels": "EEG delta power",
        "eeg_theta_relative_power_mean_all_channels": "EEG theta power",
        "eeg_alpha_relative_power_mean_all_channels": "EEG alpha power",
        "eeg_beta_relative_power_mean_all_channels": "EEG beta power",
        "eeg_gamma_relative_power_mean_all_channels": "EEG gamma power",
        "eeg_alpha_beta_ratio_relative_power_all_channels": "EEG alpha/beta ratio",
        "eeg_theta_beta_ratio_relative_power_all_channels": "EEG theta/beta ratio",
        "eeg_delta_absolute_power_mean_all_channels": "EEG delta absolute power",
        "eeg_theta_absolute_power_mean_all_channels": "EEG theta absolute power",
        "eeg_alpha_absolute_power_mean_all_channels": "EEG alpha absolute power",
        "eeg_beta_absolute_power_mean_all_channels": "EEG beta absolute power",
        "eeg_gamma_absolute_power_mean_all_channels": "EEG gamma absolute power",
        "video_behavior_face_presence_pct": "Face tracking",
        "video_behavior_pose_presence_pct": "Body-pose tracking",
        "video_behavior_hand_presence_pct": "Hand tracking",
        "video_behavior_both_hands_presence_pct": "Both-hand tracking",
        "video_behavior_mouth_openness_mean": "Mouth-opening proxy",
        "video_behavior_eye_openness_mean": "Eye-opening proxy",
        "video_behavior_face_motion_mean": "Facial movement",
        "video_behavior_upper_body_motion_mean": "Upper-body movement",
        "video_behavior_hand_motion_mean": "Hand movement",
        "video_behavior_gesture_activity_mean": "Gesture activity",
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
    return s.strip().title().replace("Eeg", "EEG")


def comparison_label(x: Any, short: bool = False) -> str:
    s = str(x)
    mapping_long = {
        "acclimation_vs_resting_baseline": "Acclimation → resting baseline",
        "resting_baseline_vs_task1_protocol_stage": "Resting baseline → Task 1",
        "resting_baseline_vs_task2_protocol_stage": "Resting baseline → Task 2",
        "task1_vs_task2_protocol_stage": "Task 1 → Task 2",
        "task1_vs_post_task1_survey_period": "Task 1 → post-task 1",
        "task2_vs_post_task2_close_period": "Task 2 → close",
        "all_core_phases": "Core phases",
    }
    mapping_short = {
        "acclimation_vs_resting_baseline": "P3→P4",
        "resting_baseline_vs_task1_protocol_stage": "P4→P5",
        "resting_baseline_vs_task2_protocol_stage": "P4→P7",
        "task1_vs_task2_protocol_stage": "P5→P7",
        "task1_vs_post_task1_survey_period": "P5→P6",
        "task2_vs_post_task2_close_period": "P7→P8",
        "all_core_phases": "P3–P8",
    }
    mapping = mapping_short if short else mapping_long
    if s in mapping:
        return mapping[s]

    m = re.match(r"phase_(\d+)_minus_phase_(\d+)", s)
    if m:
        return f"P{m.group(2)}→P{m.group(1)}" if short else f"{PHASE_LABEL.get(int(m.group(2)), 'P'+m.group(2)).replace(chr(10), ' ')} → {PHASE_LABEL.get(int(m.group(1)), 'P'+m.group(1)).replace(chr(10), ' ')}"
    m = re.match(r"phase_(\d+)", s)
    if m:
        return f"P{m.group(1)}" if short else PHASE_LABEL.get(int(m.group(1)), "Phase " + m.group(1)).replace("\n", " ")
    return wrap(s, 32)


def domain_from_feature(feature: Any, family: Any = None) -> str:
    f = str(feature)
    fam = str(family) if family is not None else ""
    if "face" in f or "mouth" in f or "eye" in f:
        return "Facial behavior"
    if "hand" in f or "gesture" in f or "upper_body" in f or "pose" in f:
        return "Gesture/body behavior"
    if "empatica" in f or fam.startswith("empatica"):
        return "Autonomic physiology"
    if "eeg" in f or fam.startswith("eeg"):
        return "EEG"
    if "__vs__" in f or "__x__" in fam:
        return "Cross-modal"
    return "Other"


def panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.035, 1.025, label, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=17, fontweight="bold", color=COL["ink"])


def signed_color(v: float, vmax: float = 1.0):
    if not np.isfinite(v):
        return COL["grey"]
    cmap = plt.get_cmap("RdBu_r")
    return cmap(0.5 + 0.5 * np.clip(v / vmax, -1, 1))


def legend_in_axis(ax: plt.Axes, handles: list[Any], *, ncol: int | None = None, fontsize: float = 9.4, title: str | None = None) -> None:
    """Use a dedicated empty axis as a legend/tailroom row."""
    ax.axis("off")
    if not handles:
        return
    if ncol is None:
        # Avoid a single overlong row. Wrap into compact rows.
        n = len(handles)
        ncol = min(4, max(2, math.ceil(n / 2))) if n > 4 else n
    ax.legend(handles=handles, loc="center", ncol=ncol, fontsize=fontsize,
              title=title, title_fontsize=fontsize, handlelength=2.2,
              columnspacing=1.2, handletextpad=0.6)




def annotate_heatmap_values(ax: plt.Axes, mat: pd.DataFrame, vmax: float, fmt: str = "{:.2f}") -> None:
    if mat.empty:
        return
    values = mat.values
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if pd.isna(v):
                continue
            color = "white" if abs(float(v)) >= 0.55 * vmax else COL["ink"]
            ax.text(j, i, fmt.format(float(v)), ha="center", va="center",
                    fontsize=7.6, color=color, fontweight="bold" if abs(float(v)) >= 0.75 * vmax else "normal")


def draw_heatmap_row_boundaries(ax: plt.Axes, mat: pd.DataFrame, domain_func) -> None:
    if mat.empty:
        return
    ncols = len(mat.columns)
    for i, feat in enumerate(mat.index):
        dom = domain_func(feat)
        ax.add_patch(Rectangle((-0.5, i - 0.5), ncols, 1.0, fill=False,
                               edgecolor=DOMAIN_COL.get(dom, COL["grey"]),
                               linewidth=1.1, zorder=4))
    ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(mat.index), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)

def zscore_phase_desc(desc: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    if desc.empty:
        return pd.DataFrame()
    d = desc[(desc["qc_tier"].eq("strict")) & (desc["feature"].isin(features))].copy()
    for c in ["mean", "mean_ci95_low", "mean_ci95_high"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    out = []
    for feat, g in d.groupby("feature"):
        g = g.copy()
        m = g["mean"].mean()
        s = g["mean"].std(ddof=0)
        if not np.isfinite(s) or s == 0:
            s = 1.0
        g["z"] = (g["mean"] - m) / s
        g["zlo"] = (g["mean_ci95_low"] - m) / s
        g["zhi"] = (g["mean_ci95_high"] - m) / s
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else d


def selected_available(desc: pd.DataFrame, preferred: list[str], n: int | None = None) -> list[str]:
    available = set(desc["feature"].unique()) if not desc.empty and "feature" in desc.columns else set()
    out = [f for f in preferred if f in available]
    return out[:n] if n is not None else out


def draw_profile_panel(ax: plt.Axes, d: pd.DataFrame, features: list[str], colors: list[str], title: str, title_color: str) -> list[Line2D]:
    handles = []
    ymin, ymax = 1e9, -1e9
    for feat, color in zip(features, colors):
        g = d[d["feature"].eq(feat)].sort_values("phase_order") if not d.empty else pd.DataFrame()
        if g.empty:
            continue
        ax.plot(g["phase_order"], g["z"], lw=2.2, marker="o", markersize=4.4, color=color)
        ax.fill_between(g["phase_order"], g["zlo"], g["zhi"], color=color, alpha=0.10)
        handles.append(Line2D([0], [0], color=color, lw=2.2, marker="o", markersize=4.4, label=feature_label(feat)))
        ymin = min(ymin, np.nanmin(g["zlo"]))
        ymax = max(ymax, np.nanmax(g["zhi"]))
    if ymax < ymin:
        ymin, ymax = -1, 1
    pad = max(0.12, 0.10 * (ymax - ymin))
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.axhline(0, color=COL["grid"], lw=1)
    ax.set_title(title, loc="left", fontsize=13.1, fontweight="bold", color=title_color)
    ax.set_xticks([3, 4, 5, 6, 7, 8])
    ax.set_xticklabels([PHASE_LABEL[i] for i in [3, 4, 5, 6, 7, 8]], fontsize=9.4)
    ax.set_ylabel("Standardized mean")
    ax.grid(axis="y", color=COL["grid"])
    ax.spines[["top", "right"]].set_visible(False)
    return handles


def fig01_validated_evidence_base(t: dict[str, Any], figdir: Path) -> FigureInfo:
    val = t["validation"]
    evidence = t["evidence"].copy()
    cand = t["candidates"].copy()

    def ev_count(name: str) -> int:
        row = evidence[evidence["evidence_unit"].eq(name)]
        return int(row["count"].iloc[0]) if len(row) else 0

    steps = [
        ("Sessions", ev_count("sessions"), COL["teal"]),
        ("Recorded\nphase rows", ev_count("all_phase_rows"), COL["blue"]),
        ("Analysis\nphase rows", ev_count("core_analysis_phase_rows"), COL["purple"]),
        ("Strict multimodal\nphase rows", ev_count("strict_multimodal_phase_rows"), COL["orange"]),
        ("High-confidence\nfindings", int(val.get("n_manuscript_candidate_findings", len(cand))), COL["green"]),
    ]

    fig = plt.figure(figsize=(13.2, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.02])
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax.axis("off")

    xs = np.linspace(0.08, 0.92, len(steps))
    y = 0.58
    for i, (label, value, color) in enumerate(steps):
        x = xs[i]
        box = FancyBboxPatch((x - 0.087, y - 0.16), 0.174, 0.32,
                             boxstyle="round,pad=0.018,rounding_size=0.025",
                             transform=ax.transAxes, facecolor="white",
                             edgecolor=color, linewidth=2.2)
        ax.add_patch(box)
        ax.text(x, y + 0.058, f"{value:,}", transform=ax.transAxes, ha="center", va="center",
                fontsize=23, fontweight="bold", color=color)
        ax.text(x, y - 0.077, label, transform=ax.transAxes, ha="center", va="center",
                fontsize=11.4, color=COL["ink"])
        if i < len(steps) - 1:
            arrow = FancyArrowPatch((xs[i] + 0.096, y), (xs[i + 1] - 0.096, y),
                                    transform=ax.transAxes, arrowstyle="-|>",
                                    mutation_scale=17, linewidth=1.8,
                                    color=COL["grey"], alpha=0.85)
            ax.add_patch(arrow)
    ax.set_title("Validated multimodal evidence base", loc="left", fontsize=20, fontweight="bold")
    panel(ax, "A")

    if not cand.empty:
        c = cand.copy()
        c["domain"] = [domain_from_feature(f, fam) for f, fam in zip(c["feature"], c["feature_family"])]
        comp = c.groupby(["result_type", "domain"]).size().reset_index(name="n")
        order = ["phase_contrast", "baseline_relative_change", "multimodal_correlation", "condition_contrast"]
        labels = {
            "phase_contrast": "Protocol-stage",
            "baseline_relative_change": "Baseline-relative",
            "multimodal_correlation": "Cross-modal",
            "condition_contrast": "Condition",
        }
        xcats = [o for o in order if o in comp["result_type"].unique()]
        x = np.arange(len(xcats))
        bottom = np.zeros(len(xcats))
        domains = ["EEG", "Autonomic physiology", "Facial behavior", "Gesture/body behavior", "Cross-modal", "Other"]
        handles = []
        for dom in domains:
            vals = [int(comp[(comp["result_type"].eq(rt)) & (comp["domain"].eq(dom))]["n"].sum()) for rt in xcats]
            if sum(vals) == 0:
                continue
            ax2.bar(x, vals, bottom=bottom, width=0.62, color=DOMAIN_COL.get(dom, COL["grey"]), label=dom)
            bottom += np.array(vals)
            handles.append(Line2D([0], [0], marker="s", linestyle="", color=DOMAIN_COL.get(dom, COL["grey"]), label=dom, markersize=9))
        ymax = max(bottom) if len(bottom) else 1
        ax2.set_ylim(0, ymax * 1.28)
        for xi, total in enumerate(bottom):
            if total:
                ax2.text(xi, total + 0.55, str(int(total)), ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels([labels.get(rt, rt) for rt in xcats], fontsize=12)
        if handles:
            ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.98),
                       ncol=min(3, len(handles)), fontsize=9.4, frameon=False,
                       handlelength=1.1, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.3)

    ax2.set_title("Where high-confidence evidence is concentrated", loc="left", fontsize=16, fontweight="bold")
    ax2.set_ylabel("Number of findings", fontsize=12.5)
    ax2.tick_params(axis="y", labelsize=11.5)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", color=COL["grid"])
    panel(ax2, "B")

    path = figdir / "fig_01_validated_multimodal_evidence_base.svg"
    save(fig, path)
    return FigureInfo("1", path.name, "Validated multimodal evidence base", "research_dataset_evidence_table; research_manuscript_candidate_findings", "Validated evidence flow and concentration of high-confidence findings.", "main")


def fig02_protocol_stage_atlas(t: dict[str, Any], figdir: Path) -> FigureInfo:
    cand = t["candidates"].copy()
    phase = t["phase"].copy()

    if phase.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No protocol-stage results available.", ha="center", va="center")
        path = figdir / "fig_02_protocol_stage_response_atlas.svg"
        save(fig, path)
        return FigureInfo("2", path.name, "Protocol-stage response atlas", "research_phase_contrasts", "No protocol-stage effects available.", "main")

    p = phase.copy()
    if "qc_tier" in p.columns and p["qc_tier"].eq("strict").any():
        p = p[p["qc_tier"].eq("strict")]
    if "analysis_role" in p.columns and p["analysis_role"].eq("primary").any():
        p = p[p["analysis_role"].eq("primary")]
    p["paired_dz"] = pd.to_numeric(p["paired_dz"], errors="coerce")
    p["abs"] = p["paired_dz"].abs()
    p["domain"] = [domain_from_feature(f, fam) for f, fam in zip(p["feature"], p.get("feature_family", ""))]

    if not cand.empty:
        pc = cand[cand["result_type"].eq("phase_contrast")].copy()
        if "analysis_role" in pc.columns and pc["analysis_role"].eq("primary").any():
            pc = pc[pc["analysis_role"].eq("primary")]
        pc["abs_effect_size"] = pd.to_numeric(pc["abs_effect_size"], errors="coerce")
        pc["domain"] = [domain_from_feature(f, fam) for f, fam in zip(pc["feature"], pc.get("feature_family", ""))]
        selected = []
        for dom, n in [("EEG", 4), ("Autonomic physiology", 4), ("Facial behavior", 4), ("Gesture/body behavior", 4)]:
            selected.extend(pc[pc["domain"].eq(dom)].sort_values("abs_effect_size", ascending=False)["feature"].drop_duplicates().head(n).tolist())
    else:
        selected = []
        for dom, n in [("EEG", 4), ("Autonomic physiology", 4), ("Facial behavior", 4), ("Gesture/body behavior", 4)]:
            selected.extend(p[p["domain"].eq(dom)].sort_values("abs", ascending=False)["feature"].drop_duplicates().head(n).tolist())

    selected = [s for i, s in enumerate(selected) if s not in selected[:i]]
    if not selected:
        selected = p.sort_values("abs", ascending=False)["feature"].drop_duplicates().head(16).tolist()

    plot = p[p["feature"].isin(selected)].copy()
    mat = plot.pivot_table(index="feature", columns="contrast", values="paired_dz", aggfunc="first")
    row_order = plot.groupby("feature")["abs"].max().sort_values(ascending=False).index.tolist()
    col_order = [
        "acclimation_vs_resting_baseline",
        "resting_baseline_vs_task1_protocol_stage",
        "task1_vs_post_task1_survey_period",
        "resting_baseline_vs_task2_protocol_stage",
        "task1_vs_task2_protocol_stage",
        "task2_vs_post_task2_close_period",
    ]
    mat = mat.reindex(row_order)
    mat = mat[[c for c in col_order if c in mat.columns]]

    fig, ax = plt.subplots(figsize=(13.1, max(7.6, 0.48 * len(mat) + 2.0)), constrained_layout=True)
    vmax = max(0.5, float(np.nanmax(np.abs(mat.values))) if mat.size else 1.0)
    masked = np.ma.masked_invalid(mat.values)
    im = ax.imshow(masked, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels([wrap(feature_label(f), 28) for f in mat.index], fontsize=9.8)
    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels([comparison_label(c, short=True) for c in mat.columns], fontsize=10.4)
    ax.tick_params(axis="x", pad=6)
    ax.set_title("Protocol-stage response atlas", loc="left", fontsize=18.2, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, shrink=0.84, pad=0.015)
    cb.set_label("Signed within-session effect size", fontsize=11.5)
    cb.ax.tick_params(labelsize=10)
    annotate_heatmap_values(ax, mat, vmax=vmax, fmt="{:.2f}")

    if not cand.empty:
        pc = cand[cand["result_type"].eq("phase_contrast")].copy()
        rowmap = {f: i for i, f in enumerate(mat.index)}
        colmap = {c: i for i, c in enumerate(mat.columns)}
        for _, r in pc.iterrows():
            if r.get("feature") in rowmap and r.get("comparison") in colmap:
                ax.text(colmap[r["comparison"]] + 0.33, rowmap[r["feature"]] - 0.33, "●", ha="center", va="center",
                        color=COL["ink"], fontsize=6.5, zorder=5)

    path = figdir / "fig_02_protocol_stage_response_atlas.svg"
    save(fig, path)
    return FigureInfo("2", path.name, "Protocol-stage response atlas", "research_phase_contrasts; research_manuscript_candidate_findings", "Main atlas of protocol-stage effects populated from the full strict contrast table.", "main")


def fig03_behavioral_phenotyping(t: dict[str, Any], figdir: Path) -> FigureInfo:
    desc = t["desc"].copy()
    phase = t["phase"].copy()
    cand = t["candidates"].copy()

    profile_features = selected_available(desc, [
        "video_behavior_face_motion_mean",
        "video_behavior_mouth_openness_mean",
        "video_behavior_eye_openness_mean",
        "video_behavior_hand_presence_pct",
        "video_behavior_both_hands_presence_pct",
        "video_behavior_gesture_activity_mean",
    ])
    colors = ["#BE185D", "#C026D3", "#DB2777", "#15803D", "#22C55E", "#4ADE80"][:len(profile_features)]
    d = zscore_phase_desc(desc, profile_features)

    heatmap_features = selected_available(desc, [
        "video_behavior_face_motion_mean",
        "video_behavior_mouth_openness_mean",
        "video_behavior_eye_openness_mean",
        "video_behavior_hand_presence_pct",
        "video_behavior_both_hands_presence_pct",
        "video_behavior_hand_motion_mean",
        "video_behavior_upper_body_motion_mean",
        "video_behavior_gesture_activity_mean",
    ])

    fig = plt.figure(figsize=(14.8, 10.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0])

    handles = draw_profile_panel(ax0, d, profile_features, colors, "Observed facial and gesture dynamics", COL["green"])
    if handles:
        ax0.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.98),
                   ncol=min(3, len(handles)), fontsize=8.8, frameon=False,
                   handlelength=1.8, columnspacing=0.9, handletextpad=0.4)
    panel(ax0, "A")

    video_contrasts = phase[(phase["qc_tier"].eq("strict")) & (phase["feature"].isin(heatmap_features))].copy() if not phase.empty else pd.DataFrame()
    if "analysis_role" in video_contrasts.columns and video_contrasts["analysis_role"].eq("primary").any():
        video_contrasts = video_contrasts[video_contrasts["analysis_role"].eq("primary")]
    if not video_contrasts.empty:
        video_contrasts["paired_dz"] = pd.to_numeric(video_contrasts["paired_dz"], errors="coerce")
        mat = video_contrasts.pivot_table(index="feature", columns="contrast", values="paired_dz", aggfunc="first")
        row_order = [f for f in heatmap_features if f in mat.index]
        col_order = [
            "acclimation_vs_resting_baseline",
            "resting_baseline_vs_task1_protocol_stage",
            "task1_vs_post_task1_survey_period",
            "resting_baseline_vs_task2_protocol_stage",
            "task1_vs_task2_protocol_stage",
            "task2_vs_post_task2_close_period",
        ]
        mat = mat.reindex(row_order)
        mat = mat[[c for c in col_order if c in mat.columns]]
        vmax = max(0.4, float(np.nanmax(np.abs(mat.values))) if mat.size else 1.0)
        im = ax1.imshow(mat.values, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax1.set_yticks(np.arange(len(mat.index)))
        ax1.set_yticklabels([wrap(feature_label(f), 24) for f in mat.index], fontsize=9.4)
        ax1.set_xticks(np.arange(len(mat.columns)))
        ax1.set_xticklabels([comparison_label(c, short=True) for c in mat.columns], fontsize=10.0)
        annotate_heatmap_values(ax1, mat, vmax=vmax, fmt="{:.2f}")
        if not cand.empty:
            vc = cand[cand["feature"].isin(mat.index) & cand["comparison"].isin(mat.columns)]
            rowmap = {f: i for i, f in enumerate(mat.index)}
            colmap = {c: i for i, c in enumerate(mat.columns)}
            for _, r in vc.iterrows():
                ax1.text(colmap[r["comparison"]] + 0.33, rowmap[r["feature"]] - 0.33, "●", ha="center", va="center", color=COL["ink"], fontsize=6.5, zorder=5)
        cb = fig.colorbar(im, ax=ax1, shrink=0.86, pad=0.02)
        cb.set_label("Within-session effect size", fontsize=11.5)
        cb.ax.tick_params(labelsize=10)
    else:
        ax1.axis("off")
        ax1.text(0.5, 0.5, "No contrast summary available", ha="center", va="center")
    ax1.set_title("Effect map for observed behavior", loc="left", fontsize=13.8, fontweight="bold")
    panel(ax1, "B")

    fig.suptitle("Camera-observed facial and gesture phenotyping", fontsize=18.5, fontweight="bold")
    path = figdir / "fig_03_camera_observed_behavioral_phenotyping.svg"
    save(fig, path)
    return FigureInfo("3", path.name, "Camera-observed facial and gesture phenotyping", "research_phase_descriptives; research_phase_contrasts; research_manuscript_candidate_findings", "Dedicated behavioral phenotyping figure for observed facial and gesture measures.", "main")


def fig04_baseline_deviation_map(t: dict[str, Any], figdir: Path) -> FigureInfo:
    baseline = t["baseline"].copy()
    cand = t["candidates"].copy()

    if baseline.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No baseline-relative findings available.", ha="center", va="center")
        path = figdir / "fig_04_baseline_relative_deviation_map.svg"
        save(fig, path)
        return FigureInfo("4", path.name, "Baseline-relative deviation map", "research_baseline_relative_changes", "No baseline-relative findings available.", "main")

    b = baseline[baseline["qc_tier"].eq("strict")].copy() if "qc_tier" in baseline.columns and baseline["qc_tier"].eq("strict").any() else baseline.copy()
    if "paired_dz_delta_vs_baseline" in b.columns:
        b["effect"] = pd.to_numeric(b["paired_dz_delta_vs_baseline"], errors="coerce")
    elif "mean_delta_vs_baseline" in b.columns:
        b["effect"] = pd.to_numeric(b["mean_delta_vs_baseline"], errors="coerce")
    else:
        b["effect"] = np.nan
    b["abs_effect"] = b["effect"].abs()
    b["domain"] = [domain_from_feature(f, fam) for f, fam in zip(b["feature"], b.get("feature_family", ""))]

    bl_cand = cand[cand["result_type"].eq("baseline_relative_change")].copy() if not cand.empty else pd.DataFrame()
    selected = []
    if not bl_cand.empty:
        bl_cand["domain"] = [domain_from_feature(f, fam) for f, fam in zip(bl_cand["feature"], bl_cand.get("feature_family", ""))]
        bl_cand["abs_effect_size"] = pd.to_numeric(bl_cand["abs_effect_size"], errors="coerce")
        for dom, n in [("EEG", 4), ("Autonomic physiology", 4), ("Facial behavior", 3), ("Gesture/body behavior", 3)]:
            selected.extend(
                bl_cand[bl_cand["domain"].eq(dom)]
                .sort_values("abs_effect_size", ascending=False)["feature"]
                .drop_duplicates()
                .head(n)
                .tolist()
            )
    for dom, n in [("EEG", 4), ("Autonomic physiology", 4), ("Facial behavior", 3), ("Gesture/body behavior", 3)]:
        already = set(selected)
        extra = (
            b[(b["domain"].eq(dom)) & (~b["feature"].isin(already))]
            .sort_values("abs_effect", ascending=False)["feature"]
            .drop_duplicates()
            .head(n)
            .tolist()
        )
        selected.extend(extra)

    selected = [s for i, s in enumerate(selected) if s not in selected[:i]][:14]
    if not selected:
        selected = b.sort_values("abs_effect", ascending=False)["feature"].drop_duplicates().head(12).tolist()

    plot = b[b["feature"].isin(selected)].copy()
    mat = plot.pivot_table(index="feature", columns="comparison_phase_order", values="effect", aggfunc="first")
    row_order = plot.groupby("feature")["abs_effect"].max().sort_values(ascending=False).index.tolist()
    mat = mat.reindex(row_order)

    # Show the resting-baseline anchor explicitly as P4 with zero deviation.
    # Other columns are deviations relative to this baseline phase.
    if 4 not in mat.columns:
        mat[4] = 0.0
    else:
        mat[4] = pd.to_numeric(mat[4], errors="coerce").fillna(0.0)

    col_order = [3, 4, 5, 6, 7, 8]
    mat = mat.reindex(columns=[c for c in col_order if c in mat.columns])

    fig, ax = plt.subplots(figsize=(13.2, max(7.2, 0.50 * max(1, len(mat)) + 1.8)), constrained_layout=True)
    vmax = max(0.35, float(np.nanmax(np.abs(mat.values))) if mat.size else 1.0)
    im = ax.imshow(np.ma.masked_invalid(mat.values), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels([wrap(feature_label(f), 27) for f in mat.index], fontsize=9.6)
    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels([f"P{int(c)}" for c in mat.columns], fontsize=10.4)
    ax.set_xlabel("Phase relative to resting baseline", fontsize=12.5)
    ax.set_title("Baseline-relative deviation map", loc="left", fontsize=18.0, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, shrink=0.84, pad=0.015)
    cb.set_label("Baseline-relative effect size", fontsize=11.5)
    cb.ax.tick_params(labelsize=10)

    annotate_heatmap_values(ax, mat, vmax=vmax, fmt="{:.2f}")
    if not bl_cand.empty:
        rowmap = {f: i for i, f in enumerate(mat.index)}
        colmap = {c: i for i, c in enumerate(mat.columns)}
        for _, r in bl_cand.iterrows():
            phase = r.get("phase_order")
            try:
                phase = int(float(phase))
            except Exception:
                phase = None
            if r.get("feature") in rowmap and phase in colmap:
                ax.text(colmap[phase] + 0.33, rowmap[r["feature"]] - 0.33, "●", ha="center", va="center",
                        color=COL["ink"], fontsize=6.5, zorder=5)

    path = figdir / "fig_04_baseline_relative_deviation_map.svg"
    save(fig, path)
    return FigureInfo("4", path.name, "Baseline-relative deviation map", "research_baseline_relative_changes; research_manuscript_candidate_findings", "Baseline-relative deviations across EEG, physiology, and observed behavior.", "main")


def fig05_cross_modal_convergence(t: dict[str, Any], figdir: Path) -> FigureInfo:
    cand = t["candidates"].copy()
    rm = t["rmcorr"].copy()
    cur = t["curated"].copy()

    assoc = cand[cand["result_type"].eq("multimodal_correlation")].copy() if not cand.empty else pd.DataFrame()
    assoc["abs_effect_size"] = pd.to_numeric(assoc.get("abs_effect_size", assoc.get("effect_size")), errors="coerce").abs() if not assoc.empty else []
    top = assoc.sort_values("abs_effect_size", ascending=False).head(1)
    fx, fy = None, None
    if not top.empty and "__vs__" in str(top.iloc[0]["feature"]):
        fx, fy = str(top.iloc[0]["feature"]).split("__vs__", 1)
    elif not rm.empty:
        rm0 = rm[rm["qc_tier"].eq("strict")].copy() if "qc_tier" in rm else rm.copy()
        if rm0.empty:
            rm0 = rm.copy()
        rm0["abs"] = pd.to_numeric(rm0["within_session_pearson_r"], errors="coerce").abs()
        tr = rm0.sort_values("abs", ascending=False).head(1)
        if not tr.empty:
            fx, fy = tr.iloc[0]["feature_x"], tr.iloc[0]["feature_y"]

    fig = plt.figure(figsize=(13.6, 10.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0])

    phase_handles = []
    if fx and fy and not cur.empty and fx in cur.columns and fy in cur.columns:
        df = cur[["session_id", "phase_order", fx, fy]].copy()
        df[fx] = pd.to_numeric(df[fx], errors="coerce")
        df[fy] = pd.to_numeric(df[fy], errors="coerce")
        df = df.dropna()
        df = df[df["phase_order"].between(3, 8)]
        counts = df.groupby("session_id").size()
        df = df[df["session_id"].isin(counts[counts >= 2].index)].copy()
        df["x_centered"] = df[fx] - df.groupby("session_id")[fx].transform("mean")
        df["y_centered"] = df[fy] - df.groupby("session_id")[fy].transform("mean")

        phases = sorted(df["phase_order"].dropna().unique())
        phase_colors = {p: plt.get_cmap("viridis")((p - min(phases)) / max(1, max(phases) - min(phases))) for p in phases}
        for p, g in df.groupby("phase_order"):
            ax0.scatter(g["x_centered"], g["y_centered"], s=34, alpha=0.66, color=phase_colors[p],
                        edgecolor="white", linewidth=0.35)
            phase_handles.append(Line2D([0], [0], marker="o", linestyle="", color=phase_colors[p],
                                        label=PHASE_SHORT.get(int(p), str(p)), markersize=7))
        if len(df) > 2 and df["x_centered"].std() > 0:
            coef = np.polyfit(df["x_centered"], df["y_centered"], 1)
            xs = np.linspace(df["x_centered"].min(), df["x_centered"].max(), 100)
            ax0.plot(xs, coef[0] * xs + coef[1], color=COL["ink"], lw=2.3)
        ax0.axhline(0, color=COL["grid"], lw=1)
        ax0.axvline(0, color=COL["grid"], lw=1)
        ax0.set_xlabel(f"{feature_label(fx)}\nwithin-session deviation")
        ax0.set_ylabel(f"{feature_label(fy)}\nwithin-session deviation")
        ax0.set_title("Repeated-measures exemplar", loc="left", fontsize=14.4, fontweight="bold")
        ax0.spines[["top", "right"]].set_visible(False)
        ax0.grid(color=COL["grid"], alpha=0.75)
        if not rm.empty:
            sub = rm[((rm["feature_x"].eq(fx)) & (rm["feature_y"].eq(fy))) | ((rm["feature_x"].eq(fy)) & (rm["feature_y"].eq(fx)))]
            if "qc_tier" in sub.columns:
                sub = sub[sub["qc_tier"].isin(["strict", "relaxed"])]
            if not sub.empty:
                best = sub.iloc[0]
                ax0.text(0.03, 0.97, f"within-session r = {best['within_session_pearson_r']:.2f}",
                         transform=ax0.transAxes, va="top", ha="left",
                         bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=COL["grid"]),
                         fontsize=10.2)
        if phase_handles:
            uniq = []
            seen = set()
            for h in phase_handles:
                if h.get_label() not in seen:
                    uniq.append(h); seen.add(h.get_label())
            ax0.legend(handles=uniq, loc="lower right", ncol=min(3, len(uniq)),
                       fontsize=8.4, frameon=False, handlelength=1.1,
                       columnspacing=0.9, handletextpad=0.4)
    else:
        ax0.axis("off")
        ax0.text(0.5, 0.5, "No cross-modal convergence data available", ha="center", va="center")
    panel(ax0, "A")

    if not rm.empty:
        rmdf = rm.copy()
        if "qc_tier" in rmdf.columns and (rmdf["qc_tier"] == "strict").any():
            rmdf = rmdf[rmdf["qc_tier"].eq("strict")]
        rmdf["abs_r"] = pd.to_numeric(rmdf["within_session_pearson_r"], errors="coerce").abs()
        rmdf = rmdf[(rmdf["feature_x"].astype(str).str.contains("video_behavior")) | (rmdf["feature_y"].astype(str).str.contains("video_behavior"))]
        rmdf = rmdf.sort_values("abs_r", ascending=False).head(12)
        y = np.arange(len(rmdf))[::-1]
        vals = pd.to_numeric(rmdf["within_session_pearson_r"], errors="coerce").to_numpy()
        vmax = max(0.25, np.nanmax(np.abs(vals)) if len(vals) else 0.25)
        labels = [wrap(f"{feature_label(a)} ↔ {feature_label(b)}", 34) for a, b in zip(rmdf["feature_x"], rmdf["feature_y"])]
        ax1.barh(y, vals, color=[signed_color(v, vmax) for v in vals], height=0.70)
        ax1.axvline(0, color=COL["ink"], lw=1)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=8.8)
        ax1.set_xlabel("Within-session association")
        ax1.set_title("Observed behavior linked to other streams", loc="left", fontsize=14.4, fontweight="bold")
        ax1.grid(axis="x", color=COL["grid"])
        ax1.spines[["top", "right", "left"]].set_visible(False)
    else:
        ax1.axis("off")
    panel(ax1, "B")

    fig.suptitle("Cross-modal behavioral convergence", fontsize=18.5, fontweight="bold")
    path = figdir / "fig_05_cross_modal_behavioral_convergence.svg"
    save(fig, path)
    return FigureInfo("5", path.name, "Cross-modal behavioral convergence", "research_curated_analysis_matrix; research_multimodal_repeated_measures_correlations", "Repeated-measures-supported convergence between observed behavior and other streams.", "main")


def fig_s01_condition_landscape(t: dict[str, Any], figdir: Path) -> FigureInfo:
    cond = t["condition"].copy()
    cand = t["candidates"].copy()
    df = cond[cond["qc_tier"].eq("strict")].copy() if not cond.empty and "qc_tier" in cond else cond.copy()
    if "analysis_role" in df.columns and df["analysis_role"].eq("primary").any():
        df = df[df["analysis_role"].eq("primary")]
    if "hedges_g_red_minus_blue" in df.columns:
        df["effect"] = pd.to_numeric(df["hedges_g_red_minus_blue"], errors="coerce")
    else:
        df["effect"] = np.nan
    top = df.groupby("feature")["effect"].apply(lambda x: np.nanmax(np.abs(x))).sort_values(ascending=False).head(18).index if not df.empty else []
    df = df[df["feature"].isin(top)] if not df.empty else df
    mat = df.pivot_table(index="feature", columns="phase_order", values="effect", aggfunc="first") if not df.empty else pd.DataFrame()
    if not mat.empty:
        mat = mat.loc[mat.abs().max(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(11.0, max(6.2, 0.42 * max(1, len(mat)) + 1.2)), constrained_layout=True)
    if mat.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "Condition contrast table unavailable", ha="center", va="center")
    else:
        vmax = max(0.3, float(np.nanmax(np.abs(mat.values))))
        im = ax.imshow(mat.values, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xticks(np.arange(len(mat.columns)))
        ax.set_xticklabels([f"P{int(p)}" for p in mat.columns], fontsize=10.0)
        ax.set_yticks(np.arange(len(mat.index)))
        ax.set_yticklabels([wrap(feature_label(f), 28) for f in mat.index], fontsize=9.2)
        annotate_heatmap_values(ax, mat, vmax=vmax, fmt="{:.2f}")
        cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.84)
        cb.set_label("Hedges g, red minus blue")
        cc = cand[cand["result_type"].eq("condition_contrast")] if not cand.empty else pd.DataFrame()
        if not cc.empty:
            rowmap = {f: i for i, f in enumerate(mat.index)}
            colmap = {p: i for i, p in enumerate(mat.columns)}
            for _, r in cc.iterrows():
                if r.get("feature") in rowmap and r.get("phase_order") in colmap:
                    ax.text(colmap[r["phase_order"]] + 0.33, rowmap[r["feature"]] - 0.33, "●", ha="center", va="center", color=COL["ink"], fontsize=6.5, zorder=5)
        ax.set_xlabel("Protocol phase")
    ax.set_title("Supplementary condition-effect landscape", loc="left", fontsize=17.5, fontweight="bold")
    path = figdir / "fig_s01_condition_effect_landscape.svg"
    save(fig, path)
    return FigureInfo("S1", path.name, "Supplementary condition-effect landscape", "research_condition_contrasts", "Supplementary effect-size landscape for condition contrasts.", "supplementary")


def fig_s02_qc_sensitivity(t: dict[str, Any], figdir: Path) -> FigureInfo:
    qc = t["qcsens"].copy()
    fig = plt.figure(figsize=(11.8, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0])

    if not qc.empty:
        summ = qc.groupby("analysis_type")["robust_to_qc_tier"].agg(["size", "sum"]).reset_index()
        summ["pct"] = 100 * summ["sum"] / summ["size"]
        label_map = {
            "phase_contrast": "Protocol-stage",
            "baseline_relative_change": "Baseline-relative",
            "multimodal_correlation": "Cross-modal",
            "condition_contrast": "Condition",
        }
        summ["label"] = summ["analysis_type"].map(label_map).fillna(summ["analysis_type"])
        ax0.bar(np.arange(len(summ)), summ["pct"], color=COL["purple"], width=0.62)
        ax0.set_xticks(np.arange(len(summ)))
        ax0.set_xticklabels([wrap(v, 13) for v in summ["label"]], rotation=0, ha="center")
        ax0.set_ylabel("Robust across QC tiers (%)")
        ax0.set_ylim(0, 100)
        for i, v in enumerate(summ["pct"]):
            ax0.text(i, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax0.grid(axis="y", color=COL["grid"])
        ax0.spines[["top", "right"]].set_visible(False)

        top = qc.copy()
        top["absolute_difference"] = pd.to_numeric(top["absolute_difference"], errors="coerce")
        top = top.sort_values("absolute_difference", ascending=False).head(12)
        y = np.arange(len(top))[::-1]
        vals = top["absolute_difference"].to_numpy()
        ax1.barh(y, vals, color=COL["teal"], height=0.68)
        ax1.set_yticks(y)
        ax1.set_yticklabels([wrap(f"{feature_label(f)} | {comparison_label(c, short=True)}", 38) for f, c in zip(top["feature"], top["comparison"])], fontsize=7.9)
        ax1.set_xlabel("Absolute difference between QC-tier estimates")
        ax1.grid(axis="x", color=COL["grid"])
        ax1.spines[["top", "right", "left"]].set_visible(False)
    else:
        ax0.axis("off")
        ax1.axis("off")

    ax0.set_title("QC robustness by result class", loc="left", fontsize=14, fontweight="bold")
    ax1.set_title("Largest QC-sensitive estimates", loc="left", fontsize=14, fontweight="bold")
    panel(ax0, "A")
    panel(ax1, "B")
    fig.suptitle("Supplementary quality-control robustness", fontsize=18, fontweight="bold")
    path = figdir / "fig_s02_qc_sensitivity_robustness.svg"
    save(fig, path)
    return FigureInfo("S2", path.name, "Supplementary quality-control robustness", "research_qc_sensitivity", "Shows how stable estimates are across QC tiers.", "supplementary")


def fig_s03_extended_response_profiles(t: dict[str, Any], figdir: Path) -> FigureInfo:
    desc = t["desc"].copy()
    groups = [
        ("EEG", selected_available(desc, [
            "eeg_delta_relative_power_mean_all_channels", "eeg_theta_relative_power_mean_all_channels",
            "eeg_alpha_relative_power_mean_all_channels", "eeg_beta_relative_power_mean_all_channels",
            "eeg_gamma_relative_power_mean_all_channels"], 5), ["#6D28D9", "#7C3AED", "#8B5CF6", "#A78BFA", "#C4B5FD"]),
        ("Autonomic physiology", selected_available(desc, [
            "empatica_eda_mean", "empatica_eda_slope_per_min", "empatica_temp_mean",
            "empatica_temp_slope_per_min", "empatica_acc_enmo_mean"], 5), ["#0F766E", "#0D9488", "#14B8A6", "#2DD4BF", "#5EEAD4"]),
        ("Facial behavior", selected_available(desc, [
            "video_behavior_face_motion_mean", "video_behavior_mouth_openness_mean",
            "video_behavior_eye_openness_mean", "video_behavior_face_presence_pct"], 4), ["#BE185D", "#C026D3", "#DB2777", "#EC4899"]),
        ("Gesture/body behavior", selected_available(desc, [
            "video_behavior_hand_presence_pct", "video_behavior_both_hands_presence_pct",
            "video_behavior_hand_motion_mean", "video_behavior_upper_body_motion_mean",
            "video_behavior_gesture_activity_mean"], 5), ["#15803D", "#16A34A", "#22C55E", "#4ADE80", "#86EFAC"]),
    ]
    all_features = []
    for _, feats, _ in groups:
        all_features.extend(feats)
    d = zscore_phase_desc(desc, all_features)

    fig = plt.figure(figsize=(15.2, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    axes = [
        fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    ]
    for i, (ax, (title, feats, colors)) in enumerate(zip(axes, groups)):
        panel_handles = draw_profile_panel(ax, d, feats, colors[:len(feats)], title, DOMAIN_COL.get(title, COL["grey"]))
        if panel_handles:
            ax.legend(
                handles=panel_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.98),
                ncol=min(3, len(panel_handles)),
                fontsize=7.8,
                frameon=False,
                handlelength=1.7,
                columnspacing=0.8,
                handletextpad=0.4,
                borderaxespad=0.3,
            )
        panel(ax, chr(ord("A") + i))
    fig.suptitle("Supplementary extended response profiles", fontsize=18, fontweight="bold")
    path = figdir / "fig_s03_extended_response_profiles.svg"
    save(fig, path)
    return FigureInfo("S3", path.name, "Supplementary extended response profiles", "research_phase_descriptives", "Extended domain-specific phase trajectories.", "supplementary")


def write_inventory(records: list[FigureInfo], dirs: dict[str, Path]) -> None:
    df = pd.DataFrame([r.__dict__ for r in records])
    if not df.empty:
        df["relative_path"] = "figures_svg/manuscript_final_candidates/" + df["filename"]
        df["size_bytes"] = df["filename"].map(lambda x: (dirs["fig"] / x).stat().st_size if (dirs["fig"] / x).exists() else 0)
        df["exists"] = df["filename"].map(lambda x: (dirs["fig"] / x).exists())
    df.to_csv(dirs["inventory"] / "manuscript_final_candidate_figure_inventory.csv", index=False)


def write_validation(records: list[FigureInfo], dirs: dict[str, Path], warnings: list[str], errors: list[str]) -> None:
    missing, empty = [], []
    for r in records:
        p = dirs["fig"] / r.filename
        if not p.exists():
            missing.append(r.filename)
        elif p.stat().st_size == 0:
            empty.append(r.filename)
    report = {
        "script": "12_build_manuscript_research_figures.py",
        "version": "v14_s03_panel_legends",
        "run_timestamp_utc": utc_now_iso(),
        "n_figures_generated": len(records),
        "figure_files": [r.filename for r in records],
        "missing_figures": missing,
        "empty_figures": empty,
        "validation_passed": len(errors) == 0 and len(missing) == 0 and len(empty) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }
    (dirs["validation"] / "manuscript_final_candidate_figures_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def write_fragment(records: list[FigureInfo], dirs: dict[str, Path]) -> None:
    rows = "\n".join(
        f"<tr><td>{r.figure_id}</td><td>{r.title}</td><td><code>figures_svg/manuscript_final_candidates/{r.filename}</code></td><td>{r.message}</td></tr>"
        for r in records
    )
    html = f"""
<section id="manuscript-final-candidate-figures">
  <h2>Manuscript final-candidate research figures</h2>
  <p>Main figures emphasize validated evidence, protocol-stage effects, observed facial/gesture phenotyping, baseline-relative deviations, and repeated-measures cross-modal convergence. Supplementary figures cover condition effects, quality-control robustness, and extended response profiles.</p>
  <table>
    <thead><tr><th>ID</th><th>Title</th><th>File</th><th>Main message</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</section>
""".strip()
    (dirs["fragment"] / "manuscript_final_candidate_figures_fragment.html").write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build redesigned manuscript research figures for NEUROSYNC.")
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    outputs = args.outputs.resolve()
    dirs = ensure_dirs(outputs)
    setup_style()
    warnings: list[str] = []
    errors: list[str] = []

    try:
        tables = load_tables(outputs)
    except Exception as exc:
        errors.append(str(exc))
        write_validation([], dirs, warnings, errors)
        print(f"ERROR: {exc}")
        return 1

    funcs = [
        fig01_validated_evidence_base,
        fig02_protocol_stage_atlas,
        fig03_behavioral_phenotyping,
        fig04_baseline_deviation_map,
        fig05_cross_modal_convergence,
        fig_s01_condition_landscape,
        fig_s02_qc_sensitivity,
        fig_s03_extended_response_profiles,
    ]

    records = []
    for fn in funcs:
        try:
            rec = fn(tables, dirs["fig"])
            records.append(rec)
            print(f"Created: {dirs['fig'] / rec.filename}")
        except Exception as exc:
            msg = f"{fn.__name__} failed: {exc}"
            warnings.append(msg)
            print("WARNING:", msg)

    write_inventory(records, dirs)
    write_validation(records, dirs, warnings, errors)
    write_fragment(records, dirs)

    print("\nNEUROSYNC redesigned manuscript figures completed.")
    print(f"Figures generated: {len(records)}")
    print(f"Inventory: {dirs['inventory'] / 'manuscript_final_candidate_figure_inventory.csv'}")
    print(f"Validation: {dirs['validation'] / 'manuscript_final_candidate_figures_validation_report.json'}")
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(" -", w)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
