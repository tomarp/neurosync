#!/usr/bin/env python3
"""
NEUROSYNC Script 12: Build Manuscript Research Figures

Purpose
-------
Build the final manuscript-oriented SVG figure layer from Script 11 research
outputs. This script is not a diagnostic plot exporter. It turns the research
result tables into high-level scientific figures.

Input result tables
-------------------
outputs/results/research_dataset_evidence_table.csv
outputs/results/research_manuscript_candidate_findings.csv
outputs/results/research_robust_findings_table.csv
outputs/results/research_key_findings_summary.csv
outputs/results/research_phase_descriptives.csv
outputs/results/research_condition_contrasts.csv
outputs/results/research_phase_contrasts.csv
outputs/results/research_baseline_relative_changes.csv
outputs/results/research_multimodal_correlations.csv
outputs/results/research_multimodal_repeated_measures_correlations.csv
outputs/results/research_feature_selection_summary.csv

Outputs
-------
outputs/figures_svg/manuscript_research/
  fig_m01_evidence_and_analysis_readiness.svg
  fig_m02_manuscript_candidate_finding_atlas.svg
  fig_m03_protocol_stage_response_profiles.svg
  fig_m04_primary_phase_contrast_forest.svg
  fig_m05_cross_modal_association_network.svg
  fig_m06_condition_effect_landscape.svg
  fig_m07_results_evidence_dashboard.svg

outputs/inventory/manuscript_research_figure_inventory.csv
outputs/validation/manuscript_research_figures_validation_report.json
outputs/report_fragments/manuscript_research_figures_fragment.html

Scientific policy
-----------------
1. Figures are built from research outputs, not raw data.
2. Manuscript-candidate findings drive main evidence figures.
3. Protocol-stage contrasts are not labelled as pure frequency effects.
4. Video features are labelled as behavioral proxies.
5. Cross-modal association figures emphasize repeated-measures support when available.
6. Condition figures show absence/presence of robust effects without overstating null claims.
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
from matplotlib.patches import FancyBboxPatch, PathPatch, Circle
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D


PHASE_LABELS = {
    3: "P3\nAcclimation",
    4: "P4\nRest baseline",
    5: "P5\nTask 1",
    6: "P6\nPost-task 1",
    7: "P7\nTask 2",
    8: "P8\nClose",
}

RESULT_TYPE_LABELS = {
    "condition_contrast": "Condition\ncontrast",
    "phase_contrast": "Protocol-stage\ncontrast",
    "baseline_relative_change": "Baseline-relative\nchange",
    "multimodal_correlation": "Cross-modal\nassociation",
}

FAMILY_LABELS = {
    "empatica_eda": "EDA",
    "empatica_temperature": "Skin temp.",
    "empatica_motion": "Wearable motion",
    "empatica_bvp": "BVP",
    "eeg_bandpower": "EEG bandpower",
    "eeg_band_ratio": "EEG ratio",
    "eeg_regional_bandpower": "EEG regional",
    "video_behavior": "Video behavior",
    "survey": "Survey",
    "empatica_motion__x__video_behavior": "Motion × video",
    "empatica_temperature__x__video_behavior": "Temp. × video",
    "eeg_bandpower__x__video_behavior": "EEG × video",
    "eeg_regional_bandpower__x__video_behavior": "EEG regional × video",
    "empatica_eda__x__eeg_bandpower": "EDA × EEG",
    "empatica_eda__x__eeg_band_ratio": "EDA × EEG ratio",
    "empatica_eda__x__eeg_regional_bandpower": "EDA × EEG regional",
}

PALETTE = {
    "ink": "#17202A",
    "muted": "#667085",
    "grid": "#E6E8EC",
    "paper": "#FFFFFF",
    "soft": "#F6F8FB",
    "blue": "#2563EB",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "green": "#059669",
    "orange": "#D97706",
    "teal": "#0F766E",
    "pink": "#DB2777",
    "grey": "#98A2B3",
    "light_blue": "#DBEAFE",
    "light_red": "#FEE2E2",
    "light_green": "#D1FAE5",
    "light_orange": "#FFEDD5",
    "light_purple": "#EDE9FE",
}


@dataclass
class FigureRecord:
    figure_id: str
    filename: str
    title: str
    source_tables: str
    main_message: str
    manuscript_role: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(outputs: Path) -> dict[str, Path]:
    dirs = {
        "fig": outputs / "figures_svg" / "manuscript_research",
        "inventory": outputs / "inventory",
        "validation": outputs / "validation",
        "fragment": outputs / "report_fragments",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.labelsize": 10,
        "axes.edgecolor": PALETTE["grid"],
        "axes.linewidth": 0.8,
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "text.color": PALETTE["ink"],
        "axes.titleweight": "bold",
        "axes.facecolor": PALETTE["paper"],
        "figure.facecolor": PALETTE["paper"],
        "legend.frameon": False,
        "svg.fonttype": "none",
    })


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


def wrap_label(s: Any, width: int = 28) -> str:
    s = str(s).replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return "\n".join(textwrap.wrap(s, width=width, break_long_words=False))


def compact_feature(s: Any) -> str:
    s = str(s)
    repl = {
        "empatica_": "",
        "video_behavior_": "video_",
        "relative_power_mean_all_channels": "rel.",
        "absolute_power_mean_all_channels": "abs.",
        "_protocol_stage": "",
        "resting_baseline": "baseline",
        "post_task": "post-task",
        "task1": "task 1",
        "task2": "task 2",
        "_": " ",
    }
    for a, b in repl.items():
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


def save_svg(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.04, 1.05, label, transform=ax.transAxes, fontsize=14, fontweight="bold",
            va="bottom", ha="right", color=PALETTE["ink"])


def add_note(fig: plt.Figure, text: str, y: float = 0.02) -> None:
    fig.text(0.02, y, text, fontsize=8.5, color=PALETTE["muted"], ha="left", va="bottom")


def nice_family(fam: Any) -> str:
    fam = str(fam)
    return FAMILY_LABELS.get(fam, wrap_label(fam, 18))


def nice_result_type(rt: Any) -> str:
    return RESULT_TYPE_LABELS.get(str(rt), wrap_label(rt, 18))


def fdr_col(df: pd.DataFrame) -> str | None:
    for c in ["fdr_p_value", "fdr_p_value_within_qc_tier_and_role", "fdr_p_value_within_qc_tier"]:
        if c in df.columns:
            return c
    return None


def signed_color(val: float, vmax: float = 1.0) -> str:
    # Matplotlib colormap returns RGBA.
    if not np.isfinite(val):
        return PALETTE["grey"]
    cmap = plt.get_cmap("coolwarm")
    norm = 0.5 + 0.5 * np.clip(val / vmax, -1, 1)
    return cmap(norm)


def feature_direction_value(row: pd.Series) -> float:
    val = row.get("effect_size", row.get("effect_estimate", np.nan))
    try:
        return float(val)
    except Exception:
        return np.nan


def maybe_top(df: pd.DataFrame, n: int, col: str = "abs_effect_size") -> pd.DataFrame:
    if df.empty:
        return df
    if col in df.columns:
        return df.sort_values(col, ascending=False).head(n)
    return df.head(n)


def load_tables(outputs: Path) -> dict[str, pd.DataFrame | dict[str, Any]]:
    r = outputs / "results"
    return {
        "validation": read_json(outputs / "validation" / "research_analysis_validation_report.json"),
        "evidence": read_csv(r / "research_dataset_evidence_table.csv"),
        "candidates": read_csv(r / "research_manuscript_candidate_findings.csv", required=False),
        "robust": read_csv(r / "research_robust_findings_table.csv", required=False),
        "key": read_csv(r / "research_key_findings_summary.csv", required=False),
        "descriptives": read_csv(r / "research_phase_descriptives.csv", required=False),
        "condition": read_csv(r / "research_condition_contrasts.csv", required=False),
        "phase": read_csv(r / "research_phase_contrasts.csv", required=False),
        "baseline": read_csv(r / "research_baseline_relative_changes.csv", required=False),
        "corr": read_csv(r / "research_multimodal_correlations.csv", required=False),
        "rmcorr": read_csv(r / "research_multimodal_repeated_measures_correlations.csv", required=False),
        "features": read_csv(r / "research_feature_selection_summary.csv", required=False),
    }


def fig_evidence_and_analysis_readiness(t: dict[str, Any], figdir: Path) -> FigureRecord:
    evidence = t["evidence"].copy()
    validation = t.get("validation", {})
    candidates = t["candidates"].copy()

    fig = plt.figure(figsize=(13.5, 7.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.3], width_ratios=[1.35, 1.0, 1.0])

    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, 1:])
    for ax in [ax0, ax1, ax2, ax3]:
        ax.set_facecolor(PALETTE["paper"])

    # Evidence bars
    ev = evidence.copy()
    ev["label"] = ev["evidence_unit"].map({
        "sessions": "Sessions",
        "all_phase_rows": "All phase rows",
        "core_analysis_phase_rows": "Core phase rows",
        "strict_multimodal_phase_rows": "Strict multimodal",
        "relaxed_multimodal_phase_rows": "Relaxed multimodal",
    }).fillna(ev["evidence_unit"])
    ev = ev.head(5)
    y = np.arange(len(ev))[::-1]
    ax0.barh(y, ev["reference_count"], color=PALETTE["soft"], edgecolor=PALETTE["grid"], height=0.72)
    ax0.barh(y, ev["count"], color=[PALETTE["green"], PALETTE["green"], PALETTE["blue"], PALETTE["purple"], PALETTE["teal"]][:len(ev)], height=0.46)
    for yi, (_, r) in zip(y, ev.iterrows()):
        ax0.text(r["reference_count"] * 1.02, yi, f"{int(r['count'])}/{int(r['reference_count'])}\n{r['pct_of_reference']:.1f}%",
                 va="center", fontsize=9, color=PALETTE["ink"])
    ax0.set_yticks(y)
    ax0.set_yticklabels(ev["label"])
    ax0.set_xlabel("Count")
    ax0.set_title("Analysis evidence base", loc="left")
    ax0.spines[["top", "right", "left"]].set_visible(False)
    ax0.grid(axis="x", color=PALETTE["grid"], linewidth=0.8)
    add_panel_label(ax0, "A")

    # Curated features tile grid
    fam_counts = validation.get("feature_families", {})
    fam_df = pd.DataFrame({"family": list(fam_counts.keys()), "n": list(fam_counts.values())})
    fam_df = fam_df.sort_values("n", ascending=False).head(9)
    ax1.axis("off")
    ax1.set_title("Curated feature families", loc="left")
    cols = 3
    for i, (_, r) in enumerate(fam_df.iterrows()):
        row, col = divmod(i, cols)
        x, yy = col / cols + 0.02, 0.82 - row * 0.27
        w, h = 0.29, 0.19
        box = FancyBboxPatch((x, yy), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                             transform=ax1.transAxes, facecolor=PALETTE["soft"], edgecolor=PALETTE["grid"])
        ax1.add_patch(box)
        ax1.text(x + 0.02, yy + h - 0.055, str(int(r["n"])), transform=ax1.transAxes,
                 fontsize=15, fontweight="bold", color=PALETTE["blue"])
        ax1.text(x + 0.02, yy + 0.04, wrap_label(nice_family(r["family"]), 12), transform=ax1.transAxes,
                 fontsize=7.7, color=PALETTE["ink"], va="bottom")
    add_panel_label(ax1, "B")

    # Result counts tile
    ax2.axis("off")
    ax2.set_title("Layer-2 result yield", loc="left")
    result_tiles = [
        ("Curated features", validation.get("n_curated_research_features", 0), PALETTE["blue"]),
        ("Robust findings", validation.get("n_robust_findings_true", 0), PALETTE["purple"]),
        ("Manuscript candidates", validation.get("n_manuscript_candidate_findings", len(candidates)), PALETTE["green"]),
        ("RM correlations", validation.get("n_repeated_measures_correlation_rows", 0), PALETTE["teal"]),
    ]
    for i, (lab, val, color) in enumerate(result_tiles):
        yy = 0.78 - i * 0.21
        box = FancyBboxPatch((0.02, yy), 0.92, 0.15, boxstyle="round,pad=0.012,rounding_size=0.025",
                             transform=ax2.transAxes, facecolor="white", edgecolor=color, linewidth=1.5)
        ax2.add_patch(box)
        ax2.text(0.07, yy + 0.075, lab, transform=ax2.transAxes, va="center", fontsize=9)
        ax2.text(0.88, yy + 0.075, str(int(val)), transform=ax2.transAxes, va="center", ha="right",
                 fontsize=16, fontweight="bold", color=color)
    add_panel_label(ax2, "C")

    # Candidate composition
    ax3.set_title("Manuscript-candidate finding composition", loc="left")
    if not candidates.empty:
        comp = candidates.groupby(["result_type", "analysis_role"], dropna=False).size().reset_index(name="n")
        comp["label"] = comp["result_type"].map(lambda x: nice_result_type(x).replace("\n", " "))
        roles = list(comp["analysis_role"].dropna().unique())
        xlabels = list(comp["label"].drop_duplicates())
        bottom = np.zeros(len(xlabels))
        role_colors = {"primary": PALETTE["blue"], "exploratory": PALETTE["orange"], "association": PALETTE["teal"]}
        for role in roles:
            vals = []
            for xl in xlabels:
                sub = comp[(comp["label"] == xl) & (comp["analysis_role"] == role)]
                vals.append(int(sub["n"].sum()) if len(sub) else 0)
            ax3.bar(xlabels, vals, bottom=bottom, label=str(role), color=role_colors.get(str(role), PALETTE["grey"]))
            for xi, v, b in zip(range(len(vals)), vals, bottom):
                if v:
                    ax3.text(xi, b + v / 2, str(v), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            bottom += np.array(vals)
        ax3.legend(ncols=3, loc="upper right")
        ax3.set_ylabel("Number of findings")
        ax3.spines[["top", "right"]].set_visible(False)
        ax3.grid(axis="y", color=PALETTE["grid"])
    else:
        ax3.text(0.5, 0.5, "No manuscript-candidate findings table found", ha="center", va="center")
    add_panel_label(ax3, "D")

    fig.suptitle("NEUROSYNC research analysis readiness and evidence structure", fontsize=18, fontweight="bold")
    add_note(fig, "Core analysis uses phases 3–8; manuscript candidates are downstream of curated features, QC filtering, confidence intervals, effect-size thresholds, and repeated-measures checks where relevant.")
    path = figdir / "fig_m01_evidence_and_analysis_readiness.svg"
    save_svg(fig, path)
    return FigureRecord("M01", path.name, "Evidence and analysis readiness", "research_dataset_evidence_table; research_analysis_validation_report; research_manuscript_candidate_findings", "Validated analysis base and manuscript-candidate finding composition.", "main")


def fig_candidate_finding_atlas(t: dict[str, Any], figdir: Path) -> FigureRecord:
    cand = t["candidates"].copy()
    if cand.empty:
        cand = t["robust"].copy()
        cand = cand[cand.get("robust_finding", False) == True] if "robust_finding" in cand else cand
    df = cand.copy()
    if df.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No candidate findings available", ha="center", va="center")
        ax.axis("off")
        path = figdir / "fig_m02_manuscript_candidate_finding_atlas.svg"
        save_svg(fig, path)
        return FigureRecord("M02", path.name, "Manuscript candidate finding atlas", "research_manuscript_candidate_findings", "No candidates available.", "main")

    df["display_feature"] = df["feature"].map(compact_feature)
    df["display_comparison"] = df["comparison"].map(lambda x: compact_feature(str(x)).replace(" protocol stage", ""))
    df["effect"] = pd.to_numeric(df["effect_size"], errors="coerce")
    df["abs_effect"] = df["effect"].abs()
    df = df.sort_values(["result_type", "abs_effect"], ascending=[True, False]).head(45).copy()

    ylabels = [wrap_label(x, 34) for x in df["display_feature"] + " | " + df["display_comparison"]]
    y = np.arange(len(df))[::-1]
    xcats = list(df["result_type"].drop_duplicates())
    xpos = df["result_type"].map({c: i for i, c in enumerate(xcats)}).to_numpy()

    fig, ax = plt.subplots(figsize=(13, max(8, 0.25 * len(df) + 2)))
    vmax = max(0.5, float(np.nanmax(df["abs_effect"])))
    sizes = 80 + 480 * (df["abs_effect"] / vmax).fillna(0).to_numpy()
    colors = [signed_color(v, vmax=vmax) for v in df["effect"]]
    ax.scatter(xpos, y, s=sizes, c=colors, edgecolor="white", linewidth=1.2, alpha=0.92)

    # Mark repeated-measures supported associations with an outer ring.
    if "repeated_measures_supported" in df.columns:
        mask = df["repeated_measures_supported"].fillna(False).astype(bool).to_numpy()
        ax.scatter(xpos[mask], y[mask], s=sizes[mask] * 1.2, facecolors="none", edgecolors=PALETTE["ink"], linewidth=1.0)

    ax.set_xticks(np.arange(len(xcats)))
    ax.set_xticklabels([nice_result_type(c) for c in xcats])
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.set_xlim(-0.6, len(xcats) - 0.4)
    ax.set_title("Manuscript-candidate finding atlas", loc="left", fontsize=17, fontweight="bold")
    ax.set_xlabel("Finding class")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=1.0)

    # Colorbar-like legend.
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=-vmax, vmax=vmax))
    cb = fig.colorbar(sm, ax=ax, pad=0.02, shrink=0.75)
    cb.set_label("Signed effect size / association")

    handles = [
        Line2D([0], [0], marker="o", color="w", label="small", markerfacecolor=PALETTE["grey"], markersize=6),
        Line2D([0], [0], marker="o", color="w", label="large", markerfacecolor=PALETTE["grey"], markersize=14),
        Line2D([0], [0], marker="o", color=PALETTE["ink"], label="repeated-measures supported", markerfacecolor="none", markersize=10),
    ]
    ax.legend(handles=handles, loc="lower right", title="Encoding", fontsize=8)

    add_note(fig, "Bubble size encodes absolute effect magnitude. Color encodes direction. Black ring marks repeated-measures-supported cross-modal association when applicable.")
    path = figdir / "fig_m02_manuscript_candidate_finding_atlas.svg"
    save_svg(fig, path)
    return FigureRecord("M02", path.name, "Manuscript candidate finding atlas", "research_manuscript_candidate_findings", "Compact atlas of findings that passed robust manuscript-candidate filtering.", "main")


def fig_protocol_stage_response_profiles(t: dict[str, Any], figdir: Path) -> FigureRecord:
    desc = t["descriptives"].copy()
    candidates = t["candidates"].copy()
    if desc.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No phase descriptives available", ha="center", va="center")
        ax.axis("off")
        path = figdir / "fig_m03_protocol_stage_response_profiles.svg"
        save_svg(fig, path)
        return FigureRecord("M03", path.name, "Protocol-stage response profiles", "research_phase_descriptives", "No phase descriptives available.", "main")

    primary_features = []
    if not candidates.empty:
        sub = candidates[candidates["result_type"].isin(["phase_contrast", "baseline_relative_change"])].copy()
        if "analysis_role" in sub.columns:
            sub = sub[sub["analysis_role"] == "primary"]
        sub["abs_effect_size"] = pd.to_numeric(sub.get("abs_effect_size", sub.get("effect_size", np.nan)), errors="coerce").abs()
        primary_features = sub.sort_values("abs_effect_size", ascending=False)["feature"].drop_duplicates().head(8).tolist()

    if not primary_features:
        primary_features = [
            "eeg_delta_relative_power_mean_all_channels",
            "eeg_beta_relative_power_mean_all_channels",
            "empatica_temp_mean",
            "video_behavior_face_motion_mean",
            "video_behavior_upper_body_motion_mean",
            "video_behavior_hand_motion_mean",
        ]
    primary_features = [f for f in primary_features if f in desc["feature"].unique()][:8]

    plot = desc[(desc["qc_tier"] == "strict") & (desc["feature"].isin(primary_features))].copy()
    plot["mean"] = pd.to_numeric(plot["mean"], errors="coerce")
    plot["mean_ci95_low"] = pd.to_numeric(plot["mean_ci95_low"], errors="coerce")
    plot["mean_ci95_high"] = pd.to_numeric(plot["mean_ci95_high"], errors="coerce")
    # z-score means feature-wise for visual comparability.
    zrows = []
    for feat, g in plot.groupby("feature"):
        m = g["mean"].mean()
        s = g["mean"].std(ddof=0)
        if not np.isfinite(s) or s == 0:
            s = 1.0
        gg = g.copy()
        gg["z_mean"] = (gg["mean"] - m) / s
        gg["z_low"] = (gg["mean_ci95_low"] - m) / s
        gg["z_high"] = (gg["mean_ci95_high"] - m) / s
        zrows.append(gg)
    plot = pd.concat(zrows, ignore_index=True) if zrows else plot

    n = len(primary_features)
    ncols = 2
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2.7 * nrows + 1), sharex=True)
    axes = np.atleast_1d(axes).ravel()

    colors = [PALETTE["blue"], PALETTE["purple"], PALETTE["green"], PALETTE["orange"], PALETTE["teal"], PALETTE["pink"], PALETTE["red"], PALETTE["grey"]]
    for i, feat in enumerate(primary_features):
        ax = axes[i]
        g = plot[plot["feature"] == feat].sort_values("phase_order")
        x = g["phase_order"].to_numpy()
        y = g["z_mean"].to_numpy()
        lo = g["z_low"].to_numpy()
        hi = g["z_high"].to_numpy()
        c = colors[i % len(colors)]
        ax.plot(x, y, color=c, linewidth=2.2, marker="o", markersize=5)
        ax.fill_between(x, lo, hi, color=c, alpha=0.16, linewidth=0)
        ax.axhline(0, color=PALETTE["grid"], linewidth=1)
        ax.set_title(wrap_label(compact_feature(feat), 42), loc="left", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("z mean")
        ax.set_xticks([3, 4, 5, 6, 7, 8])
        ax.set_xticklabels([PHASE_LABELS[p] for p in [3, 4, 5, 6, 7, 8]], fontsize=8)
        ax.grid(axis="y", color=PALETTE["grid"])
        ax.spines[["top", "right"]].set_visible(False)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Protocol-stage response profiles for manuscript-candidate features", fontsize=17, fontweight="bold")
    add_note(fig, "Values are standardized within feature for visual comparison. Ribbons show bootstrap 95% confidence intervals around phase means.")
    path = figdir / "fig_m03_protocol_stage_response_profiles.svg"
    save_svg(fig, path)
    return FigureRecord("M03", path.name, "Protocol-stage response profiles", "research_phase_descriptives; research_manuscript_candidate_findings", "Phase-wise trajectories for strongest candidate features.", "main")


def fig_primary_phase_contrast_forest(t: dict[str, Any], figdir: Path) -> FigureRecord:
    cand = t["candidates"].copy()
    df = cand[(cand["result_type"] == "phase_contrast") & (cand["analysis_role"] == "primary")].copy() if not cand.empty else pd.DataFrame()
    if df.empty:
        df = t["robust"].copy()
        if not df.empty:
            df = df[(df["result_type"] == "phase_contrast") & (df.get("robust_finding", False) == True)].copy()
    df["effect_size"] = pd.to_numeric(df.get("effect_size"), errors="coerce")
    df["ci95_low"] = pd.to_numeric(df.get("ci95_low"), errors="coerce")
    df["ci95_high"] = pd.to_numeric(df.get("ci95_high"), errors="coerce")
    df["abs_effect_size"] = df["effect_size"].abs()
    df = df.sort_values("abs_effect_size", ascending=False).head(22).copy()

    fig, ax = plt.subplots(figsize=(11.5, max(6, 0.38 * len(df) + 1.5)))
    if df.empty:
        ax.text(0.5, 0.5, "No primary phase-contrast candidates", ha="center", va="center")
        ax.axis("off")
    else:
        y = np.arange(len(df))[::-1]
        labels = [wrap_label(f"{compact_feature(f)} | {compact_feature(c)}", 44) for f, c in zip(df["feature"], df["comparison"])]
        for yi, (_, r) in zip(y, df.iterrows()):
            val = r["effect_size"]
            lo = r["ci95_low"]
            hi = r["ci95_high"]
            color = PALETTE["blue"] if val >= 0 else PALETTE["red"]
            ax.plot([lo, hi], [yi, yi], color=color, linewidth=2.3, alpha=0.88)
            ax.scatter([val], [yi], s=75, color=color, edgecolor="white", zorder=3)
        ax.axvline(0, color=PALETTE["ink"], linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Paired effect size / signed standardized effect")
        ax.set_title("Primary protocol-stage findings with confidence intervals", loc="left", fontsize=17, fontweight="bold")
        ax.grid(axis="x", color=PALETTE["grid"])
        ax.spines[["top", "right", "left"]].set_visible(False)
    add_note(fig, "Rows are strict-QC manuscript candidates. Intervals are bootstrap 95% CIs for the signed phase difference; effect metric is paired dz for phase contrasts.")
    path = figdir / "fig_m04_primary_phase_contrast_forest.svg"
    save_svg(fig, path)
    return FigureRecord("M04", path.name, "Primary phase-contrast forest", "research_manuscript_candidate_findings", "Top primary protocol-stage effects with confidence intervals.", "main")


def curved_edge(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: Any, lw: float, alpha: float = 0.75) -> None:
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    # Pull curve slightly toward center.
    cx, cy = mx * 0.55, my * 0.55
    path = MplPath([(x0, y0), (cx, cy), (x1, y1)], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
    patch = PathPatch(path, facecolor="none", edgecolor=color, lw=lw, alpha=alpha, capstyle="round")
    ax.add_patch(patch)


def fig_cross_modal_association_network(t: dict[str, Any], figdir: Path) -> FigureRecord:
    cand = t["candidates"].copy()
    df = cand[cand["result_type"] == "multimodal_correlation"].copy() if not cand.empty else pd.DataFrame()
    if df.empty:
        df = t["corr"].copy()
        if not df.empty:
            fc = fdr_col(df)
            if fc:
                df = df[(df["qc_tier"] == "strict") & (pd.to_numeric(df[fc], errors="coerce") < 0.05)].copy()
                df["feature"] = df["feature_x"].astype(str) + "__vs__" + df["feature_y"].astype(str)
                df["effect_size"] = pd.to_numeric(df["spearman_rho"], errors="coerce")
    df = df.copy()
    if df.empty:
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.text(0.5, 0.5, "No cross-modal candidate associations", ha="center", va="center")
        ax.axis("off")
        path = figdir / "fig_m05_cross_modal_association_network.svg"
        save_svg(fig, path)
        return FigureRecord("M05", path.name, "Cross-modal association network", "research_manuscript_candidate_findings; research_multimodal_repeated_measures_correlations", "No associations available.", "main")

    df["abs_effect"] = pd.to_numeric(df.get("abs_effect_size", df.get("effect_size")), errors="coerce").abs()
    df = df.sort_values("abs_effect", ascending=False).head(18)

    # Feature nodes are collapsed to compact feature labels.
    edges = []
    nodes = set()
    for _, r in df.iterrows():
        pair = str(r["feature"])
        if "__vs__" in pair:
            a, b = pair.split("__vs__", 1)
        else:
            continue
        a_lab = compact_feature(a)
        b_lab = compact_feature(b)
        nodes.update([a_lab, b_lab])
        edges.append((a_lab, b_lab, float(r.get("effect_size", np.nan)), bool(r.get("repeated_measures_supported", False))))

    nodes = sorted(nodes)
    n = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {node: (math.cos(a), math.sin(a)) for node, a in zip(nodes, angles)}

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_aspect("equal")
    ax.axis("off")

    max_abs = max([abs(e[2]) for e in edges if np.isfinite(e[2])] + [1])
    for a, b, eff, rm in edges:
        x0, y0 = pos[a]
        x1, y1 = pos[b]
        color = signed_color(eff, vmax=max_abs)
        lw = 1.5 + 5.0 * abs(eff) / max_abs
        curved_edge(ax, x0, y0, x1, y1, color=color, lw=lw, alpha=0.75 if rm else 0.45)

    # Nodes
    for node, (x, y) in pos.items():
        family_color = PALETTE["blue"]
        if "video" in node:
            family_color = PALETTE["green"]
        elif "acc" in node or "enmo" in node or "motion" in node:
            family_color = PALETTE["orange"]
        elif "eeg" in node or "delta" in node or "alpha" in node or "beta" in node:
            family_color = PALETTE["purple"]
        elif "eda" in node or "temp" in node:
            family_color = PALETTE["teal"]
        ax.add_patch(Circle((x, y), 0.055, facecolor=family_color, edgecolor="white", lw=1.5, zorder=5))
        ha = "left" if x >= 0 else "right"
        ax.text(x * 1.12, y * 1.12, wrap_label(node, 22), ha=ha, va="center", fontsize=8)

    ax.set_title("Cross-modal association network with repeated-measures support", fontsize=17, fontweight="bold", pad=20)

    # Legend
    handles = [
        Line2D([0], [0], color=PALETTE["red"], lw=4, label="negative association"),
        Line2D([0], [0], color=PALETTE["blue"], lw=4, label="positive association"),
        Line2D([0], [0], color=PALETTE["grey"], lw=6, alpha=0.75, label="thicker = stronger"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncols=3, fontsize=9)
    add_note(fig, "Edges are manuscript-candidate cross-modal associations. Higher opacity indicates repeated-measures-supported association when available.")
    path = figdir / "fig_m05_cross_modal_association_network.svg"
    save_svg(fig, path)
    return FigureRecord("M05", path.name, "Cross-modal association network", "research_manuscript_candidate_findings; research_multimodal_repeated_measures_correlations", "Network of cross-modal manuscript-candidate associations.", "main")


def fig_condition_effect_landscape(t: dict[str, Any], figdir: Path) -> FigureRecord:
    condition = t["condition"].copy()
    if condition.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No condition contrast table available", ha="center", va="center")
        ax.axis("off")
        path = figdir / "fig_m06_condition_effect_landscape.svg"
        save_svg(fig, path)
        return FigureRecord("M06", path.name, "Condition effect landscape", "research_condition_contrasts", "No condition table available.", "main")

    df = condition[condition["qc_tier"] == "strict"].copy() if "qc_tier" in condition.columns else condition.copy()
    # Prefer primary if present.
    if "analysis_role" in df.columns and (df["analysis_role"] == "primary").any():
        df = df[df["analysis_role"] == "primary"].copy()
    df["effect"] = pd.to_numeric(df.get("hedges_g_red_minus_blue", df.get("effect_size", np.nan)), errors="coerce")
    fc = fdr_col(df)
    df["fdr"] = pd.to_numeric(df[fc], errors="coerce") if fc else np.nan
    top = df.groupby("feature")["effect"].apply(lambda s: np.nanmax(np.abs(s))).sort_values(ascending=False).head(22).index
    df = df[df["feature"].isin(top)].copy()
    mat = df.pivot_table(index="feature", columns="phase_order", values="effect", aggfunc="first")
    mat = mat.loc[mat.abs().max(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(11.5, max(6, 0.32 * len(mat) + 1.5)))
    vmax = max(0.3, float(np.nanmax(np.abs(mat.values))) if mat.size else 1.0)
    im = ax.imshow(mat.values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)

    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels([f"P{int(c)}" for c in mat.columns])
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels([wrap_label(compact_feature(x), 34) for x in mat.index], fontsize=8)
    ax.set_title("Red-vs-blue condition effect landscape", loc="left", fontsize=17, fontweight="bold")
    ax.set_xlabel("Protocol phase")
    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label("Hedges g, red minus blue")

    # mark FDR-significant cells, if any
    if fc:
        sig = df[pd.to_numeric(df[fc], errors="coerce") < 0.05]
        if not sig.empty:
            rowmap = {r: i for i, r in enumerate(mat.index)}
            colmap = {c: i for i, c in enumerate(mat.columns)}
            for _, r in sig.iterrows():
                if r["feature"] in rowmap and r["phase_order"] in colmap:
                    ax.text(colmap[r["phase_order"]], rowmap[r["feature"]], "●", ha="center", va="center", color=PALETTE["ink"], fontsize=8)

    add_note(fig, "Effect sizes are shown even when not robust. Absence of marked cells indicates no FDR-significant condition effects under the selected table.")
    path = figdir / "fig_m06_condition_effect_landscape.svg"
    save_svg(fig, path)
    return FigureRecord("M06", path.name, "Condition effect landscape", "research_condition_contrasts", "Visual evidence that red-vs-blue effects are not robust under the curated analysis.", "supplementary")


def fig_results_evidence_dashboard(t: dict[str, Any], figdir: Path) -> FigureRecord:
    key = t["key"].copy()
    robust = t["robust"].copy()
    cand = t["candidates"].copy()
    rm = t["rmcorr"].copy()

    fig = plt.figure(figsize=(13.5, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, :])

    # Robust vs candidates by type
    if not robust.empty:
        r1 = robust.groupby("result_type")["robust_finding"].sum().reset_index(name="robust")
    else:
        r1 = pd.DataFrame(columns=["result_type", "robust"])
    if not cand.empty:
        r2 = cand.groupby("result_type").size().reset_index(name="candidate")
    else:
        r2 = pd.DataFrame(columns=["result_type", "candidate"])
    comp = pd.merge(r1, r2, on="result_type", how="outer").fillna(0)
    x = np.arange(len(comp))
    ax0.bar(x - 0.18, comp["robust"], width=0.36, color=PALETTE["purple"], label="robust")
    ax0.bar(x + 0.18, comp["candidate"], width=0.36, color=PALETTE["green"], label="manuscript candidate")
    ax0.set_xticks(x)
    ax0.set_xticklabels([nice_result_type(v).replace("\n", " ") for v in comp["result_type"]], rotation=20, ha="right")
    ax0.set_title("Finding funnel after robust filtering", loc="left", fontsize=14, fontweight="bold")
    ax0.set_ylabel("Count")
    ax0.legend()
    ax0.grid(axis="y", color=PALETTE["grid"])
    ax0.spines[["top", "right"]].set_visible(False)
    add_panel_label(ax0, "A")

    # Repeated-measures correlation evidence
    if not rm.empty:
        rm2 = rm[rm["qc_tier"] == "strict"].copy() if "qc_tier" in rm.columns else rm.copy()
        fc = fdr_col(rm2)
        rm2["abs_r"] = pd.to_numeric(rm2["within_session_pearson_r"], errors="coerce").abs()
        rm2["fdr"] = pd.to_numeric(rm2[fc], errors="coerce") if fc else np.nan
        rm2 = rm2.sort_values("abs_r", ascending=False).head(12)
        labels = [wrap_label(f"{compact_feature(a)} ↔ {compact_feature(b)}", 28) for a, b in zip(rm2["feature_x"], rm2["feature_y"])]
        y = np.arange(len(rm2))[::-1]
        vals = pd.to_numeric(rm2["within_session_pearson_r"], errors="coerce").to_numpy()
        colors = [signed_color(v, vmax=max(0.2, np.nanmax(np.abs(vals)))) for v in vals]
        ax1.barh(y, vals, color=colors)
        ax1.axvline(0, color=PALETTE["ink"], linewidth=1)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=7)
        ax1.set_title("Repeated-measures association check", loc="left", fontsize=14, fontweight="bold")
        ax1.set_xlabel("Within-session Pearson r")
        ax1.grid(axis="x", color=PALETTE["grid"])
        ax1.spines[["top", "right", "left"]].set_visible(False)
    else:
        ax1.text(0.5, 0.5, "No repeated-measures correlations available", ha="center", va="center")
        ax1.axis("off")
    add_panel_label(ax1, "B")

    # Key messages
    ax2.axis("off")
    ax2.set_title("Interpretation guardrails and manuscript use", loc="left", fontsize=14, fontweight="bold")
    messages = [
        ("Condition", "No robust red-vs-blue condition effect should be claimed unless present in the manuscript-candidate table.", PALETTE["red"]),
        ("Protocol stage", "Phase/task differences are protocol-stage effects; Task1 vs Task2 is not a pure frequency contrast.", PALETTE["blue"]),
        ("Video", "Face/pose/hand features are model-derived behavioral proxies, not emotion or stress ground truth.", PALETTE["green"]),
        ("Associations", "Cross-modal claims should prefer associations supported by repeated-measures-centered analysis.", PALETTE["purple"]),
    ]
    for i, (title, msg, color) in enumerate(messages):
        x0 = 0.02 + (i % 2) * 0.49
        y0 = 0.62 - (i // 2) * 0.36
        box = FancyBboxPatch((x0, y0), 0.45, 0.25, boxstyle="round,pad=0.018,rounding_size=0.025",
                             transform=ax2.transAxes, facecolor="white", edgecolor=color, linewidth=1.5)
        ax2.add_patch(box)
        ax2.text(x0 + 0.025, y0 + 0.18, title, transform=ax2.transAxes, fontsize=11, fontweight="bold", color=color)
        ax2.text(x0 + 0.025, y0 + 0.05, textwrap.fill(msg, 54), transform=ax2.transAxes, fontsize=9, color=PALETTE["ink"], va="bottom")
    add_panel_label(ax2, "C")

    fig.suptitle("Research-result evidence dashboard", fontsize=18, fontweight="bold")
    path = figdir / "fig_m07_results_evidence_dashboard.svg"
    save_svg(fig, path)
    return FigureRecord("M07", path.name, "Research-result evidence dashboard", "research_key_findings_summary; research_robust_findings_table; research_manuscript_candidate_findings; research_multimodal_repeated_measures_correlations", "Dashboard for robust findings, repeated-measures support, and interpretation guardrails.", "main")


def write_inventory(records: list[FigureRecord], dirs: dict[str, Path]) -> None:
    df = pd.DataFrame([r.__dict__ for r in records])
    if not df.empty:
        df["relative_path"] = "figures_svg/manuscript_research/" + df["filename"]
        df["exists"] = df["filename"].map(lambda f: (dirs["fig"] / f).exists())
        df["size_bytes"] = df["filename"].map(lambda f: (dirs["fig"] / f).stat().st_size if (dirs["fig"] / f).exists() else 0)
    df.to_csv(dirs["inventory"] / "manuscript_research_figure_inventory.csv", index=False)


def write_validation(records: list[FigureRecord], dirs: dict[str, Path], warnings: list[str], errors: list[str]) -> None:
    inv = pd.DataFrame([r.__dict__ for r in records])
    generated = len(records)
    missing = []
    empty = []
    for r in records:
        p = dirs["fig"] / r.filename
        if not p.exists():
            missing.append(r.filename)
        elif p.stat().st_size == 0:
            empty.append(r.filename)
    report = {
        "script": "12_build_manuscript_research_figures.py",
        "run_timestamp_utc": utc_now_iso(),
        "n_figures_generated": generated,
        "figure_files": [r.filename for r in records],
        "missing_figures": missing,
        "empty_figures": empty,
        "validation_passed": len(errors) == 0 and len(missing) == 0 and len(empty) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }
    (dirs["validation"] / "manuscript_research_figures_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def write_fragment(records: list[FigureRecord], dirs: dict[str, Path]) -> None:
    rows = []
    for r in records:
        rows.append(f"""
        <tr>
          <td>{r.figure_id}</td>
          <td>{r.title}</td>
          <td><code>figures_svg/manuscript_research/{r.filename}</code></td>
          <td>{r.main_message}</td>
        </tr>
        """)
    html = f"""
<section id="manuscript-research-figures">
  <h2>Manuscript Research Figures</h2>
  <p>Figures generated from the Layer-2 research-result tables. These are intended for manuscript planning and high-level result interpretation.</p>
  <table>
    <thead>
      <tr><th>ID</th><th>Title</th><th>File</th><th>Main message</th></tr>
    </thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
</section>
""".strip()
    (dirs["fragment"] / "manuscript_research_figures_fragment.html").write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build NEUROSYNC manuscript research SVG figures from Script 11 research outputs.")
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--skip-existing", action="store_true", help="Do not overwrite existing manuscript SVG figures.")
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
        records: list[FigureRecord] = []
        write_validation(records, dirs, warnings, errors)
        print(f"ERROR: {exc}")
        return 1

    records = []
    figure_funcs = [
        fig_evidence_and_analysis_readiness,
        fig_candidate_finding_atlas,
        fig_protocol_stage_response_profiles,
        fig_primary_phase_contrast_forest,
        fig_cross_modal_association_network,
        fig_condition_effect_landscape,
        fig_results_evidence_dashboard,
    ]

    for fn in figure_funcs:
        try:
            record = fn(tables, dirs["fig"])
            records.append(record)
            print(f"Created: {dirs['fig'] / record.filename}")
        except Exception as exc:
            msg = f"{fn.__name__} failed: {exc}"
            warnings.append(msg)
            print("WARNING:", msg)

    write_inventory(records, dirs)
    write_validation(records, dirs, warnings, errors)
    write_fragment(records, dirs)

    print("\nNEUROSYNC manuscript research figure generation completed.")
    print(f"Figures generated: {len(records)}")
    print(f"Inventory: {dirs['inventory'] / 'manuscript_research_figure_inventory.csv'}")
    print(f"Validation: {dirs['validation'] / 'manuscript_research_figures_validation_report.json'}")
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(" -", w)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
