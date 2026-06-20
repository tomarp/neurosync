#!/usr/bin/env python3
"""Compare protocol-phase and chromatic-condition explanatory contributions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


CORE_PHASES = [3, 4, 5, 6, 7, 8]
MODELS = ["null", "condition", "phase", "phase_condition", "interaction"]


def booleans(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def standardize(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    sd = values.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=values.index)
    return (values - values.mean()) / sd


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"session_id", "phase_order", "light_condition"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    data = frame.copy()
    data["phase_order"] = pd.to_numeric(data["phase_order"], errors="coerce")
    data = data[data["phase_order"].isin(CORE_PHASES)]
    if "analysis_include_multimodal_strict" in data:
        data = data[booleans(data["analysis_include_multimodal_strict"])]
    data["light_condition"] = data["light_condition"].astype(str).str.strip().str.lower()
    return data[data["light_condition"].isin({"red", "blue"})].copy()


def design_matrix(data: pd.DataFrame, model: str) -> np.ndarray:
    columns = [np.ones(len(data))]
    red = data["light_condition"].eq("red").astype(float).to_numpy()
    if model in {"condition", "phase_condition", "interaction"}:
        columns.append(red)
    if model in {"phase", "phase_condition", "interaction"}:
        phase = pd.Categorical(data["phase_order"].astype(int), categories=CORE_PHASES)
        dummies = pd.get_dummies(phase, drop_first=True, dtype=float)
        columns.extend(dummies[c].to_numpy(float) for c in dummies.columns)
        if model == "interaction":
            columns.extend(dummies[c].to_numpy(float) * red for c in dummies.columns)
    return np.column_stack(columns)


def fit(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    y, x = y[valid], x[valid]
    if len(y) <= x.shape[1] + 1:
        return np.nan, np.nan
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    residual = y - x @ beta
    rss = float(np.sum(residual**2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / tss if tss > 0 else np.nan
    aic = len(y) * np.log(max(rss / len(y), 1e-12)) + 2 * x.shape[1]
    return r2, aic


def analyze_feature(data: pd.DataFrame, feature: str) -> dict[str, object]:
    subset = data[["session_id", "phase_order", "light_condition", feature]].dropna().copy()
    subset["y"] = standardize(subset[feature])
    subset = subset.dropna(subset=["y"])
    base = {"feature": feature, "n_rows": len(subset), "n_sessions": subset["session_id"].nunique()}
    if len(subset) < 30 or subset["session_id"].nunique() < 8:
        return {**base, "status": "insufficient_data"}

    fitted = {model: fit(subset["y"].to_numpy(float), design_matrix(subset, model)) for model in MODELS}
    r2 = {model: fitted[model][0] for model in MODELS}
    aic = {model: fitted[model][1] for model in MODELS}
    increments = {
        "phase": r2["phase"] - r2["null"],
        "condition": r2["condition"] - r2["null"],
        "condition_added_to_phase": r2["phase_condition"] - r2["phase"],
        "interaction_added": r2["interaction"] - r2["phase_condition"],
    }
    selected = min((m for m in MODELS if np.isfinite(aic[m])), key=aic.get)
    dominant = max(increments, key=lambda key: increments[key] if np.isfinite(increments[key]) else -np.inf)
    row: dict[str, object] = {**base, "status": "ok"}
    row.update({f"r2_{model}": r2[model] for model in MODELS})
    row.update({
        "delta_r2_phase_vs_null": increments["phase"],
        "delta_r2_condition_vs_null": increments["condition"],
        "delta_r2_condition_added_to_phase": increments["condition_added_to_phase"],
        "delta_r2_interaction_added": increments["interaction_added"],
    })
    row.update({f"aic_{model}": aic[model] for model in MODELS})
    row["aic_selected_model"] = selected
    row["dominant_component_by_delta_r2"] = dominant
    return row


def bootstrap(data: pd.DataFrame, feature: str, iterations: int, seed: int) -> dict[str, object]:
    subset = data[["session_id", "phase_order", "light_condition", feature]].dropna().copy()
    sessions = np.array(sorted(subset["session_id"].unique()))
    base = {"feature": feature}
    if len(subset) < 30 or len(sessions) < 8:
        return {**base, "bootstrap_status": "insufficient_data", "n_bootstrap_success": 0}
    rng = np.random.default_rng(seed)
    fields = [
        "delta_r2_phase_vs_null",
        "delta_r2_condition_vs_null",
        "delta_r2_condition_added_to_phase",
        "delta_r2_interaction_added",
    ]
    values = {field: [] for field in fields}
    selected, dominant = [], []
    for _ in range(iterations):
        sampled = rng.choice(sessions, size=len(sessions), replace=True)
        blocks = []
        for index, session in enumerate(sampled):
            block = subset[subset["session_id"].eq(session)].copy()
            block["session_id"] = f"cluster_{index}"
            blocks.append(block)
        result = analyze_feature(pd.concat(blocks, ignore_index=True), feature)
        if result.get("status") != "ok":
            continue
        for field in fields:
            values[field].append(float(result[field]))
        selected.append(str(result["aic_selected_model"]))
        dominant.append(str(result["dominant_component_by_delta_r2"]))
    row: dict[str, object] = {
        **base,
        "n_bootstrap_success": len(selected),
        "bootstrap_status": "ok" if selected else "failed",
    }
    for field, samples in values.items():
        array = np.asarray(samples, dtype=float)
        row[f"{field}_median"] = np.nanmedian(array) if len(array) else np.nan
        row[f"{field}_ci95_low"] = np.nanpercentile(array, 2.5) if len(array) else np.nan
        row[f"{field}_ci95_high"] = np.nanpercentile(array, 97.5) if len(array) else np.nan
    if selected:
        row["aic_selected_model_mode"] = pd.Series(selected).mode().iloc[0]
        row["dominant_component_mode"] = pd.Series(dominant).mode().iloc[0]
        row["phase_dominance_bootstrap_pct"] = 100 * np.mean(np.asarray(dominant) == "phase")
    return row


def feature_names(data: pd.DataFrame, feature_list: Path | None) -> list[str]:
    if feature_list:
        table = pd.read_csv(feature_list)
        if "feature" not in table:
            raise ValueError("Feature-list CSV must contain a 'feature' column")
        return [name for name in table["feature"].dropna().astype(str).unique() if name in data]
    prefixes = ("empatica_", "eeg_", "video_behavior_")
    return [name for name in data if name.startswith(prefixes) and pd.api.types.is_numeric_dtype(data[name])]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Controlled-access session-by-phase CSV.")
    parser.add_argument("--feature-list", type=Path, help="CSV containing the priority feature column to analyze.")
    parser.add_argument("--output", type=Path, default=Path("generated/results"))
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = prepare(pd.read_csv(args.input))
    features = feature_names(data, args.feature_list)
    if not features:
        raise SystemExit("No eligible features were found")
    point = pd.DataFrame(analyze_feature(data, feature) for feature in features)
    sampled = pd.DataFrame(bootstrap(data, feature, args.bootstrap_iters, args.seed + i) for i, feature in enumerate(features))
    args.output.mkdir(parents=True, exist_ok=True)
    point.to_csv(args.output / "dominance_ols_aic_r2_table.csv", index=False)
    sampled.to_csv(args.output / "dominance_cluster_bootstrap_table.csv", index=False)
    print(f"Wrote design-sensitivity results for {len(features)} features to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
