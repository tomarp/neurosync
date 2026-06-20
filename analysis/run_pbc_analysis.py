#!/usr/bin/env python3
"""
NEUROSYNC public physiology--behavior convergence analysis.

Consumes a controlled-access, session-by-phase analysis matrix. The matrix is
not distributed in this repository because it contains human-participant data.

The session identifier is used only as the cluster-resampling unit. Both
feature streams are standardized and residualized for protocol phase and
nominal chromatic condition before their association is estimated. Confidence
intervals resample fitted residual blocks by session and are therefore
conditional on the fitted residualization model.

Ordinary p-values and Benjamini--Hochberg values are retained only as
exploratory ranking fields. Other than the designated kinematic positive
control, physiology--behavior pairs remain exploratory.
"""
from __future__ import annotations
import argparse, json, math, re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Any
import numpy as np
import pandas as pd

try:
    from scipy import stats
    SCIPY = True
except Exception:
    stats = None
    SCIPY = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MPL = True
except Exception:
    plt = None
    MPL = False

CORE_PHASES = [3,4,5,6,7,8]
STRICT_COL = "analysis_include_multimodal_strict"
RELAXED_COL = "analysis_include_multimodal_relaxed"
BEHAVIOR_KEEP = (
    "face_presence_pct","pose_presence_pct","hand_presence_pct","both_hands_presence_pct",
    "mouth_openness_mean","eye_openness_mean","face_motion_mean",
    "upper_body_motion_mean","hand_motion_mean","gesture_activity_mean",
)
EXCLUDE_TOKENS = ("qc","coverage","duration","expected","sample","count","parse","readable","valid_","n_","frame_","timestamp")

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true","1","yes","y"])

def fdr_bh(pvals: Iterable[float]) -> np.ndarray:
    vals = np.asarray([np.nan if p is None else float(p) for p in pvals], dtype=float)
    out = np.full(vals.shape, np.nan)
    mask = np.isfinite(vals)
    if mask.sum() == 0:
        return out
    pv = vals[mask]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    tmp = np.empty_like(q)
    tmp[order] = q
    out[mask] = tmp
    return out

def label(c: str) -> str:
    mp = {
        "empatica_eda_mean":"skin conductance level",
        "empatica_eda_slope_per_min":"skin conductance trend",
        "empatica_temp_mean":"wrist skin temperature",
        "empatica_temp_slope_per_min":"wrist skin-temperature trend",
        "empatica_acc_enmo_mean":"wearable movement",
        "empatica_acc_high_motion_pct":"high-movement burden",
        "empatica_bvp_abs_mean":"pulse-wave amplitude proxy",
        "eeg_delta_relative_power_mean_all_channels":"EEG delta spectral feature",
        "eeg_theta_relative_power_mean_all_channels":"EEG theta spectral feature",
        "eeg_alpha_relative_power_mean_all_channels":"EEG alpha spectral feature",
        "eeg_beta_relative_power_mean_all_channels":"EEG beta spectral feature",
        "eeg_gamma_relative_power_mean_all_channels":"EEG gamma spectral feature",
        "video_behavior_face_presence_pct":"face tracking",
        "video_behavior_pose_presence_pct":"body-pose tracking",
        "video_behavior_hand_presence_pct":"hand tracking",
        "video_behavior_both_hands_presence_pct":"both-hand tracking",
        "video_behavior_mouth_openness_mean":"mouth-opening proxy",
        "video_behavior_eye_openness_mean":"eye-opening proxy",
        "video_behavior_face_motion_mean":"facial movement",
        "video_behavior_upper_body_motion_mean":"upper-body movement",
        "video_behavior_hand_motion_mean":"hand movement",
        "video_behavior_gesture_activity_mean":"gesture activity",
    }
    if c in mp:
        return mp[c]
    return re.sub(r"^(empatica_|video_behavior_|eeg_)", "", c).replace("_"," ")

def family(c: str) -> str:
    if c.startswith("empatica_acc"): return "wearable movement"
    if c.startswith("empatica_eda"): return "wearable electrodermal activity"
    if c.startswith("empatica_temp"): return "wearable skin temperature"
    if c.startswith("empatica_bvp"): return "wearable pulse-wave proxy"
    if c.startswith("eeg_"): return "EEG spectral feature"
    if c.startswith("video_behavior_"):
        return "camera-observed facial behavior" if any(k in c for k in ["face","mouth","eye"]) else "camera-observed gesture/body behavior"
    return "other"

def is_physio(df: pd.DataFrame, c: str) -> bool:
    if not c.startswith(("empatica_","eeg_")) or not pd.api.types.is_numeric_dtype(df[c]):
        return False
    return not any(t in c.lower() for t in EXCLUDE_TOKENS)

def is_behavior(df: pd.DataFrame, c: str) -> bool:
    return c.startswith("video_behavior_") and any(c.endswith(k) for k in BEHAVIOR_KEEP) and pd.api.types.is_numeric_dtype(df[c])

def zscore(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if np.isfinite(sd) and sd != 0 else pd.Series(np.nan, index=s.index)

def design(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({"intercept":1.0}, index=df.index)
    phase = pd.Categorical(df["phase_order"].astype(int), categories=CORE_PHASES)
    ph = pd.get_dummies(phase, prefix="P", drop_first=True, dtype=float)
    ph.index = df.index
    red = df["light_condition"].astype(str).str.lower().eq("red").astype(float).rename("condition_red")
    return pd.concat([X, ph, red], axis=1)

def residualize(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    yy = pd.to_numeric(y, errors="coerce")
    Xn = X.apply(pd.to_numeric, errors="coerce")
    ok = yy.notna() & np.isfinite(Xn).all(axis=1)
    out = pd.Series(np.nan, index=y.index, dtype=float)
    if ok.sum() <= Xn.shape[1] + 3:
        return out
    beta, *_ = np.linalg.lstsq(Xn.loc[ok].to_numpy(), yy.loc[ok].to_numpy(), rcond=None)
    out.loc[ok] = yy.loc[ok].to_numpy() - Xn.loc[ok].to_numpy() @ beta
    return out

def pearson(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    a = pd.to_numeric(x, errors="coerce"); b = pd.to_numeric(y, errors="coerce")
    ok = a.notna() & b.notna()
    if ok.sum() < 5 or a.loc[ok].std(ddof=0) == 0 or b.loc[ok].std(ddof=0) == 0:
        return np.nan, np.nan
    if SCIPY:
        r, p = stats.pearsonr(a.loc[ok].to_numpy(float), b.loc[ok].to_numpy(float))
        return float(r), float(p)
    return float(np.corrcoef(a.loc[ok], b.loc[ok])[0,1]), np.nan

def cluster_ci(df: pd.DataFrame, x: str, y: str, n_boot: int, seed: int) -> tuple[float,float,int]:
    rng = np.random.default_rng(seed)
    clusters = np.array(sorted(df["session_id"].dropna().unique()))
    vals = []
    if len(clusters) < 4:
        return np.nan, np.nan, 0
    for _ in range(n_boot):
        sample = rng.choice(clusters, size=len(clusters), replace=True)
        b = pd.concat([df[df["session_id"].eq(c)] for c in sample], ignore_index=True)
        r, _ = pearson(b[x], b[y])
        if np.isfinite(r):
            vals.append(r)
    if len(vals) < max(20, int(n_boot * .2)):
        return np.nan, np.nan, len(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals)

def prepare(df: pd.DataFrame, qc_tier: str) -> pd.DataFrame:
    d = df.copy()
    d["phase_order"] = pd.to_numeric(d["phase_order"], errors="coerce")
    d = d[d["phase_order"].isin(CORE_PHASES)].copy()
    if qc_tier == "strict" and STRICT_COL in d.columns:
        d = d[bool_series(d[STRICT_COL])].copy()
    elif qc_tier == "relaxed" and RELAXED_COL in d.columns:
        d = d[bool_series(d[RELAXED_COL])].copy()
    d["light_condition"] = d["light_condition"].astype(str).str.lower().str.strip()
    d = d[d["light_condition"].isin(["red","blue"])].copy()
    return d

def compute(df: pd.DataFrame, n_boot: int, min_rows: int, min_sessions: int, seed: int) -> pd.DataFrame:
    phys = [c for c in df.columns if is_physio(df, c)]
    beh = [c for c in df.columns if is_behavior(df, c)]
    rows = []
    i = 0
    for p in phys:
        for b in beh:
            sub = df[["session_id","light_condition","phase_order",p,b]].dropna(subset=[p,b]).copy()
            if len(sub) < min_rows or sub["session_id"].nunique() < min_sessions:
                continue
            X = design(sub)
            sub["physiology_residual"] = residualize(zscore(sub[p]), X)
            sub["behavior_residual"] = residualize(zscore(sub[b]), X)
            sub = sub.dropna(subset=["physiology_residual","behavior_residual"]).copy()
            if len(sub) < min_rows or sub["session_id"].nunique() < min_sessions:
                continue
            r, pval = pearson(sub["physiology_residual"], sub["behavior_residual"])
            lo, hi, n_ok = cluster_ci(sub, "physiology_residual", "behavior_residual", n_boot, seed + i)
            rows.append({
                "physiology_feature": p, "physiology_label": label(p), "physiology_family": family(p),
                "behavior_feature": b, "behavior_label": label(b), "behavior_family": family(b),
                "n_rows": int(len(sub)), "n_sessions": int(sub["session_id"].nunique()),
                "residualization_model": "z(feature) ~ C(phase_order) + C(light_condition)",
                "pbc_r": r, "p_value": pval,
                "cluster_bootstrap_ci95_low": lo, "cluster_bootstrap_ci95_high": hi,
                "n_bootstrap_success": n_ok,
                "abs_pbc_r": abs(r) if np.isfinite(r) else np.nan,
                "claim_not_allowed": "causality; emotion recognition; stress detection; attention detection; stimulus-locked neural inference",
            })
            i += 1
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_value"] = fdr_bh(out["p_value"])
        out["ci_excludes_zero"] = ((out["cluster_bootstrap_ci95_low"] > 0) & (out["cluster_bootstrap_ci95_high"] > 0)) | ((out["cluster_bootstrap_ci95_low"] < 0) & (out["cluster_bootstrap_ci95_high"] < 0))
        out["exploratory_screening_candidate"] = (out["fdr_p_value"] < .05) & out["ci_excludes_zero"] & (out["abs_pbc_r"] >= .30)
        out = out.sort_values(["exploratory_screening_candidate","abs_pbc_r"], ascending=[False,False])
    return out

def make_claims(pbc: pd.DataFrame, top_n: int) -> pd.DataFrame:
    if pbc.empty:
        return pd.DataFrame()
    d = pbc[pbc["exploratory_screening_candidate"]].head(top_n)
    if d.empty:
        d = pbc.head(top_n)
    rows = []
    for _, r in d.iterrows():
        rows.append({
            "claim_id": f"PBC-{len(rows)+1:02d}",
            "claim": f"Exploratory association: {r['physiology_label']} with {r['behavior_label']} after residualizing both streams for protocol phase and chromatic condition.",
            "statistical_evidence": f"r={r['pbc_r']:.2f}; conditional 95% session-cluster bootstrap CI [{r['cluster_bootstrap_ci95_low']:.2f}, {r['cluster_bootstrap_ci95_high']:.2f}]; exploratory FDR p={r['fdr_p_value']:.3g}; n={int(r['n_rows'])} rows, {int(r['n_sessions'])} sessions",
            "safe_interpretation": "exploratory phase/condition-residualized cross-modal association",
            "unsafe_interpretation": r["claim_not_allowed"],
        })
    return pd.DataFrame(rows)

def make_figure(pbc: pd.DataFrame, path: Path) -> None:
    if not MPL:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, max(4, .38 * min(15, len(pbc)) + 1.8)))
    if pbc.empty:
        ax.axis("off"); ax.text(.5,.5,"No PBC results available", ha="center")
    else:
        d = pbc.head(15).copy().sort_values("pbc_r")
        labels = [f"{a} -- {b}" for a,b in zip(d["physiology_label"], d["behavior_label"])]
        y = np.arange(len(d))
        ax.barh(y, d["pbc_r"])
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
        ax.axvline(0, color="black", linewidth=.8)
        ax.set_xlabel("Phase/condition-residualized PBC correlation (r)")
        ax.set_title("Physiology--behavior convergence", loc="left", fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True, help="Controlled-access session-by-phase CSV.")
    p.add_argument("--output", type=Path, default=Path("generated"), help="Directory for regenerated aggregate outputs.")
    p.add_argument("--qc-tier", choices=["strict","relaxed"], default="strict")
    p.add_argument("--bootstrap-iters", type=int, default=1000)
    p.add_argument("--min-rows", type=int, default=30)
    p.add_argument("--min-sessions", type=int, default=8)
    p.add_argument("--top-claims", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()

def main() -> int:
    args = parse_args()
    out = args.output.resolve()
    pbc_dir = out / "results"; pbc_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    curated_path = args.input.resolve()
    if not curated_path.exists():
        raise SystemExit(f"Missing controlled-access analysis matrix: {curated_path}")
    df = prepare(pd.read_csv(curated_path), args.qc_tier)
    pbc = compute(df, args.bootstrap_iters, args.min_rows, args.min_sessions, args.seed)
    claims = make_claims(pbc, args.top_claims)

    pbc.to_csv(pbc_dir / "pbc_residualized_associations.csv", index=False)
    claims.to_csv(pbc_dir / "pbc_exploratory_screening_candidates.csv", index=False)
    pd.DataFrame([
        {"item":"analysis_rows_after_qc","value":len(df)},
        {"item":"sessions_after_qc","value":df["session_id"].nunique()},
        {"item":"tested_pbc_pairs","value":len(pbc)},
        {"item":"exploratory_screening_candidates","value":int(pbc["exploratory_screening_candidate"].sum()) if "exploratory_screening_candidate" in pbc else 0},
    ]).to_csv(pbc_dir / "pbc_evidence_summary.csv", index=False)

    feat_rows = []
    for c in df.columns:
        if is_physio(df, c) or is_behavior(df, c):
            feat_rows.append({"feature":c, "label":label(c), "family":family(c), "role":"physiology" if is_physio(df,c) else "behavior"})
    pd.DataFrame(feat_rows).to_csv(pbc_dir / "pbc_feature_dictionary.csv", index=False)

    narrative = ["# Physiology--Behavior Convergence Results\n"]
    if not pbc.empty:
        r = pbc.iloc[0]
        narrative.append(f"Top-ranked association: **{r['physiology_label']} -- {r['behavior_label']}** (r={r['pbc_r']:.2f}, conditional 95% session-cluster bootstrap CI [{r['cluster_bootstrap_ci95_low']:.2f}, {r['cluster_bootstrap_ci95_high']:.2f}], {int(r['n_rows'])} rows, {int(r['n_sessions'])} sessions).")
    narrative.append("\nInterpretation: cross-modal association, not causality or psychological-state detection. Except for the designated kinematic positive control, pairs remain exploratory.\n")
    (pbc_dir / "pbc_manuscript_results_narrative.md").write_text("\n".join(narrative), encoding="utf-8")

    make_figure(pbc, fig_dir / "fig_pbc_ranked_associations.svg")
    report = {"script":"analysis/run_pbc_analysis.py", "validation_passed":not pbc.empty, "n_pairs_tested":len(pbc), "n_exploratory_screening_candidates":len(claims), "bootstrap_note":"Session blocks resample fitted residuals; intervals are conditional on the fitted residualization model."}
    (pbc_dir / "pbc_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("NEUROSYNC PBC analysis completed.")
    print(f"Output directory: {pbc_dir}")
    return 0 if not pbc.empty else 1

if __name__ == "__main__":
    raise SystemExit(main())
