#!/usr/bin/env python3
"""Revision robustness analyses for highlighted NEUROSYNC PBC pairs.

This script is deliberately narrow: it operates on the archived strict session-phase
analysis matrix and recomputes the robustness analyses requested during revision.
It does not alter the source matrix or redefine the primary PBC estimator.

Analyses:
  1. same-metric Pearson estimands: unadjusted, condition-adjusted, phase-adjusted,
     phase+condition adjusted, phase+condition+time-of-day adjusted, within-session centered;
  2. full-pipeline session-cluster bootstrap (re-standardize + refit residualization per replicate);
  3. session fixed-effect regression y ~ x + phase + session (cluster-robust CI);
  4. leave-one-session-out full-pipeline refitting;
  5. condition- and time-stratum-preserving session-block permutation null, with
     max-|r| calibration across the five physiological pairs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

CORE_PHASES = [3, 4, 5, 6, 7, 8]
STRICT_COL = "analysis_include_multimodal_strict"
SEED = 20261013

PAIR_SPECS = [
    {
        "pair_id": "CTRL",
        "role": "cross-sensor positive control",
        "physiology_feature": "empatica_acc_enmo_mean",
        "behavior_feature": "video_behavior_hand_presence_pct",
        "label": "Wearable movement - hand tracking",
        "phys_label": "Wearable movement",
        "beh_label": "Hand tracking",
    },
    {
        "pair_id": "P1",
        "role": "exploratory physiological PBC",
        "physiology_feature": "eeg_temporal_alpha_relative_power_mean",
        "behavior_feature": "video_behavior_gesture_activity_mean",
        "label": "Temporal alpha - gesture activity",
        "phys_label": "Temporal alpha relative power",
        "beh_label": "Gesture activity",
    },
    {
        "pair_id": "P2",
        "role": "exploratory physiological PBC",
        "physiology_feature": "eeg_temporal_alpha_relative_power_mean",
        "behavior_feature": "video_behavior_hand_motion_mean",
        "label": "Temporal alpha - hand movement",
        "phys_label": "Temporal alpha relative power",
        "beh_label": "Hand movement",
    },
    {
        "pair_id": "P3",
        "role": "exploratory physiological PBC",
        "physiology_feature": "eeg_frontal_alpha_relative_power_mean",
        "behavior_feature": "video_behavior_hand_presence_pct",
        "label": "Frontal alpha - hand tracking",
        "phys_label": "Frontal alpha relative power",
        "beh_label": "Hand tracking",
    },
    {
        "pair_id": "P4",
        "role": "exploratory physiological PBC",
        "physiology_feature": "eeg_temporal_theta_relative_power_mean",
        "behavior_feature": "video_behavior_hand_presence_pct",
        "label": "Temporal theta - hand tracking",
        "phys_label": "Temporal theta relative power",
        "beh_label": "Hand tracking",
    },
    {
        "pair_id": "P5",
        "role": "exploratory physiological PBC",
        "physiology_feature": "empatica_bvp_abs_mean",
        "behavior_feature": "video_behavior_eye_openness_mean",
        "label": "Pulse-wave amplitude - eye-opening proxy",
        "phys_label": "Pulse-wave amplitude proxy",
        "beh_label": "Eye-opening proxy",
    },
]


def bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def prepare_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"session_id", "participant_id", "phase_order", "light_condition", "time_cluster", STRICT_COL}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df["phase_order"] = pd.to_numeric(df["phase_order"], errors="coerce")
    df = df[df["phase_order"].isin(CORE_PHASES) & bool_series(df[STRICT_COL])].copy()
    df["light_condition"] = df["light_condition"].astype(str).str.strip().str.lower()
    df["time_cluster"] = df["time_cluster"].astype(str).str.strip().str.lower()
    df = df[df["light_condition"].isin(["red", "blue"])].copy()
    return df


def zscore(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    sd = x.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=x.index, dtype=float)
    return (x - x.mean()) / sd


def design_matrix(df: pd.DataFrame, *, phase: bool, condition: bool, tod: bool) -> pd.DataFrame:
    X = pd.DataFrame({"intercept": 1.0}, index=df.index)
    if phase:
        cat = pd.Categorical(df["phase_order"].astype(int), categories=CORE_PHASES)
        dum = pd.get_dummies(cat, prefix="phase", drop_first=True, dtype=float)
        dum.index = df.index
        X = pd.concat([X, dum], axis=1)
    if condition:
        X["condition_red"] = df["light_condition"].eq("red").astype(float)
    if tod:
        cats = sorted(df["time_cluster"].dropna().unique())
        cat = pd.Categorical(df["time_cluster"], categories=cats)
        dum = pd.get_dummies(cat, prefix="tod", drop_first=True, dtype=float)
        dum.index = df.index
        X = pd.concat([X, dum], axis=1)
    return X.astype(float)


def residualize(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    yy = pd.to_numeric(y, errors="coerce")
    ok = yy.notna() & np.isfinite(X.to_numpy(float)).all(axis=1)
    out = pd.Series(np.nan, index=y.index, dtype=float)
    if ok.sum() <= X.shape[1] + 2:
        return out
    beta, *_ = np.linalg.lstsq(X.loc[ok].to_numpy(float), yy.loc[ok].to_numpy(float), rcond=None)
    out.loc[ok] = yy.loc[ok].to_numpy(float) - X.loc[ok].to_numpy(float) @ beta
    return out


def corr(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> float:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    ok = np.isfinite(aa) & np.isfinite(bb)
    if ok.sum() < 5 or np.std(aa[ok]) == 0 or np.std(bb[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(aa[ok], bb[ok])[0, 1])


def pair_data(df: pd.DataFrame, p: str, b: str) -> pd.DataFrame:
    cols = ["session_id", "participant_id", "phase_order", "light_condition", "time_cluster", p, b]
    return df[cols].dropna(subset=[p, b]).copy()


def residual_corr(sub: pd.DataFrame, p: str, b: str, *, phase: bool, condition: bool, tod: bool) -> float:
    if len(sub) < 10 or sub["session_id"].nunique() < 4:
        return float("nan")
    X = design_matrix(sub, phase=phase, condition=condition, tod=tod)
    rx = residualize(zscore(sub[p]), X)
    ry = residualize(zscore(sub[b]), X)
    return corr(rx, ry)


def same_metric_estimands(sub: pd.DataFrame, p: str, b: str) -> dict[str, float]:
    out = {
        "r_unadjusted": corr(zscore(sub[p]), zscore(sub[b])),
        "r_condition_adjusted": residual_corr(sub, p, b, phase=False, condition=True, tod=False),
        "r_phase_adjusted": residual_corr(sub, p, b, phase=True, condition=False, tod=False),
        "r_phase_condition": residual_corr(sub, p, b, phase=True, condition=True, tod=False),
        "r_phase_condition_tod": residual_corr(sub, p, b, phase=True, condition=True, tod=True),
    }
    xc = pd.to_numeric(sub[p], errors="coerce") - sub.groupby("session_id")[p].transform("mean")
    yc = pd.to_numeric(sub[b], errors="coerce") - sub.groupby("session_id")[b].transform("mean")
    out["r_within_session_centered"] = corr(xc, yc)
    return out


def session_fixed_effect_model(sub: pd.DataFrame, p: str, b: str) -> dict[str, float]:
    d = sub.copy()
    d["x_z"] = zscore(d[p])
    d["y_z"] = zscore(d[b])
    phase = pd.get_dummies(pd.Categorical(d["phase_order"].astype(int), categories=CORE_PHASES), prefix="phase", drop_first=True, dtype=float)
    phase.index = d.index
    sess = pd.get_dummies(d["session_id"].astype(str), prefix="session", drop_first=True, dtype=float)
    sess.index = d.index
    X = pd.concat([pd.DataFrame({"const": 1.0, "x_z": d["x_z"]}, index=d.index), phase, sess], axis=1).astype(float)
    model = sm.OLS(d["y_z"].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": d["session_id"]})
    return {
        "session_fe_beta": float(model.params["x_z"]),
        "session_fe_ci95_low": float(model.conf_int().loc["x_z", 0]),
        "session_fe_ci95_high": float(model.conf_int().loc["x_z", 1]),
        "session_fe_p_cluster": float(model.pvalues["x_z"]),
    }


def loso(sub: pd.DataFrame, p: str, b: str) -> dict[str, float | int]:
    vals = []
    ids = sorted(sub["session_id"].unique())
    observed = residual_corr(sub, p, b, phase=True, condition=True, tod=False)
    for sid in ids:
        d = sub[sub["session_id"] != sid].copy()
        vals.append(residual_corr(d, p, b, phase=True, condition=True, tod=False))
    a = np.asarray(vals, dtype=float)
    good = a[np.isfinite(a)]
    sign = np.sign(observed)
    same_sign = int(np.sum(np.sign(good) == sign)) if sign != 0 else 0
    return {
        "loso_min": float(np.min(good)),
        "loso_median": float(np.median(good)),
        "loso_max": float(np.max(good)),
        "loso_n": int(len(good)),
        "loso_same_sign_n": same_sign,
    }


def bootstrap_full_pipeline(sub: pd.DataFrame, p: str, b: str, n_boot: int, seed: int) -> dict[str, float | int]:
    """Session-cluster bootstrap with the residualization pipeline refit in every replicate."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(sub["session_id"].astype(str).unique()), dtype=object)
    blocks = {}
    for sid in ids:
        d = sub[sub["session_id"].astype(str).eq(sid)]
        blocks[sid] = (
            pd.to_numeric(d[p], errors="coerce").to_numpy(float),
            pd.to_numeric(d[b], errors="coerce").to_numpy(float),
            d["phase_order"].to_numpy(int),
            d["light_condition"].eq("red").to_numpy(float),
        )
    vals = np.empty(n_boot, dtype=float)
    vals[:] = np.nan
    for i in range(n_boot):
        draw = rng.choice(ids, size=len(ids), replace=True)
        xs, ys, ps, cs = [], [], [], []
        for sid in draw:
            x0, y0, p0, c0 = blocks[sid]
            xs.append(x0); ys.append(y0); ps.append(p0); cs.append(c0)
        x = np.concatenate(xs); y = np.concatenate(ys)
        phase = np.concatenate(ps); cond = np.concatenate(cs)
        # With an intercept, residualizing z-scored values is algebraically identical
        # (up to a positive scale factor) to residualizing the raw values; the resulting
        # residual correlation is therefore exact while avoiding repeated DataFrame work.
        vals[i] = _residual_corr_numpy(x, y, phase, cond)
    vals = vals[np.isfinite(vals)]
    return {
        "full_boot_ci95_low": float(np.percentile(vals, 2.5)),
        "full_boot_ci95_high": float(np.percentile(vals, 97.5)),
        "full_boot_median": float(np.median(vals)),
        "full_boot_n_success": int(len(vals)),
    }

def random_derangement(items: list[str], rng: np.random.Generator) -> dict[str, str]:
    arr = np.asarray(items, dtype=object)
    if len(arr) < 2:
        # Cannot break correspondence in a singleton stratum; caller should prevent this.
        return {str(arr[0]): str(arr[0])}
    for _ in range(1000):
        perm = rng.permutation(arr)
        if np.all(perm != arr):
            return {str(a): str(b) for a, b in zip(arr, perm)}
    # Deterministic non-zero cyclic shift fallback.
    shift = int(rng.integers(1, len(arr)))
    perm = np.roll(arr, shift)
    return {str(a): str(b) for a, b in zip(arr, perm)}


def strata_session_map(df: pd.DataFrame, rng: np.random.Generator) -> dict[str, str]:
    meta = df[["session_id", "light_condition", "time_cluster"]].drop_duplicates()
    # Every session has one condition and one time stratum.
    if meta["session_id"].duplicated().any():
        raise ValueError("Session metadata not unique")
    mapping: dict[str, str] = {}
    for _, g in meta.groupby(["light_condition", "time_cluster"], sort=True):
        ids = sorted(g["session_id"].astype(str).tolist())
        if len(ids) < 2:
            raise ValueError(f"Permutation stratum has <2 sessions: {ids}")
        mapping.update(random_derangement(ids, rng))
    return mapping


def _residual_corr_numpy(x: np.ndarray, y: np.ndarray, phase: np.ndarray, condition_red: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(phase) & np.isfinite(condition_red)
    if ok.sum() < 10:
        return float("nan")
    xx = x[ok].astype(float)
    yy = y[ok].astype(float)
    pp = phase[ok].astype(int)
    cc = condition_red[ok].astype(float)
    cols = [np.ones(len(xx), dtype=float)]
    for lev in CORE_PHASES[1:]:
        cols.append((pp == lev).astype(float))
    cols.append(cc)
    X = np.column_stack(cols)
    bx, *_ = np.linalg.lstsq(X, xx, rcond=None)
    by, *_ = np.linalg.lstsq(X, yy, rcond=None)
    rx = xx - X @ bx
    ry = yy - X @ by
    return corr(rx, ry)


def permutation_null(df: pd.DataFrame, specs: list[dict], n_perm: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Session-block permutation preserving phase, condition, time stratum, and repeated-measures blocks.

    Behavior session blocks are deranged within condition x time_cluster strata.  The same
    session mapping is used for every tested pair in a replicate, preserving dependencies
    among the five highlighted physiological tests for the max-|r| calibration.
    """
    rng = np.random.default_rng(seed)
    sessions = sorted(df["session_id"].astype(str).unique())
    meta = df[["session_id", "light_condition", "time_cluster"]].drop_duplicates().copy()
    strata: list[list[str]] = []
    for _, g in meta.groupby(["light_condition", "time_cluster"], sort=True):
        ids = sorted(g["session_id"].astype(str).tolist())
        if len(ids) < 2:
            raise ValueError(f"Permutation stratum has <2 sessions: {ids}")
        strata.append(ids)

    # Pre-index behavior values by (session, phase), and target-row arrays by pair.
    pair_cache = {}
    observed = {}
    for s in specs:
        p, b = s["physiology_feature"], s["behavior_feature"]
        obs_sub = pair_data(df, p, b)
        observed[s["pair_id"]] = residual_corr(obs_sub, p, b, phase=True, condition=True, tod=False)
        target = df[["session_id", "phase_order", "light_condition", p]].copy()
        target = target[pd.to_numeric(target[p], errors="coerce").notna()].copy()
        lookup = {(str(sid), int(ph)): float(val) if pd.notna(val) else np.nan
                  for sid, ph, val in df[["session_id", "phase_order", b]].itertuples(index=False, name=None)}
        pair_cache[s["pair_id"]] = {
            "p": pd.to_numeric(target[p], errors="coerce").to_numpy(float),
            "phase": target["phase_order"].to_numpy(int),
            "condition_red": target["light_condition"].eq("red").to_numpy(float),
            "target_session": target["session_id"].astype(str).to_numpy(),
            "lookup": lookup,
        }

    null = {s["pair_id"]: np.empty(n_perm, dtype=float) for s in specs}
    phys_ids = [s["pair_id"] for s in specs if s["role"] == "exploratory physiological PBC"]
    max_abs_phys = np.empty(n_perm, dtype=float)

    for i in range(n_perm):
        mapping: dict[str, str] = {}
        for ids in strata:
            mapping.update(random_derangement(ids, rng))
        phys_vals = []
        for s in specs:
            c = pair_cache[s["pair_id"]]
            donor = np.fromiter((mapping[sid] for sid in c["target_session"]), dtype=object, count=len(c["target_session"]))
            yperm = np.fromiter((c["lookup"].get((str(ds), int(ph)), np.nan) for ds, ph in zip(donor, c["phase"])), dtype=float, count=len(donor))
            r = _residual_corr_numpy(c["p"], yperm, c["phase"], c["condition_red"])
            null[s["pair_id"]][i] = r
            if s["pair_id"] in phys_ids:
                phys_vals.append(abs(r))
        max_abs_phys[i] = np.nanmax(phys_vals)

    rows = []
    for s in specs:
        a = null[s["pair_id"]]
        a = a[np.isfinite(a)]
        obs = observed[s["pair_id"]]
        p_emp = (1 + np.sum(np.abs(a) >= abs(obs))) / (len(a) + 1)
        row = {
            "pair_id": s["pair_id"],
            "observed_r": obs,
            "perm_null_median": float(np.median(a)),
            "perm_null_ci95_low": float(np.percentile(a, 2.5)),
            "perm_null_ci95_high": float(np.percentile(a, 97.5)),
            "permutation_p_two_sided": float(p_emp),
            "n_permutations": int(len(a)),
        }
        if s["pair_id"] in phys_ids:
            p_max = (1 + np.sum(max_abs_phys >= abs(obs))) / (len(max_abs_phys) + 1)
            row["permutation_p_max_abs_5phys"] = float(p_max)
        else:
            row["permutation_p_max_abs_5phys"] = np.nan
        rows.append(row)
    null_summary = pd.DataFrame(rows)
    null_draws = pd.DataFrame({**{f"r_{k}": v for k, v in null.items()}, "max_abs_5phys": max_abs_phys})
    return null_summary, null_draws

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--bootstrap-iters", type=int, default=5000)
    ap.add_argument("--permutation-iters", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    df = prepare_matrix(args.matrix)

    # Verify the time-of-day/condition design in the strict cohort.
    sess_meta = df[["session_id", "light_condition", "time_cluster"]].drop_duplicates()
    ct = pd.crosstab(sess_meta["time_cluster"], sess_meta["light_condition"])
    ct.to_csv(out / "strict_condition_time_balance.csv")

    rows = []
    for j, spec in enumerate(PAIR_SPECS):
        p, b = spec["physiology_feature"], spec["behavior_feature"]
        if p not in df.columns or b not in df.columns:
            raise ValueError(f"Missing pair columns: {p}, {b}")
        sub = pair_data(df, p, b)
        est = same_metric_estimands(sub, p, b)
        fe = session_fixed_effect_model(sub, p, b)
        ls = loso(sub, p, b)
        bs = bootstrap_full_pipeline(sub, p, b, args.bootstrap_iters, args.seed + 1000 + j)
        rows.append({
            **{k: spec[k] for k in ["pair_id", "role", "physiology_feature", "behavior_feature", "label", "phys_label", "beh_label"]},
            "n_rows": int(len(sub)),
            "n_sessions": int(sub["session_id"].nunique()),
            **est,
            **fe,
            **ls,
            **bs,
            "delta_r_tod_vs_primary": est["r_phase_condition_tod"] - est["r_phase_condition"],
        })
    summary = pd.DataFrame(rows)

    perm_summary, perm_draws = permutation_null(df, PAIR_SPECS, args.permutation_iters, args.seed + 50000)
    summary = summary.merge(perm_summary, on=["pair_id"], how="left", suffixes=("", "_perm"))

    summary.to_csv(out / "revision_pbc_robustness_summary.csv", index=False)
    perm_summary.to_csv(out / "revision_pbc_permutation_summary.csv", index=False)
    perm_draws.to_csv(out / "revision_pbc_permutation_null_draws.csv", index=False)

    # Machine-readable audit report.
    report = {
        "source_matrix": str(args.matrix),
        "qc_tier": "strict",
        "core_phases": CORE_PHASES,
        "strict_rows": int(len(df)),
        "strict_sessions": int(df["session_id"].nunique()),
        "strict_session_condition_counts": sess_meta["light_condition"].value_counts().sort_index().to_dict(),
        "strict_condition_time_balance": {str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in ct.to_dict(orient="index").items()},
        "bootstrap_iterations": args.bootstrap_iters,
        "permutation_iterations": args.permutation_iters,
        "permutation_scheme": "behavior session blocks deranged within light_condition x time_cluster strata; phase order retained; identical mapping shared across pairs; residualization refit each draw",
        "permutation_familywise_calibration": "max absolute residualized correlation across five highlighted physiological pairs",
        "seed": args.seed,
        "pairs": [s["pair_id"] for s in PAIR_SPECS],
    }
    (out / "revision_pbc_robustness_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
