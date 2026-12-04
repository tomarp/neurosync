#!/usr/bin/env python3
"""Confirmatory and secondary tests of the beat-frequency EEG response (section 7 of ../preregistration.md).

Input: the participant-level SNR rows written by beat_spectra.py (and, for the frequency-null check, the
median spectra). Output (aggregate only, published):
  primary_tests.csv        H1 (40 Hz) and H2 (10 Hz): paired contrast, one-sided t-test, Holm, TOST if not significant
  secondary_tests.csv      versus baseline, control frequencies, frontal channels, local-maximum SNR, both-channel subset
  robustness_models.csv    linear mixed model per frequency (phase x channel, participant random intercept)
  frequency_null.csv       the same contrast at every 0.1 Hz bin from 5 to 45 Hz: where the beat frequency ranks
  artefact_check.csv       SNR at the folded carrier frequencies: is the audio signal itself in the EEG?
  moderators.csv           exploratory: lighting condition and distance of the individual alpha peak from 10 Hz
  snr_summary.csv          mean, SD and n of the SNR per phase, channel and frequency
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PRIMARY_CH = ["TP9", "TP10"]
FRONTAL_CH = ["AF7", "AF8"]
SESOI_DZ = 0.5          # equivalence bounds, standardized paired difference
ALPHA = 0.05
ARTEFACT_DB = 3.0       # mean carrier-alias SNR above this in the block that plays it flags electrical pickup

# (hypothesis, frequency column, phase where the beat plays, comparison phase)
PRIMARY = [("H1_40Hz", "beat40", "block2", "block1"), ("H2_10Hz", "beat10", "block1", "block2")]


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def channel_mean(rows: pd.DataFrame, value: str, channels: list[str], both_only: bool = False) -> pd.DataFrame:
    """Per session and phase: mean of `value` over the valid channels in `channels` (participant-level)."""
    d = rows[rows.channel.isin(channels) & rows.valid & rows[value].notna()]
    g = d.groupby(["session_id", "participant_id", "light_condition", "phase"])[value].agg(["mean", "count"]).reset_index()
    if both_only:
        g = g[g["count"] == len(channels)]
    return g.pivot_table(index=["session_id", "participant_id", "light_condition"], columns="phase", values="mean").reset_index()


def paired(wide: pd.DataFrame, a: str, b: str, alternative: str) -> dict:
    d = (wide[a] - wide[b]).dropna()
    n = len(d)
    if n < 3:
        return {"n": n}
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    t, p = stats.ttest_1samp(d, 0.0, alternative=alternative)
    w = stats.wilcoxon(d, alternative=alternative) if np.any(d != 0) else None
    return {"n": n, "mean_diff_db": m, "sd_diff_db": sd, "ci95_low": m - tcrit * se, "ci95_high": m + tcrit * se,
            "dz": m / sd if sd > 0 else np.nan, "t": float(t), "p": float(p),
            "wilcoxon_p": float(w.pvalue) if w is not None else np.nan}


def tost(wide: pd.DataFrame, a: str, b: str) -> dict:
    """Two one-sided tests against +/- SESOI_DZ standard deviations of the paired difference."""
    d = (wide[a] - wide[b]).dropna()
    n, sd = len(d), float(d.std(ddof=1))
    bound = SESOI_DZ * sd
    p_low = stats.ttest_1samp(d, -bound, alternative="greater").pvalue
    p_high = stats.ttest_1samp(d, bound, alternative="less").pvalue
    p = float(max(p_low, p_high))
    return {"tost_bound_db": bound, "tost_p": p, "equivalent": bool(p < ALPHA)}


def primary_tests(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for hyp, freq, on, off in PRIMARY:
        wide = channel_mean(rows, f"{freq}_snr_db", PRIMARY_CH)
        r = {"hypothesis": hyp, "frequency": freq, "beat_phase": on, "comparison_phase": off,
             "channels": "+".join(PRIMARY_CH), **paired(wide, on, off, "greater")}
        r["_wide"] = wide
        out.append(r)
    for r, p in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = p
        r["supported"] = bool(p < ALPHA)
        r.update(tost(r.pop("_wide"), r["beat_phase"], r["comparison_phase"]) if not r["supported"] else {})
    return pd.DataFrame(out)


def secondary_tests(rows: pd.DataFrame) -> pd.DataFrame:
    specs = []
    for hyp, freq, on, off in PRIMARY:
        specs += [(f"{hyp}_vs_baseline", f"{freq}_snr_db", PRIMARY_CH, on, "baseline", False),
                  (f"{hyp}_frontal", f"{freq}_snr_db", FRONTAL_CH, on, off, False),
                  (f"{hyp}_localmax", f"{freq}_snr_db_localmax", PRIMARY_CH, on, off, False),
                  (f"{hyp}_both_channels_only", f"{freq}_snr_db", PRIMARY_CH, on, off, True)]
    # Control frequencies near each beat: the same contrasts should show nothing.
    specs += [("control37_block2_vs_block1", "control37_snr_db", PRIMARY_CH, "block2", "block1", False),
              ("control13_block1_vs_block2", "control13_snr_db", PRIMARY_CH, "block1", "block2", False)]
    out = []
    for name, value, chans, on, off, both in specs:
        wide = channel_mean(rows, value, chans, both_only=both)
        out.append({"test": name, "value": value, "channels": "+".join(chans), "phase": on, "comparison_phase": off,
                    **paired(wide, on, off, "two-sided")})
    for r, p in zip(out, holm([r.get("p", 1.0) for r in out])):
        r["p_holm_secondary_family"] = p
    return pd.DataFrame(out)


def mixed_models(rows: pd.DataFrame) -> pd.DataFrame:
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return pd.DataFrame([{"note": "statsmodels not installed"}])
    out = []
    for hyp, freq, on, off in PRIMARY:
        d = rows[rows.channel.isin(PRIMARY_CH) & rows.valid & rows.phase.isin([on, off])].copy()
        d["beat_on"] = (d.phase == on).astype(int)
        d = d.rename(columns={f"{freq}_snr_db": "snr"}).dropna(subset=["snr"])
        res = smf.mixedlm("snr ~ beat_on * C(channel)", d, groups=d["participant_id"]).fit(reml=True)
        out.append({"hypothesis": hyp, "term": "beat_on", "estimate_db": res.params["beat_on"],
                    "se": res.bse["beat_on"], "p_two_sided": res.pvalues["beat_on"], "n_rows": len(d),
                    "n_participants": d.participant_id.nunique()})
    return pd.DataFrame(out)


def frequency_null(npz: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Contrast (beat block minus other block, TP channels) at every bin 5-45 Hz; rank of the beat frequency."""
    z = np.load(npz)
    freqs, keys, spectra = z["freqs"], [k.split("|") for k in z["keys"]], z["spectra"]
    lookup = {tuple(k): s for k, s in zip(keys, spectra)}
    valid = rows[rows.valid & rows.channel.isin(PRIMARY_CH)]
    df = freqs[1] - freqs[0]
    inner, outer = int(round(0.5 / df)), int(round(1.5 / df))
    idx = np.where((freqs >= 5) & (freqs <= 45))[0]

    def snr_curve(spec):
        out = np.full(len(idx), np.nan)
        for j, i in enumerate(idx):
            nb = np.r_[spec[i - outer:i - inner + 1], spec[i + inner:i + outer + 1]]
            out[j] = 10 * np.log10(spec[i] / nb.mean())
        return out

    res = []
    for hyp, freq, on, off in PRIMARY:
        diffs = []
        for sid, g in valid.groupby("session_id"):
            per_ch = []
            for ch in PRIMARY_CH:
                if (sid, on, ch) in lookup and (sid, off, ch) in lookup:
                    per_ch.append(snr_curve(lookup[(sid, on, ch)]) - snr_curve(lookup[(sid, off, ch)]))
            if per_ch:
                diffs.append(np.nanmean(per_ch, axis=0))
        mean_diff = np.nanmean(diffs, axis=0)
        target = float({"beat10": 10.0, "beat40": 40.0}[freq])
        ti = int(np.argmin(np.abs(freqs[idx] - target)))
        away = np.abs(freqs[idx] - target) > 0.5
        rank = float((mean_diff[away] >= mean_diff[ti]).mean())
        res.append({"hypothesis": hyp, "target_hz": target, "mean_contrast_at_target_db": float(mean_diff[ti]),
                    "null_bins": int(away.sum()), "fraction_of_bins_at_or_above_target": rank,
                    "null_p95_db": float(np.nanpercentile(mean_diff[away], 95))})
    return pd.DataFrame(res)


def artefact_check(rows: pd.DataFrame) -> pd.DataFrame:
    plays = {"alias170": "block1", "alias180": "block1", "alias134": "block2", "alias174": "block2"}
    out = []
    for name, phase in plays.items():
        d = rows[rows.valid & (rows.phase == phase)][f"{name}_snr_db"].dropna()
        base = rows[rows.valid & (rows.phase == "baseline")][f"{name}_snr_db"].dropna()
        out.append({"alias": name, "folded_hz": {"alias170": 86, "alias180": 76, "alias134": 122, "alias174": 82}[name],
                    "phase_playing": phase, "mean_snr_db_playing": float(d.mean()), "mean_snr_db_baseline": float(base.mean()),
                    "pickup_flag": bool(d.mean() > ARTEFACT_DB)})
    return pd.DataFrame(out)


def moderators(rows: pd.DataFrame, npz: Path) -> pd.DataFrame:
    out = []
    for hyp, freq, on, off in PRIMARY:
        wide = channel_mean(rows, f"{freq}_snr_db", PRIMARY_CH)
        wide["diff"] = wide[on] - wide[off]
        red, blue = wide[wide.light_condition == "red"]["diff"].dropna(), wide[wide.light_condition == "blue"]["diff"].dropna()
        t = stats.ttest_ind(red, blue, equal_var=False)
        out.append({"hypothesis": hyp, "moderator": "light_condition", "n_red": len(red), "n_blue": len(blue),
                    "mean_red_db": red.mean(), "mean_blue_db": blue.mean(), "p_two_sided": float(t.pvalue)})
    # Individual alpha peak frequency (7-13 Hz, baseline, TP channels) versus the 10 Hz contrast.
    z = np.load(npz)
    freqs, keys, spectra = z["freqs"], [k.split("|") for k in z["keys"]], z["spectra"]
    band = (freqs >= 7) & (freqs <= 13)
    iaf = {}
    for (sid, phase, ch), s in zip(map(tuple, keys), spectra):
        if phase == "baseline" and ch in PRIMARY_CH:
            iaf.setdefault(sid, []).append(freqs[band][np.argmax(s[band])])
    wide = channel_mean(rows, "beat10_snr_db", PRIMARY_CH)
    wide["diff"] = wide["block1"] - wide["block2"]
    wide["iaf_distance_hz"] = wide.session_id.map(lambda s: abs(np.mean(iaf[s]) - 10.0) if s in iaf else np.nan)
    d = wide.dropna(subset=["diff", "iaf_distance_hz"])
    rho, p = stats.spearmanr(d["iaf_distance_hz"], d["diff"]) if len(d) > 3 else (np.nan, np.nan)
    out.append({"hypothesis": "H2_10Hz", "moderator": "distance_of_individual_alpha_peak_from_10Hz", "n": len(d),
                "spearman_rho": rho, "p_two_sided": p})
    return pd.DataFrame(out)


def snr_summary(rows: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in rows.columns if c.endswith("_snr_db")]
    long = rows[rows.valid].melt(id_vars=["phase", "channel"], value_vars=cols, var_name="frequency", value_name="snr_db")
    return (long.groupby(["frequency", "phase", "channel"])["snr_db"]
                .agg(n="count", mean="mean", sd="std", median="median").reset_index())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rowdir", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    a = p.parse_args()
    rows = pd.read_csv(a.rowdir / "beat_snr_rows.csv")
    npz = a.rowdir / "beat_spectra.npz"
    a.outdir.mkdir(parents=True, exist_ok=True)
    tables = {
        "primary_tests.csv": primary_tests(rows),
        "secondary_tests.csv": secondary_tests(rows),
        "robustness_models.csv": mixed_models(rows),
        "frequency_null.csv": frequency_null(npz, rows),
        "artefact_check.csv": artefact_check(rows),
        "moderators.csv": moderators(rows, npz),
        "snr_summary.csv": snr_summary(rows),
    }
    for name, t in tables.items():
        t.to_csv(a.outdir / name, index=False)
    print(tables["primary_tests.csv"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
