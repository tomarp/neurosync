#!/usr/bin/env python3
"""Narrowband EEG spectra at the binaural-beat frequencies, per session, protocol phase and channel.

Implements sections 4-6 of ../preregistration.md. For the eyes-open baseline and the two task blocks it
cuts the central part of each phase, puts the Muse samples on a uniform 256 Hz grid, splits them into
10 s segments, rejects segments with artefacts, takes the median power spectrum across clean segments
(0.1 Hz resolution) and computes the signal-to-noise ratio (SNR) at each frequency of interest.

Outputs
  --rowdir   participant-level rows (not published): beat_snr_rows.csv, beat_spectra.npz
  --outdir   aggregate data-quality table (published): data_quality.csv

With --inventory-only, only the clean-segment counts are computed (no spectra), so the data quality can
be described before any outcome is looked at.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FS = 256.0                       # uniform grid, Hz (Muse nominal rate)
SEG_SEC = 10.0                   # segment length -> 0.1 Hz resolution
STEP_SEC = 5.0                   # 50 % overlap
MAX_GAP_SEC = 0.05               # a larger gap between samples starts a new contiguous run
ABS_UV = 500.0                   # reject a segment with any |sample| above this (as in code/process/eeg.py)
FLAT_SD_UV = 0.10                # reject a flat segment (as in code/process/eeg.py)
MIN_CLEAN_SEGMENTS = 20          # per session x phase x channel, else the cell is missing
CHANNELS = ["TP9", "AF7", "AF8", "TP10"]

# phase key -> (phase_name in timeline_master.csv, seconds trimmed at start, seconds trimmed at end)
PHASES = {
    "baseline": ("eyes_open_resting_baseline", 30.0, 30.0),
    "block1": ("task1_verbal_semantic_10hz", 90.0, 60.0),
    "block2": ("task2_visuospatial_40hz", 90.0, 60.0),
}

# Frequencies of interest. Carriers (Hz) of the audio files: 10 Hz beat = 170 / 180, 40 Hz beat = 134 / 174.
# Above the Nyquist frequency (128 Hz) a pure tone would appear folded at FS - f, if it reached the EEG.
TARGETS = {
    "beat10": 10.0, "beat40": 40.0,
    "control13": 13.0, "control37": 37.0,
    "alias170": FS - 170.0, "alias180": FS - 180.0, "alias134": FS - 134.0, "alias174": FS - 174.0,
}
NB_INNER, NB_OUTER = 0.5, 1.5    # neighbour bins: 0.5 <= |df| <= 1.5 Hz
LOCAL_MAX = 0.2                  # sensitivity: peak within +/- 0.2 Hz of the target

N_SEG = int(round(SEG_SEC * FS))
N_STEP = int(round(STEP_SEC * FS))
FREQS = np.fft.rfftfreq(N_SEG, 1.0 / FS)
_WIN = np.hanning(N_SEG)
_SCALE = 1.0 / (FS * np.sum(_WIN ** 2))


def contiguous_runs(t: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [i, j) of samples without gaps larger than MAX_GAP_SEC or backward steps."""
    if len(t) == 0:
        return []
    breaks = np.where((np.diff(t) > MAX_GAP_SEC) | (np.diff(t) <= 0))[0] + 1
    edges = np.concatenate([[0], breaks, [len(t)]])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]


def clean_segments(t: np.ndarray, x: np.ndarray) -> tuple[list[np.ndarray], int]:
    """Uniformly resampled 10 s segments that pass the artefact checks, and the number of segments tried."""
    keep, tried = [], 0
    for a, b in contiguous_runs(t):
        grid = np.arange(t[a], t[b - 1], 1.0 / FS)
        if len(grid) < N_SEG:
            continue
        y = np.interp(grid, t[a:b], x[a:b])
        for s in range(0, len(y) - N_SEG + 1, N_STEP):
            seg = y[s:s + N_SEG]
            tried += 1
            if np.max(np.abs(seg)) > ABS_UV or np.std(seg) < FLAT_SD_UV:
                continue
            keep.append(seg)
    return keep, tried


def median_spectrum(segments: list[np.ndarray]) -> np.ndarray:
    """Median across segments of the Hann-windowed periodogram of each linearly detrended segment."""
    k = np.arange(N_SEG)
    psd = []
    for seg in segments:
        coef = np.polyfit(k, seg, 1)
        z = (seg - np.polyval(coef, k)) * _WIN
        psd.append(_SCALE * np.abs(np.fft.rfft(z)) ** 2)
    return np.median(np.asarray(psd), axis=0)


def snr_db(spectrum: np.ndarray, f: float, local_max: bool = False) -> tuple[float, float, float]:
    """(power at f, mean neighbour power, SNR in dB); the target is the bin at f, or the peak within LOCAL_MAX."""
    df = np.abs(FREQS - f)
    nb = (df >= NB_INNER - 1e-9) & (df <= NB_OUTER + 1e-9)
    if local_max:
        p = float(np.max(spectrum[df <= LOCAL_MAX + 1e-9]))
    else:
        p = float(spectrum[int(np.argmin(df))])
    noise = float(np.mean(spectrum[nb]))
    return p, noise, float(10.0 * np.log10(p / noise)) if p > 0 and noise > 0 else float("nan")


def phase_windows(timeline: pd.DataFrame, session_id: str) -> dict[str, tuple[float, float]]:
    """Analysis window (Unix seconds) of each phase: the reconstructed phase minus the trims."""
    rows = timeline[timeline.session_id == session_id]
    out = {}
    for key, (name, trim_a, trim_b) in PHASES.items():
        r = rows[rows.phase_name == name]
        if r.empty:
            continue
        a = pd.Timestamp(r.start_time_local.iloc[0]).timestamp() + trim_a
        b = pd.Timestamp(r.end_time_local.iloc[0]).timestamp() - trim_b
        if b > a:
            out[key] = (a, b)
    return out


def read_eeg(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    stamps = pd.to_datetime(df["Timestamp"], utc=True, format="ISO8601")
    df["t"] = (stamps - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()   # unit-safe (pandas >= 3 uses us)
    return df.sort_values("t", kind="stable")


def analyse_session(eeg: pd.DataFrame, windows: dict, inventory_only: bool):
    rows, spectra = [], {}
    for phase, (a, b) in windows.items():
        part = eeg[(eeg.t >= a) & (eeg.t < b)]
        for ch in CHANNELS:
            ok = part[ch].notna().to_numpy()
            segs, tried = clean_segments(part.t.to_numpy()[ok], part[ch].to_numpy(dtype=float)[ok])
            row = {"phase": phase, "channel": ch, "window_sec": round(b - a, 1),
                   "segments_tried": tried, "segments_clean": len(segs),
                   "valid": len(segs) >= MIN_CLEAN_SEGMENTS}
            if row["valid"] and not inventory_only:
                spec = median_spectrum(segs)
                spectra[(phase, ch)] = spec.astype(np.float32)
                for name, f in TARGETS.items():
                    p, noise, s = snr_db(spec, f)
                    row[f"{name}_power"], row[f"{name}_noise"], row[f"{name}_snr_db"] = p, noise, s
                    row[f"{name}_snr_db_localmax"] = snr_db(spec, f, local_max=True)[2]
            rows.append(row)
    return rows, spectra


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--rowdir", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--inventory-only", action="store_true")
    a = p.parse_args()

    index = pd.read_csv(a.dataset / "metadata/session_index.csv")
    timeline = pd.read_csv(a.dataset / "metadata/timeline_master.csv")
    rows, spectra = [], {}
    for s in index.itertuples():
        path = a.dataset / "sessions" / s.session_id / "physiology/eeg.csv"
        if not (s.has_eeg == 1 and path.exists()):
            continue
        r, sp = analyse_session(read_eeg(path), phase_windows(timeline, s.session_id), a.inventory_only)
        for row in r:
            row.update(session_id=s.session_id, participant_id=s.participant_id,
                       light_condition=s.light_condition, time_cluster=s.time_cluster_code)
        rows += r
        spectra.update({(s.session_id, *k): v for k, v in sp.items()})
        print(f"{s.session_id}: {sum(x['valid'] for x in r)}/{len(r)} phase-channel cells valid")

    df = pd.DataFrame(rows)
    front = ["session_id", "participant_id", "light_condition", "time_cluster", "phase", "channel"]
    df = df[front + [c for c in df.columns if c not in front]]
    a.rowdir.mkdir(parents=True, exist_ok=True)
    a.outdir.mkdir(parents=True, exist_ok=True)
    if not a.inventory_only:
        df.to_csv(a.rowdir / "beat_snr_rows.csv", index=False)
        keys = list(spectra)
        np.savez_compressed(a.rowdir / "beat_spectra.npz", freqs=FREQS.astype(np.float32),
                            keys=np.array(["|".join(k) for k in keys]), spectra=np.stack([spectra[k] for k in keys]))
    quality = (df.groupby(["phase", "channel"])
                 .agg(sessions=("session_id", "nunique"), sessions_valid=("valid", "sum"),
                      window_sec_median=("window_sec", "median"),
                      clean_segments_median=("segments_clean", "median"),
                      clean_fraction_median=("segments_clean", lambda s: float(np.median(
                          s / df.loc[s.index, "segments_tried"].clip(lower=1)))))
                 .reset_index())
    quality.to_csv(a.outdir / "data_quality.csv", index=False)
    print(quality.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
