#!/usr/bin/env python3
"""Check the pipeline on synthetic EEG with a known answer, before it is run on participant data.

Twenty synthetic sessions have pink background noise, a broad alpha rhythm that is stronger during the
verbal block, irregular Muse-like timestamps, short gaps and artefact bursts. Two scenarios:

  effect  a weak 40 Hz line during block 2 only, no 10 Hz line. Expected: H1 supported, H2 not supported
          (despite the stronger alpha in block 1), controls and carrier aliases unremarkable, 40 Hz ranked
          first in the frequency-null check.
  null    no line at all. Expected: neither hypothesis supported (no false positive).

Run: python studies/beat_entrainment_psyp/code/test_synthetic.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(20261204)
FS_TRUE = 251.0          # irregular, slightly below the nominal 256 Hz, as in the Muse files
LINE_UV = 0.35           # 40 Hz line amplitude during block 2 (background RMS about 10 uV)


def pink(n: int) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / FS_TRUE)
    spec = (RNG.normal(size=len(f)) + 1j * RNG.normal(size=len(f))) / np.sqrt(np.maximum(f, 0.5))
    x = np.fft.irfft(spec, n)
    return 10 * x / x.std()


def alpha(t: np.ndarray, gain: float) -> np.ndarray:
    iaf = 9.5 + RNG.uniform(-0.8, 0.8)
    out = np.zeros_like(t)
    for f in iaf + np.linspace(-1, 1, 9):                       # broad peak, about 2 Hz wide
        out += np.sin(2 * np.pi * f * t + RNG.uniform(0, 2 * np.pi))
    return gain * 2.0 * out / 3.0


def session(start: pd.Timestamp, phases: list[tuple[str, float]], line_uv: float) -> tuple[pd.DataFrame, list[dict]]:
    t_all, x_all, rows, t0 = [], [], [], 0.0
    for name, minutes in phases:
        n = int(minutes * 60 * FS_TRUE)
        t = t0 + np.cumsum(RNG.uniform(0.7, 1.3, n)) / FS_TRUE  # jittered sample times
        x = np.vstack([pink(n) + alpha(t, 1.6 if "task1" in name else 1.0) for _ in range(4)]).T
        if "task2" in name:
            x += line_uv * np.sin(2 * np.pi * 40.0 * t)[:, None]
        burst = RNG.integers(0, n - 300)
        x[burst:burst + 250] += 900.0                            # artefact: rejected by the amplitude rule
        keep = np.ones(n, bool)
        gap = RNG.integers(0, n - 200)
        keep[gap:gap + 40] = False                                # 0.16 s gap: starts a new contiguous run
        t_all.append(t[keep]); x_all.append(x[keep])
        rows.append({"phase_name": name, "start_time_local": (start + pd.Timedelta(seconds=t0)).isoformat(),
                     "end_time_local": (start + pd.Timedelta(seconds=t0 + minutes * 60)).isoformat()})
        t0 += minutes * 60
    t, x = np.concatenate(t_all), np.vstack(x_all)
    stamps = (start + pd.to_timedelta(t, unit="s")).strftime("%Y-%m-%dT%H:%M:%S.%f+01:00")
    eeg = pd.DataFrame({"Timestamp": stamps, "TP9": x[:, 0], "AF7": x[:, 1], "AF8": x[:, 2], "TP10": x[:, 3]})
    return eeg, rows


def build(root: Path, n_sessions: int = 20, line_uv: float = LINE_UV) -> None:
    phases = [("eyes_open_resting_baseline", 4.7), ("task1_verbal_semantic_10hz", 10.4),
              ("post_task1_survey_response", 3.7), ("task2_visuospatial_40hz", 10.5)]
    index, timeline = [], []
    for i in range(n_sessions):
        sid = f"S{i + 1:02d}_{'red' if i % 2 else 'blue'}_t{i % 4 + 1}"
        start = pd.Timestamp("2030-01-01 09:00:00") + pd.Timedelta(hours=i)
        eeg, rows = session(start, phases, line_uv)
        d = root / "sessions" / sid / "physiology"
        d.mkdir(parents=True)
        eeg.to_csv(d / "eeg.csv", index=False)
        index.append({"session_id": sid, "participant_id": sid[:3], "light_condition": sid.split("_")[1],
                      "time_cluster_code": sid[-2:], "has_eeg": 1})
        timeline += [{"session_id": sid, **r} for r in rows]
    (root / "metadata").mkdir()
    pd.DataFrame(index).to_csv(root / "metadata/session_index.csv", index=False)
    tl = pd.DataFrame(timeline)
    tl["start_time_local"] = tl.start_time_local + "+01:00"
    tl["end_time_local"] = tl.end_time_local + "+01:00"
    tl.to_csv(root / "metadata/timeline_master.csv", index=False)


def run_scenario(name: str, line_uv: float) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build(root / "dataset", line_uv=line_uv)

        def run(*args):
            r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(r.stderr)

        run(HERE / "beat_spectra.py", "--dataset", root / "dataset", "--rowdir", root / "rows", "--outdir", root / "out")
        run(HERE / "beat_statistics.py", "--rowdir", root / "rows", "--outdir", root / "out")
        primary = pd.read_csv(root / "out/primary_tests.csv").set_index("hypothesis")
        secondary = pd.read_csv(root / "out/secondary_tests.csv").set_index("test")
        null = pd.read_csv(root / "out/frequency_null.csv").set_index("hypothesis")
        artefact = pd.read_csv(root / "out/artefact_check.csv")
        quality = pd.read_csv(root / "out/data_quality.csv")

        checks = {
            "all phase-channel cells valid": bool((quality.sessions_valid == quality.sessions).all()),
            "H2 (10 Hz) not supported": not bool(primary.loc["H2_10Hz", "supported"]),
            "H2 tested for equivalence": "tost_p" in primary.columns and not np.isnan(primary.loc["H2_10Hz", "tost_p"]),
            "37 Hz control unremarkable": bool(secondary.loc["control37_block2_vs_block1", "p"] > 0.01),
            "no carrier pickup flagged": not bool(artefact.pickup_flag.any()),
        }
        if line_uv > 0:
            checks["H1 (40 Hz) supported"] = bool(primary.loc["H1_40Hz", "supported"])
            checks["40 Hz ranks first in the frequency-null check"] = bool(
                null.loc["H1_40Hz", "fraction_of_bins_at_or_above_target"] == 0.0)
        else:
            checks["H1 (40 Hz) not supported"] = not bool(primary.loc["H1_40Hz", "supported"])
        print(f"== scenario: {name} (40 Hz line {line_uv} uV)")
        print(primary[["n", "mean_diff_db", "dz", "p_holm", "supported"]].to_string())
        for label, ok in checks.items():
            print(f"{'PASS' if ok else 'FAIL'}  {label}")
        return all(checks.values())


def main() -> int:
    results = [run_scenario("effect", LINE_UV), run_scenario("null", 0.0)]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
