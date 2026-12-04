# EEG response at the binaural-beat frequencies (pre-registered)

**Paper (planned):** *Do binaural beats entrain the EEG during cognitive work? A frequency-tagged
analysis of 10 Hz and 40 Hz background audio in a controlled indoor experiment.* Target journal:
Psychophysiology (provisional). Status: **analysis plan written, to be registered on Zenodo; outcome
not yet computed.**

**Question:** Did the participants' EEG respond at the beat frequency, 10 Hz during block 1 and
40 Hz during block 2? The outcome is the signal-to-noise ratio (SNR) at the beat frequency, power at
the exact frequency relative to neighbouring frequencies, which isolates a frequency-specific
response from the broadband differences between tasks. The analytical unit is one participant ×
protocol phase.

The full plan, with hypotheses, windows, pre-processing, tests, sample size and interpretation rules,
is in [`preregistration.md`](preregistration.md).

## Chain: dataset → analyses → results

```text
data/dataset/sessions/*/physiology/eeg.csv      raw Muse EEG (TP9, AF7, AF8, TP10)
data/dataset/metadata/timeline_master.csv       reconstructed protocol phases
data/dataset/metadata/session_index.csv         sessions with EEG
   │
   ├─ code/beat_spectra.py --inventory-only  ─► results/data_quality.csv        clean segments per phase and channel
   │
   ├─ code/beat_spectra.py                   ─► data/beat_snr_rows.csv          SNR per session, phase, channel (not published)
   │                                            data/beat_spectra.npz           median spectra (not published)
   │
   └─ code/beat_statistics.py                ─► results/primary_tests.csv       H1 (40 Hz), H2 (10 Hz), Holm, TOST
                                                results/secondary_tests.csv     vs baseline, frontal, local maximum, controls
                                                results/robustness_models.csv   mixed models
                                                results/frequency_null.csv      specificity to the beat frequency
                                                results/artefact_check.csv      carrier pickup indicator
                                                results/moderators.csv          lighting, individual alpha peak (exploratory)
                                                results/snr_summary.csv         SNR by phase, channel and frequency
```

No shared processing step is needed: the study reads the curated dataset directly.

| Command | Effect |
|---|---|
| `python studies/beat_entrainment_psyp/run_analysis.py --list` | Show the steps |
| `python studies/beat_entrainment_psyp/run_analysis.py --step data_quality` | Data-quality inventory only (no spectra) |
| `python studies/beat_entrainment_psyp/run_analysis.py` | Full analysis (**only after registration**) |
| `python studies/beat_entrainment_psyp/code/test_synthetic.py` | Pipeline check on synthetic EEG with a known answer |

## Status

| Step | State |
|---|---|
| Stimulus check: beat files are 170/180 Hz (10 Hz) and 134/174 Hz (40 Hz) carriers | Done |
| Data-quality inventory: 38 participants for the primary contrasts | Done (`results/data_quality.csv`) |
| Pipeline verified on synthetic EEG (effect and null scenarios) | Done |
| Pre-registration deposited on Zenodo | **To do (authors)** |
| Spectra, statistics, figures, manuscript | After registration |

## Relationship to the other NEUROSYNC studies

- Uses the EEG, which the AIA and ORE studies do not use, at a resolution (0.1 Hz) no other study
  uses; the Building and Environment study used broadband power per phase.
- Tests a premise of the auditory manipulation shared by all NEUROSYNC papers, which describe the
  audio as binaural-beat stimulation without testing a neural response to it.
- Makes no claim about effects of the beats on cognition or subjective state.

## Not published (working copy only)

- `data/`: participant-level SNR rows and spectra.
- `manuscript/`: drafts, when started.
