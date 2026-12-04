# Pre-registration: EEG response at the binaural-beat frequencies during cognitive work

Pre-registration of a secondary analysis of existing data, following the structure of the OSF
template *Preregistration for secondary data analysis*. Written on 2026-12-04, before any
spectrum of the participants' EEG was computed, and registered by deposit on Zenodo: the Zenodo
record's publication date and DOI fix this document and the analysis code in time.

**Working title:** Do binaural beats entrain the EEG during cognitive work? A frequency-tagged
analysis of 10 Hz and 40 Hz background audio in a controlled indoor experiment.

**Authors:** Puneet Tomar, Anna Laura Pisello (Environmental Applied Physics Lab at CIRIAF,
Department of Engineering, University of Perugia, Italy).

**Analysis code:** `studies/beat_entrainment_psyp/` in https://github.com/tomarp/neurosync-project.
The registered code version is archived in the same Zenodo record (section 9).

---

## 1. Study information

### 1.1 Rationale

In the NEUROSYNC experiment, participants performed two cognitive task blocks with
binaural-beat background audio: 10 Hz during the verbal-semantic block (block 1) and 40 Hz
during the visuospatial block (block 2). A binaural beat is not present in either ear's signal; it
arises in the auditory brainstem from two tones of slightly different frequency, one per ear. Claims
that binaural beats change brain activity rest on the brain responding at the beat frequency
("frequency-following" or entrainment), and the evidence for this is mixed. No NEUROSYNC study has
tested whether the participants' EEG responded at the beat frequencies.

Block 1 and block 2 differ in task, beat frequency and position in the session, so broadband EEG
differences between the blocks cannot be attributed to the audio. A response at the beat frequency
is different: it would appear as a narrow spectral line at exactly 10.00 Hz or 40.00 Hz, whereas
task and time-on-task effects change broad bands. Comparing the power at the beat frequency with the
power at neighbouring frequencies (a signal-to-noise ratio, SNR) therefore isolates a
frequency-specific response. Each beat frequency has a block in which it plays and a comparable
block (same task context, different beat) in which it does not.

### 1.2 Research question

Does binaural-beat background audio at 10 Hz and 40 Hz produce a frequency-specific EEG response at
the beat frequency, measurable with a four-channel consumer EEG headband, while participants perform
cognitive tasks?

### 1.3 Hypotheses (confirmatory)

- **H1 (40 Hz).** The SNR at 40.0 Hz over the temporal channels (TP9, TP10) is higher in block 2,
  when the 40 Hz beat plays, than in block 1, when it does not.
- **H2 (10 Hz).** The SNR at 10.0 Hz over the temporal channels is higher in block 1, when the
  10 Hz beat plays, than in block 2, when it does not.

Both hypotheses are directional. The temporal channels are primary: TP9 and TP10 sit over the
mastoid–temporal region and the headband's reference is at Fpz, so they span the frontocentral-to-
mastoid axis along which auditory steady-state responses are conventionally recorded. The frontal
channels (AF7, AF8) lie close to the reference and are secondary.

---

## 2. Data description

### 2.1 Dataset

NEUROSYNC Multimodal Study Dataset (Non-Video Cohort), Zenodo, DOI 10.5281/zenodo.20733804
(restricted access). Protocol: DOI 10.17504/protocols.io.rm7vz4e52lx1/v1. Forty adult volunteers,
one session each, in the NEXT.ROOM test room at the University of Perugia, under red (n = 20) or blue
(n = 20) ambient lighting. Approved by the University of Perugia Ethical Board (Protocol 11/2024);
all participants gave informed consent.

### 2.2 Session sequence

Entry survey, acclimation (150 s), eyes-open resting baseline (300 s), block 1 (verbal-semantic task,
10 × 60 s items, 10 Hz binaural-beat background audio), post-task survey, block 2 (visuospatial task,
10 × 60 s items, 40 Hz binaural-beat background audio), post-task survey. The acclimation and
baseline had no audio. Audio was played through wireless earbuds.

### 2.3 Stimulus

Measured from the audio files used in the sessions (spectral peaks of the first 60 s of each channel):

| File | Left carrier | Right carrier | Beat |
|---|---|---|---|
| `10HzBinauralBeats.mp3` | 170.0 Hz | 180.0 Hz | 10.0 Hz |
| `40HzBinauralBeats.mp3` | 134.0 Hz | 174.0 Hz | 40.0 Hz |

Each channel carries one tone (dichotic presentation, no amplitude modulation).

### 2.4 EEG

Muse S headband, channels TP9, AF7, AF8, TP10, effective sampling about 250 Hz (nominal 256 Hz),
time-stamped samples (`sessions/<id>/physiology/eeg.csv`). Phase boundaries are reconstructed from
survey-submission times (`metadata/timeline_master.csv`); the study-period software did not log the
exact start of each block, so boundaries are uncertain by up to about one minute.

### 2.5 Prior knowledge of the data

- The authors collected the data and have published or submitted four analyses of it: survey
  descriptives (AIA conference), dataset architecture and completeness (Journal of Building
  Engineering, submitted), residualized physiology–behaviour associations (Building and Environment,
  under review) and subjective task experience (Open Research Europe, in preparation).
- The Building and Environment screening tables include **broadband** EEG power per phase (delta
  1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz, absolute and relative), and the authors
  have seen these. Broadband averages over 5–15 Hz do not show narrowband power at 10.0 Hz or 40.0 Hz
  relative to adjacent bins.
- **No narrowband spectrum, SNR or beat-frequency measure of the participants' EEG had been computed
  or inspected before this registration.**
- Before registration, and without computing any spectrum, we (a) measured the carrier frequencies
  of the audio files (section 2.3) and (b) counted the clean 10 s EEG segments per session, phase and
  channel to establish the expected sample size (section 5.2, table in `results/data_quality.csv`).
- The analysis pipeline was developed and tested on synthetic EEG only (section 8).

---

## 3. Variables

### 3.1 Analysis windows

| Phase key | Phase in `timeline_master.csv` | Window analysed |
|---|---|---|
| `baseline` | `eyes_open_resting_baseline` | phase start + 30 s to phase end − 30 s |
| `block1` | `task1_verbal_semantic_10hz` | phase start + 90 s to phase end − 60 s |
| `block2` | `task2_visuospatial_40hz` | phase start + 90 s to phase end − 60 s |

The longer trims for the task blocks keep the analysis inside the period in which the audio played,
given the uncertainty of the reconstructed boundaries (the reconstructed task phase includes task
instructions before the first item).

### 3.2 Pre-processing

Per session, phase and channel:

1. Samples with missing values are dropped. The remaining samples are split into contiguous runs at
   any gap longer than 50 ms or any backward time step.
2. Each run is linearly interpolated onto a uniform 256 Hz grid from the recorded timestamps.
3. Runs are cut into 10 s segments (2560 samples) with 5 s overlap.
4. A segment is rejected if any sample exceeds ±500 µV or its standard deviation is below 0.10 µV
   (the thresholds of the shared NEUROSYNC EEG pipeline).
5. Each clean segment is linearly detrended and Hann-windowed; its periodogram is computed with a
   frequency resolution of 0.1 Hz.
6. The spectrum of the cell is the **median** across clean segments (robust to residual artefacts).

A cell (session × phase × channel) is valid if it has at least 20 clean segments (about 105 s of
data).

### 3.3 Outcome: SNR

For a frequency *f*:

SNR(*f*) = 10 · log₁₀ [ P(*f*) / mean P(*f′*) ] dB, over neighbour bins 0.5 ≤ |*f′* − *f*| ≤ 1.5 Hz,

where P(*f*) is the power in the bin at *f*. The primary outcome for a session and phase is the mean
SNR over TP9 and TP10 (or the one valid channel, if only one is valid).

### 3.4 Frequencies

| Role | Frequencies (Hz) |
|---|---|
| Beat (primary) | 10.0, 40.0 |
| Control (no stimulus; same contrasts expected to show nothing) | 13.0, 37.0 |
| Carrier aliases (artefact check, section 6.4) | 86, 76 (block 1 carriers 170, 180 Hz), 122, 82 (block 2 carriers 134, 174 Hz), i.e. 256 − carrier |

---

## 4. Confirmatory analysis

For each hypothesis, the per-participant difference in primary-outcome SNR is computed:

- H1: d₄₀ = SNR₄₀(block 2) − SNR₄₀(block 1)
- H2: d₁₀ = SNR₁₀(block 1) − SNR₁₀(block 2)

Each is tested with a **one-sided paired t-test** (mean difference > 0). The two p-values are
**Holm-adjusted**; a hypothesis is supported if its adjusted p < 0.05. We report the mean
difference in dB, its 95 % CI, Cohen's d_z and a Wilcoxon signed-rank p as a robustness check.

**Equivalence.** If a hypothesis is not supported, two one-sided tests (TOST, α = 0.05) are run
against equivalence bounds of ±0.5 standard deviations of the paired difference (d_z = ±0.5). If
both one-sided tests are significant, we conclude that any response is smaller than the smallest
effect of interest; otherwise the result is inconclusive.

**Smallest effect of interest and sensitivity.** With no prior study measuring beat-frequency SNR
with this headband, the bound is set by sensitivity: with n = 38, a one-sided paired t-test at
α = 0.025 (the Holm worst case) has 80 % power for d_z = 0.47 and 90 % for d_z = 0.54; at α = 0.05,
80 % power for d_z = 0.41. TOST with bounds of d_z = ±0.5 has 83 % power when the true effect is
zero (simulation, 20 000 runs).

---

## 5. Inclusion and sample size

### 5.1 Rules

- Sessions with an EEG record (`has_eeg = 1`) are eligible.
- A session enters a contrast if the primary outcome exists in both phases of the contrast
  (at least one valid temporal channel in each).
- No session is excluded for any reason other than these data-quality rules, and no outlier
  exclusion is applied to SNR values. The robustness of the result to extreme values is shown by
  the Wilcoxon test.

### 5.2 Expected sample

From the data-quality inventory (`results/data_quality.csv`, computed before registration without
spectra): 39 sessions have EEG; 38 have valid cells in block 1 and block 2 on all four channels; 33
to 35 (by channel) have valid baseline cells. The primary contrasts are therefore expected to
include **38 participants**, and baseline contrasts 33–35.

---

## 6. Secondary, robustness and exploratory analyses

Reported in full regardless of outcome. Secondary tests are two-sided and Holm-adjusted within the
secondary family; they do not change the conclusion on H1 and H2.

### 6.1 Secondary

1. Each beat block versus the no-audio baseline (SNR₄₀ block 2 vs baseline; SNR₁₀ block 1 vs
   baseline).
2. The same contrasts on the frontal channels (AF7, AF8).
3. The same contrasts with the SNR taken at the spectral peak within ±0.2 Hz of the target
   (tolerates a small clock mismatch between the audio and EEG devices).
4. The primary contrasts restricted to sessions in which both temporal channels are valid.
5. Control frequencies: SNR₃₇ (block 2 − block 1) and SNR₁₃ (block 1 − block 2), expected null.

### 6.2 Robustness

1. Linear mixed model per hypothesis: SNR ~ beat-on × channel, participant random intercept,
   temporal channels, REML.
2. **Frequency-null check:** the primary contrast (beat block − other block, temporal channels) is
   computed at every 0.1 Hz bin from 5 to 45 Hz. The fraction of bins more than 0.5 Hz away from the
   target whose mean contrast is at least as large as at the target is reported (an empirical
   p-value for the specificity of the effect to the beat frequency), with the 95th percentile of the
   null contrasts.

### 6.3 Exploratory

1. Lighting condition: d₄₀ and d₁₀ compared between red and blue sessions (Welch t-test).
2. Individual alpha peak: Spearman correlation between the distance of each participant's alpha
   peak (7–13 Hz, baseline, temporal channels) from 10 Hz and d₁₀ (a 10 Hz response could be
   confused with alpha when the alpha peak lies near 10 Hz).

### 6.4 Artefact rule

The beat itself is not present in either earbud's signal, but nonlinear electrical coupling between
the earbuds and the headband could create a component at the difference frequency. As an indicator
of electrical pickup, the SNR at the folded carrier frequencies (section 3.4) is computed for the
block in which each carrier plays. **If the mean SNR at any folded carrier frequency exceeds 3 dB in
the block in which that carrier plays, a supported hypothesis for that block is reported as possibly
artefactual**, and this is stated in the abstract.

---

## 7. Interpretation

| Outcome | Conclusion |
|---|---|
| H supported, no artefact flag, frequency-null check places the target in the top 5 % | A frequency-specific EEG response to the beat was detected at that frequency |
| H supported, artefact flag raised | A response at the beat frequency was detected, but electrical pickup cannot be excluded |
| H not supported, TOST equivalent | No response at the beat frequency larger than d_z = 0.5 |
| H not supported, TOST not equivalent | Inconclusive |

Effects at 10 Hz and 40 Hz are interpreted separately: the frequencies differ in task context,
position in the session and expected response size. No conclusion is drawn about effects of the
beats on cognition, performance or subjective state, which this design cannot separate from task
and order.

---

## 8. Code and verification before registration

- `code/beat_spectra.py`: windows, pre-processing, spectra and SNR (sections 3–3.4).
- `code/beat_statistics.py`: all tests in sections 4 and 6.
- `code/test_synthetic.py`: runs both scripts on 20 synthetic sessions with Muse-like irregular
  timestamps, gaps, artefact bursts and a broad alpha rhythm that is stronger in block 1. With a
  0.35 µV, 40 Hz line in block 2 (about 1/30 of the background amplitude), H1 is supported, H2 is
  not, the 37 Hz control is null, no artefact is flagged and 40 Hz ranks first in the frequency-null
  check. Without the line, neither hypothesis is supported.

## 9. Registration record

| Item | Value |
|---|---|
| Registry | Zenodo (time-stamped, versioned deposit with a DOI) |
| Contents of the record | this document (PDF) and the study code as registered (`code/`, `run_analysis.py`, `results/data_quality.csv`), with the repository commit in `REGISTERED_COMMIT.txt` |
| Registration DOI and date | the DOI and publication date of the Zenodo record |

The outcome analysis (steps `spectra` and `statistics`) is run only after the record is published.

## 10. Deviations

Any departure from this plan will be listed in the paper and in the study README, with the reason,
and the pre-registered analysis will be reported alongside the modified one.
