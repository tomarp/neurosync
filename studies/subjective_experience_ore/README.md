# Subjective task experience and acoustic appraisal

**Paper:** *NEUROSYNC: Subjective task experience and acoustic appraisal during
auditory stimulation under chromatic ambient lighting*, Open Research Europe
(Brief Report). Ready for submission (version of 2026-12-03).

**What it reports:** within-participant comparison of the post-task survey
after block 1 (verbal-semantic task, 10 Hz) and block 2 (visuospatial task,
40 Hz): engagement, focus, alertness during the last task, difficulty of the
last task, overall relaxation/alertness, room acoustics and acoustic
satisfaction, plus how many participants found the room noisy, were
dissatisfied, or preferred quieter conditions, and whether the same
participants did so at both checkpoints. The first descriptive results were
presented at the AIA conference (`../preliminary_findings_aia/`); this study
reanalyses the participant-level responses.

## Chain: dataset → processing → analyses → results

```text
data/dataset/sessions/*/surveys/  and  timing metadata
   │  shared processing (code/): session_metadata, protocol_timeline, surveys
   ▼
data/processed/surveys/matrices/survey_item_long.csv
data/processed/protocol_timeline/matrices/timeline_summary_matrix.csv
   │
   ├─ code/block_comparison.py       ─► results/block_summary.csv              mean, SD, median, 95% CI per item and block
   │                                     results/paired_differences.csv        block 2 − block 1: mean, 95% CI, d_z, Wilcoxon p (raw and Holm)
   │                                     results/acoustic_counts.csv           noisy, dissatisfied, prefers quieter, per block
   │                                     results/quieter_preference_transitions.csv
   │                                     results/cohort_summary.csv            cohort composition (counts)
   │                                     results/session_intervals.csv         observed intervals between survey submissions
   ├─ code/verify_against_dataset.py ─► results/aggregates_from_dataset.csv
   │                                     results/reported_vs_dataset_verification.csv
   ├─ code/generate_protocol.py      ─► figures/figure1.{png,pdf}              study design and session sequence
   └─ code/generate_figure.py        ─► figures/figure2.{png,pdf}              outcomes by block (from results/)
```

Run everything with `python studies/subjective_experience_ore/run_analysis.py`
(add `--from-processed` to start from the existing `data/processed/`, or
`--step <name>` for a single step).

## Main results (n = 40, paired)

| Outcome (scale) | Block 1 | Block 2 | Difference (95% CI) |
|---|---|---|---|
| Engagement (1–9) | 3.95 | 5.13 | 1.18 (0.51 to 1.84) |
| Focus (1–7) | 3.63 | 4.75 | 1.13 (0.61 to 1.64) |
| Alertness during the last task (1–9) | 3.53 | 4.25 | 0.73 (0.19 to 1.26) |
| Difficulty of the last task (1–9) | 3.55 | 4.18 | 0.63 (−0.00 to 1.25) |
| Overall relaxation/alertness (1–9) | 3.93 | 4.38 | 0.45 (−0.19 to 1.09) |
| Room acoustics (1 very noisy – 5 very quiet) | 2.80 | 2.75 | −0.05 (−0.28 to 0.18) |
| Acoustic satisfaction (1–5) | 2.83 | 2.60 | −0.23 (−0.51 to 0.06) |

25 and 26 of 40 participants preferred quieter conditions after blocks 1 and
2; 22 of them did so after both blocks.

## Check of the conference values

`results/reported_aggregates.csv` holds the 18 values of the AIA conference
paper. `verify_against_dataset.py` reproduces all 18 from the dataset. The
values the conference paper labelled "overall relaxation/alertness"
(3.52 / 4.25) are those of the item *alertness during the last task*; the
paper also described the task-state items as 1–7 scales. The ORE report uses
the deployed item labels and scales, listed in
`results/survey_dictionary_crosscheck.csv` (compiled by hand from the deployed
questionnaire; see `docs/instruments/`).

## Contents

| Folder | Files |
|---|---|
| `code/` | the scripts above; `requirements.txt` (versions used) |
| `results/` | aggregate tables listed above (CC BY 4.0) |
| `figures/` | Figure 1 and Figure 2 of the paper |

## Not published (working copy only)

| Folder | Contents |
|---|---|
| `manuscript/submission_ready_2026-12-03/` | Manuscript (DOCX, PDF), figures, cover letter, submission metadata: the version to submit |
| `manuscript/submission_package_prepared_2026-12-01/` | Earlier draft based on the conference aggregates (superseded) |
