# Subjective task experience and acoustic appraisal

**Paper:** *NEUROSYNC: Subjective task experience and acoustic appraisal during
auditory stimulation under chromatic ambient lighting*, Open Research Europe
(Brief Report). Submission package prepared on 2026-12-01; not yet submitted.

**What it reports:** survey means for engagement, focus, task difficulty,
relaxation/alertness and room acoustics after each task block, plus counts of
noise-related responses. The values were first reported in the AIA conference
paper (`../preliminary_findings_aia/`).

## Chain: dataset → processing → analyses → results

```text
data/dataset/sessions/*/surveys/
   │  shared processing (code/): session_metadata, protocol_timeline, surveys
   ▼
data/processed/surveys/matrices/survey_item_long.csv
   │  code/verify_against_dataset.py  ─► results/aggregates_from_dataset.csv
   │                                     results/reported_vs_dataset_verification.csv
   │
results/reported_aggregates.csv   (the values as reported in the paper)
   │  code/analyze_aggregates.py      ─► results/derived_changes.csv, results/preference_bounds.csv
   │  code/generate_figure.py         ─► figures/figure2.{png,pdf}
   │  code/generate_protocol.py       ─► figures/figure1.{png,pdf}
   └─ code/test_aggregates.py         (unit tests)
```

Run everything with `python studies/subjective_experience_ore/run_analysis.py`.

## Check of the reported values against the dataset

`results/reported_vs_dataset_verification.csv` recomputes each of the 9 reported
outcomes for both blocks (18 values) from the dataset. Block 1 is the survey
after task 1 and block 2 the survey after task 2.

- **16 of 18 values are reproduced exactly:**
  - engagement (3.95 / 5.12), focus (3.62 / 4.75) and task difficulty
    (3.55 / 4.17);
  - room acoustics (2.80 / 2.75) and acoustic satisfaction (2.83 / 2.60);
  - noisy or very noisy (20 / 20), dissatisfied (17 / 20) and prefer quieter
    (25 / 26).
- **"Overall relaxation/alertness" (3.52 / 4.25) does not match that item.**
  The *Overall relaxation / alertness* item gives 3.925 / 4.375 in the dataset.
  The reported values are exactly those of a different item, *Alertness during
  last task* (3.525 / 4.250). The package records that the corresponding author
  confirmed the "overall" item, so this should be resolved before submission:
  either relabel the outcome as alertness during the last task, or report
  the overall item's means, 3.925 / 4.375.

The derived quantities, figures and tests use the values as reported, so they
are unaffected until that decision is made.

## Contents

| Folder | Files |
|---|---|
| `code/` | the scripts above; `requirements.txt` (originally tested with Python 3.13.5, Matplotlib 3.10.8, NumPy 2.3.5) |
| `results/` | reported aggregates (input), dataset recomputation and verification, derived changes, preference bounds, survey item cross-check |
| `figures/` | Figure 1 (protocol schematic) and Figure 2 (reported means and counts) |

The blank survey instruments are in `docs/instruments/`. The ORE package names
them `survey_base.md` and `survey_task.md`.

The preference bounds (both 11–25, changed binary endorsement 1–29) are
identification bounds conditional on complete pairing, not confidence
intervals.

## Not published (working copy only)

| Folder | Contents |
|---|---|
| `manuscript/submission_package_prepared_2026-12-01/` | Manuscript (DOCX/PDF), figures, cover letter, the release payload this folder was built from, submission guide (`00_START_HERE.md`, with the remaining pre-submission checks) |
