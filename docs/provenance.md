# Provenance and consistency

This document describes how each part of the project was checked against the
others. Each study's own trace is in `studies/<study>/README.md`.

## Lineage

```
data/raw/00_source_exports            original EEG, Empatica, survey and light exports
  └─► data/raw/01_arranged_by_participant   (EEG via data/raw/02_eeg_deduplicated)
        └─► data/dataset                curated 40 sessions
              └─► code/run_pipeline.py ──► data/processed/<stream>/
                    └─► studies/<study>/run_analysis.py ──► studies/<study>/{data, results, figures}
                          └─► studies/<study>/manuscript/
```

## Checks (2026-12-03)

| What | How | Result |
|---|---|---|
| Dataset against raw data | `code/prepare_dataset/verify_dataset_against_raw.py` | All files match, apart from 2 documented survey-timestamp corrections (P03, P05) |
| Integrity of raw data and dataset | SHA-256 manifests in `data/provenance/` | Recorded |
| Pipeline reproduces the PBC paper | PBC analyses rerun from the processed data | Curated matrix byte-identical; PBC and robustness results within 5e-15 |
| Manuscript numbers | All 465 decimals in BAE revision 2 searched in the result tables | All found |
| Revision supplement | Checksums of the analysis matrix and robustness script against the revision's traceability record | Match |
| Shared processing | Metadata, timeline, surveys and EEG rerun from the dataset; `multimodal_checks` rerun | Byte-identical, or within 1e-6; 320 phases, 40 sessions, 240 core, 208 strict rows |
| ORE brief report | Each reported aggregate recomputed from the dataset | 16 of 18 values reproduced. "Overall relaxation/alertness" matches the item *alertness during last task* instead (see the study README) |
| JBE methods paper | Completeness table recomputed from the dataset | Every row matches the manuscript; the three figures are byte-identical to those submitted |
| AIA conference paper | Post-task survey summary computed from the dataset | Recorded in `studies/preliminary_findings_aia/results/` |
| Published files | `tests/validate_public_release.py` (runs on every pull request) | No participant-level data; manifest valid |

## Single sources

- **Code.** Each analysis has one implementation. The standalone
  reimplementations of the PBC and design-sensitivity analyses that existed
  earlier reproduced the pipeline to within 1e-9 and were removed. One copy
  is enough.
- **Results.** Published results are the outputs themselves
  (`studies/*/results/`), not copies.
- **Figures.** Manuscript figures are in `studies/<study>/figures/final/`.
  They are the code-generated figures finished by hand, plus hand-drawn
  schematics.

## Open issues

1. The ORE brief report reports "overall relaxation/alertness" as
   3.52 / 4.25, but those are the means of *alertness during last task*. The
   overall item gives 3.925 / 4.375. Resolve this before submission.
2. The script that assembled `data/dataset` from the raw stages was not
   preserved. Its result is fully verified (see above), but it cannot be
   rebuilt automatically.
3. The exact file list of the Zenodo deposit is not stored locally (see
   `data/README.md`).
4. The JBE manuscript cites the platform as v1.1.0 under DOI
   10.5281/zenodo.19356074, but that record is v1.0.0. Archive v1.1.0 on
   Zenodo and update the citation.
5. Two older public repositories hold early platform versions,
   `tomarp/auditory_stimulation` and `tomarp/platform_app1`. Consider
   archiving them.
