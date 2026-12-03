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
| AIA conference values | Each of the 18 reported survey aggregates recomputed from the dataset (in the ORE study) | All 18 reproduced; the two labelled "overall relaxation/alertness" are the item *alertness during the last task* (see the ORE study README) |
| JBE methods paper | Completeness table recomputed from the dataset | Every row matches the manuscript; the three figures are byte-identical to those submitted |
| AIA conference paper | Post-task survey summary computed from the dataset | Recorded in `studies/preliminary_findings_aia/results/` |
| Published files | `tests/validate_public_release.py` (runs on every pull request) | No participant-level data; manifest valid |

## Single sources

- **Code.** Each analysis has one implementation. The standalone
  reimplementations of the PBC and design-sensitivity analyses that existed
  earlier reproduced the pipeline to within 1e-9 and were removed.
- **Results.** Published results are the outputs themselves
  (`studies/*/results/`), not copies.
- **Figures.** Manuscript figures are in `studies/<study>/figures/final/`.
  They are the code-generated figures finished by hand, plus hand-drawn
  schematics.

## Known limitations and corrections

1. The script that assembled `data/dataset` from the raw stages was not
   preserved. Its result is fully verified (see above), but it cannot be
   rebuilt automatically.
2. The exact file list of the Zenodo deposit is not stored in this project
   (see `data/README.md`).
3. The AIA conference paper labelled the item *alertness during the last
   task* (3.52 / 4.25) as "overall relaxation/alertness" and described the
   task-state items as 1–7 scales. The ORE brief report uses the deployed
   item labels and scales; see `studies/subjective_experience_ore/`.
4. The submitted JBE manuscript cites the platform as v1.1.0 with DOI
   10.5281/zenodo.19356074. That DOI archives v1.0.0, which has the same
   procedure and timings (v1.1.0 only removed release documents). The
   citation will be corrected at revision.
5. The repository was renamed from `tomarp/neurosync` to
   `tomarp/neurosync-project` in December 2026. The submitted BAE and JBE
   manuscripts cite the old address, which GitHub redirects to the new one;
   the citations will be updated at revision.
6. The platform version used during data collection is preserved in the
   public repository `tomarp/auditory_stimulation`; see the platform's
   `docs/version-history.md`.
