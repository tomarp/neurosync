# Residualized physiology–behavior convergence (PBC)

**Paper:** *Residualized Physiology–Behavior Convergence for Interpreting
Multimodal Occupant-Response Inference in Controlled Indoor Experiments*,
Building and Environment, manuscript BAE-D-26-05580. Under review (revision 2,
October 2026).

**Question:** Which associations between physiology (EEG, wearable) and
camera-observed behavior remain after removing the mean structure due to
protocol phase and lighting condition? The analytical unit is one session ×
protocol phase.

## Chain: dataset → processing → analyses → results

```text
data/dataset/sessions               (40 sessions: physiology, EEG, surveys, video)
        │  shared processing (code/): raw_inventory, session_metadata, protocol_timeline, surveys,
        │  wearable, eeg, video_timecode, video_behavior, multimodal, multimodal_checks
        ▼
data/processed/multimodal/
        │
        ▼  code/analysis_matrix.py
data/research_curated_analysis_matrix.csv         208 strict rows × 36 sessions (not published)
        │
        ├─► code/context.py               ─► results/context/
        ├─► code/pbc.py                   ─► results/pbc/                    ← primary result
        ├─► code/robustness_revision2.py  ─► results/robustness_revision2/
        ├─► code/figures.py               ─► figures/generated/  ─(hand-finished)─► figures/final/
        └─► code/summary.py               ─► results/summary/
        (code/analysis_matrix.py also writes results/analysis_matrix/ and results/screening/)
```

- `python studies/pbc_bae/run_analysis.py` runs the whole chain.
- `--from-processed` starts from the existing `data/processed/`.
- `--step <name>` runs a single analysis.

Video processing needs Tesseract and the MediaPipe model, and takes several
hours. The Zenodo dataset has no video, so it reproduces the physiology and
survey parts of the chain but not the camera-based behavior features this
paper relies on.

## What each analysis produces

| Analysis (`--step`) | Results folder | Used in the manuscript for |
|---|---|---|
| `analysis_matrix` | `results/analysis_matrix/` | Evidence base: 40 sessions → 320 phases → 240 core → 208 strict rows (Fig. 1) |
| | `results/screening/` | Secondary screening: protocol-stage, baseline-relative, condition and repeated-measures analyses (Figs 2–5, S1–S3) |
| `context` | `results/context/` | Evidence hierarchy, lighting metrology, environmental reporting, condition balance, design-dominance models |
| `pbc` | `results/pbc/` | **Primary result:** 140 residualized pairs, for example movement–hand tracking r = 0.54 |
| `robustness_revision2` | `results/robustness_revision2/` | Revision 2: full-pipeline bootstrap CI [0.41, 0.65], time-of-day and within-session sensitivity, session fixed effects, leave-one-session-out, session-block permutation |
| `figures` | `figures/generated/` | Figures as drawn by the code |
| `summary` | `results/summary/` | Results narrative, figure captions, claims-and-evidence and supplementary tables |

## Figures

| Manuscript figure | File in `figures/final/` | Made by |
|---|---|---|
| Figs 1–5 | `main/fig_01` … `fig_05` | `code/figures.py`, then labels finished in Inkscape |
| Figs S1–S3 | `supplementary/fig_s01` … `fig_s03` | `code/figures.py`, then finished in Inkscape |
| Protocol workflow | `main/fig_protocol_experimental_workflow.svg` | Drawn by hand |
| Temporal strata balance | `main/fig_temporal_strata_balance.svg` | Drawn by hand |
| NEXT.ROOM privacy context | `main/fig_nextroom_privacy_context.svg` | Photo composite |

Fig. 5 shows the within-session-centered repeated-measures screening
(`results/screening/research_multimodal_repeated_measures_correlations.csv`),
not the residualized PBC estimates, which appear in the manuscript's tables.
Rerunning `--step figures` rewrites `generated/` but never touches `final/`.

## Reproducibility

The following was verified on 2026-12-03; details are in
`docs/rerun_verification_2026-12-03.md`.

- **Inputs.** The curated matrix (SHA-256 `00190132376e…`) and the robustness
  script (`8592d5ab5b36…`) match the checksums in the revision's traceability
  record. The script was submitted under the name
  `26_run_revision_pbc_robustness.py` and is identical to
  `code/robustness_revision2.py`.
- **Rerun.** Rerunning all analyses reproduces the curated matrix
  byte-for-byte, and the PBC and robustness results to within 5e-15. All 465
  decimal values in the revision-2 manuscript trace to the regenerated tables.
- **Library-version differences.** These change no reported number:
  - SciPy ≥ 1.18 returns NaN for 6 Mann–Whitney tests with constant groups,
    so FDR values in `results/screening/` can shift by at most 0.023 and no
    test changes significance.
  - `results/context/dominance_gee_sensitivity_table.csv` is filled only when
    statsmodels is installed. The manuscript does not use it.
- **Regenerated context tables.** `results/context/` was rerun with the
  current code on 2026-12-03. Its numbers are identical to the run used for
  the manuscript. Only wording and file paths in text columns changed, and the
  exact collection dates were replaced by the window length (20 days). All
  other folders are the outputs of the manuscript run.

## Not published (working copy only)

- `data/research_curated_analysis_matrix.csv` holds derived, camera-based
  participant data.
- `manuscript/` holds every version of the paper:

| Folder | Contents |
|---|---|
| `draft_v0_2026-05-15/` | First LaTeX draft |
| `draft_v1_supervisor_review_2026-06-17/` | Draft with supervisor comments and responses |
| `draft_v2_2026-06-17/` | Revised draft |
| `submission_1_2026-06-17/` | First submission |
| `revision_1_2026-07-13/` | Revision 1, with the editor's comments |
| `revision_2_package_2026-09-24/` | First revision-2 package (superseded) |
| `revision_2_final_2026-10-13/` | **Current**: revision 2, with the response to reviewers and the robustness supplement |
