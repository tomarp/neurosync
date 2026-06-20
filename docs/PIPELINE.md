# Computational pipeline

The pipeline is organized by data maturity. Dataset files are hosted separately
on Zenodo and remain outside this code repository. Stage names, defaults, and
quality-control decisions reflect the NEUROSYNC protocol and the current paper.
See `STUDY_EXTENSIONS.md` for how future analyses should relate to this release.

| Stage | Public implementation | Main output |
|---|---|---|
| Raw-file discovery | `pipeline/00_discover_raw_data.py` | Stream inventory and missing-file checks |
| Session metadata | `pipeline/01_run_metadata.py` | Session metadata and QC matrices |
| Protocol reconstruction | `pipeline/02_run_timeline.py` | Session-by-phase timeline |
| Survey processing | `pipeline/03_run_surveys.py` | Numeric survey summaries and QC |
| Wearable processing | `pipeline/04_run_empatica.py` | Minute- and phase-level wearable features |
| EEG processing | `pipeline/05_run_eeg.py` | Epoch QC and phase-level spectral summaries |
| Video alignment | `pipeline/06a_run_video_qc.py` | Timecode, sampling, and coverage QC |
| Observable behavior | `pipeline/06b_run_video_behavior.py` | Face/hand/pose visibility and kinematic summaries |
| Multimodal integration | `pipeline/09_run_multimodal_integration.py` | Session-by-phase multimodal matrix |
| Matrix validation | `pipeline/10_validate_integrated_outputs.py` | Inclusion and consistency checks |
| Statistical summaries | `pipeline/11_run_research_analysis.py` | Phase, condition, baseline, cross-modal, and QC tables |
| PBC analysis | `analysis/run_pbc_analysis.py` | Residualized associations and cluster-bootstrap intervals |
| Design sensitivity | `analysis/run_design_sensitivity.py` | Phase/condition incremental R2, AIC, and cluster-bootstrap stability |
| Figure construction | `pipeline/12_build_manuscript_research_figures.py` | SVG research figures from aggregate tables |

## PBC estimand

For each eligible physiology feature and observable-behavior feature, both
streams are standardized and separately residualized using:

```text
z(feature) ~ categorical protocol phase + nominal chromatic condition
```

Pearson correlation is then calculated between the fitted residual streams.
Confidence intervals use session-block resampling of the fitted residuals. The
intervals are conditional on the fitted residualization model because that
model is not refitted within each bootstrap sample.

Eligibility requires at least 30 pairwise-complete session-by-phase rows and at
least eight sessions. Pairwise missingness therefore explains why individual
analyses can contain fewer rows than the 208-row strict multimodal matrix.

Ordinary p-values and within-family Benjamini--Hochberg values are exploratory
screening fields. The manuscript emphasizes effect sizes, session counts,
session-cluster bootstrap intervals, and repeated-measures sensitivity checks.
