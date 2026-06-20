# NEUROSYNC

NEUROSYNC is a multimodal human-building study of auditory stimulation under
chromatic ambient lighting. The study combines protocol-controlled exposure
with survey, wearable physiology, EEG, video, and environmental measurements
to investigate human responses in indoor environments.

This repository is the public computational and research-output repository for
the NEUROSYNC study. Its initial release contains the analysis pipeline,
aggregate results, and figures developed for the first paper arising from the
study. It is not limited to that paper: the repository is intended to support
future NEUROSYNC research questions, analysis extensions, validation work, and
public aggregate releases while preserving a traceable connection to the same
study protocol and dataset.

## Study resources

- **Study protocol:** [NEUROSYNC: Multimodal auditory stimulation under
  chromatic ambient lighting](https://doi.org/10.17504/protocols.io.rm7vz4e52lx1/v1)
  on protocols.io.
- **Study dataset:** [NEUROSYNC on Zenodo](https://doi.org/10.5281/zenodo.20733804).
- **Experimental platform:** [NEUROSYNC Platform Repository](https://github.com/tomarp/neurosync-platform).

The protocol is the authoritative description of the experimental design. The
Zenodo record is the authoritative source for dataset files, access conditions,
licensing, and version information. This code repository does not duplicate
the dataset.

## Scope of this repository

The current code covers:

1. raw-session inventory and stream-availability checks;
2. session metadata validation and protocol-phase reconstruction;
3. survey, wearable, EEG, and video processing and quality control;
4. QC-aware multimodal integration at session and phase levels;
5. descriptive, contrast, sensitivity, and cross-modal analyses; and
6. generation of aggregate tables and publication-ready SVG figures.

Most pipeline decisions reflect the NEUROSYNC protocol, its devices, its data
organization, and the requirements of the current paper. The code should not be
presented as a general-purpose multimodal framework. Future additions should
remain explicitly connected to a NEUROSYNC study question or methodological
extension and should document any changed assumptions.

See [the computational pipeline](docs/PIPELINE.md) for the stage-by-stage
workflow and [future study extensions](docs/STUDY_EXTENSIONS.md) for the
repository's intended longer-term scope.

## Repository layout

| Path | Purpose |
|---|---|
| `pipeline/` | NEUROSYNC preprocessing, QC, integration, analysis, and figure scripts |
| `analysis/` | Standalone analyses developed for the current paper |
| `results/` | Aggregate outputs from the current analysis release |
| `figures/` | Editable SVG figures and their inventory |
| `docs/` | Pipeline, dataset access, study-extension, and provenance documentation |
| `tests/` | Public-release integrity and disclosure validation |

## Current paper release

The initial repository release supports the manuscript:

> *Residualized Physiology--Behavior Convergence for Interpreting Multimodal
> Occupant-Response Inference in Controlled Indoor Environment*

The analytical unit is a session-by-phase observation. The designated
movement--hand-tracking pair is a cross-sensor kinematic positive control;
other physiological associations are exploratory. The released tables and
figures support inspection of this analysis and its provenance, but they do not
support causal, clinical, diagnostic, emotion-recognition, stress-detection,
or attention-detection claims.

The paper is one use of the NEUROSYNC study. Future analyses may address other
questions using the protocol and dataset without being part of this paper's
specific findings. Figure-to-table mappings for the current release are listed
in [Figure provenance](docs/FIGURE_PROVENANCE.md).

## Environment and release validation

Python 3.10 or newer is recommended.

```bash
cd neurosync-public-repo
python -m venv .venv
```

Activate the environment, then install and validate:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python tests/validate_public_release.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`; on macOS or
Linux, use `source .venv/bin/activate`. Video timecode OCR additionally requires
a system installation of Tesseract. It is not needed to inspect aggregate CSV
files or SVG figures.

## Reproducing or extending an analysis

Obtain the dataset from the [Zenodo record](https://doi.org/10.5281/zenodo.20733804)
and follow the record's access and licensing terms. Keep downloaded or derived
row-level data outside version control. The numbered scripts expose their
supported arguments through `--help`:

```bash
python pipeline/00_discover_raw_data.py --help
python pipeline/09_run_multimodal_integration.py --help
```

With a compatible session-by-phase matrix, the current paper's residualized
physiology--behavior convergence analysis can be run with:

```bash
python analysis/run_pbc_analysis.py \
  --input /path/to/analysis_matrix.csv \
  --output generated \
  --bootstrap-iters 1000 \
  --seed 2026
```

The design-sensitivity analysis can be run with:

```bash
python analysis/run_design_sensitivity.py \
  --input /path/to/analysis_matrix.csv \
  --feature-list results/dominance_ols_aic_r2_table.csv \
  --output generated/results \
  --bootstrap-iters 1000 \
  --seed 2026
```

The matrix must contain `session_id`, `light_condition`, `phase_order`, the
required inclusion fields, relevant wearable or EEG features, and
`video_behavior_*` features. Consult the protocol and pipeline documentation
before interpreting or changing these fields.

## Integrity, privacy, and provenance

`MANIFEST.sha256` records checksums for the portable public release. Run the
validator after any public-package change:

```bash
python tests/validate_public_release.py
```

The validator checks manifest coverage and rejects common raw-data formats,
row-level headers, credentials, direct contact information, and local absolute
paths. This repository intentionally contains aggregate outputs only; see
[Dataset access and privacy](docs/DATA_ACCESS.md).

## Contributing

Issues and pull requests may cover corrections to the current release or new
work that advances the broader NEUROSYNC study. Read
[CONTRIBUTING.md](CONTRIBUTING.md) and follow the
[Code of Conduct](CODE_OF_CONDUCT.md). Report suspected vulnerabilities or
privacy disclosures through the private process in [SECURITY.md](SECURITY.md),
not a public issue.

## Citation and licenses

Use the protocol citation for the experimental design, the Zenodo citation for
the dataset, and `CITATION.cff` for this repository release. Cite the associated
paper when reusing its findings, tables, or figures.

Source code and documentation are licensed under the [MIT License](LICENSE).
Files under `results/` and `figures/` are available under
[CC BY 4.0](LICENSE-OUTPUTS.md). Dataset licensing is specified separately in
the Zenodo record.
