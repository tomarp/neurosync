<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/neurosync-logo-dark.svg">
  <img src="docs/images/neurosync-logo-light.svg" alt="NEUROSYNC: Neurophysiological Synchronization in Multisensory Environments" width="560">
</picture>

# NEUROSYNC project

*Neurophysiological Synchronization in Multisensory Environments*

[![Dataset DOI](https://img.shields.io/badge/dataset-10.5281%2Fzenodo.20733804-1682d4)](https://doi.org/10.5281/zenodo.20733804)
[![Protocol](https://img.shields.io/badge/protocol-protocols.io-4a90d9)](https://doi.org/10.17504/protocols.io.rm7vz4e52lx1/v1)
[![Platform](https://img.shields.io/badge/platform-neurosync.ptomar.com-2fd2ff)](https://neurosync.ptomar.com)
[![License: MIT](https://img.shields.io/badge/code-MIT-22c55e)](LICENSE)

</div>

NEUROSYNC is a multimodal human-building experiment on auditory stimulation
under chromatic ambient lighting. Forty participants each completed one seated
session in the NEXT.ROOM test room at the University of Perugia. Each session
followed a fixed protocol: pre-experiment survey, acclimation, resting
baseline, a verbal-semantic task with 10 Hz binaural beats, a survey, a
visuospatial task with 40 Hz beats, and a final survey. The study recorded
surveys, wearable physiology (Empatica), 4-channel EEG (Muse) and video, under
red or blue light.

This repository holds the study's code, documentation and published results.
**The data are never in it.** The curated dataset (`data/dataset/`) is
deposited on Zenodo (https://doi.org/10.5281/zenodo.20733804, restricted, without
video) and stays local; see [data/README.md](data/README.md).

## How the repository is organized

```text
neurosync-project/
├── data/            participant data: not published (only data/README.md)
│   ├── raw/         original exports
│   ├── dataset/     curated 40-session dataset, the input to all code
│   └── processed/   outputs of the shared processing, one folder per data stream
├── code/            shared code, used by every study
│   ├── run_pipeline.py      one command: data/dataset → data/processed
│   ├── prepare_dataset/     how raw exports became data/dataset, and its verification
│   ├── process/             one script per data stream
│   └── integrate/           joins the streams into multimodal matrices
├── studies/         one folder per paper: its own code, results and figures
│   ├── pbc_bae/                       Building and Environment: physiology–behavior convergence
│   ├── methods_jbe/                   Journal of Building Engineering: protocol-to-data architecture
│   ├── subjective_experience_ore/     Open Research Europe: subjective task experience
│   └── preliminary_findings_aia/      AIA conference: design and preliminary findings
├── docs/            protocol, survey instruments, data dictionary, pipeline, provenance
└── tests/           release checks (no private data, valid manifest)
```

Every study runs the same chain with one command:

```
data/dataset  ──(code/: shared processing)──►  data/processed  ──(studies/<paper>/code/)──►  studies/<paper>/results
```

## The studies

| Study | Question | Status |
|---|---|---|
| [`studies/pbc_bae`](studies/pbc_bae/README.md) | Which physiology–behavior associations survive adjustment for protocol phase and lighting condition? | Under review, Building and Environment |
| [`studies/methods_jbe`](studies/methods_jbe/README.md) | How the protocol, platform and data are organized for auditability | Submitted, Journal of Building Engineering |
| [`studies/subjective_experience_ore`](studies/subjective_experience_ore/README.md) | Subjective task experience and acoustic appraisal | Ready for submission, Open Research Europe |
| [`studies/preliminary_findings_aia`](studies/preliminary_findings_aia/README.md) | Experiment design and first survey findings | Presented, AIA conference 2026 |

Every study folder has the same layout:

- `README.md`: the question, inputs, how to run it, and which file supports which result.
- `run_analysis.py`: runs the whole chain for this study, from the dataset
  through the processing it needs to its results.
- `code/`: the analyses used only by this study.
- `results/`: tables, one folder per analysis.
- `figures/`: `generated/` from the code and `final/` as published.

## Running the analysis

```bash
python -m pip install -r requirements.txt   # or requirements-verified.txt for the exact versions used

# one study, from the dataset to its results
python studies/subjective_experience_ore/run_analysis.py --list   # show the chain
python studies/subjective_experience_ore/run_analysis.py          # dataset → processing → results

# the same for any study
python studies/pbc_bae/run_analysis.py
python studies/methods_jbe/run_analysis.py
python studies/preliminary_findings_aia/run_analysis.py
```

- Each study runs only the shared processing steps it needs. The surveys
  studies need the survey processing; the PBC paper needs every stream.
- Add `--from-processed` to reuse existing `data/processed/`, or
  `--step <name>` to run a single analysis.
- `python code/run_pipeline.py` runs the shared processing on its own.
- Video processing also needs Tesseract and the MediaPipe model (see
  [code/README.md](code/README.md)).
- To add a new analysis, create `studies/<new_study>/` with the same layout
  (see [studies/README.md](studies/README.md)).

## Related resources

| Resource | Link |
|---|---|
| Study protocol | https://doi.org/10.17504/protocols.io.rm7vz4e52lx1/v1 |
| Dataset (restricted, non-video) | https://doi.org/10.5281/zenodo.20733804 |
| Project website | https://neurosync.ptomar.com |
| Experiment platform (NEUROSYNC experiment platform: multisensory experiments in the browser) | https://neurosync.ptomar.com/#/platform · https://github.com/tomarp/neurosync-platform |
| Platform software archive | https://doi.org/10.5281/zenodo.19356073 (v2.0.0: https://doi.org/10.5281/zenodo.24793961; v1.0.0, used for data collection: https://doi.org/10.5281/zenodo.19356074) |

## Privacy, integrity and licenses

- **Privacy.** The repository never contains participant-level data.
  `tests/validate_public_release.py` checks every published file. It runs on
  each pull request, and `MANIFEST.sha256` lists every published file with
  its checksum.
- **Licenses.** Code is under the [MIT License](LICENSE). Results and figures
  are under [CC BY 4.0](LICENSE-OUTPUTS.md). The dataset has its own terms on
  Zenodo.
- **Citation.** Cite this repository with [CITATION.cff](CITATION.cff), and
  cite the relevant paper when reusing its results.

## Working copy (not published)

In the author's working copy, the folders `data/`, `studies/*/data/`,
`studies/*/manuscript/`, `platform/` (the separate platform repository),
`admin/` and `archive/` sit alongside the published folders. `.gitignore`
keeps them out of the repository.
