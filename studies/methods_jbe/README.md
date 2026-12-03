# Protocol-to-data architecture (methods paper)

**Paper:** *NEUROSYNC: An auditable protocol-to-data architecture for multimodal
occupant-response experiments under chromatic ambient lighting and auditory
stimulation*, Journal of Building Engineering. Submitted on 2026-10-16.

**What it describes:** how the protocol, the experiment platform and the data
are organized so that every analysed value can be traced back to its source.
It reports dataset completeness, not statistical analyses.

## Chain: dataset → processing → analyses → results

```text
data/dataset/
   │  shared processing (code/): raw_inventory, session_metadata, protocol_timeline, eeg
   ▼
data/processed/  (file inventory, session metadata, phase timeline, EEG quality checks)
   │  code/session_completeness.py  ─► results/session_completeness.csv
   │  code/make_figures.py          ─► figures/generated/  (Figs 1–3, schematic, no data)
```

Run it with `python studies/methods_jbe/run_analysis.py`.

## Results

`results/session_completeness.csv` recomputes the paper's completeness table
and prints the manuscript value next to each row. All rows match:

| Metric | From the dataset |
|---|---|
| Participant sessions | 40/40 |
| Lighting allocation | 20 red / 20 blue |
| Time-of-day strata | 10 per stratum; red 6/4/6/4, blue 4/6/4/6 |
| Survey records | 40/40 at each of the three stages |
| Peripheral physiology (ACC, BVP, EDA, temperature) | 40/40 each |
| Participant videos | 40/40 |
| EEG record retained | 39/40 |
| EEG without valid task-block epochs | P01_red_t4 (invalid), P03_red_t1 (incomplete) |
| Protocol phases | 8 per session |
| Collection window | 20 days (exact dates are not published here) |

The three generated figures are byte-identical to those in the submitted
package.

| Topic in the paper | Where it is in this repository |
|---|---|
| Protocol and acquisition design | `docs/protocol/`, `docs/instruments/` |
| Experiment software | https://github.com/tomarp/neurosync-platform |
| Data organization | `data/README.md`, `docs/data_dictionary.md` |

## Platform citation

The paper cites the platform as Zenodo `10.5281/zenodo.19356074`, "Version
v1.1.0". That Zenodo record archives tag `v1.0.0`. It runs the same procedure
as v1.1.0 (150 s acclimation, 300 s baseline, 10 × 60 s items per block), so
what the paper describes is correct. Only the version label differs. At the
next revision, cite version v1.0.0 for that DOI, or cite the concept DOI
`10.5281/zenodo.19356073`, which covers every version. The software that ran
the 2025 sessions is described in the platform's
[version history](https://github.com/tomarp/neurosync-platform/blob/main/docs/version-history.md).

## Not published (working copy only)

| Folder | Contents |
|---|---|
| `manuscript/drafts_2026-04_to_2026-10/` | Journal of Neuroscience Methods drafts (JNM v1–v2), JBE v1–v3, earlier figures (see its `ARCHIVE_INDEX.txt`) |
| `manuscript/submission_1_2026-10-16/` | **Current**: submitted package with LaTeX source, figures, highlights and cover letter |
