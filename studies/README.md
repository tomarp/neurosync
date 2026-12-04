# studies

Each folder is one paper. Every study follows the same chain, run by its
`run_analysis.py`:

```
data/dataset ──► shared processing (code/) ──► data/processed ──► this study's code/ ──► results/, figures/
```

```text
studies/<study>/
├── README.md         question, chain, results, and which file supports which result
├── run_analysis.py   runs the whole chain for this study
├── code/             analysis code used only by this study
├── data/             row-level data derived for this study (not published)
├── results/          tables, one per analysis (published; aggregate only)
├── figures/          generated/ (drawn by code) and final/ (as published)
└── manuscript/       every version of the paper (not published)
```

| Study | Paper | Shared processing it runs | Its analyses |
|---|---|---|---|
| `pbc_bae/` | Residualized physiology–behavior convergence (Building and Environment) | all streams | analysis matrix, context, PBC, robustness, figures, summary |
| `methods_jbe/` | Protocol-to-data architecture (Journal of Building Engineering) | inventory, metadata, timeline, EEG | session completeness table, schematic figures |
| `subjective_experience_ore/` | Subjective task experience (Open Research Europe) | metadata, timeline, surveys | paired block comparison, acoustic counts and preference transitions, check of the conference values, figures |
| `preliminary_findings_aia/` | Design and preliminary findings (AIA conference) | metadata, timeline, surveys | descriptive summary of the post-task surveys |
| `beat_entrainment_psyp/` | EEG response at the binaural-beat frequencies (pre-registered, in preparation) | none (reads the curated EEG directly) | data quality, narrowband spectra and SNR, confirmatory and secondary tests |

Useful options for every `run_analysis.py`:

| Option | Effect |
|---|---|
| `--list` | Show the chain |
| `--from-processed` | Skip the shared processing and reuse `data/processed/` |
| `--step <name>` | Run one analysis |
| `--dry-run` | Print the commands only |

## Starting a new study

1. Create `studies/<topic>_<venue>/` with the layout above.
2. Write the analysis scripts in `code/`. Each reads the processed inputs it
   needs from the working folder and writes its tables.
3. Write `run_analysis.py`, using `subjective_experience_ore/run_analysis.py`
   as a short example. List the shared processing steps the study needs
   (`PROCESSING`) and its own analyses (`STEPS`), each with the folder its
   outputs go to.
4. Keep `results/` aggregate-only, because it is published. Row-level
   derivatives go in `data/`. `tests/validate_public_release.py` enforces this.
