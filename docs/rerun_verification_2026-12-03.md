# Rerun verification, 2026-12-03

> This rerun was made just before the repository was reorganized on the same
> day. Under the old layout, analyses were numbered stages. They are now named
> steps:
>
> | Old stage | Now |
> |---|---|
> | 17 | `code/run_pipeline.py --step multimodal_checks` |
> | 18 and 23 | `studies/pbc_bae/run_analysis.py --step analysis_matrix` (writes `results/analysis_matrix/` and `results/screening/`) |
> | 21 | `--step context` → `results/context/` |
> | 22 | `--step pbc` → `results/pbc/` |
> | 24 | `--step figures` → `figures/generated/` |
> | 25 | `--step summary` → `results/summary/` |
> | 26 | `--step robustness_revision2` → `results/robustness_revision2/` |
>
> The old folder names below map as follows: `5_processed/` is now
> `data/processed/`, the paper analysis folder is now `studies/pbc_bae/`,
> `4_code/neurosync` is now the repository root, and `3_data/` is now `data/`.

Stages 17–26 were rerun from copies of `5_processed/` and
`6_papers/2026_BAE_PBC_results/analysis/`, using `--restore-work-cache`, so
nothing came from the original work cache. The fresh outputs were then compared
with the stored ones.

**Environment:** Python 3.15.2, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
statsmodels 0.15.0, matplotlib 3.11.2.
**Code:** `4_code/neurosync`, commit `2185d11`.

```bash
python 4_code/neurosync/pipeline/run_layered_pbc_pipeline.py \
  --sessions 3_data/dataset/sessions --outputs <copy of 5_processed> \
  --paper-outputs <copy of analysis> --work-outputs <temp> \
  --restore-work-cache --from-stage 17 \
  --light-measurements-path 3_data/raw/00_source_exports/light
```

## Results

| Stage | Result |
|---|---|
| 17 integration validation | Checks identical: 320 phases, 40 sessions, 240 core, 208 strict |
| 18 curated analysis matrix | **Byte-identical** (SHA-256 `00190132376e…`) |
| 21 context assets | Within 6e-13. The light-data path text differs, and the GEE table is now computed (it read `statsmodels_not_available` before) |
| 22 PBC primary analysis | Within 5e-15 |
| 23 secondary screening | Seeded bootstraps identical. See the note below |
| 24 figures | `generated/` redrawn; `final/` untouched |
| 25 results pack | Follows from stage 23; top findings within 2e-14 |
| 26 revision robustness | Within 5e-15 of the submitted revision supplement |
| BAE revision 2 manuscript | **All 465 reported decimals trace to the rerun outputs** |

**Note on stage 23.** For 6 condition contrasts, both groups are constant
(pose presence 100% vs 100%). SciPy 1.18 returns NaN for Mann–Whitney there,
where the original environment returned p = 1.0. That removes 6 tests from the
FDR family and shifts adjusted p-values by at most 0.023. No contrast is
FDR-significant in either version, and 22 within-session Spearman ρ values
differ by at most 3e-4, with identical significance counts. No reported number
changes.

**Not rerun:** stages 01–16. They need the raw session files, video OCR and
MediaPipe, and were not changed by the reorganization. Their outputs are
inputs to the verified stages, and the dataset itself is verified against raw
in `3_data/provenance/`.
