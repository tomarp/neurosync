# Dataset access and privacy

The NEUROSYNC study dataset is hosted separately on Zenodo:

<https://doi.org/10.5281/zenodo.20733804>

Use the Zenodo record as the authoritative source for files, access conditions,
licensing, citation, versioning, and any reuse restrictions. Dataset files are
not duplicated in this repository.

This repository distributes processing and analysis code, aggregate
statistical tables and figures (`studies/*/results/`, `studies/*/figures/`), and
documentation. It does not contain:

- participant-level or session-level records;
- raw video, raw EEG or wearable signals;
- survey responses;
- per-session dates or recording timestamps;
- the analysis matrix of any study.

The only date information published is the overall study period (first and
last session date), in
`studies/pbc_bae/results/context/environmental_reporting_table.csv`.

`tests/validate_public_release.py` enforces these rules on every published
file. The data themselves are described in [data/README.md](../data/README.md).

Keep downloaded and derived row-level data outside version control. Users are
responsible for following the dataset terms and all applicable ethics, consent,
privacy, security, retention, and disclosure requirements. Dataset availability
does not remove those obligations.

Do not submit participant data in issues or pull requests. Report suspected
accidental disclosures through the private process in `SECURITY.md`.
