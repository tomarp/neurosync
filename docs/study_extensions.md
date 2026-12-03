# Future NEUROSYNC study extensions

The initial public release is centered on one paper, but the NEUROSYNC protocol
and dataset can support broader study-level work. This repository can therefore
grow beyond the current findings without being recast as a generic software
framework.

Appropriate future additions may include:

- new research questions evaluated against the NEUROSYNC dataset;
- alternative statistical models and robustness analyses;
- additional quality-control or validation studies;
- new aggregate tables and visualizations;
- corrections or improvements to the study-specific processing pipeline; and
- documented links to future NEUROSYNC publications and dataset versions.

Each extension should state its research question, data subset, analytical
unit, inclusion criteria, protocol assumptions, multiplicity strategy, and
relationship to prior NEUROSYNC outputs. Each extension gets its own
folder, `studies/<topic>_<venue>/`, with the layout described in
[studies/README.md](../studies/README.md), so its provenance stays separate
from earlier papers.

Changes that introduce another experiment, population, protocol, or dataset
should clearly distinguish that work from the original NEUROSYNC study rather
than implying direct comparability. Human-participant governance and the
dataset record's terms continue to apply.

The authoritative resources are the
[study protocol](https://doi.org/10.17504/protocols.io.rm7vz4e52lx1/v1) and the
[Zenodo dataset record](https://doi.org/10.5281/zenodo.20733804).
