# Contributing to NEUROSYNC

Contributions that improve the correctness, reproducibility, documentation, or
validation of NEUROSYNC research are welcome. Future analyses should advance a
clearly stated NEUROSYNC study question rather than present the repository as a
general-purpose data-processing framework.

## Before submitting a change

1. Open an issue for substantial changes so the study question, scope,
   provenance, and data-governance effects can be discussed before implementation.
2. Never commit raw, row-level, identifiable, or controlled participant data.
   Use synthetic fixtures that cannot be linked to real people.
3. Keep changes focused and document any new input schema, dependency, output,
   QC threshold, or scientific assumption.
4. Preserve command-line compatibility unless the change explicitly documents
   a breaking interface.

## Local checks

Create a Python 3.10+ virtual environment and install `requirements.txt`, then
run:

```bash
python -m compileall -q analysis pipeline tests
python tests/validate_public_release.py
```

If a change affects a pipeline stage, also test it on synthetic or authorized
data and describe that validation in the pull request. Do not attach protected
data, logs containing identifiers, or screenshots of participant records.

## Pull requests

Explain the problem, the implementation, affected stages, tests performed, and
any privacy or reproducibility impact. By contributing, you agree that your
code and documentation contributions are licensed under the repository's MIT
License.
