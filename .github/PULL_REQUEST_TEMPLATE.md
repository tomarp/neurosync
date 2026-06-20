## Summary

Describe the problem and the implemented change.

## Validation

- [ ] `python -m compileall -q analysis pipeline tests`
- [ ] `python tests/validate_public_release.py`
- [ ] Affected stages were tested with synthetic or authorized data, or are not applicable.

## Public-release safety

- [ ] No raw, row-level, identifiable, controlled, or credential-bearing data are included.
- [ ] New assumptions, schemas, dependencies, outputs, and breaking changes are documented.
