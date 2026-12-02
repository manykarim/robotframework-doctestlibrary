# Spec Delta

## MODIFIED Requirements

### Requirement: Multi-Python validation
The toolchain SHALL validate Python 3.11 through 3.15. For each interpreter, `uv sync --all-extras` succeeds, an automated audit checks that the resolved versions of the marker-controlled packages match the expectation table, and CI runs the test suite. The audit SHALL fail when the running interpreter has no entry in the table. A local `invoke multipython` task SHALL run sync, audit and import smoke for all supported interpreters.

#### Scenario: Dashboard code runs on the oldest supported Python
- **WHEN** the dashboard unit tests run under Python 3.11 with the dashboard extra installed
- **THEN** they pass

#### Scenario: Local multi-Python task
- **WHEN** `invoke multipython` runs on a development machine
- **THEN** every supported interpreter is synced, audited against the expectation table, and import-smoked, with a per-version summary

#### Scenario: Audit covers the newest interpreter
- **WHEN** the audit runs under Python 3.15
- **THEN** it checks the 3.15 expectations (including the numpy 2.5.2 and deepdiff 9.2.1 floors) instead of reporting an unsupported interpreter
