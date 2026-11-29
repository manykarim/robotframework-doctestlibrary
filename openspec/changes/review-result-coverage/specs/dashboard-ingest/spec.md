# Spec Delta

## ADDED Requirements

### Requirement: Every DocTest comparison keyword is collected
Ingestion SHALL collect a keyword as a comparison when its library name starts with `DocTest.` and its name starts with `Compare`. It SHALL also collect a keyword that logged a `DOCTEST_RESULT:` message itself, including messages inside its control structures but not inside nested keywords. Collection SHALL not descend into a collected keyword. Only the last `DOCTEST_RESULT:` message of a collected keyword SHALL be used.

#### Scenario: Web baseline comparison
- **WHEN** a run with `Compare Page To Baseline` from `DocTest.WebVisualTest` and sidecars enabled is ingested
- **THEN** the comparison is stored from its sidecar, not degraded, with its capture context

#### Scenario: Print-job comparison
- **WHEN** a run with a failing `Compare Print Job Text` and sidecars enabled is ingested
- **THEN** one failed comparison with the sidecar's facets is stored

#### Scenario: Library imported under another name
- **WHEN** `DocTest.VisualTest` is imported `AS Visual` and `Visual.Compare Images` writes a sidecar
- **THEN** the comparison is collected

#### Scenario: User keyword wrapping two comparisons
- **WHEN** a user keyword calls `Compare Images` twice
- **THEN** two comparisons are stored, one per `Compare Images` call

### Requirement: Rendering-only outcomes stay reviewable
When a collected keyword passed while its sidecar's status is `FAIL`, ingestion SHALL store the comparison as passed for the CI gate and SHALL mark it as rendering-only, so that it can be listed, filtered and accepted.

#### Scenario: DOM-identical web difference
- **WHEN** a web comparison passed through `accept_rendering_only` with a `FAIL` sidecar is ingested
- **THEN** the comparison does not block the gate, carries the rendering-only mark, and can be selected for accept
