# Spec Delta

## MODIFIED Requirements

### Requirement: Automatic baseline creation
When the named baseline does not exist and the missing-baseline policy is `create` (the default), the capture SHALL be stored as the new
baseline and the keyword SHALL pass with a logged warning; when `${REFERENCE_RUN}`
is truthy the capture SHALL overwrite the baseline, or create it when missing, whatever the policy. Baseline names SHALL be
sanitized so they cannot escape the baseline directory.

#### Scenario: First run creates the baseline
- **WHEN** `Compare Page To Baseline    new-page` runs and no baseline exists
- **THEN** the capture is saved as the baseline and the test passes with a warning

#### Scenario: Traversal attempt
- **WHEN** a baseline name contains path separators or `..`
- **THEN** the stored baseline still resolves inside the baseline directory

#### Scenario: Reference run with a missing baseline
- **WHEN** `${REFERENCE_RUN}` is true, the policy is `fail` and no baseline exists
- **THEN** the capture is saved as the baseline and the keyword passes

### Requirement: Stabilization retry
On comparison failure the keyword SHALL recapture and recompare until
`retry_timeout` expires (default 3 seconds, disable with 0), re-raising the last
failure afterwards. The keyword SHALL log exactly one `DOCTEST_RESULT:` message for the final attempt, and no sidecar or rendering of a superseded attempt SHALL remain in the output directory.

#### Scenario: Late-settling page passes
- **WHEN** the page reaches its final state during the retry window
- **THEN** a later recapture matches and the keyword passes

#### Scenario: Real difference still fails
- **WHEN** the page differs from the baseline permanently
- **THEN** the keyword fails after the retry window with the comparison failure

#### Scenario: Pass on the third attempt with sidecars
- **WHEN** a comparison with sidecars enabled fails twice and passes on the third attempt
- **THEN** the log has one `DOCTEST_RESULT:` message, `doctest_results/` holds one sidecar for this call, and its context records 3 attempts

## ADDED Requirements

### Requirement: Missing-baseline policy
The web keywords SHALL accept `on_missing_baseline` with the values `create` and `fail` (any case), as import argument, per call, or through `${DOCTEST_ON_MISSING_BASELINE}`; a per-call value overrides the import argument, which overrides the variable. Another value SHALL fail with an error listing both. With `fail`, a missing baseline SHALL fail the keyword naming the baseline path, and no baseline SHALL be stored.

#### Scenario: CI run with a mistyped baseline name
- **WHEN** `Compare Page To Baseline    hompage` runs with `on_missing_baseline=fail` and no such baseline exists
- **THEN** the keyword fails naming the expected baseline path, and no file is created in the baseline directory

#### Scenario: Unknown policy value
- **WHEN** the library is imported with `on_missing_baseline=skip`
- **THEN** the import fails with an error listing `create` and `fail`

#### Scenario: Unknown variable value
- **WHEN** `${DOCTEST_ON_MISSING_BASELINE}` is `false` and a web keyword runs
- **THEN** the keyword fails with an error listing `create` and `fail`

### Requirement: Baseline results are written
With sidecars enabled, a web keyword that creates, updates or refuses to create a baseline SHALL write a sidecar whose `context.baseline` is `created`, `updated` or `missing`, with the capture as the candidate rendering and the baseline path as the reference path. Created and updated baselines SHALL be `PASS`, and missing baselines SHALL be `FAIL`.

#### Scenario: Missing baseline under the fail policy
- **WHEN** a capture has no baseline under `on_missing_baseline=fail` with sidecars enabled
- **THEN** a `FAIL` sidecar records `missing`, references the capture, and accepting it in the dashboard creates the baseline from the capture

#### Scenario: Reference run update
- **WHEN** `${REFERENCE_RUN}` is true and a baseline exists, with sidecars enabled
- **THEN** a `PASS` sidecar records `updated`

### Requirement: Web results name their keyword
Sidecars written by the web keywords SHALL name the web keyword that ran (for example `Compare Page To Baseline`) and the library `DocTest.WebVisualTest`.

#### Scenario: Element comparison sidecar
- **WHEN** `Compare Element To Baseline` writes a sidecar
- **THEN** its `keyword` is `Compare Element To Baseline` and its `library` is `DocTest.WebVisualTest`

### Requirement: Capture DOM snapshot is kept for review
With `dom_analysis` enabled, the web keywords SHALL store the capture's DOM snapshot beside the capture and record its path, relative to the output directory, as `context.dom_snapshot`. A reviewer's accept can then update the baseline's snapshot, which is stored at the baseline path with its extension replaced by `.dom.json`.

#### Scenario: Failing comparison with DOM analysis
- **WHEN** a web comparison with `dom_analysis` and sidecars enabled fails
- **THEN** `context.dom_snapshot` names a DOM snapshot file of the capture that exists in the output directory
