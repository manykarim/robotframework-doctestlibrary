# Spec Delta

## ADDED Requirements

### Requirement: Findings view for results without renderings
A comparison whose sidecar has no per-page records SHALL be shown with its facets, grouped by page where the facet names a page, its settings and its document descriptors, without the image viewer and without page-level actions.

#### Scenario: Print-job text differences
- **WHEN** a reviewer opens a failed `Compare Print Job Text` comparison
- **THEN** the changed lines are listed under their page, the settings and both document formats are shown, and no viewer modes or page accept are offered

### Requirement: Accept requires a promotable reference
Accept SHALL promote only when both documents are local files, the candidate exists, both resolve under the configured roots, and the formats match when both are recorded. A path outside the roots SHALL be refused with 403. A missing path, a URL reference or differing formats SHALL be refused with 409 and an explanation. No refusal writes a file.

#### Scenario: Cross-format text comparison
- **WHEN** a reviewer accepts a failed `Compare Print Job Text` between a PDF reference and a PCL candidate
- **THEN** accept is refused with 409 and an explanation naming both formats, and no file changes

#### Scenario: Ticket dictionary reference
- **WHEN** a reviewer accepts a ticket comparison whose reference was a ticket dictionary
- **THEN** accept is refused with 409 because there is no reference file

#### Scenario: Reference downloaded from a URL
- **WHEN** a reviewer accepts a comparison whose reference descriptor records a URL
- **THEN** accept is refused with 409, and the downloaded copy is not changed

#### Scenario: Same-format print job
- **WHEN** a reviewer accepts a failed `Compare Print Jobs` between two PCL 5 files
- **THEN** the candidate job replaces the reference job and the decision records both hashes

### Requirement: Accept creates a missing reference
When the reference file does not exist, accept SHALL create it from the candidate, including missing parent directories, provided the nearest existing ancestor directory resolves under the configured roots.

#### Scenario: Missing web baseline in a new split directory
- **WHEN** a reviewer accepts a `missing` web baseline whose directory `visual_baselines/chromium/1280x720/` does not exist yet
- **THEN** the directories and the baseline are created from the capture, and the decision records no previous hash

### Requirement: Recompare only for visual comparisons
Recompare SHALL be offered only for comparisons whose sidecar comes from `DocTest.VisualTest` or `DocTest.WebVisualTest`, has per-page records, records no baseline event, and whose reference file exists. For other comparisons, the recompare actions in the comparison view and the mask editor SHALL be hidden, and the API SHALL refuse with 409 and an explanation.

#### Scenario: Recompare a print-job comparison
- **WHEN** a client requests a recompare of a `Compare Print Job Tickets` comparison
- **THEN** the request is refused with 409 and an explanation, and no comparison runs

#### Scenario: Recompare a missing baseline
- **WHEN** a client requests a recompare of a web comparison whose baseline is `missing`
- **THEN** the request is refused with 409 because there is no baseline to compare with

### Requirement: Baseline events are reviewable
A comparison whose sidecar records a baseline event SHALL show a "New baseline", "Updated baseline" or "Missing baseline" badge in the grid and the comparison view. It SHALL be listed by a matching filter, and SHALL be shown as a single image when only the capture is recorded.

#### Scenario: First run of a web suite
- **WHEN** a run that created three web baselines is ingested
- **THEN** the "New baseline" filter lists exactly those three, each showing its captured image

#### Scenario: Missing baseline blocks the gate until accepted
- **WHEN** a run contains a `missing` baseline and a reviewer accepts it
- **THEN** the gate fails before the accept and passes after it

### Requirement: Assessment panel
The comparison view SHALL show the stored LLM assessment (decision, reason, confidence, notes) and the stored DOM verdict with its change summary, when the sidecar contains them. The grid SHALL show badges for a DOM-identical verdict and an LLM `approve` decision.

#### Scenario: Rendering-only web difference
- **WHEN** a reviewer opens a web comparison whose DOM verdict is `identical`
- **THEN** the view shows the verdict, and the grid row carries a DOM-identical badge

#### Scenario: No assessment stored
- **WHEN** a sidecar has neither an LLM assessment nor a DOM verdict
- **THEN** no assessment panel is shown

### Requirement: Assessment and baseline filters
The run grid SHALL filter on the server by rendering-only results, DOM-identical verdicts, LLM `approve` decisions and each baseline event, combined with the existing status and review filters and with pagination.

#### Scenario: Rendering-only filter across pages
- **WHEN** a run has 120 comparisons of which 60 are rendering-only, and the reviewer selects the rendering-only filter
- **THEN** the total count is 60 and pagination covers only those 60

### Requirement: Run-level accept includes rendering-only results
Accepting all of a run SHALL include rendering-only comparisons that are not yet accepted, along with the unresolved failures.

#### Scenario: Accept run with rendering-only differences
- **WHEN** a run has two unresolved failures and three rendering-only comparisons, and a reviewer accepts the whole run
- **THEN** all five baselines are promoted, each with its own decision

### Requirement: Grid thumbnails without failing pages
The run grid SHALL show a thumbnail for a comparison from its first failing page, or from its first page with an image when no page failed.

#### Scenario: Passing new baseline
- **WHEN** a passing comparison that created a baseline is listed
- **THEN** its row shows the captured image as thumbnail

### Requirement: Accepting a web comparison updates its DOM snapshot
When a reviewer accepts a web comparison whose sidecar records `context.dom_snapshot`, accept SHALL also copy that snapshot to the baseline's snapshot location (the baseline path with its extension replaced by `.dom.json`), provided the snapshot resolves under the configured roots.

#### Scenario: DOM change accepted
- **WHEN** a reviewer accepts a web comparison whose DOM verdict is `changed`
- **THEN** the next run with the same page reports the DOM verdict `identical`
