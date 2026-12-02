# Spec: dashboard-review

## Purpose
Reviewing visual comparison results in a web dashboard: viewers, decisions, batch review, identification and visual identity.
## Requirements
### Requirement: Run and test browsing
The dashboard SHALL present a run list with pass/fail/unresolved counts and a test grid per run with status filters and diff thumbnails (first failing page's diff). Failed comparisons SHALL enter review state `unresolved`.

#### Scenario: Filter unresolved failures
- **WHEN** a reviewer filters the test grid by `unresolved`
- **THEN** only comparisons with failed pages lacking a decision are listed, each with a diff thumbnail

### Requirement: Diff viewer modes
The detail view SHALL offer side-by-side (synced zoom/pan), overlay, blink, and swipe modes, plus diff-region navigation (next/previous difference) when region data is available from the sidecar. Mode switching SHALL be keyboard-accessible. Zoom (mouse wheel, 0.25×–8×) and pan (drag) SHALL be available in every mode, synchronized across side-by-side panes, with double-click reset; navigating to a diff region SHALL center it at the current zoom.

#### Scenario: Synced zoom in side-by-side
- **WHEN** a reviewer zooms and pans in one side-by-side pane
- **THEN** the other pane shows the same viewport

#### Scenario: Region centering under zoom
- **WHEN** a reviewer at 4× zoom presses "next difference"
- **THEN** the viewport centers on that region without changing the zoom level

#### Scenario: Navigate diff regions
- **WHEN** a reviewer presses "next difference" on a page with three diff regions
- **THEN** the viewport centers on the next region in document order, wrapping after the last

#### Scenario: Degraded record limits viewer honestly
- **WHEN** a comparison was ingested without a sidecar
- **THEN** the viewer shows the combined images, disables region navigation and per-page accept, and explains how to enable `result_json`

### Requirement: Accept promotes the baseline with audit
Accept SHALL copy the candidate source file over the reference file. For single-image comparisons accept SHALL be offered per page; for multi-page PDF sources accept SHALL be offered at document granularity only, with an explanation and a mask-creation alternative. Every promotion SHALL record actor, timestamp, optional reason, and SHA-256 of the file before and after in the `decisions` table. The resulting file layout SHALL be identical to what a `REFERENCE_RUN` would produce.

#### Scenario: Accept image candidate
- **WHEN** a reviewer accepts a failed single-image comparison
- **THEN** the reference file's bytes equal the candidate's, the comparison state becomes `accepted`, and a decision row stores both hashes

#### Scenario: PDF page accept redirected
- **WHEN** a reviewer attempts a page-level accept on a multi-page PDF comparison
- **THEN** the UI offers document-level accept or mask creation, and no partial file write occurs

#### Scenario: Promotion refused outside roots
- **WHEN** a comparison's reference path resolves outside the configured roots
- **THEN** accept is rejected with an explanatory error and no file is written

### Requirement: Reject with bug-data export
Reject SHALL store an optional reason, mark the comparison `rejected`, and offer a downloadable ZIP bundle containing reference, candidate, diff images, the sidecar, and decision metadata.

#### Scenario: Bug bundle contents
- **WHEN** a reviewer rejects a failed comparison and downloads the bundle
- **THEN** the ZIP contains the reference file, candidate file, every failing page's diff image, the sidecar JSON, and a metadata file with reason and timestamps

### Requirement: New runs reset stale decisions
When a newer run containing the same comparison (same suite/test/keyword identity) is ingested, pages whose images changed SHALL return to `unresolved` while prior decisions remain in history.

#### Scenario: Changed page reopens
- **WHEN** an accepted comparison reappears in a newer ingested run with a different candidate image
- **THEN** its state is `unresolved` and the earlier decision is still queryable

### Requirement: End-to-end review journey
The full journey — ingest a real run, browse, view diffs, accept one comparison, reject another with a bundle — SHALL be covered by automated browser tests against a served instance with no mocked backend.

#### Scenario: Journey test passes
- **WHEN** the Playwright suite runs the ingest→review→accept→reject journey against real robot output
- **THEN** all steps pass, the accepted reference file changed on disk, and the audit rows exist

### Requirement: Reviewable thumbnails
Grid and group thumbnails SHALL use the highlighted candidate renderings when the sidecar provides them, never the raw absolute-diff image.

#### Scenario: v1.1 sidecar thumbnails
- **WHEN** a run produced with the current library is ingested
- **THEN** grid thumbnails reference the sidecar's `thumb` images

### Requirement: Viewer fit and highlight mode
The viewer SHALL fit the page into the pane on load, with Fit and 100% controls; double-click refits. Fit SHALL use the size of the pane on screen when it is applied. After a mode switch or pane resize the view SHALL refit unless the reviewer zoomed, panned or navigated since the last fit. Zoom SHALL reach the fitted scale when it is below 0.25×. The viewer SHALL offer a `highlight` mode rendering the highlighted candidate when available.

#### Scenario: Page visible on open
- **WHEN** a comparison larger than the pane opens
- **THEN** the whole page is visible without manual zooming

#### Scenario: Fit in side-by-side mode
- **WHEN** a reviewer opens a 1000×700 comparison, switches to side-by-side and clicks Fit
- **THEN** the whole page lies inside each of the reference, candidate and diff panes

#### Scenario: Mode switch keeps a chosen zoom
- **WHEN** a reviewer zooms to 4× in overlay mode and switches to side-by-side
- **THEN** the zoom stays at 4×

#### Scenario: Window resize while fitted
- **WHEN** the browser window narrows while the view is still fitted
- **THEN** the page is refitted to the narrower pane

#### Scenario: Tall full-page capture
- **WHEN** a 1000×6000 capture is fitted into a side-by-side pane
- **THEN** the whole capture is visible and zooming out from the fitted scale does not jump to 0.25×

#### Scenario: Baseline event capture
- **WHEN** a reviewer opens a new-baseline comparison whose capture is larger than the pane
- **THEN** the capture is fitted into the pane

### Requirement: Region visibility
All detected diff regions SHALL be outlined in the viewer by default (toggleable), with the selected region visually distinct.

#### Scenario: Regions visible without stepping
- **WHEN** a failing page with three regions opens
- **THEN** three outlines are visible before any keyboard interaction

### Requirement: Identification
Runs SHALL display distinguishable names (suite + source folder, user-editable label, relative timestamps); the comparison header SHALL show the test name or sidecar label, and labeled comparisons SHALL keep their identity across test renames.

#### Scenario: Editable run label
- **WHEN** a reviewer renames a run
- **THEN** the list shows the label and the original name remains as fallback metadata

#### Scenario: Label-stable identity
- **WHEN** two runs contain comparisons labeled `name=Invoice header` under different test names
- **THEN** they share one identity (history joins them)

### Requirement: Focused chrome and state
Grid selection SHALL reset when switching between flat and similarity views; page-less comparisons SHALL NOT render image-viewer controls; decision actions SHALL remain visible while scrolling.

#### Scenario: No stale selection in groups view
- **WHEN** rows are selected in the flat view and the reviewer switches to the similarity view
- **THEN** no selection-dependent actions are offered there

### Requirement: Design token layer
All dashboard chrome colors, radii and shadows SHALL be defined as CSS custom properties in a single token layer; component styles SHALL reference tokens only.

#### Scenario: One place to restyle
- **WHEN** a token value changes
- **THEN** every component using that semantic role follows without per-component edits

### Requirement: Dark mode
The dashboard SHALL support a dark theme: initial value from the OS preference, a persistent user toggle in the top bar, and document renderings kept on neutral-light surfaces in both themes.

#### Scenario: Toggle persists
- **WHEN** a reviewer switches to dark mode and reloads the page
- **THEN** the dashboard renders dark without flashing light first

### Requirement: Empty states
A dashboard without ingested runs SHALL show an onboarding empty state naming the ingestion paths, and the mask editor without a loaded document SHALL point to Browse/Upload instead of rendering non-functional controls.

#### Scenario: Fresh install
- **WHEN** the runs page loads with zero runs
- **THEN** an onboarding card explains how to ingest results instead of an empty table

### Requirement: Batch accept
Reviewers SHALL be able to accept multiple comparisons at once: all unresolved failures of a run, or an explicit selection from the grid. Each promotion SHALL produce its own audit row; comparisons that cannot be promoted (degraded, outside roots, missing candidate) SHALL be skipped with a reason without aborting the batch. The UI SHALL require a confirmation that states how many files will be written.

#### Scenario: Accept whole run
- **WHEN** a reviewer confirms "accept all" on a run with unresolved failures
- **THEN** every eligible candidate is promoted with its own decision row and the response lists accepted and skipped items with reasons

#### Scenario: Accept selection
- **WHEN** a reviewer selects specific comparisons and confirms
- **THEN** exactly those comparisons are promoted

#### Scenario: Degraded rows skipped honestly
- **WHEN** a batch contains a degraded comparison
- **THEN** it is skipped with a reason and the rest of the batch proceeds

### Requirement: Capture context display
The comparison view SHALL display capture context (browser, viewport, device
pixel ratio, URL) when the sidecar provides it.

#### Scenario: Web comparison shows its configuration
- **WHEN** a comparison with sidecar context is opened
- **THEN** browser and viewport chips are visible in the header area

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

### Requirement: Score shown as a difference
The viewer and the history SHALL label the per-page score as a difference (0 means identical), not as SSIM, and SHALL explain that it is 1 − SSIM, or the worst block for block-based comparisons. Scores below 0.0001 SHALL be shown in scientific notation, never rounded to zero.

#### Scenario: Tiny failing difference
- **WHEN** a reviewer opens a failing page whose score is 3.5e-7
- **THEN** the viewer and the history show the score as a difference of 3.5e-7, not `0.0000` and not as SSIM

### Requirement: Rendering DPI only for rendered documents
The comparison header SHALL show the rendering DPI only when a compared document is a rendered format (PDF, PCL 5, PCL XL, PostScript). The format SHALL be taken from the descriptor and, for results without one, from the file extension. The DPI SHALL still be passed to the mask editor.

#### Scenario: Web screenshot comparison
- **WHEN** a reviewer opens a web comparison whose descriptors record DPI 200 and format `image`
- **THEN** no DPI chip is shown

#### Scenario: PDF comparison from an older result
- **WHEN** a reviewer opens a PDF comparison whose descriptors record DPI 200 but no format
- **THEN** the DPI 200 chip is shown

### Requirement: Failing pages without regions are explained
A failing page without diff regions SHALL show a notice that the difference could not be outlined. The notice SHALL point only to views available for that page: blink and overlay when both images exist, and the diff image when one was saved. Region navigation SHALL be disabled for that page.

#### Scenario: Older result without regions
- **WHEN** a reviewer opens a failing page with reference, candidate and diff images but no diff regions
- **THEN** the notice is shown, names blink, overlay and the diff image, and next/previous difference are disabled

#### Scenario: Size mismatch without a diff image
- **WHEN** a reviewer opens a failing page with no diff image and no regions
- **THEN** the notice does not mention the diff image

### Requirement: Page notes are shown
The viewer SHALL show the notes recorded for the current page in the result.

#### Scenario: Fallback region note
- **WHEN** a reviewer opens a page whose result notes say that small differences were outlined individually
- **THEN** that note is shown next to the viewer
