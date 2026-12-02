# Spec Delta

## MODIFIED Requirements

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

## ADDED Requirements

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
