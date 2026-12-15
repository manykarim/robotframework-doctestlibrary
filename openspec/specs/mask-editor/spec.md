# Spec: mask-editor

## Purpose
Creating and editing ignore masks visually against real document renderings.

## Requirements

### Requirement: Schema-exact masks.json round-trip
The editor SHALL read and write the exact mask schema consumed by `IgnoreAreaManager`/`DocumentRepresentation` — types `coordinates` (x/y/width/height, unit px/mm/cm/pt), `area` (location/percent), `pattern`, `line_pattern`, `word_pattern` (regex, optional xoffset/yoffset), each with `page` ("all", int, or numeric string) and optional `name` — introducing no proprietary fields. Loading a file and saving it without edits SHALL be content-preserving (stable key order, pretty-printed). Imports of the shorthand string form (`top:10;bottom:10`) SHALL be normalized to area masks; exports SHALL always be JSON.

#### Scenario: Round-trip preserves library compatibility
- **WHEN** an existing `masks.json` from the library's test data is loaded and saved unchanged
- **THEN** the saved file parses identically through `IgnoreAreaManager` and a comparison using it behaves identically

#### Scenario: Shorthand import
- **WHEN** a user imports the string `top:10;bottom:5`
- **THEN** the editor shows two area masks (top 10%, bottom 5%) and exports them as JSON area entries

### Requirement: Coordinate mask editing with unit/DPI fidelity
Coordinate masks SHALL be drawable by drag, adjustable via handles and synced numeric fields, with a unit selector. The stored value SHALL remain in the user's chosen unit; conversion SHALL happen for display only, using the rendering DPI from the comparison sidecar. The DPI SHALL be displayed prominently for rendered documents (PDF, PCL 5, PCL XL, PostScript) and whenever a physical unit (mm, cm, pt) is selected.

#### Scenario: Millimetre mask displays correctly
- **WHEN** a user creates a 25.4 mm wide mask on a page whose sidecar DPI is 200
- **THEN** the canvas rectangle is 200 px wide, and the saved JSON stores `width: 25.4, unit: "mm"`

#### Scenario: Pixel masks on a screenshot
- **WHEN** a user edits pixel masks for a web screenshot comparison
- **THEN** no DPI is shown, and selecting mm shows the DPI used for the conversion

### Requirement: Area mask configuration with preview
Area masks SHALL be configured from a panel (location selector, percent slider, page scope toggle) and previewed as a translucent band on the page rendering.

#### Scenario: Percent slider preview
- **WHEN** a user sets a top area mask to 15 percent
- **THEN** a band covering the top 15% of the displayed page appears before saving

### Requirement: Pattern mask live preview
Pattern, line_pattern, and word_pattern masks SHALL offer a live match preview: the backend resolves the regex through the library's own text-extraction path for the displayed page and returns the bounding boxes that would be masked, which the editor highlights. Preview requests SHALL be debounced and results cached per (file, page, engine, pattern). When OCR capability is unavailable, pattern preview SHALL be disabled with an explanation while other mask types remain editable.

#### Scenario: Date pattern preview
- **WHEN** a user types a date regex matching visible text on the displayed page
- **THEN** the matched line/word bounding boxes are highlighted within the debounce-plus-processing interval

### Requirement: Create mask from diff region
In the diff viewer, each detected diff region SHALL offer a one-click "add ignore mask" action that opens the editor pre-seeded with a `coordinates` mask of that region plus configurable padding, targeting a masks.json chosen via a picker rooted at the configured data roots.

#### Scenario: One-click mask from diff
- **WHEN** a reviewer clicks "add ignore mask" on a diff region at (410, 36, 150, 42)
- **THEN** the editor opens with a coordinates mask covering at least that rectangle, ready to save to the selected masks.json

### Requirement: Safe file writes
Saving SHALL be atomic (write temp, rename), create a `.bak` of the previous content, and refuse paths outside configured roots.

#### Scenario: Backup on save
- **WHEN** a user saves changes to an existing masks.json
- **THEN** the new content is in place and the prior content exists alongside as a backup

### Requirement: End-to-end editor journey
The journey — open editor from a diff, draw/adjust masks of each type, live-preview a pattern, save, and verify a robot re-run with the saved file passes — SHALL be covered by automated browser tests using the real backend and library.

#### Scenario: Editor journey test passes
- **WHEN** the Playwright suite runs the mask-editing journey on the `birthday_1080` test pair
- **THEN** the saved masks.json makes the previously failing comparison pass in an actual library run

### Requirement: Upload-relative mask target is platform-correct
After a document is uploaded in the mask editor, the suggested `masks.json` target SHALL be in the same folder as the uploaded file, whichever path separator the server's platform uses.

#### Scenario: Windows server path
- **WHEN** the upload endpoint returns `C:\data\uploads\9ae81ac8\ref.png`
- **THEN** the editor suggests `C:\data\uploads\9ae81ac8\masks.json` as the mask target, and saving to it succeeds

#### Scenario: POSIX server path
- **WHEN** the upload endpoint returns `/srv/data/uploads/9ae81ac8/ref.png`
- **THEN** the editor suggests `/srv/data/uploads/9ae81ac8/masks.json`

### Requirement: Browser-picked mask target keeps the native separator
When a user enters a new file name in the file browser's save mode, the selected target SHALL be that name inside the browsed directory, joined with the directory path's own separator.

#### Scenario: New file in a Windows directory
- **WHEN** the browser shows `C:\data\artifacts` and the user enters `browser_masks.json`
- **THEN** the selected mask target is `C:\data\artifacts\browser_masks.json`

#### Scenario: New file in a POSIX directory
- **WHEN** the browser shows `/srv/data/artifacts` and the user enters `browser_masks.json`
- **THEN** the selected mask target is `/srv/data/artifacts/browser_masks.json`

### Requirement: Page zoom starts at the fit
The mask editor SHALL show a page at the automatic fit: the largest zoom, at most 100 %, at which the page fits a 900 × 640 px box. A Scale control (slider, number field, Fit button) SHALL change the zoom. Fit SHALL return to the automatic fit. Opening another document SHALL reset the zoom to its fit. Moving between pages of the same document SHALL keep the zoom, within the limits of the page shown.

#### Scenario: Default view
- **WHEN** a 1000 × 700 px image is opened in the editor
- **THEN** the page is drawn 900 px wide and the number field and the slider show 90

#### Scenario: Fit after zooming
- **WHEN** the zoom is set to 150 % and the user presses Fit
- **THEN** the page is drawn at the automatic fit again

#### Scenario: Another document
- **WHEN** the zoom is 150 % and a 400 × 300 px image is opened
- **THEN** that image is drawn at its fit, 100 %

#### Scenario: Next page of the same document
- **WHEN** the zoom is 150 % on page 1 of a two-page PDF and the user moves to page 2
- **THEN** page 2 is drawn at 150 %

#### Scenario: Next page has a higher lowest zoom
- **WHEN** a document's first page fits at 4 %, the user sets 6 %, and the next page is a normal page whose lowest zoom is 10 %
- **THEN** the next page is drawn at 10 % and both controls show 10

### Requirement: Zoom limits
The lowest zoom SHALL be 10 %, or the page's fit when that is lower. The highest zoom SHALL be 400 %, lowered for large pages or high-density screens so the page is still drawn, and the lowest never exceeds it. The slider and the number field SHALL share these limits, shown as whole percents of at least 1, and show the zoom at which the page is drawn, rounded to a whole percent of at least 1.

#### Scenario: Fit below 10 %
- **WHEN** a 400 × 18000 px image is opened (fit 3.56 %, drawn 640 px tall)
- **THEN** the number field and the slider both show 4 and their lowest value is 4

#### Scenario: Lowest value returns to the fit
- **WHEN** the 400 × 18000 px image is zoomed to 50 % and the user presses Home on the slider, or types `4` without pressing Enter, or types `1` and leaves the field
- **THEN** the page is drawn at its exact fit, 640 px tall (not 720 px, as at 4 %), the same as after Fit, and both controls show 4

#### Scenario: Fit at or above 10 %
- **WHEN** a 1000 × 700 px image is opened and the user presses Home on the slider
- **THEN** the zoom is 10 %

#### Scenario: Large page on a high-density screen
- **WHEN** a 3508 × 4961 px page is shown at a device pixel ratio of 2 and the user types 400 in the number field and presses Enter
- **THEN** the zoom is clamped to the highest zoom for that page (below 400 %), the slider shows the same value, and the page is still drawn

### Requirement: Typed zoom values
The number field SHALL accept a zoom typed key by key. A value within the limits SHALL apply as it is typed. On Enter or leaving the field, a value outside the limits SHALL be clamped to the nearest limit, and an empty or non-numeric value SHALL restore the current zoom. The field's up and down arrows SHALL change the zoom by 1 %.

#### Scenario: Typing a value
- **WHEN** the user selects the field's text and types `150` key by key
- **THEN** the page is drawn at 150 % before Enter is pressed, and after Enter the field shows 150

#### Scenario: Value out of range
- **WHEN** a 1000 × 700 px image is open and the user types `5`, or `450`, and leaves the field
- **THEN** the zoom is set to 10 %, or 400 %, and both controls show it

#### Scenario: Cleared field
- **WHEN** the user clears the field and leaves it
- **THEN** the field shows the current zoom again and the page is unchanged

#### Scenario: Arrow keys
- **WHEN** the 400 × 18000 px image is at 50 % and the user presses the up arrow in the number field
- **THEN** the zoom is 51 %
