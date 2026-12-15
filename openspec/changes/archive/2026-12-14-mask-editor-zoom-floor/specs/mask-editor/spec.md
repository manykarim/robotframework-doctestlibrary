## ADDED Requirements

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
