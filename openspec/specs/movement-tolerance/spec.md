# movement-tolerance Specification

## Purpose

What `move_tolerance` accepts as movement and what it rejects, for images and for PDF text, so that content moved by a few pixels passes and every real change fails.

## Requirements

### Requirement: Moved content within the tolerance passes
With `move_tolerance=N`, a failing page SHALL pass when every changed region is explained by a shift of at most N px (compared with N + 0.5, the nearest whole pixel). A region SHALL count as shifted only when, at the found offset, at most 1% of its changed pixels (or 2 px in a region of at least 100 changed pixels) lack a match within 20 grey levels in the other image's 3×3 neighbourhood, checked in both directions.

#### Scenario: Button moved by 1 to 3 px
- **WHEN** a button with text moved by 1, 2 or 3 px horizontally, or 2 px diagonally, and the comparison uses `move_tolerance=5`
- **THEN** the comparison passes and logs the measured distance (1.00, 2.00, 3.00 or 2.83 px)

#### Scenario: Move beyond the tolerance
- **WHEN** the same button moved by 8 px and `move_tolerance=5` is given
- **THEN** the comparison fails

#### Scenario: Diagonal just over the tolerance
- **WHEN** content moved by (4, 4), a distance of 5.66 px, and `move_tolerance=5` is given
- **THEN** the comparison fails

### Requirement: Real changes are never accepted as movement
A changed region SHALL fail when no shift within the tolerance reproduces it, when the best shift is 0 unless it is a sub-pixel move (equal within one grey level in a 3×3 neighbourhood, and both darker and lighter), or when it is flat. When region detection leaves no rectangle on a failing page, the small-difference regions SHALL be checked instead; when none remain, the page SHALL fail.

#### Scenario: New dot
- **WHEN** a 6×6 px dot was added and `move_tolerance=1` is given
- **THEN** the comparison fails instead of passing with "No difference areas detected"

#### Scenario: Changed price digit
- **WHEN** a receipt's total changed from 19.99 to 19.98 and `move_tolerance=3` (or 10, or 30) is given
- **THEN** the comparison fails, although a similar digit exists a few pixels away

#### Scenario: Several independent moves
- **WHEN** two texts at least 10 px apart moved by different offsets within the tolerance
- **THEN** each is checked on its own and the comparison passes

#### Scenario: One-pixel edits are not sub-pixel moves
- **WHEN** a text was made bolder by one pixel, or a 1 px border became 2 px, and `move_tolerance=5` is given
- **THEN** the comparison fails

#### Scenario: Sub-pixel move
- **WHEN** text moved by a quarter pixel (anti-aliasing shifted) and `move_tolerance=3` is given
- **THEN** the comparison passes

### Requirement: PDF text movement checks the pixels too
For PDFs compared through their text, a region without text SHALL fail, and a region whose words did not move (below 0.5 px) while its pixels differ SHALL fail as changed in place.

#### Scenario: Recoloured text in a PDF
- **WHEN** a PDF's total line was recoloured from black to red and `move_tolerance=5` is given
- **THEN** the comparison fails instead of reporting "moved 0"

#### Scenario: Added dot in a PDF
- **WHEN** a 1.5 pt dot was added to a PDF and `move_tolerance=5` is given
- **THEN** the comparison fails

#### Scenario: Moved text in a PDF
- **WHEN** the text of a PDF moved by 3 pt and `move_tolerance=10` is given at the default DPI
- **THEN** the comparison passes

### Requirement: An explicit movement method is respected
A `movement_detection` given to the keyword or set with `Set Movement Detection` SHALL be used as given. Otherwise, including a value set at library import, PDFs with text SHALL use the text-based movement check, as before.

#### Scenario: Template method on a PDF
- **WHEN** `Compare Images` compares two PDFs with text, with `move_tolerance=5` and `movement_detection=template`
- **THEN** the log says "Image-based movement check", while without the argument it says "Text-based movement check"
