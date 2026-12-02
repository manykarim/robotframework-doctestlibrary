# colour-comparison Specification

## Purpose

Detection of colour changes that keep a page's brightness, which a grayscale comparison cannot see, and how they are configured and reported.

## Requirements

### Requirement: Colour-only changes fail the comparison
`Compare Images` SHALL check every page the grayscale comparison accepts for colour-only pixels: Lab chroma difference, box-blurred over 7×7 px, above 20 while the 7×7-blurred grey difference is at most 20. The page SHALL fail when colour-only pixels make up more than `color_threshold` of the page (default: the comparison's `threshold`). Pixel budgets, `ignore_antialiasing` and `move_tolerance` SHALL NOT override a colour failure.

#### Scenario: Red replaced by green of the same brightness
- **WHEN** a red rectangle is replaced by a green one of the same grey value and the images are compared with default settings
- **THEN** the comparison fails

#### Scenario: Budgets do not hide a colour change
- **WHEN** the candidate also has 30 grayscale-changed pixels elsewhere and the pair is compared with `max_diff_pixels=100`
- **THEN** the budget accepts the grayscale pixels, and the comparison still fails on the colour change

#### Scenario: Re-encoded photo
- **WHEN** `testdata/Beach_left.jpg` is compared with a JPEG re-encode of itself at quality 70 with a `threshold` that accepts the grayscale noise
- **THEN** no colour-only pixel is counted and the comparison passes

### Requirement: Colour check configuration
`check_color=False` (keyword or library import) SHALL turn the check off. `color_threshold` (0 to 1, else `ValueError`) SHALL be the allowed share of colour-only pixels per page, defaulting to `threshold`. The check SHALL be skipped with watermark handling, for pages rescued by `check_text_content`, and for identical pages. Masked areas and areas accepted as movement SHALL NOT count.

#### Scenario: Opt out
- **WHEN** the red/green pair is compared with `check_color=False`
- **THEN** the comparison passes

#### Scenario: Raised threshold also tolerates colour
- **WHEN** two photos with real differences are compared with `threshold=0.05` and their colour-only pixels cover 0.02% of the page
- **THEN** the comparison passes, and with `color_threshold=0` it fails

#### Scenario: Allowed share
- **WHEN** the colour-only pixels cover 2% of the page and `color_threshold=0.05` is given
- **THEN** the comparison passes, and with `color_threshold=0.01` it fails

#### Scenario: Masked colour change
- **WHEN** the changed rectangle is covered by a mask
- **THEN** the comparison passes

#### Scenario: Library-wide opt-out
- **WHEN** the library is imported with `check_color=False` and the red/green pair is compared
- **THEN** the comparison passes

#### Scenario: Moved coloured element
- **WHEN** a coloured element moved by 3 px on a background of similar brightness and `move_tolerance=5` is given
- **THEN** the moved area is not counted as a colour change

### Requirement: Colour failures are reviewable
A page that fails only the colour check SHALL report its colour-only areas as difference regions, add a page note naming the number of colour-only pixels, and save a chroma difference image as its diff image, in the log and in the result sidecar.

#### Scenario: Sidecar of a colour failure
- **WHEN** the red/green pair fails with the result sidecar enabled
- **THEN** the page record has status FAIL, at least one diff region covering the rectangle, a note mentioning the colour-only pixels and a diff image that is not black, and the sidecar settings record `check_color` and `color_threshold`
