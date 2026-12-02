# Spec: template-detection-config

## Purpose
Configuring the detection method used by template matching (`Image Should Contain Template`) at library level: resolution order, validation, aliasing, and its separation from movement detection.
## Requirements
### Requirement: Library-level template detection setting
`VisualTest` SHALL accept a `template_detection` import argument and provide a `Set Template Detection` keyword, both selecting the default detection method used by `Image Should Contain Template`. Supported values are `template`, `orb` and `sift`, with `classic` accepted as an alias for `template`. Values SHALL be case-insensitive. An unsupported value SHALL raise an error naming the offending value and listing the supported values.

#### Scenario: Import argument sets the default for every call
- **WHEN** the library is imported with `template_detection=sift` and `Image Should Contain Template` is called without a `detection` argument
- **THEN** SIFT-based detection is used

#### Scenario: Keyword changes the setting mid-suite
- **WHEN** `Set Template Detection    sift` runs and a later `Image Should Contain Template` call omits `detection`
- **THEN** SIFT-based detection is used for that call

#### Scenario: Unsupported value is rejected
- **WHEN** the library is imported with `template_detection=bogus`
- **THEN** an error is raised naming `bogus` and listing `orb`, `sift`, `template`

#### Scenario: Case and alias handling
- **WHEN** `template_detection=SIFT` or `template_detection=classic` is given
- **THEN** they resolve to `sift` and `template` respectively

### Requirement: Detection resolution order preserves existing behavior
The detection method for `Image Should Contain Template` SHALL resolve as: the explicit `detection` call argument, else the library-level `template_detection`, else `template`. An omitted or empty `detection` argument SHALL be treated as "not provided". A suite that sets neither SHALL behave exactly as before this change.

#### Scenario: Call argument wins over library setting
- **WHEN** the library sets `template_detection=sift` but a call passes `detection=template`
- **THEN** template matching is used for that call

#### Scenario: Unchanged default for existing suites
- **WHEN** neither `template_detection` nor `detection` is provided
- **THEN** template matching is used, as before

### Requirement: Movement detection is configured independently
The library SHALL keep `movement_detection` and `template_detection` as separate settings, because `movement_detection` additionally supports `text`, which is not a valid template-matching method. Setting `movement_detection` SHALL NOT change the method used by `Image Should Contain Template`.

#### Scenario: movement_detection does not leak into template matching
- **WHEN** the library is imported with `movement_detection=text` and `Image Should Contain Template` is called without `detection`
- **THEN** template matching is used and no error about `text` is raised

### Requirement: Documented movement detection aliases are accepted at import
The `movement_detection` import argument SHALL accept every documented value including the `classic` alias, resolving it to `template`. Type conversion SHALL NOT reject documented aliases before the library validates them.

#### Scenario: classic alias works at import
- **WHEN** a suite imports the library with `movement_detection=classic`
- **THEN** the import succeeds and the effective movement detection method is `template`

### Requirement: Exact template search
`Image Should Contain Template` with `detection=template` SHALL accept a match whose normalized squared difference is within 1e-6 of `threshold`. With `threshold=0.0` it SHALL additionally require that the image region at a candidate position is pixel-identical to the template, checking every position within that tolerance, so float noise from OpenCV neither hides an exact match nor accepts a near-exact one. A failure message SHALL include the raw best match value.

#### Scenario: Exact crop is found
- **WHEN** the template is an exact crop of the image and OpenCV reports a best match value of 2.6e-16
- **THEN** the keyword passes with `threshold=0.0`

#### Scenario: One changed pixel is not exact
- **WHEN** the template differs from the image region by one pixel changed by 4 levels and the match value at that position is 0.0 (as OpenCV 5 reports; simulated in tests)
- **THEN** the keyword fails with `threshold=0.0`

#### Scenario: Reported location of the exact match
- **WHEN** the exact match is not the position with the lowest match value
- **THEN** the keyword reports and draws the exact match's position as integer coordinates

#### Scenario: Tolerant search unaffected
- **WHEN** `threshold=0.1` is given
- **THEN** a match is accepted when the best match value is at most 0.1 plus 1e-6, without a pixel check

### Requirement: orb and sift are deprecated for movement detection
`movement_detection=orb` and `movement_detection=sift` SHALL still be accepted, SHALL log a deprecation warning once per library instance, and SHALL use the image-based movement check that `template` uses. `Image Should Contain Template` SHALL keep supporting `orb` and `sift` unchanged.

#### Scenario: sift for movement
- **WHEN** a comparison uses `move_tolerance=5` and `movement_detection=sift`
- **THEN** a deprecation warning is logged once, and moves and changes are judged as with `template`

#### Scenario: sift for template search
- **WHEN** `Image Should Contain Template` is called with `detection=sift`
- **THEN** it behaves as before, without a deprecation warning
