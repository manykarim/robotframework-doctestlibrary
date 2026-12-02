# mask-validation Specification

## Purpose

Which mask definitions and mask sources the comparison keywords accept, and how they report invalid masks and unknown keyword arguments, so that a mistake never silently changes what is compared.

## Requirements

### Requirement: Masks are validated before comparing
Every mask SHALL be validated before any page is processed. An invalid mask SHALL raise `ValueError` naming its position, its content and the problem, with a suggestion for a close misspelling. A `type` of `coordinate` SHALL be accepted as `coordinates`. Additional keys such as `name` SHALL be allowed.

#### Scenario: Misspelled location
- **WHEN** a comparison uses `{"type": "area", "location": "botom", "percent": 10}`
- **THEN** it raises `ValueError` naming `botom` and the valid locations, instead of masking the whole page

#### Scenario: Unknown type
- **WHEN** a mask has `"type": "areaa"`
- **THEN** it raises `ValueError` suggesting `area`

#### Scenario: Documented alias
- **WHEN** a mask has `"type": "coordinate"` with numeric x, y, width and height
- **THEN** it is applied as a `coordinates` mask

#### Scenario: Unknown unit
- **WHEN** a coordinates mask has `"unit": "inch"`
- **THEN** it raises `ValueError` naming the unit and the valid units

#### Scenario: Invalid page
- **WHEN** a mask has `"page": "first"` or `"page": 0`
- **THEN** it raises `ValueError` saying that page is a page number or "all"

### Requirement: Mask validation rules
`type` SHALL be one of area, coordinates, pattern, word_pattern or line_pattern. An `area` mask SHALL have `location` top, bottom, left or right and `percent` from 0 to 100. A `coordinates` mask SHALL have numeric `x`, `y`, `width`, `height` and `unit` px (default), mm, cm or pt. A pattern mask SHALL have a non-empty `pattern` that compiles and numeric offsets. `page` SHALL be a positive integer, a numeric string or "all".

#### Scenario: Pattern that does not compile
- **WHEN** a `pattern` mask has `"pattern": "[0-9"`
- **THEN** it raises `ValueError` naming the regular-expression error

#### Scenario: Valid masks of the repository
- **WHEN** the mask files in `testdata/` and `utest/testdata/` are validated
- **THEN** all of them are accepted

### Requirement: Mask sources are combined and must exist
A `placeholder_file` that does not exist, cannot be read or is not valid JSON SHALL raise an error naming the file. When both `placeholder_file` and `mask` are given, their masks SHALL be combined. A `mask` string that is a path ending in `.json` SHALL be loaded as a mask file. An invalid entry in the `location:percent` shorthand SHALL raise `ValueError`.

#### Scenario: Missing mask file
- **WHEN** `Compare Images` is called with `placeholder_file=does_not_exist.json`
- **THEN** it fails with an error naming `does_not_exist.json`

#### Scenario: File and inline mask
- **WHEN** `placeholder_file` masks the bottom 10% and `mask=top:10` masks the top 10%
- **THEN** both areas are masked

#### Scenario: Mask file given as mask
- **WHEN** `Compare Images` is called with `mask=masks.json` and the file exists
- **THEN** the masks in the file are applied

#### Scenario: Invalid shorthand entry
- **WHEN** the mask is `top:10;botom:5`
- **THEN** it raises `ValueError` naming `botom`

### Requirement: Unknown keyword arguments are reported
`Compare Images`, the web keywords that forward to it, `Compare Pdf Documents` and `Compare Pdf Structure` SHALL log a warning naming every keyword argument they do not know, with a suggestion for a close match, and continue. `Compare Pdf Documents` SHALL raise `ValueError` for an unknown `compare` facet, naming it and the valid facets.

#### Scenario: Misspelled threshold
- **WHEN** `Compare Images` is called with `treshold=0.5`
- **THEN** a warning says that `treshold` is unknown and suggests `threshold`

#### Scenario: Unknown facet
- **WHEN** `Compare Pdf Documents` is called with `compare=struture`
- **THEN** it raises `ValueError` suggesting `structure` instead of comparing nothing

#### Scenario: Known options stay silent
- **WHEN** `Compare Images` is called only with documented options, including `printing_papersize` and the LLM options
- **THEN** no warning is logged

### Requirement: Dashboard validates masks it feeds to the engine
Mask preview, recompare and save in the dashboard SHALL validate masks with the library's validator and answer with a client error naming the problem. Loading an existing mask file SHALL NOT validate it, so a broken file can be opened and repaired.

#### Scenario: Saving an invalid mask
- **WHEN** the editor saves a mask with `"location": "botom"`
- **THEN** the server answers 4xx with the validation message and does not write the file
