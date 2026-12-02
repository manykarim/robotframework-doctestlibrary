# Spec Delta

## MODIFIED Requirements

### Requirement: Page-scoped ignore areas apply to all document types
Page-scoped ignore areas (`{"page": N, ...}`) SHALL be applied uniformly for every supported input format, including PCL and PostScript documents, and for every mask type (`area`, `coordinates`, `pattern`, `word_pattern`, `line_pattern`): a mask with `page: N` SHALL affect page N only, and a mask without `page` or with `page: "all"` SHALL affect every page. Pattern masks scoped to another page SHALL NOT trigger OCR of the current page.

#### Scenario: Page-scoped mask on PCL
- **WHEN** a `.pcl` document is compared with an area mask scoped to `page: 1`
- **THEN** the mask is applied to page 1 exactly as it would be for a PDF input

#### Scenario: Coordinates mask for page 2 leaves page 1 compared
- **WHEN** two 2-page PDFs differ only in the top-left corner of page 1 and are compared with a `coordinates` mask over that corner scoped to `page: 2`
- **THEN** the comparison fails on page 1

#### Scenario: Pattern mask for page 2 leaves page 1 compared
- **WHEN** the same PDFs differ in a date on page 1 and a `pattern` mask matching dates is scoped to `page: 2` (also as `word_pattern` and `line_pattern`, and with `page: "2"`)
- **THEN** the comparison fails on page 1

#### Scenario: Unscoped mask applies everywhere
- **WHEN** the same coordinates mask has no `page` key
- **THEN** it masks the corner on both pages and the comparison passes
