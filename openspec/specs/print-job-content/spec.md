# print-job-content Specification

## Purpose

Provides the content of a print job's pages (text, ink coverage, page fingerprints and a reproducible PDF form) for PCL 5, PCL XL and PostScript, so tests can assert and compare what a job prints, also against a PDF or a job in another printer language, and later align and split jobs by content.

## Requirements

### Requirement: Page text is extracted for every supported language
`Get Print Job Text` SHALL return the text of a PCL 5, PCL XL or PostScript job as lines in reading order, page by page. Lines SHALL be ordered top to bottom and characters left to right. Words SHALL be separated by single spaces.

#### Scenario: Resident-font PCL 5 job
- **WHEN** the text of a two-page PCL 5 job that prints "Page one" and "Page two" in a printer-resident font is read
- **THEN** page 1 is `Page one` and page 2 is `Page two`

#### Scenario: PostScript job with a standard font
- **WHEN** the text of a two-page PostScript job that shows "Page 1" and "Page 2" in Helvetica is read
- **THEN** page 1 is `Page 1` and page 2 is `Page 2`

### Requirement: Text from downloaded fonts is decoded, never returned raw
Text drawn with a downloaded font whose character codes are not real characters SHALL be decoded before it is returned or compared. When no method can decode a page, the keyword SHALL fail with an error naming the page. Raw character codes SHALL never be returned or compared as text.

#### Scenario: Driver-generated PCL 5 job
- **WHEN** the text of `testdata/invoice.pcl` is read
- **THEN** it contains the words `Invoice` and `Total`, not the raw codes `!"#$%&`

#### Scenario: OCR is unavailable for a page that needs it
- **WHEN** a page can only be decoded with OCR and Tesseract is not installed
- **THEN** the keyword fails with an error that names the page and says OCR is required

### Requirement: Extraction methods are tried in a fixed order
For each page, text SHALL come from the first method in this order that can decode it:
1. `direct`: fonts that carry real characters;
2. `font_match`: downloaded PCL XL fonts identified by their character widths against installed or configured fonts;
3. `glyph_vote`: downloaded glyphs mapped to characters by OCR majority vote;
4. `ocr`: whole-page OCR, used only for pages without a usable text layer (no glyphs, or glyphs that need OCR but have no measurable shape).

#### Scenario: Identified PCL XL font
- **WHEN** the text of a PCL XL job is read whose downloaded TrueType font matches a font in the configured font directories
- **THEN** its pages report method `font_match` and the decoded text matches that font's characters

#### Scenario: Unidentified downloaded font
- **WHEN** no configured or installed font matches a job's downloaded font
- **THEN** its pages are decoded with method `glyph_vote`

#### Scenario: Page without a text layer
- **WHEN** a page carries only raster graphics
- **THEN** its text comes from method `ocr`

### Requirement: Each page reports its method and confidence
The content of every page SHALL include the extraction method used and a confidence value between 0 and 1. `direct` text SHALL have confidence 1. Pages decoded with `glyph_vote` or `ocr` SHALL report the share of characters whose decoding the OCR evidence supports.

#### Scenario: Mixed methods in one comparison
- **WHEN** a comparison fails between a page decoded with `direct` and a page decoded with `glyph_vote`
- **THEN** the failure message names both methods and the confidence of the `glyph_vote` page

### Requirement: Encoded text from downloaded fonts needs OCR confirmation
Text claimed by a Type3 font, or by a font whose codes are numbered in order of first use, SHALL be accepted as `direct` only when OCR evidence confirms it for at least 90 % of the glyphs OCR could judge. Accents and look-alike characters (`I`/`l`/`1`, `O`/`0`) SHALL count as agreement. Otherwise the font SHALL be decoded with the next method.

#### Scenario: Misleading character map
- **WHEN** a downloaded font's character map labels the driver's sequential codes as `space`, `exclam`, `quotedbl`, …
- **THEN** OCR evidence contradicts the map and the page is decoded with `glyph_vote`

#### Scenario: Honest glyph names
- **WHEN** a PostScript job shows text with a Type3 font whose glyph names are the letters they draw
- **THEN** OCR confirms the names and the page is read with method `direct`

### Requirement: Page OCR reads pages in any orientation
Whole-page OCR SHALL read a page in the quarter-turn orientation in which its text is recognized best, so pages printed rotated or upside down are read.

#### Scenario: Upside-down raster page
- **WHEN** `testdata/invoice_letterformat.pcl`, whose raster content is printed upside down, is read
- **THEN** its text contains `Invoice #: 123` and `Total: $385.00`

### Requirement: Identical glyphs decode identically within a comparison
When two jobs are read for one comparison, glyphs with an identical shape SHALL decode to the same character in both jobs. The OCR evidence for a shape SHALL be pooled across both jobs.

#### Scenario: Same driver, image-only change
- **WHEN** `testdata/invoice.pcl` and `testdata/invoice_no_logo.pcl` (same text, logo removed) are compared with `Compare Print Job Text`
- **THEN** the comparison passes

#### Scenario: Same driver, one character changed
- **WHEN** `testdata/invoice.pcl` is compared with a copy in which one character of a text run is replaced by another glyph of the same font
- **THEN** the comparison fails and reports exactly the line that contains the changed character

### Requirement: Text comparison is page by page
`Compare Print Job Text` SHALL compare the normalized text of the reference and candidate page by page. Pages SHALL be paired by position. It SHALL fail when any page pair differs, or when the page counts differ. Either side MAY be a PDF file.

#### Scenario: Different page counts
- **WHEN** a one-page job is compared with a two-page job whose first page has the same text
- **THEN** the comparison fails and reports the page counts and the unmatched page 2

#### Scenario: Print job against its PDF source
- **WHEN** a print job is compared with a PDF document that has the same text on each page
- **THEN** the comparison passes

### Requirement: Text normalization is configurable
Before comparing, lines SHALL be stripped, runs of whitespace collapsed and empty lines dropped. Lines matching any of the `ignore_patterns` regular expressions SHALL be dropped on both sides. With `case_sensitive=False`, letter case SHALL be ignored.

#### Scenario: Volatile date line
- **WHEN** two jobs differ only in a line `Date: 2026-11-28` vs `Date: 2026-11-29`, and `ignore_patterns=Date: .*` is given
- **THEN** the comparison passes

#### Scenario: Default is exact
- **WHEN** the same jobs are compared without `ignore_patterns`
- **THEN** the comparison fails and reports the date line

### Requirement: A similarity threshold allows near matches
`Compare Print Job Text` SHALL accept a `similarity` between 0 and 1 (default 1). A page pair whose text similarity ratio is at least the threshold SHALL count as equal. The message SHALL report the ratio of every page pair that fails.

#### Scenario: Cross-language near match
- **WHEN** two pages whose text differs in one character out of 200 are compared with `similarity=0.99`
- **THEN** the comparison passes

#### Scenario: Threshold not met
- **WHEN** the same pages are compared with the default `similarity`
- **THEN** the comparison fails and reports the page's similarity ratio

### Requirement: Text differences are reported as changed lines
A failing text comparison SHALL report, per differing page, the removed and the added lines in the form `page N: - <reference line>` and `page N: + <candidate line>`. It SHALL report at most 20 lines and state how many were omitted.

#### Scenario: Changed total
- **WHEN** page 2 of the candidate shows `Total: 13.00` where the reference shows `Total: 12.00`
- **THEN** the message contains `page 2: - Total: 12.00` and `page 2: + Total: 13.00`

### Requirement: Expected text can be asserted without a reference
`Print Job Should Contain Text` SHALL pass when every expected string occurs in the job's text, either on the given `page` or on any page. With `regex=True`, the expected values SHALL be treated as regular expressions. It SHALL fail and name every expected value that was not found. `Get Print Job Text` SHALL also support the library's assertion operators.

#### Scenario: Expected strings on one page
- **WHEN** `Print Job Should Contain Text` is called with `Invoice` and `Total` for page 1 of `testdata/invoice.pcl`
- **THEN** it passes

#### Scenario: Missing string
- **WHEN** it is called with `Credit note` for the same job
- **THEN** it fails and names `Credit note`

### Requirement: Content model exposes per-page fingerprints
`Get Print Job Content` SHALL return, for each page:
- the page number and the index of the job it belongs to (or none when unknown);
- the text lines, method and confidence;
- a text fingerprint of the normalized text;
- an image fingerprint of the rendered page;
- the ink coverage.

It SHALL also return the renderer name and version.

#### Scenario: Two concatenated jobs
- **WHEN** the content of a file holding a one-page PCL 5 job followed by a one-page PCL XL job is read
- **THEN** page 1 belongs to job 0, page 2 belongs to job 1, and each page has a text and an image fingerprint

#### Scenario: Equal pages have equal fingerprints
- **WHEN** the content of two jobs with identical pages is read
- **THEN** the text and image fingerprints of each page pair are equal

### Requirement: Print jobs convert to a reproducible PDF
`Convert Print Job To Pdf` SHALL convert a PCL or PostScript job to a PDF file and return its path. Converting the same job twice with the same renderer version SHALL produce byte-identical files. Conversion errors and conversions that produce no pages SHALL fail the keyword.

#### Scenario: Repeated conversion
- **WHEN** `testdata/invoice.pcl` is converted twice
- **THEN** both PDF files are byte-identical and have one page

#### Scenario: Empty job
- **WHEN** an empty `.pcl` file is converted
- **THEN** the keyword fails with an error stating that no pages were produced

### Requirement: Ink coverage is compared per page and channel
`Compare Print Job Ink Coverage` SHALL compare the per-page cyan, magenta, yellow and black coverage of two jobs. It SHALL fail when any channel of any page differs by more than `tolerance` (default 0.005, a fraction of the page area), or when the page counts differ. The message SHALL name the page, channel and both values.

#### Scenario: Logo removed
- **WHEN** `testdata/invoice.pcl` is compared with `testdata/invoice_no_logo.pcl`
- **THEN** the comparison fails and names page 1 and at least one channel

#### Scenario: Same job
- **WHEN** a job is compared with itself
- **THEN** the comparison passes

### Requirement: Colour pages are detected
`Print Job Should Be Monochrome` SHALL fail when the rendered pixels of any page (or of the given `page`) contain colour, that is, red, green and blue values that differ by more than a tolerance. The message SHALL name every coloured page.

#### Scenario: Grey-only invoice
- **WHEN** `testdata/invoice.pcl` is checked
- **THEN** the check passes

#### Scenario: Red rectangle
- **WHEN** a PostScript job that fills a red rectangle on page 2 is checked
- **THEN** the check fails and names page 2
