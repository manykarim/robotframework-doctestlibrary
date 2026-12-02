# input-robustness Specification

## Purpose

How comparisons treat inputs that cannot be compared as given (documents without pages, file paths with non-ASCII characters) and the files they write for parallel (pabot) runs, so that such inputs fail clearly instead of passing, crashing or losing output.

## Requirements

### Requirement: Documents without pages are rejected
`Compare Images`, `Compare Pdf Documents`, `Compare Pdf Structure` and `Image Should Contain Template` SHALL fail with an error naming the document and saying it has no pages when the reference or the candidate has 0 pages. In `Compare Images` and `Compare Pdf Documents`, a page-count mismatch SHALL fail as a test failure that names both counts. `DocumentRepresentation` and `Get Text From Document` SHALL keep their behaviour.

#### Scenario: Both documents have no pages
- **WHEN** `Compare Images` compares two PDFs that each have 0 pages
- **THEN** the keyword fails with a message that the reference has no pages

#### Scenario: Empty candidate
- **WHEN** a 1-page reference is compared with a 0-page candidate
- **THEN** the keyword fails with a message that the candidate has no pages

#### Scenario: Page-count mismatch
- **WHEN** `Compare Images` compares a 1-page reference with a 2-page candidate
- **THEN** the keyword fails with an `AssertionError` naming "reference 1" and "candidate 2"

#### Scenario: Text of an empty PDF
- **WHEN** `Get Text From Document` reads a 0-page PDF
- **THEN** it returns an empty string as before

### Requirement: Reference runs never promote an empty candidate
A reference run in `VisualTest` and `PdfTest` SHALL check that the candidate can be opened and has at least one page before saving it as the reference, whether the reference is missing, empty or differs. A candidate that fails the check SHALL fail the keyword and SHALL NOT create or overwrite the reference. An existing reference without pages SHALL be replaced by a valid candidate during a reference run.

#### Scenario: Missing reference and empty candidate
- **WHEN** `reference_run` is on, the reference file does not exist and the candidate PDF has 0 pages
- **THEN** the keyword fails and no reference file is created

#### Scenario: Empty reference is repaired
- **WHEN** `reference_run` is on, the existing reference PDF has 0 pages and the candidate has 1 page
- **THEN** the candidate is saved as the reference and the keyword passes

### Requirement: Screenshot links survive pabot artifact copying
When screenshots are written as files, the log SHALL link the file name that was written, relative to the output directory, with no prefix added for the pabot queue index, so that pabot's link rewriting matches the copied artifact. When the write fails, the library SHALL log a warning naming the path and SHALL NOT log a link to the missing file.

#### Scenario: Default pabot artifacts
- **WHEN** a failing comparison runs under pabot with `--artifacts jpg,png --artifactsinsubfolders`
- **THEN** every screenshot link in the merged log resolves to an existing file

#### Scenario: Write failure
- **WHEN** the screenshot cannot be written
- **THEN** a warning names the path and no `<img>` link to it is logged

### Requirement: Image files are read and written with Unicode paths
Every image file the library reads or writes (input images, rendered print-job pages, screenshots, result-sidecar images, dashboard renders) and the EAST model file SHALL be accessed through the platform's Unicode file API, with OpenCV used only to encode and decode. Paths with non-ASCII characters SHALL behave like ASCII paths on every OS.

#### Scenario: Input under a non-ASCII folder on Windows
- **WHEN** `Compare Images` reads `Bestätigung/red.png` on Windows
- **THEN** the image loads and the comparison runs

#### Scenario: Output directory with umlauts
- **WHEN** Robot's output directory is `Ergebnisse_äöü` and a comparison fails
- **THEN** every linked screenshot and every sidecar image exists on disk

#### Scenario: Non-ASCII TEMP for print jobs
- **WHEN** the TEMP directory contains a non-ASCII character and a PCL job is compared
- **THEN** the rendered pages load and the comparison runs
