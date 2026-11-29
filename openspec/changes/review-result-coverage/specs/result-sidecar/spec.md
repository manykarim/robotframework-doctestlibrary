# Spec Delta

## MODIFIED Requirements

### Requirement: Opt-in machine-readable comparison result
`VisualTest` and `PdfTest` SHALL accept a `result_json` option (constructor argument and `Set Result Json` keyword, default off). When enabled, every comparison keyword SHALL write a JSON sidecar to `{OUTPUT_DIR}/doctest_results/{uuid}.json` and log exactly one INFO message of the form `DOCTEST_RESULT: <path relative to OUTPUT_DIR>`, for both passing and failing comparisons.

#### Scenario: Failing image comparison emits sidecar
- **WHEN** `Compare Images` runs with `result_json=True` on two differing images
- **THEN** a sidecar file exists under `doctest_results/`, its `status` is `FAIL`, and the log contains one `DOCTEST_RESULT:` message pointing to it

#### Scenario: Passing comparison emits sidecar
- **WHEN** `Compare Images` runs with `result_json=True` on identical images
- **THEN** a sidecar with `status` `PASS` and per-page records (score, no diff images) is written

#### Scenario: Disabled by default
- **WHEN** a comparison runs without `result_json` and without `${DOCTEST_RESULT_JSON}`
- **THEN** no `doctest_results/` directory is created and no `DOCTEST_RESULT:` message is logged

### Requirement: Separate per-page renderings for review
When `result_json` is enabled, the library SHALL save separate reference and candidate renderings per page (and the diff image for failing pages) as lossless PNG regardless of `screenshot_format`, and reference them from the page records. Baseline results of the web keywords compare nothing and SHALL carry only the capture rendering and its thumbnail.

#### Scenario: Failing PDF comparison saves review images
- **WHEN** `Compare Images` on a multi-page PDF pair fails on a page with `result_json=True`
- **THEN** that page's record references existing PNG files for reference, candidate, and diff renderings, each loadable and matching the page dimensions

#### Scenario: PdfTest emits document-level sidecars
- **WHEN** `Compare Pdf Documents` (text/structure comparison) runs with `result_json=True`
- **THEN** a sidecar with overall status, facet differences as notes, and document descriptors is written; per-page records are reserved for visual comparisons

#### Scenario: Missing web baseline
- **WHEN** a web keyword records a missing baseline with `result_json=True`
- **THEN** its page record references the capture as `candidate` and a `thumb`, and no reference or diff rendering

### Requirement: Highlighted renderings and thumbnails
Failing page records SHALL additionally reference a `candidate_with_diff` PNG (the clean candidate rendering with the page's diff regions outlined) and a small `thumb` PNG derived from it. Baseline results, which have no diff regions, SHALL reference only the `thumb`.

#### Scenario: Failing page ships highlighted images
- **WHEN** a comparison fails with `result_json` enabled
- **THEN** the failing page's images include existing `candidate_with_diff` and `thumb` files, and the highlighted candidate differs from the clean candidate

## ADDED Requirements

### Requirement: Run-wide result switch
Every DocTest library that writes sidecars SHALL honour the Robot variable `${DOCTEST_RESULT_JSON}`, read when the comparison runs. An explicit `result_json` import argument or `Set Result Json` call SHALL take precedence over the variable, including an explicit false. `DocTest.PrintJobTests`, which has no import arguments, SHALL be switched by the variable alone.

#### Scenario: Variable enables every library
- **WHEN** a run uses `--variable DOCTEST_RESULT_JSON:True` and imports `VisualTest`, `PdfTest`, `WebVisualTest` and `PrintJobTests` without `result_json`
- **THEN** comparisons of all four libraries write sidecars

#### Scenario: Explicit false wins
- **WHEN** `${DOCTEST_RESULT_JSON}` is true and `VisualTest` or `WebVisualTest` is imported with `result_json=False`
- **THEN** that library's comparisons write no sidecar

#### Scenario: Suite-level switch
- **WHEN** a suite sets `${DOCTEST_RESULT_JSON}` to true with `Set Suite Variable` before a print-job comparison
- **THEN** that comparison writes a sidecar

### Requirement: Switches follow Robot truth rules
The `result_json` import argument and the Robot variables `${REFERENCE_RUN}` and `${DOCTEST_RESULT_JSON}` SHALL be interpreted with Robot Framework's truth rules. The strings `False`, `No`, `Off`, `0`, `None` and the empty string (any case) SHALL count as false.

#### Scenario: Reference run switched off on the command line
- **WHEN** a run uses `--variable REFERENCE_RUN:False` and `Compare Images` finds a difference
- **THEN** the reference is not overwritten and the keyword fails

#### Scenario: String false as import argument
- **WHEN** `DocTest.WebVisualTest` is imported with `result_json=False` written as plain Robot text
- **THEN** no sidecar is written

### Requirement: Print-job comparison sidecars
When sidecars are enabled, `Compare Print Jobs`, `Compare Print Job Tickets`, `Compare Print Job Text` and `Compare Print Job Ink Coverage` SHALL each write one sidecar, for passing and failing comparisons. The sidecar SHALL carry the keyword, `library` `DocTest.PrintJobTests`, the overall status, both document descriptors, the comparison settings, and no per-page records.

#### Scenario: Failing text comparison
- **WHEN** `Compare Print Job Text` with sidecars enabled finds a changed line on page 2
- **THEN** one sidecar with `status` `FAIL` is written and one `DOCTEST_RESULT:` message points to it

#### Scenario: Passing ink comparison
- **WHEN** `Compare Print Job Ink Coverage` with sidecars enabled passes
- **THEN** a sidecar with `status` `PASS`, the tolerance in its settings and no facets is written

### Requirement: Print-job findings as facets
A print-job sidecar SHALL record each finding as a facet `{facet, description, details, data}`. Findings that belong to a page SHALL be grouped into one facet per page, with the page number in `data`. Findings for the whole job SHALL form one job-level facet. The facet name SHALL be `properties`, `ticket`, `text` or `ink`.

#### Scenario: Ticket differences on two pages
- **WHEN** `Compare Print Job Tickets` reports `page 1: duplex` and `page 3: input_tray` differences with sidecars enabled
- **THEN** the sidecar has two `ticket` facets whose `data.page` values are 1 and 3, each listing its own differences in `details`

#### Scenario: Property differences
- **WHEN** `Compare Print Jobs` finds a different page orientation on page 2 and a different page count
- **THEN** the sidecar has a `properties` facet for page 2 and a job-level `properties` facet naming both page counts

### Requirement: Document descriptors without a file
A document descriptor's `path` SHALL be optional and SHALL be absent when the compared input is not a file, such as a ticket dictionary. When the input was downloaded from a URL, the descriptor SHALL record that `url`. Consumers SHALL parse sidecars without these fields exactly as before.

#### Scenario: Ticket dictionary input
- **WHEN** `Compare Print Job Tickets` compares a ticket dictionary returned by `Get Print Job Ticket` with a file, with sidecars enabled
- **THEN** the reference descriptor has no `path` and the candidate descriptor has the file path

#### Scenario: Reference given as a URL
- **WHEN** `Compare Images` compares a reference URL with a local candidate, with sidecars enabled
- **THEN** the reference descriptor records the URL

### Requirement: Detected document format
Each document descriptor SHALL record `format` (`pcl5`, `pclxl`, `ps`, `pdf` or `image`) detected from the file content, after any job control prefix such as PJL. When the content matches none of these, `format` SHALL be absent.

#### Scenario: PJL-wrapped PCL XL spool file
- **WHEN** a job named `job.prn` that starts with PJL and enters PCL XL is compared with sidecars enabled
- **THEN** its descriptor records `format` `pclxl`

#### Scenario: Unknown content
- **WHEN** a compared file is neither a print job, a PDF nor an image
- **THEN** its descriptor has no `format`

### Requirement: Complete LLM assessment in sidecars
When an LLM assessment ran for a comparison, the sidecar's `llm` object SHALL contain the decision, reason, confidence and notes the model returned. This SHALL hold for `VisualTest`, `PdfTest` and the web keywords.

#### Scenario: PDF comparison with LLM
- **WHEN** `Compare Pdf Documents With Llm` runs with sidecars enabled
- **THEN** the sidecar's `llm` object holds the decision, reason, confidence and notes
