# Tasks

## 1. Switches and sidecar schema

- [x] 1.1 Add one helper that reads a Robot switch variable with Robot's truth rules, and use it for `${REFERENCE_RUN}` in `VisualTest` and `PdfTest` (design D2). Verify with unit tests: `False`, `no`, `0` and empty are false; `True` and `yes` are true. A `--variable REFERENCE_RUN:False` acceptance run no longer overwrites a reference.
- [x] 1.2 Make `result_json` `Optional[bool] = None` on `VisualTest` and `PdfTest`, and parse a non-`None` value, including the string forwarded by `WebVisualTest`'s `**kwargs`, with the same helper. `None` follows `${DOCTEST_RESULT_JSON}`, read at comparison time, and `Set Result Json` sets an explicit value. Verify with unit tests for `VisualTest`, `PdfTest` and `WebVisualTest`: variable on; explicit false over variable on, also as the string `"False"`; `Set Suite Variable` taking effect. Also check that the libdoc of each library documents the import argument.
- [x] 1.3 Make `DocumentRef.path` optional in the dashboard sidecar model, and add `url` for inputs downloaded from a URL in `VisualTest`, `PdfTest` and `PrintJobTests`. Write `format` from content detection (design D4): magic bytes for PDF and images, then the first `split_jobs` segment for print jobs, and no `format` for unknown content. Verify:
  - the sidecar contract test passes;
  - a descriptor without a path parses;
  - a PJL-wrapped PCL XL job (`invoice_diff_format.pcl`, and a copy named `job.prn`) records `pclxl`;
  - a PNG records `image`, and unknown bytes record no format;
  - a URL reference records its `url`.
- [x] 1.4 Build the sidecar `llm` object (decision, reason, confidence, notes) in one helper used by `VisualTest` and `PdfTest`, and pass it from `PdfTest` (design D10). Verify with unit tests using a stubbed LLM decision for both libraries.

## 2. Print-job sidecars

- [x] 2.1 Add a facet builder that groups `page N: …` findings from the ticket, text and ink helpers into one facet per page and puts the rest into a job-level facet. Refactor `compare_properties` to return its difference dictionaries and group them by the page carried in the value, keeping its log output and error (design D3). Verify with unit tests on the real messages and dictionaries of all four helpers, including a page-count difference.
- [x] 2.2 Write sidecars from `Compare Print Jobs`, `Compare Print Job Tickets`, `Compare Print Job Text` and `Compare Print Job Ink Coverage` when `${DOCTEST_RESULT_JSON}` is true. Include `${OUTPUT DIR}` and the pabot index, the settings, both descriptors (no path for ticket dictionaries), the facets, and one `DOCTEST_RESULT:` message. Verify with unit tests for pass and fail for each keyword, plus an acceptance test in `atest/PrintJobs.robot` that checks a sidecar file exists. Update the keyword docs and the README's print-job section.

## 3. Web results

- [x] 3.1 Add private instance state to `VisualTest` that, during a web keyword's retry loop, names the sidecar after the web keyword, defers the `DOCTEST_RESULT:` log line and records the written sidecar and image folder (design D6). Delete superseded attempt files before each retry, set `context.attempts`, and log once from `finally`. Verify with fake-adapter unit tests: a pass on attempt 3 leaves one sidecar with `attempts: 3`; a final failure leaves one `FAIL` sidecar; a rendering-only accept leaves one sidecar. Each case logs exactly one message.
- [x] 3.2 Add `on_missing_baseline=create|fail` (case-insensitive) as import argument, per-call argument and `${DOCTEST_ON_MISSING_BASELINE}`, with reference runs evaluated first (design D7). Write baseline sidecars with `context.baseline` set to `created`, `updated` or `missing`, carrying only the `candidate` and `thumb` images. Verify with unit tests for:
  - each policy;
  - a reference run with a missing baseline;
  - an unknown value rejected at import, and an unknown variable value rejected at the first keyword;
  - no file created under `fail`.

  Add an acceptance test in `atest/web/browser_vrt.robot` for `fail` with a mistyped name.
- [x] 3.3 With `dom_analysis`, write the capture's DOM snapshot beside the capture and record `context.dom_snapshot` relative to `${OUTPUT DIR}` (design D9). Verify with a unit test that the file exists and that the sidecar path resolves against the output directory.
- [x] 3.4 Document the policy, the variables and the single-result behaviour in `docs/web-visual-testing.md`, the README web section and the libdoc. Regenerate the keyword surface baselines for the per-call argument. Verify that `check_docs` and the keyword surface tests pass.

## 4. Dashboard collection and storage

- [x] 4.1 Replace `DOCTEST_LIBRARIES` with the collection rule from design D1. A keyword is collected by its `DocTest.` prefix and `Compare` name, or by a result message in its own body or control structures, and collection doesn't descend into collected keywords. Verify with ingest unit tests on real `output.xml` fixtures: a web keyword, a print-job keyword, an `AS` alias, and a user keyword wrapping two comparisons, which must give two comparisons.
- [x] 4.2 At ingest, add nullable columns for `rendering_only`, the DOM verdict, `llm_decision` and the baseline event, using the existing additive `ALTER TABLE` pattern. Rows marked `rendering_only` must stay selectable. Verify with unit tests:
  - an `accept_rendering_only` pass is stored as PASS with the flag and doesn't block `doctest-dashboard gate`;
  - a `missing` baseline blocks the gate until it is accepted;
  - an old database upgrades in place.
- [x] 4.3 Add server-side grid filters for rendering-only, DOM identical, LLM `approve` and each baseline event, and a thumbnail fallback to the first page with an image. Verify with API tests for totals and pagination across filters, and for a passing new baseline that has a thumbnail.

## 5. Dashboard review

- [x] 5.1 Gate accept on promotable references (design D4):
  - 403 for paths outside the roots;
  - 409 for a missing path, a recorded `url`, or differing recorded formats;
  - create a missing reference and its directories after checking the nearest existing ancestor.

  Verify with review unit tests: cross-format, ticket dictionary, URL reference, the existing outside-roots 403 test, same-format PCL 5 promotion with hashes, and a `missing` web baseline in a non-existent split directory created by accept.
- [x] 5.2 Extend run-level accept to rendering-only rows that are not yet accepted (design D8). Verify with an API test: a run with two failures and three rendering-only rows promotes five, each with its own decision.
- [x] 5.3 Allow recompare only for visual sidecars without a baseline event whose reference exists, returning 409 otherwise for single and batch recompare. Expose `recompare_allowed` in the comparison detail (design D5). Verify with API tests for a print-job, a PdfTest and a `missing` baseline comparison, and a regression test that image recompare still works.
- [x] 5.4 On accept, copy `context.dom_snapshot` to the reference path with its extension replaced by `.dom.json`, after a root check (design D9). Verify with a unit test that, after the accept, the DOM verdict for the same snapshot is `identical`.
- [x] 5.5 In the UI:
  - add the findings view for sidecars without pages: facets grouped by page, settings and both descriptors with their formats, no viewer or page actions;
  - add the single-image view for baseline sidecars;
  - add the "New", "Updated" and "Missing baseline" badges;
  - add the assessment panel (LLM and DOM), grid badges and filter controls;
  - enable run-level accept for rendering-only rows;
  - hide recompare in `ComparisonView.tsx` and `MaskEditor.tsx` where it isn't allowed.

  Verify with end-to-end journeys:
  - review of a failed print-job text comparison;
  - a refused cross-format accept;
  - the new-baseline filter with its single image;
  - accepting a missing baseline, after which the gate passes;
  - the rendering-only filter followed by accept;
  - no recompare button for a print-job comparison.

  Update `docs/dashboard.md` and verify that the frontend build and the wheel-parity gate pass.

## 6. Integration

- [x] 6.1 Run the full unit and acceptance suites on Windows and in the Linux CI image, one at a time. Then ingest the real `atest` output, covering web, print jobs, PDFs and images, into a fresh dashboard. Verify: every DocTest comparison keyword in that run appears as a comparison with no unexpected degraded rows, and `doctest-dashboard gate` reports the expected count.
- [x] 6.2 Validate the change with `openspec validate review-result-coverage --strict`, and get CI to pass on the pull request.
