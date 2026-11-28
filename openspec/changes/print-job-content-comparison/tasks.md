# Tasks

## 1. Fixtures

- [x] 1.1 Extend `utest/testdata/printjobs/make_fixtures.py` with content fixtures:
  - `content_invoice_one_char.pcl`: `testdata/invoice.pcl` with one byte of one text run (found with `iter_pcl5` `text` tokens) replaced by another code of the same soft font;
  - `content_date_a.ps` / `content_date_b.ps`: identical except for a `Date: 2026-11-28` / `Date: 2026-11-29` line;
  - `content_total_a.ps` / `content_total_b.ps`: two pages, page 2 shows `Total: 12.00` / `Total: 13.00`;
  - `content_near_a.ps` / `content_near_b.ps`: one page of about 200 characters differing in one character;
  - `content_two_jobs.pcl`: a UEL-separated one-page PCL 5 job followed by a one-page PCL XL job;
  - `content_red_page2.ps`: two pages, page 2 fills a red rectangle;
  - `content_raster.pcl`: one page carrying only a PCL raster image of the text `TASTE TEST`;
  - `content_type3_names.ps`: a Type3 bitmap font whose glyph names are the real letters (`/A /E /S /T`);
  - `content_pages.pdf`: a PDF (written with PyMuPDF) with `Page 1` / `Page 2`, matching `ps_09_two_pages.ps`.

  Verify the fixture byte-equality test passes with the regenerated set, and that each PostScript fixture renders without error in Ghostscript.

## 2. Conversion and renderer version

- [x] 2.1 Move the renderer checks of `_render_print_job()` (exit status, error markers, zero pages, structural PCL page count) into a shared helper used by both rendering and conversion. Verify the existing `utest/test_print_job_rendering.py` and the rendering acceptance tests pass unchanged.
- [x] 2.2 Add `renderer_version(path)` (Ghostscript `--version`, GhostPCL `-h` → `Version: X.Y.Z`, cached per path) and log `Rendered <file> with <renderer> <version>` from rendering and conversion. Verify with unit tests on mocked outputs of both tools, and with a real run that the log names GhostPCL and its version.
- [x] 2.3 Implement the conversion to PDF (design D1): deterministic flags, paper default, private temp directory, in-process cache (key = file SHA-256 + renderer path/version + paper default, 16 entries), PDF input passed through. Verify:
  - two conversions of `testdata/invoice.pcl` are byte-identical with 1 page;
  - an empty `.pcl` fails with the no-pages error;
  - a second call for the same file does not start the renderer (mocked call count).
- [x] 2.4 Implement the Ghostscript-version warning (D9) in `Compare Images` and in the text comparison. Verify with unit tests:
  - a PDF with Producer `GPL Ghostscript 9.56.1` against a job rendered with a mocked 10.08.0 logs a WARN naming both versions and does not change the result;
  - a PDF from another producer logs nothing.

## 3. Glyph model and lines

- [x] 3.1 Read glyphs per page from `get_texttrace()`: font xref, code, origin, and shape id (SHA-1 of the Type3 CharProc stream, or `(font, code)` otherwise). Take each glyph's ink box from MuPDF's accurate glyph bounding boxes, matched to the trace by origin (D2). Verify:
  - `invoice.pcl` and `invoice_no_logo.pcl` share all their shape ids;
  - `invoice.pcl` and `invoice.ps` share none;
  - at least 90 % of the drawn glyphs of `invoice.pcl` have an ink box, each with a non-zero height.
- [x] 3.2 Build lines (baseline grouping, x order, gap-based spaces). Verify `pcl5_two_pages.pcl` and `ps_09_two_pages.ps` give `Page one`/`Page two` and `Page 1`/`Page 2` with method `direct` and confidence 1.

## 4. Glyph table and voting

- [x] 4.1 Implement the shared `GlyphTable` and OCR voting at 300 dpi, with blank glyphs as spaces, early stop (≥ 3 votes, two-thirds majority) and confidence (D4). Verify:
  - `testdata/invoice.pcl` text contains the lines `Invoice #: 123` and `Item Price`, method `glyph_vote`, confidence ≥ 0.9;
  - with one table fed by `invoice.pcl` and `invoice_no_logo.pcl`, every shared shape decodes to the same character in both.
- [x] 4.2 Implement the claimed-encoding check (90 % agreement, accents and look-alikes tolerated) for Type3 fonts and fonts whose codes are numbered in order of first use. Verify:
  - the sequential map of `invoice.pcl` is rejected, giving `glyph_vote`;
  - a Type3 font with honest names (a generated PostScript fixture defining a Type3 font with `/A /B …` glyphs drawn as those letters) is accepted as `direct`.
- [x] 4.3 Implement whole-page `ocr` (in the orientation that reads best) for pages without a usable text layer, and the "OCR required" error when Tesseract is missing. Verify:
  - `content_raster.pcl` gives `TASTE TEST` with method `ocr`;
  - with `pytesseract` mocked as missing, `invoice.pcl` fails with an error naming page 1, and `pcl5_two_pages.pcl` still succeeds.

## 5. PCL XL font matching

- [x] 5.1 Add `with_data=False` to `iter_pclxl()`, yielding embedded data as `XL_EMBEDDED_DATA` after its operator. Decode the `ReadChar` glyph id and advance width per the PCL XL Feature Reference character data formats, and correct the experiment's offsets if they differ. Verify:
  - the default output of `iter_pclxl()`, `read_pclxl_pages()` and the ticket tests is unchanged;
  - `invoice_diff_format.pcl` yields its `ReadChar` blocks with glyph ids and advances.
- [x] 5.2 Implement candidate fonts (D6: `font_dirs` plus platform directories, advances and characters read from the TrueType `hmtx`/`cmap` tables, cached per file) and matching (offset −4…+4, ≥ 95 % agreement within ±1/1000 em). Verify:
  - on a machine with Arial, `invoice_diff_format.pcl` matches Arial/Arial Bold (the test skips when Arial is absent);
  - a synthetic PCL XL fixture built at test time from any TrueType font found on the machine matches that font through `font_dirs` (the test skips only when no TrueType font exists).
- [x] 5.3 Decode matched PCL XL pages from `Text` runs (`SetCursor`/`SetCursorRel`, `XSpacingData`, line grouping). Fall back to `glyph_vote` when any font on a page is unmatched. Verify:
  - with Arial, `invoice_diff_format.pcl` page 1 contains `Invoice` with method `font_match`;
  - with `font_dirs` pointing to an empty directory and platform fonts disabled, it uses `glyph_vote`.

## 6. Content model, ink and colour

- [x] 6.1 Implement `PrintJobContent`/`PageContent` with `as_dict()`, text fingerprint, 16×16 dHash image fingerprint at 36 dpi, and job membership from per-section structural page counts (D8). Verify:
  - `content_two_jobs.pcl` assigns page 1 to job 0 and page 2 to job 1;
  - identical jobs give equal fingerprints;
  - a mismatching structural count gives `job` `None` with a warning.
- [x] 6.2 Implement ink coverage from one `inkcov` run per job, one line per page, with the conversion's checks. Verify `invoice.pcl` and `invoice_no_logo.pcl` give one page each with different C values (0.0594 vs 0.0569 within ±0.001 with GhostPCL 10.08.0).
- [x] 6.3 Implement the monochrome check (72 dpi RGB, spread > 16, more than 0.01 % of pixels). Verify `invoice.pcl` is monochrome, and `content_red_page2.ps` is coloured on page 2 only.

## 7. Text comparison

- [x] 7.1 Implement normalization (strip, collapse, drop empty lines, `ignore_patterns` with `re.search`, casefold), `pair_pages` (by position), similarity, and the report (`page N: - …` / `page N: + …`, method/confidence/ratio summary, 20-line cap, page-count line) (D7). Verify the spec scenarios as unit tests:
  - the date pair passes with `ignore_patterns=Date: .*` and fails without it;
  - the total pair reports `page 2: - Total: 12.00` and `page 2: + Total: 13.00`;
  - the near pair passes with `similarity=0.99` and reports its ratio at the default;
  - a 1-page vs 2-page comparison reports both page counts and page 2;
  - `invoice.pcl` vs `invoice_no_logo.pcl` passes;
  - `invoice.pcl` vs `content_invoice_one_char.pcl` reports exactly one changed line pair;
  - `ps_09_two_pages.ps` vs `content_pages.pdf` passes.

## 8. Keywords

- [x] 8.1 Add the seven keywords of design D10 to `DocTest/PrintJobTests.py`, with keyword docs and examples. `Get Print Job Text` uses `assertionengine` operators, and list arguments accept a list or a single string. Verify:
  - unit tests cover every keyword's pass and fail path from the spec;
  - `Convert Print Job To Pdf` writes `<OUTPUT_DIR>/<stem>.pdf` by default;
  - the keyword-surface and signature baselines regenerate with additions only.

## 9. Packaging, quality gates, acceptance and docs

- [x] 9.1 Add `DocTest/PrintJobContent.py` to the wheel and sdist baselines. Verify the parity gate passes on a fresh `uv build`, `uvx ruff check DocTest` is clean, and `uv run --locked --no-build --with mypy mypy DocTest` is clean.
- [x] 9.2 Add acceptance tests to `atest/PrintJobs.robot`: text of `invoice.pcl`, the same-driver logo pair, the one-character change, the date pattern, the PDF comparison, the conversion round trip, ink coverage and monochrome. Verify they pass locally (Windows, GhostPCL 10.08.0) and on CI (Linux, GhostPCL 9.56.1). Arial-dependent cases skip on CI.
- [x] 9.3 Add a README section "Compare the text and content of print jobs" covering the extraction methods, confidence, `font_dirs`, the within-driver vs cross-language accuracy note, the content model for alignment, and the renderer version. Verify every README example runs as a Robot test against the fixtures.
- [x] 9.4 Run the full unit suite and all acceptance suites. Verify 0 failures locally and on CI, and that the existing print-job, ticket and rendering tests are unchanged.

## Workflow follow-up

- Push the branch and open the PR after review; merge once CI passes.
- Archive the change with `/opsx:archive`, syncing `print-job-content` and the `print-job-rendering` delta into the main specs.
- Change D (`print-job-spool-alignment`) builds on `pair_pages`, `PageContent.job` and the fingerprints.
