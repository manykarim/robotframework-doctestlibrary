## Why

Testers of statement and invoice output need to know whether a print job *says* the right thing: the totals, names and dates on each page. Today they have two weak options:
- **Pixel comparison.** `Compare Images` renders the job and compares pixels. It tells them *that* a page changed, not *what* changed. It cannot compare a PCL job with its PDF source or with a PostScript re-implementation, because halftoning keeps pixel similarity at about 0.83–0.86 for identical content.
- **Text from OCR.** `Get Text From Document` runs OCR on the rendered page. OCR noise makes exact comparisons unreliable.

Reading the text from the job directly does not work for real driver output. Drivers download their own fonts with arbitrary character codes, so the repository's sample jobs decode to garbage. For example, "Invoice" in `invoice_diff_format.pcl` reads as `-RZSMGI`, and `invoice.pcl` and `invoice.ps` read as `!"#$%&`. The exploration found working remedies:
- identifying downloaded PCL XL fonts by their character widths;
- mapping each downloaded glyph to a character by OCR majority vote;
- a reproducible PDF conversion.

None of the open-source or commercial tools reviewed offers this for PCL and PostScript.

This change also lays the groundwork for print-job splitting and page alignment (change D). It records per-page content fingerprints, so D can align pages and split jobs without reading them again.

## What Changes

- **Text extraction for PCL 5, PCL XL and PostScript jobs.**
  - Text is extracted through a fixed chain of methods:
    - read the text directly from fonts that carry real characters;
    - identify downloaded PCL XL fonts by their character widths against installed or configured fonts;
    - work out each downloaded glyph's character by OCR majority vote;
    - OCR the whole page, but only for pages without a usable text layer.
  - Every page records the method used and a confidence value.
  - Undecodable text is never returned or compared as if it were real text.
- **Consistent decoding within a comparison.** When two jobs are compared, glyphs with the same shape decode to the same character in both jobs, so OCR mistakes cannot appear as differences between jobs from the same driver.
- **New keywords in `DocTest.PrintJobTests`:**
  - `Get Print Job Text`: the text of a job or of one page, with optional assertion operators.
  - `Print Job Should Contain Text`: checks one or more expected strings or patterns, on one page or on any page.
  - `Compare Print Job Text`:
    - compares page by page, also across languages and against a PDF;
    - supports ignore patterns, case-insensitive comparison and a similarity threshold;
    - reports the changed lines of each page and the method used.
  - `Get Print Job Content`: the full per-page content model. Per page it holds the text lines, method, confidence, text and image fingerprints, ink coverage and the job each page belongs to. It also records the renderer and its version.
  - `Convert Print Job To Pdf`: a byte-reproducible PDF of a print job, for use with `PdfTest` or as a stored baseline.
  - `Compare Print Job Ink Coverage`: per-page, per-channel CMYK coverage compared within a tolerance. For example, it detects a missing logo.
  - `Print Job Should Be Monochrome`: fails when a page (or any page) prints in colour.
- **Renderer version recorded.**
  - Every print-job render logs the renderer and its version.
  - Comparing a print job with a PDF made by an earlier conversion warns when that PDF names a different Ghostscript version.
- **No behavior change** for the existing keywords: `Compare Print Jobs`, the ticket keywords, `Compare Images` (apart from the version log line and warning) and `Get Text From Document`.

## Capabilities

### New Capabilities
- `print-job-content`: the content of a print job's pages. It covers:
  - the text extraction chain and its methods and confidence;
  - the shared glyph table within a comparison;
  - the per-page content model and fingerprints, including what change D needs;
  - reproducible PDF conversion and ink coverage;
  - the seven new keywords.

### Modified Capabilities
- `print-job-rendering`: adds a requirement that every render records the renderer and its version, with a warning when a converted PDF baseline came from a different version.

## Impact

- **Code:**
  - New `DocTest/PrintJobContent.py`: conversion, the extraction chain, the glyph table, font identification, line building, fingerprints, ink coverage and text comparison.
  - `DocTest/PrintJobParsing.py`: additive only. The PCL XL decoder can also yield embedded data (downloaded characters), and there are renderer-version helpers.
  - The new keywords are exported from `DocTest/PrintJobTests.py`.
  - `DocTest/DocumentRepresentation.py` and `DocTest/VisualTest.py`: the renderer-version log line and the warning.
- **Dependencies:** none new. It uses PyMuPDF, pytesseract, numpy and OpenCV, which are already required. Glyph voting and page OCR need the Tesseract binary, as OCR already does. Without it, those pages fail with a clear error.
- **External tools:** Ghostscript and GhostPCL, as today, including the `pdfwrite` and `inkcov` devices.
- **Public surface:** seven new keywords. The keyword-surface and signature baselines change additively only. The wheel baseline gains the new module.
- **Tests and docs:**
  - new fixtures, such as a one-character text change in driver output and a colour page;
  - unit tests per extraction method;
  - acceptance tests in `atest/PrintJobs.robot`;
  - keyword docs and a README section.
- **Not in scope:**
  - splitting jobs into documents;
  - content-based page alignment and pairing by key (change D);
  - layout or position comparison of text;
  - routing VisualTest's `Get Text From Document` through the new chain.
