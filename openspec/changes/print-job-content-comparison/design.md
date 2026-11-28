# Design

## Context

See proposal.md (Why). What exists:
- **Byte-level readers.** `DocTest/PrintJobParsing.py` has:
  - `split_jobs()`: UEL/PJL sections with their language;
  - `iter_pcl5()` and `read_pcl5_pages()`: structural PCL 5 pages;
  - `iter_pclxl()`: operators and attributes. It skips embedded data (`0xFA`/`0xFB`).
  - `find_ghostscript()`.
- **Rendering.** `DocTest/DocumentRepresentation.py` renders `.pcl` with GhostPCL and `.ps` with Ghostscript. Its `_render_print_job()` checks exit codes, error markers and zero pages, and passes `-J@PJL DEFAULT PAPER=<size>`.
- **Dependencies.** PyMuPDF (1.26+, tested with 1.28.2), pytesseract, numpy and OpenCV are already required.

Findings from the exploration, rechecked on the repository samples with Ghostscript and GhostPCL 10.08.0:
- **pdfwrite.**
  - With `-dOmitInfoDate -dOmitID -dOmitXMP` the output is byte-identical between runs. The Producer still names the version (`GPL Ghostscript 10.08.0`), also for GhostPCL.
  - Downloaded PCL 5 and PCL XL fonts and `ps2write` fonts become **Type3** fonts.
  - Resident PCL fonts and standard PostScript fonts become real Type1/TrueType fonts. Their text is correct.
- **Type3 encodings are misleading.**
  - Type3 fonts converted from PCL 5 carry a `ToUnicode` map and standard glyph names (`/space /exclam /quotedbl …`). The names follow the driver's sequential code assignment, so the text reads `!"#$%&`.
  - Type3 fonts converted from PCL XL have names `/a0 /a1 …` and no `ToUnicode` map.
- **Glyph shapes are stable within a driver.** Hashing each Type3 glyph's CharProc stream gave 74 distinct shapes in `invoice.pcl` and the same 74 in `invoice_no_logo.pcl`. `invoice.ps` and `invoice_diff_format.pcl` share no shapes with `invoice.pcl`.
- **PyMuPDF `get_texttrace()`** gives each span's font as `Type3 (<xref> 0 R)`, plus character codes, origins and drawing order (`seqno`). Its Type3 glyph boxes are degenerate (height about 0.12 pt).
- **PCL XL downloaded TrueType.**
  - `ReadChar` data carries the original glyph id and its advance width.
  - `Text` operators carry glyph ids. For example, `invoice_diff_format.pcl` shows "Invoice" as glyph ids that are character code minus 28.
  - Matching advance widths against installed fonts identified Arial and Arial Bold, and all 16 text runs decoded exactly.
  - Pairing PDF codes with PCL XL glyph ids by reading order does **not** work: 42 of 53 ids paired with more than one code.
- **Glyph vote.** OCR the page once at 300 dpi, assign each OCR character box to the glyph it covers, and take a majority vote per glyph. This recovered 38 of 40 words of the PCL 5 invoice in 0.5 s.
- **Ink coverage.** The `inkcov` device works in both Ghostscript and GhostPCL, and gives per-page CMYK pixel coverage. Removing the logo changes it (C 0.0594 → 0.0569). The `ink_cov` device estimates ink volume instead, which is not comparable to coverage.
- **Rendered pixels.** The invoice renders with R = G = B everywhere, so colour can be detected from the rendered pixels.

### Corpus validation (during implementation)

A corpus of 92 jobs with known text checks the chain beyond the repository samples:
- **Sources:** 14 sources:
  - reportlab PDFs with standard and embedded TrueType fonts (Helvetica, Times 8 pt, Courier Letter, DejaVu, Liberation, Noto landscape, a Unicode page);
  - LibreOffice;
  - groff and enscript;
  - LaTeX via dvips, with Type1 fonts and with bitmap PK fonts.
- **Pipelines:** each source went through `pdftops`, `pdftops -level3`, `pdftocairo -ps`, Ghostscript `ps2write`/`pxlmono`/`pxlcolor`/`ljet4`, and GhostPCL re-encodings of the driver samples.
- **Single jobs:**
  - Windows (Ghostscript/GhostPCL 10.08.0): 77 jobs decode exactly, and all others reach a similarity of at least 0.976, except the Unicode page.
  - Linux (Ghostscript 10.06.0, GhostPCL 9.56.1): 79 jobs decode exactly, with the same exceptions.
- **The Unicode page** (`ü`, `ß`, `€`) through pipelines that drop the text layer or re-encode without glyph names reaches about 0.9, because OCR with the English model reads `ü` as `u`. Through pipelines that keep the text it is exact.
- **Cross-pipeline comparison** of the outputs of each source (233 pairs, `Compare Print Job Text`): 188 are exactly equal and 220 are within `similarity=0.98`. The 13 below are the Unicode page and rasterised pages compared with text pages.

## Goals / Non-Goals

**Goals:**
- One content pipeline for PCL 5, PCL XL, PostScript and PDF input. It converts each job once and reads everything from the result.
- Deterministic results. The same inputs and tool versions give the same text, fingerprints and PDF bytes.
- A page model that change D can consume without re-reading jobs: job membership, text fingerprint and image fingerprint.

**Non-Goals:**
- A PCL interpreter in Python. PCL 5 text positions come from GhostPCL's conversion, not from parsing.
- Layout or position comparison of text (PdfTest's `structure` mode covers PDFs).
- Changing `Get Text From Document`, `Compare Images` (other than the version log), or the ticket and structure keywords.
- Font files in the repository or the wheel.

## Decisions

### D1. Convert once to PDF, read everything from the PDF
Each job is converted once:
- `.ps` with Ghostscript: `-dSAFER -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dOmitInfoDate -dOmitID -dOmitXMP`;
- `.pcl` with GhostPCL, with the same flags plus `-J@PJL DEFAULT PAPER=<size>`.

The output goes to a private `mkdtemp` directory. A `.pdf` input is used as it is. The renderer checks of `_render_print_job()` are moved into a shared helper, so conversion and rendering fail the same way:
- exit status;
- error markers;
- zero pages;
- the structural PCL page count.

Text, glyph shapes, page images for OCR and fingerprints, and the monochrome check are then read from the PDF with PyMuPDF. Ink coverage is measured separately with an `inkcov` run of the original job's renderer (D8).

Converted content is cached in-process. The cache key is SHA-256 of the file + renderer path and version + paper default. It holds up to 16 entries, so `Get …` followed by `Compare …` on the same file converts it only once.

GhostPCL 9.56.1 (the CI version) ignores `-dOmitID`, `-dOmitInfoDate` and `-dOmitXMP`: it writes a random trailer `/ID`, creation dates and an XMP packet with times and UUIDs. After conversion these are replaced by values of the same length (zeroed times, an ID derived from the job hash, renderer name and version and paper size), so stream lengths and offsets stay valid and the PDF is reproducible on any machine with the same renderer version.

A job without pages converts to a blank one-page PDF; when the PCL command stream holds no pages, the conversion fails with the no-pages error instead.

*Alternatives:*
- `txtwrite` gives 0 bytes for PCL 5 soft fonts and raw codes for PCL XL.
- Parsing PCL text runs needs a full font, cursor and macro interpreter.
- Rasterising and OCR'ing everything is noisy and slow.

### D2. Glyph model
Glyphs are read per page from `page.get_texttrace()`, in drawing order. Each glyph has:
- its font name (`Type3 (<xref> 0 R)` for Type3 fonts);
- its character code (the trace's glyph field);
- its origin and advance;
- an ink box.

The trace's Type3 boxes are degenerate, and computing them from the `d1` metrics failed in the corpus (font matrices such as `[12 0 0 12 0 0]` in TeX fonts, mirrored PCL glyphs). Ink boxes therefore come from MuPDF's accurate glyph bounding boxes (`rawdict` with `TEXT_ACCURATE_BBOXES`), matched to the trace by origin. A glyph whose box is empty draws nothing and is a space. Some converted fonts (GhostPCL's own PCL XL bitmap output) have no measurable boxes; see D3.

The **shape id** of a Type3 glyph is SHA-256 of its CharProc stream. For a non-Type3 glyph it is `(font name, code)`. The glyph table (D4) is keyed by shape id.

Lines are built from the glyphs:
- glyphs are grouped by baseline, within half the median glyph height;
- each line is sorted by x;
- a space is inserted where the gap exceeds 0.25 × the glyph height, unless a space glyph is already there.

This is the rule from the glyph-vote experiment.

### D3. Extraction chain
Each font on a page is classified, and its glyphs are resolved in this order:
1. **`direct`**:
   - Fonts whose characters are all printable and which are neither Type3 nor numbered in order of first use (the first 4–8 distinct codes in drawing order are consecutive). Their Unicode value comes from PyMuPDF. Confidence is 1.
   - Type3 fonts and fonts numbered in order of first use, when their claimed characters are confirmed: OCR readings must agree for at least 90 % of the glyphs OCR can judge (letters and digits; accents and `I`/`l`/`1`, `O`/`0` count as agreement), with at least 12 such readings. This accepts TeX/dvips bitmap fonts and cairo's re-encoded subsets, which are honest, and rejects the PCL sequential maps and pdftops' control-code subsets.
   - A font with any unprintable character (control codes, U+FFFD) goes to `glyph_vote`. The corpus found such fonts in pdftops and ps2write output of LibreOffice and DejaVu PDFs (re-encoded TrueType subsets without glyph names: `post` table version 3).
2. **`font_match`** (PCL XL sections only), per downloaded font:
   - Read the `ReadChar` glyph id and advance width (D5).
   - Compare them with each candidate font, allowing a glyph-id offset of −4…+4.
   - Accept a font when at least 95 % of its downloaded glyphs agree within ±1 unit per 1000 em.

   When every font on a page is matched, that page's text comes from the PCL XL `Text` runs, decoded through the matched fonts' character maps. Runs are positioned by their `SetCursor`/`SetCursorRel` points and `XSpacingData`, and grouped into lines as in D2.

   Rejected alternative: carrying matched characters over to the PDF glyphs. Pairing by order is unreliable (see Context).
3. **`glyph_vote`**: the remaining glyphs, resolved through the shared glyph table (D4).
4. **`ocr`**: a page without a usable text layer gets whole-page OCR: a page without glyphs (raster PCL, Ghostscript's `pxlmono`/`pxlcolor` and `ljet4` output), or a page whose glyphs need OCR but mostly have no measurable box. OCR runs with `--psm 4`, and the page is read in the quarter-turn orientation whose words are recognized with the most confidence (probed at 100 dpi; the probe stops at the upright orientation when it reads well). Its confidence is the mean word confidence.

When Tesseract is missing and a page needs OCR (claimed Type3 encodings, `glyph_vote` or `ocr`), the keyword fails with an error naming the page (spec: "OCR is unavailable"). A page whose glyphs cannot be decoded is never returned with raw codes.

### D4. Shared glyph table and voting
- **Shared table.** A `GlyphTable` maps shape id → character, with vote counts. One table is created per keyword call. For a comparison, both jobs feed the same table, so equal shapes decode equally (spec: "Identical glyphs decode identically").
- **Voting.**
  - Pages are rendered at 300 dpi in grey, turned so that the dominant text direction reads left to right.
  - OCR runs with `image_to_data` (`--psm 11 --oem 1`) at word level. A word gives votes only when the number of drawn glyphs inside its box equals its number of characters; the glyphs, in x order, get one character each. Assigning per-character OCR boxes by their centre was tried first and attributed characters to neighbouring glyphs (votes scattered and differed between GhostPCL 9.56 and 10.08).
  - Glyphs without ink become spaces.
  - Words containing glyphs that got no vote (often a lone `j` or `i`) are cut out, stacked into one image and read once more with `--psm 6`; a word read with exactly as many characters as glyphs votes for its unread glyphs only.
  - The majority character wins.
  - Look-alikes (`I`, `l`, `1`, `|`) are decided per occurrence by the neighbouring characters in the word: `l` after a lowercase letter, `I` at a word start before a lowercase letter, `1` next to digits. Bold sans-serif fonts can draw `I` and `l` as the same bitmap, so one shape may stand for both; the same text gives the same decision in every job.
- **Early stop.** Pages are voted in order. Voting stops once every shape on the remaining pages already has at least 3 votes with a two-thirds majority. This bounds the OCR cost on long jobs.
- **Confidence.** For a `glyph_vote` page, confidence is the vote-weighted share of glyphs whose winning character has at least a two-thirds majority. Shapes without votes count as 0.

*Alternatives:*
- OCR'ing each glyph in isolation was less accurate in the experiments: single characters lack context.
- Keying by (font, code) instead of shape breaks cross-job consistency, because drivers number codes per job.

### D5. PCL XL embedded data
`iter_pclxl()` gains an opt-in `with_data=False` parameter. When it is true, embedded data blocks are yielded as a pseudo-operator `XL_EMBEDDED_DATA` with `{0: bytes}`, right after the operator they belong to. The default output is unchanged, so `read_pclxl_pages` and the ticket readers are unaffected.

The `ReadChar` character header is decoded per the PCL XL Feature Reference (character data formats, class 0/1/2 TrueType):
- the glyph id;
- the advance width.

The byte offsets used in the experiment (advance at 6–7, glyph id at 8–9) are verified against the reference during implementation.

### D6. Candidate fonts
Candidate fonts come from:
- the `font_dirs` argument of each keyword (there is no library-wide setting);
- the platform font directories: Windows `%WINDIR%\Fonts`; macOS `/Library/Fonts` and `~/Library/Fonts`; Linux `/usr/share/fonts`, `/usr/local/share/fonts` and `~/.fonts`.

Candidate fonts are read with a small TrueType reader: advances by glyph id from `hmtx` (scaled by `head.unitsPerEm`) and characters by glyph id from the Unicode `cmap` subtable (format 12, else 4), for each face of `.ttf`/`.ttc`/`.otf` files. Reading the character map through `pymupdf.Font` took about 11 s for the 727 Windows fonts on first use; the reader takes about 2 s, and the tables are cached per process.

Matching compares the downloaded advances with the candidate's up to one common scale (the median ratio), because downloaded advances are in the font's own units. Downloaded fonts with fewer than 6 glyphs or fewer than 3 distinct advances are not matched.

### D7. Text normalization and comparison
Normalization:
- strip each line;
- collapse whitespace runs to one space;
- drop empty lines;
- drop lines matching any `ignore_patterns` regex (`re.search`, the same semantics as PdfTest's `text_mask_patterns`);
- casefold when `case_sensitive=False`.

Comparison:
- Pages are paired through a single function, `pair_pages(reference, candidate)`, which returns `(i | None, j | None)` pairs. In this change it pairs by position. Change D replaces it with content alignment without touching the comparison or the report.
- Per pair, the similarity is `difflib.SequenceMatcher` over the joined lines. A pair is equal when the text is equal, or when the ratio ≥ `similarity`.
- Differing pairs are reported as `page N: - …` / `page N: + …` lines from `difflib.ndiff`, filtered to `-`/`+`. The report is capped at 20 lines with an omitted count, like the ticket comparison.
- Each differing page adds a summary line with its method, confidence and ratio.
- A page-count difference is reported as `page count 1 → 2` plus the unmatched pages.

### D8. Content model and fingerprints
`PrintJobContent` holds:
- the source path;
- the renderer and version;
- a list of `PageContent` entries.

Each `PageContent` holds:
- `number` (1-based) and `job`;
- `lines`, `method`, `confidence`;
- `text_fingerprint`: SHA-256 of the normalized text, without ignore patterns;
- `image_fingerprint`: a 256-bit dHash (16 × 16) of the page rendered at 36 dpi in grey, as hex;
- `ink`: `{c, m, y, k}`.

`as_dict()` is the keyword output.

**Job membership.** Every `split_jobs()` section with a page language gets its structural page count:
- PCL 5 and PCL XL: from `read_pcl_pages` per section;
- PostScript: from the DSC page count or the Ghostscript page counter.

When the per-section counts sum to the converted page count, pages are assigned to sections in order. Otherwise `job` is `None` for all pages, and a warning is logged.

**Ink coverage** comes from one `inkcov` run of the job's own renderer, one line per page. The same paper default and checks as D1 apply.

**Monochrome check.** Pages are rendered at 72 dpi in RGB. A pixel is coloured when max − min over R, G and B exceeds 16. A page is coloured when more than 0.01 % of its pixels are. This ignores anti-aliasing noise.

### D9. Renderer version
- **Version lookup.** `renderer_version(path)`:
  - Ghostscript is read with `--version`;
  - GhostPCL with `-h`, parsing `Version: X.Y.Z`.

  Results are cached per path.
- **Logging.** `_render_print_job()` and the conversion log `Rendered <file> with <renderer> <version>` at INFO.
- **Mismatch warning.** When a comparison has a PDF on one side and a print job on the other, the PDF's Producer is checked. If it matches `GPL Ghostscript (\S+)` and differs from the version in use, a WARN is logged with both versions. This applies to `Compare Images` and `Compare Print Job Text`.

### D10. Keyword surface
All new keywords live in `DocTest/PrintJobTests.py` and delegate to `DocTest/PrintJobContent.py`.

| Keyword | Arguments |
|---|---|
| `Get Print Job Text` | `print_job, page=None, assertion_operator=None, assertion_expected=None, message=None, font_dirs=None` |
| `Print Job Should Contain Text` | `print_job, *expected, page=None, regex=False, font_dirs=None` |
| `Compare Print Job Text` | `reference, candidate, ignore_patterns=None, case_sensitive=True, similarity=1.0, font_dirs=None` |
| `Get Print Job Content` | `print_job, font_dirs=None` |
| `Convert Print Job To Pdf` | `print_job, output=None` |
| `Compare Print Job Ink Coverage` | `reference, candidate, tolerance=0.005` |
| `Print Job Should Be Monochrome` | `print_job, page=None` |

Notes on the arguments:
- `Get Print Job Text` returns the whole job's text with pages separated by a form feed (`\f`), or one page's text when `page` is given. Assertions use `assertionengine` like VisualTest.
- `Convert Print Job To Pdf` writes to `output`, or by default to `<OUTPUT_DIR>/<stem>.pdf`.
- `ignore_patterns` and `font_dirs` accept a list, or a single string as one item. A comma-separated string is not split, because regular expressions and paths may contain commas.

## Risks / Trade-offs

- **[OCR errors in cross-language comparisons]** Jobs from different drivers or languages share no glyph shapes, so a vote error can differ between the two jobs. → Report the method and confidence on each differing page. Offer `similarity`. Prefer `font_match` for PCL XL. Document that within-driver comparisons are exact by construction, while cross-language ones depend on OCR quality.
- **[Fonts on CI]** `font_match` depends on the same fonts being installed. Linux CI has no Arial. → Fall back to `glyph_vote` automatically. Tests that need Arial skip when it is absent, and a synthetic PCL XL job with a synthetic TrueType font, both built at test time, covers matching on every platform.
- **[OCR language]** Glyph voting and page OCR use the English Tesseract model, which reads accented letters without their accents (`ü` as `u`). Text kept as a text layer is unaffected. → The method and confidence show where OCR was used; `similarity` absorbs single characters.
- **[GhostPCL version drift]** GhostPCL 9.56.1 on CI and 10.08.0 locally may convert differently: different Type3 programs and different shape hashes. → Shape ids are only compared within one call, so both jobs always go through the same renderer. Fingerprints are documented as renderer-specific, and the version is recorded (D9).
- **[Performance]** 300 dpi OCR costs about 0.5 s per page. → Early stop (D4), the in-process cache (D1), and no OCR at all for `direct` and `font_match` pages.
- **[Type3 glyph boxes]** `d1` metrics may be missing or zero in some fonts. → Fall back to the ink-based box around the origin from the experiment: choose the box above or below the baseline with more ink, as PCL 5 Type3 glyphs can be mirrored.
- **[Misjudged claimed encodings]** The 90 % agreement rule could reject an honest encoding when OCR is poor. → Rejection only moves the font to `glyph_vote`, which still uses the same votes, so the text stays OCR-backed, never raw.
- **[Untrusted input]** Print jobs come from the system under test. → Ghostscript always runs with `-dSAFER`. GhostPCL has no file operators exposed to PCL. Output goes only to private temp directories.

## Migration Plan

This change is additive. There are no changes to existing keyword behavior beyond the renderer-version log line and warning. Rollback means reverting the change. No data migration is needed.
