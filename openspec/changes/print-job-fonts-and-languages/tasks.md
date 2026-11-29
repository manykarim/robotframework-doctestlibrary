# Tasks

## 1. Language models and OCR settings

- [x] 1.1 Add `DocTest/TesseractModels.py`:
  - language validation;
  - language → script table, `ocr_scripts`, `char_script`, `PAGE_OCR_SCRIPTS`;
  - installed-model listing (cached `tesseract --list-langs`);
  - cache directory resolution (`DOCTEST_TESSDATA_DIR`, platform defaults);
  - `ensure_languages(language)`: use installed models, otherwise copy installed models into the cache and download missing ones from the pinned commit. Downloads are size-limited, SHA-256-verified against `DocTest/data/tessdata_fast.json`, replaced atomically, and disabled by `DOCTEST_OCR_DOWNLOAD=0`;
  - `tesseract_environment(dir)`: a locked `TESSDATA_PREFIX` context.

  Verify with unit tests: validation, script lookup, a mocked download (good, wrong hash, wrong size, disabled, unknown language), cache reuse, copying installed models.
- [x] 1.2 Thread an `OcrSettings` through every Tesseract call in `PrintJobContent.py` instead of `TESSERACT_LANG`, with `read_contents(..., ocr_language=)`. Verify the existing content tests pass, and that a call with `ocr_language=deu` on a German raster job (model downloaded or installed) returns the umlauts.

## 2. Script-aware decoding

- [x] 2.1 Line assembly (design D5):
  - combining-mark attachment;
  - no gap spaces between CJK characters;
  - the visual-to-logical pass for right-to-left lines;
  - range-limited NFKC.

  OCR word lines get the word-level bidi pass and CJK space removal. Verify with unit tests on synthetic items and word lists (Hebrew with a number, Thai marks, Japanese kana, Kangxi radical, Arabic presentation forms).
- [x] 2.2 Page OCR for page-OCR scripts, with page-level confirmation of plausible font text (agreement ≥ 0.75 → `direct`). Verify with a unit test of the confirmation (Chinese font text against agreeing and disagreeing OCR), and with an image-only Chinese PDF read with `chi_sim` (model downloaded; skipped locally when offline).
- [x] 2.3 `claim_vote` returns no evidence for scripts the OCR language does not cover; claimed fonts with no evidence decode directly. Verify with a Type3 Cyrillic fixture read with English OCR → Cyrillic text.
- [x] 2.4 Ligature votes (design D6) and look-alike heights (design D7). Verify with unit tests of the alignment helper and of the look-alike decision on synthetic glyphs (`les Item` with distinct heights; equal heights keep the vote). The multilingual corpus covers real ligature glyphs (`five`).
- [x] 2.5 `TEXT_INHIBIT_SPACES` (design D8). Verify with a PCL 5 bitmap soft-font fixture positioned glyph by glyph, printing `größeren`.
- [x] 2.6 Comparison normalization: spaces next to CJK characters are ignored, and compatibility forms are compared as plain characters. Verify with a `compare_text` unit test.
- [x] 2.7 Low-confidence hint (design D13). Verify with a mocked OCR result.

## 3. Fonts

- [x] 3.1 Width matching (design D9):
  - pad `hmtx`;
  - plausible scales;
  - tie and per-glyph agreement;
  - `FontMatch` with reasons;
  - `font_match_pages` keeps pages only when all glyphs decode.

  Verify with unit tests on synthetic fonts: a narrow variant is rejected; monospace and too-few reasons; a disagreeing glyph is left to OCR; a short `hmtx` font matches. Also verify `invoice_diff_format.pcl` still decodes with `font_match` where Arial is installed.
- [x] 3.2 Font path for Ghostscript conversions (design D11), with the cache key including the font directories and the renderer output kept on the conversion. Verify that a PostScript fixture selecting a font from a test font directory embeds that font only when `font_dirs` is given.
- [x] 3.3 `DocTest/PrintJobFonts.py` font inventory (design D10) for PostScript, PCL XL, PCL 5 and PDF, with statuses, details and hints. Verify with unit tests on:
  - fixtures (Helvetica available; a missing font substituted; the XL driver sample identified or unidentified; a PCL 5 soft font; a PCL XL resident font);
  - a Windows-driver-style PostScript snippet with `/OrigFontName`.
- [x] 3.4 Warnings in the text keywords for unidentified downloaded fonts and renderer substitutions, logged once per font and call. Verify with a caplog test.
- [x] 3.5 Resident-font rendering error (design D12). Verify with a PCL XL fixture selecting `Futura`.

## 4. Keywords, fixtures and docs

- [x] 4.1 Keywords:
  - `ocr_language` on `Get Print Job Text`, `Print Job Should Contain Text`, `Compare Print Job Text` and `Get Print Job Content`;
  - `font_dirs` on `Convert Print Job To Pdf`;
  - new `Get Print Job Fonts`.

  Verify the keyword surface and signature tests, and regenerate the keyword baselines (additive only).
- [x] 4.2 Fixtures in `make_fixtures.py`, made without font files:
  - `content_softfont_positioned.pcl`: block letters in a bitmap soft font, each glyph positioned on its own, at a size where MuPDF infers spaces;
  - `content_type3_cyrillic.ps`: Cyrillic glyph names on Latin-looking block letters;
  - `content_missing_font.ps`: `Calibri` named, not embedded;
  - `content_pclxl_resident_futura.pcl`.

  Text that needs real glyph shapes (German umlauts, Chinese) is rendered at test time into image-only PDFs with PyMuPDF's built-in fonts. Verify the fixture byte-equality test, and that the positioned soft font decodes wrongly without the fix.
- [x] 4.3 Acceptance tests in `atest/PrintJobs.robot` for `Get Print Job Fonts`, `ocr_language` (skipped when the model is unavailable and downloads are disabled) and the right-to-left order. Verify they pass on Windows and in the Linux CI image.
- [x] 4.4 README section on languages and fonts (with the core-fonts recommendation and the environment switches), `scripts/wheel_baseline.json` for the new files and data, and keyword docs. Verify `check_docs` and the wheel content test.

## 5. Validation

- [x] 5.1 Re-run the multilingual corpus, the Windows-driver set and the 92-job corpus with the implementation, not the prototype patches. The results must match or beat the prototype numbers in `design.md`.
- [x] 5.2 Full unit and acceptance suites on Windows, then in the Linux CI image, one at a time.
- [ ] 5.3 CI on the pull request.
