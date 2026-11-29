## Why

The print-job content keywords read text exactly only when the job's fonts can be decoded, and OCR only reads English. Experiments on 294 generated jobs in 37 languages, 17 real Windows PostScript-driver jobs and the existing 92-job corpus showed what that costs:
- **OCR language.** With English OCR, accented letters were recovered in about 10% of cases. The language's own model reached 96%. Greek, Cyrillic and CJK pages read as garbage (similarity 0.17–0.37).
- **Scripts.** Hebrew and Arabic lines came out in reverse word order. Thai marks were split from their letters. Chinese characters were separated by spaces. Glyph voting cannot decode Devanagari, Thai or CJK text.
- **Fonts.** Users get no feedback about fonts:
  - A PostScript job that names a font that is neither embedded nor found is rendered with a substitute. For example, Calibri becomes Courier, and the converted PDF still calls it "Calibri".
  - A PCL XL job that selects a printer font GhostPCL lacks fails with a bare "error code -945".
  - Downloaded PCL XL fonts that match no installed font silently fall back to OCR. Users are not told which font would make the text exact, nor that a free substitute (the Microsoft core fonts) exists for Arial, Times New Roman, Verdana, Georgia and Trebuchet MS.
- **Correctness bugs in the current decoder:**
  - Glyphs positioned one by one (PCL 5 driver output) lost characters such as `ö` in "größeren", because MuPDF's synthetic spaces took their ink boxes.
  - The `I`/`l` context rule turned "les" and "lazy" into "Ies" and "Iazy".
  - Width matching chose Arial Narrow for Arial, which decodes Cyrillic wrongly when Arial is not installed.
  - It ignored widths of glyphs beyond a font's `hmtx` table, so monospace fonts could never match.

## What Changes

- **OCR language selection.**
  - The text keywords (`Get Print Job Text`, `Print Job Should Contain Text`, `Compare Print Job Text`, `Get Print Job Content`) get an `ocr_language` argument. It takes Tesseract language codes such as `deu`, `deu+eng` or `chi_sim`, and defaults to `eng`.
  - Missing language models are downloaded automatically from a pinned commit of `tesseract-ocr/tessdata_fast` into a user cache. Each download is verified against a packaged SHA-256 manifest.
  - Automatic downloads can be turned off. When a model is missing and cannot be downloaded, the keyword fails with an error naming the model and how to install it.
- **Text in any script.**
  - Right-to-left lines are returned in logical order.
  - Combining marks stay with their letters, and spaces OCR inserts between CJK characters are removed.
  - Presentation forms, f-ligatures and CJK radicals are normalized to plain characters.
  - Pages that need OCR in scripts glyph voting cannot handle (Han, Kana, Hebrew, Arabic, Indic, Thai and similar) are read by whole-page OCR. A font's own characters are kept when they agree with that OCR.
  - A font's characters in a script the OCR language cannot read are trusted rather than overruled by misreadings.
  - Ligature glyphs (fi, fl, ff, ffi, ffl) receive multi-letter votes.
  - Comparisons ignore spaces next to CJK characters.
- **Font report and feedback.**
  - New keyword `Get Print Job Fonts`. It lists each font a job uses: name, origin (embedded, downloaded, printer-resident, referenced by name), format, pages, and a status. The status is one of: available, substituted by the renderer, missing, identified as an installed font file, or not identified with a reason. For fonts that need action it gives a hint.
  - The text keywords log a warning when a font limits the result: a renderer substitution, or a downloaded font decoded by OCR because no installed font matches.
  - A PCL XL job that selects a printer font GhostPCL lacks fails with an error naming that font.
- **Rendering with your fonts.** `font_dirs` is also passed to Ghostscript as its font path when converting PostScript, so fonts named but not embedded in the job are rendered with the real font instead of a substitute.
- **Fixes:**
  - Glyph ink boxes are no longer taken by synthetic spaces.
  - Word-initial `I`/`l` is decided by glyph height.
  - Width matching only accepts plausible unit scales (rejecting Narrow variants), uses the last `hmtx` width for higher glyph ids, and decodes only glyphs whose width agrees and on which all equally good candidates agree. Other glyphs go to OCR voting.

## Capabilities

### New Capabilities
- `print-job-fonts`: Inventory of the fonts a print job uses, how each was resolved for rendering and text decoding, and actionable feedback for missing, substituted or unidentified fonts.
- `print-job-text-languages`: Reading print-job text in any language and script: OCR language selection, model provisioning, script-aware decoding and comparison.

### Modified Capabilities
_None._ The text-extraction requirements this change builds on belong to the unarchived change `print-job-content-comparison`. Its behavior is extended here through the two new capabilities.

## Impact

- **Code:**
  - `DocTest/PrintJobContent.py`: decoding, OCR calls, width matching, conversion with a font path.
  - New `DocTest/PrintJobFonts.py`: the font inventory.
  - New `DocTest/TesseractModels.py`: languages, scripts and model provisioning, with the packaged manifest `DocTest/data/tessdata_fast.json`.
  - `DocTest/PrintJobTests.py`: new arguments and keyword.
  - `DocTest/DocumentRepresentation.py`: renderer error message for unavailable resident fonts.
- **Network:** downloads from `raw.githubusercontent.com` only when a requested language is not installed. Set `DOCTEST_OCR_DOWNLOAD=0` to disable them, and `DOCTEST_TESSDATA_DIR` to choose the cache.
- **Compatibility:**
  - Existing calls behave as before (English OCR, no font path).
  - Text output changes only where it was wrong: reversed RTL lines, split Thai marks, spaces between CJK characters, lost glyphs, `Ies`, and `�` for ligatures.
- **Docs:** README section, keyword documentation and keyword baselines.
