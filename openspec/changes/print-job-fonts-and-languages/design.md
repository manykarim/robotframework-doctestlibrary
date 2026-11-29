## Context

`DocTest/PrintJobContent.py` (change `print-job-content-comparison`) decodes print-job text by a chain:
1. `direct` text from fonts;
2. `font_match` of PCL XL downloads against installed fonts by width;
3. `glyph_vote`, where OCR votes per glyph shape;
4. page `ocr`.

OCR is hard-wired to English (`TESSERACT_LANG = "eng"`). The decoder knows nothing about scripts. Nothing reports which fonts a job uses.

Before this design, experiments covered (scripts and data in the session scratchpad):
- **Multilingual corpus:** 294 jobs in 37 languages. Sources were LibreOffice PDFs from HTML. They went through Ghostscript `ljet4`/`pxlmono` raster pipelines and `pdftops`, plus generated PCL 5 bitmap soft fonts and PostScript Type 3 bitmap fonts (meaningless glyph names, and honest `uniXXXX` names). Each job was evaluated with 5 language configurations × fast and best models (2,928 runs), then again with prototype fixes.
- **Windows PostScript driver:** 17 real jobs (PScript5 via print-to-file), 13 fonts, 6–12 pt, 24 languages.
- **Original 92-job corpus:** re-run as a regression check (77/92 exact, unchanged by the fixes).
- **Fonts:**
  - Ghostscript behaviour for named but missing fonts (10.08 Windows, 10.06 Linux), with and without `-sFONTPATH`;
  - GhostPCL behaviour for unknown resident fonts;
  - width matching of simulated PCL XL downloads of 20 Windows fonts × 6 languages against 740 Windows faces, and against Linux free fonts (Liberation, Carlito/Caladea, DejaVu/Noto/FreeFont, Microsoft core fonts).

Key numbers (mean similarity / share exact, fast models):

| | English OCR | language OCR | language OCR + fixes |
|---|---|---|---|
| all jobs | 0.739 / 14% | 0.949 / 38% | 0.984 / 51% |
| Latin glyph pipelines | 0.75–0.89 | 0.84–0.99 | 0.995–1.0 |
| Greek/Cyrillic | 0.37 | 0.88–0.99 | 0.98–0.999 |
| CJK (vote pipelines) | 0.18–0.30 | 0.83–0.89 | 0.96–0.97 |
| Hebrew/Arabic | 0.23–0.27 | 0.34–0.35 | 0.97 |
| Hindi/Thai | 0.31–0.34 | 0.72–0.88 | 0.88 |

The implementation reproduces the prototype and slightly beats it:
- **Multilingual corpus, language OCR:** 0.990 / 53% exact.
- **Windows-driver jobs:** every Latin, Greek, Cyrillic, Chinese, Japanese and Korean page is exact. Hebrew reaches 0.97, Arabic 0.92 (glyphs without a character mapping), Thai 0.97 and Hindi 0.98 (page OCR).
- **92-job corpus:** unchanged at 77/92 exact, and 22% faster.

Other findings:
- **Fast vs best models:** fast (0.946) equals best (0.945) and is about 50% faster.
- **Language order:** `L` (0.946) ≈ `L+eng` (0.943) > `eng+L` (0.938) > script models (equal accuracy but slow to load: Latin is 89 MB).
- **Script detection:** OSD detection is unreliable on short pages (30/37 correct, English and Polish detected as Cyrillic). It is not used.

## Goals / Non-Goals

**Goals:**
- Exact or near-exact text in the user's language for every pipeline the experiments covered.
- Fonts: tell users what is missing and how to fix it, and use the fonts they provide.
- Remove the decoder bugs the experiments exposed.

**Non-Goals:**
- **Full Unicode bidi algorithm.** Lines are reordered with a simplified visual-to-logical pass. Mixed-direction paragraphs with nested embeddings are not handled.
- **Naming a downloaded font that is not installed.** The driver's PCL XL header carries no name (`F0`, `F1`) and its outlines are rescaled and unhinted. Experiments showed that neither outline bytes nor contour/point counts match other versions of the same font, so a shipped fingerprint catalogue is not reliable.
- **Shipping or downloading fonts.**
- **Auto-detecting the OCR language.**

## Decisions

### D1. `ocr_language` is per call; the OCR context is explicit
Each text keyword takes `ocr_language` (default `eng`) and passes it to `read_contents(..., ocr_language=)`. An `OcrSettings(language, tessdata_dir)` object is threaded through the OCR helpers (`_ocr_word_boxes`, `_reread_words`, `_ocr_words`, `_ocr_page`, `_vote_page`). This replaces the module constant. Every call to Tesseract goes through one helper that applies `lang` and the tessdata directory.

The format is validated: `^(script/[A-Za-z_]+|[a-z]{3}(_[a-z]+)*)(\+(…))*$`. That rejects injection into Tesseract arguments.

### D2. Tessdata directory through the environment, not `--tessdata-dir`
On Windows, pytesseract splits `config` with `shlex(posix=False)`. A quoted `--tessdata-dir "C:\…\with space"` therefore reaches Tesseract with the quotes and fails: all three quoting variants failed in the experiment. `TESSDATA_PREFIX` works with any path. The helper sets it in `os.environ` for the duration of the call under a module lock, and restores the previous value. It is only set when a non-default directory is needed.

### D3. Provisioning: installed models first, then a verified download
- **When:** provisioning runs when a call first needs OCR (`OcrSettings.prepare()`), so jobs whose text needs no OCR never need a model.
- **Check:** `tesseract --list-langs` (cached per directory) lists the installed models and the system tessdata directory. If every requested model is installed, Tesseract runs with its default directory.
- **Cache:** otherwise the cache directory is used.
  - Location: `DOCTEST_TESSDATA_DIR`, else `%LOCALAPPDATA%\DocTest\tessdata` on Windows, `$XDG_CACHE_HOME/doctest/tessdata` (default `~/.cache/doctest/tessdata`) elsewhere, or `~/Library/Caches/DocTest/tessdata` on macOS.
  - Requested models that are installed are copied from the system directory into the cache once, because Tesseract reads all models from one directory.
  - Missing models are downloaded.
- **Source:** the download URL is `https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/<commit>/<lang>.traineddata`, pinned to commit `87416418657359cb625c412a48b6e1d6d41c29bd`.
  - Why fast models: the experiments found them as accurate as best and faster; Debian/Ubuntu packages ship them too.
  - Script models (`script/…`) are not in the manifest and must be installed by the user.
- **Manifest:** `DocTest/data/tessdata_fast.json` holds 126 models (12 KB): size and SHA-256 of each, computed from the pinned commit.
- **Download:** the existing scheme-validating opener in `DocTest/Downloader.py` streams the file to a temp file in the cache with a size limit of the manifest size. The SHA-256 is verified, then the file is moved into place with `os.replace`, the same pattern as the EAST model. Corrupt downloads are deleted.
- **Switches:** `DOCTEST_OCR_DOWNLOAD=0|false|no` disables downloading.

Why automatic: the library already provisions its EAST model automatically (spec `ocr-text-detection`). A missing model otherwise means a failed test, and the download is pinned and verified.

### D4. Script awareness
- **Script table:** `TesseractModels` maps language codes to scripts (about 70 codes; unknown three-letter codes default to Latin). `char_script` derives a letter's script from its Unicode name.
- **Page-OCR scripts:** the following scripts are read by page OCR for pages that need OCR, because `measurable()` is false when the OCR language includes one of them: Han, Hiragana, Katakana, Hebrew, Arabic, Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam, Sinhala, Thai, Lao, Khmer, Myanmar, Tibetan, Syriac and Thaana.
  - Evidence: page OCR reached 0.96–0.97 on CJK and RTL, versus 0.85–0.95 and 0.29–0.36 with voting.
  - Hangul stays on glyph voting: Tesseract inserts spaces between Hangul syllables (0.95 vs 0.905).
- **Page-level claims:** on page-OCR pages whose glyphs all carry plausible characters, the font text is compared with the OCR text, ignoring spaces. If they agree to at least 0.75, the font text is used (`direct`, confidence = agreement). This replaces per-glyph claim votes, which cannot align CJK words.
- **Claims in unreadable scripts:** `claim_vote` returns no evidence (`None`) when the claimed letter's script is non-Latin and not covered by the OCR language. With the same script, letters are compared by base letter. A claimed font left with no evidence at all is decoded directly.
  - Why: driver re-encodings (`!"#$`) are ASCII. Claimed non-Latin letters come from real glyph names, so overruling them with a model that cannot read the script destroyed correct text (Cyrillic `ps3uni` 0.37 → 0.999).

### D5. Line assembly
`build_lines` gains four post-steps:
1. **Mark attachment:** combining marks (Unicode categories Mn/Mc/Me) are merged into the preceding item in drawing order before position sorting. Thai improved from 0.893 to 0.970.
2. **Gap spaces:** a gap-inserted space is skipped between two CJK characters. Space glyphs are kept.
3. **Bidi:** a visual-to-logical pass for lines where right-to-left strong characters dominate. The line is reversed, then runs of left-to-right characters (letters, digits and number separators between them) are restored.
4. **NFKC normalization** limited to these ranges: Alphabetic Presentation Forms, Arabic Presentation Forms A/B, CJK Radicals/Kangxi, and CJK Compatibility Ideographs.

`_ocr_words` orders the OCR words of right-to-left lines with a word-level version of the same pass: Tesseract returns each word in logical order. It also removes spaces between CJK characters.

### D6. Ligature votes
A word read over *n* glyphs with *n+k* letters (k = 1 or 2) gives its glyphs votes when exactly one f-ligature (`ffi`, `ffl`, `ff`, `fi`, `fl`) of length k+1 occurs in the word. The ligature's letters go to the glyph at its position. Example: `eng pdftops` "five" went from `�ve` to `five`.

### D7. Look-alikes
A word-initial `I`/`l` followed by a lowercase letter is decided by the glyph's height above the baseline. It is compared with the median height of capitals (B, D, E…) and of ascenders (b, d, h, k) of the same font. When the font draws them alike (difference ≤ 2% of the size), or there is no reference, the OCR vote stands. The other context rules are unchanged: after a lowercase letter → `l`, next to digits → `1`. This fixes "Ies"/"Iazy" and keeps "TotaI" → "Total".

### D8. Synthetic spaces
`_BOX_FLAGS` adds `TEXT_INHIBIT_SPACES`. MuPDF otherwise inserts a zero-width space at the origin of the next glyph whenever glyphs are positioned one by one. `_ink_boxes` then gave that space's empty box to the real glyph. Experiment: `deu pcl5sf` went from 0.95 to 1.0, with no change on the 92-job corpus.

### D9. Width matching
`_read_candidate` pads the width table to the glyph count with the last `hmtx` width (TrueType rule). Previously Consolas, Courier New and other fonts with short `hmtx` tables lost all higher glyphs.

`match_font` returns a `FontMatch(candidates, chars, score, reason, advances)`:
- **Scale:** candidates are kept only if their median scale is within 1% of 1000, 1024, 2048, 4096 or the candidate's `unitsPerEm`. Arial Narrow measured 1219 against the driver's 1000, Arial 999.7.
- **Ties:** among candidates within 0.02 of the best score, a glyph's character is used only if all of them agree on it and the glyph's own width agrees. Otherwise it is `None`, and that glyph is decoded by OCR votes. Zero-width glyphs are exempt from the width check: drivers send spaces with zero width and advance the cursor themselves.
- **Reasons:** a font with fewer than 3 distinct widths is `monospace`. A font with fewer than `FONT_MATCH_MIN_GLYPHS` glyphs has `too few glyphs`. Otherwise the reason is `no installed font matches`.

`font_match_pages` builds pages only from identified fonts. Glyphs with `None` characters are left to glyph voting. Because the page is then not fully decoded, such pages fall back to the normal chain: it keeps `font_match` only for pages whose glyphs all decoded.

Experiment results: with the true font missing, Arial Bold Cyrillic was previously decoded from Arial Narrow Bold with 5 wrong letters and is now unidentified. Verdana vs MS Reference Sans had 1 wrong letter and now has 1 OCR-decoded letter.

### D10. Font inventory (`DocTest/PrintJobFonts.py`)
`read_fonts(path, font_dirs)` returns `FontEntry(name, origin, format, glyphs, status, detail, hint)`. Jobs that define their fonts without naming them (procedure-based Type 3 fonts) list the converted PDF's fonts instead.
- **PostScript:**
  - names from DSC (`%%DocumentNeededResources`, `%%IncludeResource`, `%%DocumentSuppliedResources`), `/FontName`, Windows driver `/OrigFontName <hex>`, and `findfont`/`selectfont` literals;
  - formats from `/FontType` and `Type42DictBegin`/`CIDT42Begin`;
  - status from the conversion's renderer output:
    - `Substituting font X for Y.` → Y substituted by X;
    - `Can't find (or can't open) font file Y` without a substitution → missing;
    - `Loading X font from …` for one of the 35 base fonts → available, alias X.
  - The renderer output is kept on `Conversion.log`.
- **PCL XL:**
  - downloaded fonts from `BeginFontHeader` (name, TrueType or bitmap from header byte 4, glyph count from `ReadChar`), with `match_font` status;
  - resident fonts are `SetFont` names never downloaded, status `available` (rendered with GhostPCL's resident set) unless the conversion failed with the resident-font error.
- **PCL 5:**
  - soft fonts from `ESC )s#W` headers (format 0/20 bitmap, 15/16 TrueType, name at bytes 48–63, typeface);
  - resident selections from `ESC (s#T` typeface numbers, named from a small table of common HP typefaces;
  - status `available` (GhostPCL substitutes by attributes, silently).
- **Hints:**
  - PostScript substitution: "install the font or pass its folder as font_dirs". If a platform font folder contains a file whose PostScript name matches, its path is named.
  - Unidentified PCL XL download: "text is read with OCR; install the font the document was printed with or pass its folder as font_dirs". For common Windows fonts it names the Microsoft core fonts (Arial, Times New Roman, Courier New, Verdana, Georgia, Trebuchet MS), verified to decode all six test languages. Liberation decodes only ASCII and is not recommended.

### D11. Font path for Ghostscript
For PostScript, `convert_print_job(path, paper, font_dirs)` adds `-sFONTPATH=<dirs joined by os.pathsep>`. The cache key includes the font directories. Ghostscript scans the path only when a font is missing: about 110 ms for the 917 files in `C:\Windows\Fonts`. PCL is unaffected, since GhostPCL uses its resident set.

### D12. Resident-font rendering error
When GhostPCL reports `error code -945` (PCL XL undefined font), `run_print_job_renderer` callers append the resident font names. These are the `SetFont` names of the job that no `BeginFontHeader` downloaded: "the job selects printer font(s) 'Futura', which GhostPCL does not provide".

### D13. Low-confidence hint
After decoding, if the OCR language is the default `eng` and a page used OCR with mean confidence below 0.8, or contains `�`, one warning per call suggests `ocr_language`.

## Risks / Trade-offs

- **[Risk] A download at test time slows the first run or fails offline.**
  - Mitigation: models are small (fast `deu` is 1.5 MB, the largest under 11 MB), are fetched once per cache, the switch disables downloads, and the error explains how to pre-install models.
- **[Risk] The pinned commit disappears or GitHub changes raw URLs.**
  - Mitigation: the manifest names the repository and commit, the error message names the file to install manually, and installed models are always preferred.
- **[Trade-off] The simplified bidi pass mis-orders some neutral characters at line ends, and hyphenated numbers in Arabic context.**
  - The experiments measured 0.97 (Hebrew) and 0.92–0.96 (Arabic). That is acceptable versus 0.24–0.35 before. A full UBA would add a dependency.
- **[Trade-off] Page OCR for CJK and RTL loses the per-glyph consistency guarantee** (equal shapes decode equally) on those pages. Comparisons between jobs of the same driver can therefore show OCR noise in those scripts.
- **[Risk] Width matching becomes stricter.** A previously identified font whose scale is implausible (an unusual driver unit) is now unidentified and read by OCR.
  - Mitigation: the scale set covers the units seen in practice (Microsoft driver 1000; font units). The font report names the reason.
- **[Trade-off] `font_dirs` changes PostScript rendering only when given.** By default, Ghostscript still substitutes fonts that are installed but not found by its OS query; this happened for Arial on Windows. The font report tells users to pass the folder.

## Open Questions

_None._ The experiments settled the choices above.
