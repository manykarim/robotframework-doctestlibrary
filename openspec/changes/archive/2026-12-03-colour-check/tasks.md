# Tasks

## 1. Implementation

- [x] 1.1 `DocTest/ColourCheck.py`: colour-only mask and chroma image (design D1)
- [x] 1.2 `check_color` (keyword and library import) and `color_threshold` (validated) arguments; keyword docs; sidecar settings
- [x] 1.3 The gate before the final page verdict with its skip conditions (D2) and the failure reporting (D3)

## 2. Tests

- [x] 2.1 Red/green fails; a budget that accepts grayscale pixels does not hide it; keyword and library opt-out; `color_threshold` boundaries and validation; masked change passes; moved coloured element passes; watermark handling and text-content rescue skip the check
- [x] 2.2 Noise: JPEG q70 re-encode of `testdata/Beach_left.jpg` and identical renders count no colour-only pixel; sidecar page of a colour failure has regions, the note, a non-black diff image and the settings
- [x] 2.3 Keyword-surface baseline regenerated; wheel baseline lists `DocTest/ColourCheck.py`

## 3. Docs and verification

- [x] 3.1 `docs/web-visual-testing.md` and README: colour-only changes are caught regardless of budgets, the opt-out, the thin-line limit
- [x] 3.2 Targeted unit tests (compare, pixel tolerance, movement, masks, result JSON), atest Compare and ResultJson, ruff, mypy (29 Compare Images unit-test files: 559 passed; atest Compare, ResultJson, PdfContent, MovementDetection, PrintJobs, ReferenceRun: 127 passed, 1 skipped as before)
- [x] 3.3 CI green on the pull request
