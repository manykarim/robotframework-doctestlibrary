# Proposal: input-robustness

## Why

Six open issues share one theme: inputs the library should handle cleanly instead produce a false pass, a crash or silently missing output. Each one was reproduced on `main` and each fix was tried in a spike:

- a document without pages passes the comparison and can even become the new baseline (#161);
- under pabot, every screenshot link in the merged log is broken (#178);
- an exact template search (`threshold=0.0`) misses exact crops because of float noise (#183);
- block-based SSIM crashes on 1–2 px edge blocks, including on the repository's own 450×450 test photos (#186);
- on Windows, images under non-ASCII paths can't be read, screenshots and sidecar images under such paths are silently not written, and PCL/PostScript comparisons fail completely when TEMP contains a non-ASCII character (#187);
- the docs and the `web-visual-testing` spec promise that `ignore_antialiasing` plus a pixel budget still fails on changed text, which measurements contradict (#184).

None of these changes the verdict for valid input that works today, so they can ship as a patch release.

## What Changes

- **Documents without pages are rejected (#161).**
  - `Compare Images`, `Compare Pdf Documents` and `Compare Pdf Structure` fail with "has no pages" when either document has 0 pages.
  - A reference run refuses to promote a candidate that cannot be opened or has no pages.
  - A page-count mismatch fails as a test failure naming both counts ("reference 1, candidate 2") instead of a raw `ValueError`.
  - `DocumentRepresentation` keeps raising `ValueError` for Python callers, and `Get Text From Document` on an empty PDF still returns "".
- **Screenshot links work under pabot (#178).** The log links the screenshot file name that is actually written, without the `PABOTQUEUEINDEX` prefix, so pabot's own link rewriting finds it with `--artifacts jpg,png --artifactsinsubfolders`. The docs mention `embed_screenshots=True` as the alternative.
- **`threshold=0.0` template search is exact (#183).**
  - Matches within 1e-6 of the threshold count, which absorbs float noise.
  - With `threshold=0.0`, a match also needs identical pixels: every near-zero match position is checked, so an OpenCV 5 noise ordering can't hide the exact one.
  - The failure message shows the raw match value.
- **Block-based SSIM handles thin edge blocks (#186).** A differing block thinner than 3 px is scored on a window that extends back into its neighbour, up to 7 px. Only an image that is itself thinner than 3 px uses a plain pixel check. Blocks that work today keep their scores.
- **Unicode-safe image I/O (#187).** Every image read and write in `DocTest` and `doctest_dashboard` goes through Python's file API, with OpenCV used only as codec. This covers rendered pages, screenshots, sidecar images, and loading the EAST model from a byte buffer. A failed screenshot write logs a warning instead of a dead link.
- **Honest tolerance docs (#184).**
  - The docs, the keyword docs and the `web-visual-testing` spec say that `ignore_antialiasing` and pixel budgets cannot tell a one-character change from font-rendering noise.
  - They also say that `pixel_intensity_threshold` hides subtle colour changes from the budgets.
  - Masks, stable rendering and `threshold=0` are recommended first.

## Capabilities

### New Capabilities
- `input-robustness`: how comparisons treat empty documents, non-ASCII file paths and output written for parallel (pabot) runs.

### Modified Capabilities
- `comparison-correctness`: block-based SSIM requirement gains thin-edge-block behaviour.
- `template-detection-config`: exact template search semantics for `threshold=0.0`.
- `web-visual-testing`: the anti-aliasing tolerance requirement states its limit; the "content change still fails" scenario is corrected.

## Impact

- **Code:**
  - `DocTest/VisualTest.py`: compare/promote guards, `add_screenshot_to_log`, `image_should_contain_template`.
  - `DocTest/PdfTest.py`: compare/promote guards.
  - `DocTest/DocumentRepresentation.py`: block SSIM, image reads/writes.
  - `DocTest/Ocr.py`, `DocTest/ResultWriter.py`, `DocTest/WebVisualTest.py`, `doctest_dashboard/engine.py`, `doctest_dashboard/ingest.py`.
  - New `DocTest/image_io.py`.
- **Tests:** new unit tests per issue, and `utest/test_visualtest_simple.py`, whose mock of `cv2.imwrite` must follow the helper.
- **Docs:** `docs/web-visual-testing.md`, `docs/web-vrt-analysis.md`, the keyword docstrings and the pabot note in `DocTest/__init__.py`.
- **Compatibility:** no API change. The behaviour changes only for inputs that were broken: empty documents, pabot links, non-ASCII paths, thin-block crashes, and exact-template noise.
