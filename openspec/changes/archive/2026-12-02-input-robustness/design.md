# Design: input-robustness

## Context

Each fix below was validated in a scratchpad spike against the reproductions in the issues and against the targeted existing tests (template detection, movement, compare, PDF content, print jobs, dashboard). The spikes monkeypatched the library; this design moves the same logic into the code.

## Goals / Non-Goals

**Goals**
- Fail clearly on documents without pages, and never promote them.
- Make screenshot links resolve under pabot's default artifact handling.
- Make `threshold=0.0` template search exact, independent of OpenCV's float noise.
- Remove the block-SSIM crash on thin edge blocks without changing scores that work today.
- Unicode-safe image I/O on Windows for every read and write.
- Correct the tolerance documentation and spec.

**Non-Goals**
- Mask validation, unknown arguments, movement tolerance, the colour check and the SSIM implementation swap. These are separate changes.
- Ghostscript/GhostPCL path handling. The spike rendered PCL and PS under non-ASCII input paths and TEMP correctly; only OpenCV's reads failed.

## Decisions

### D1 Empty documents (#161)
- A helper `require_pages(document, role)` in `DocTest/DocumentRepresentation.py` raises `AssertionError(f"The {role} document {path} has no pages; it cannot be compared.")`.
- **Where it is called:**
  - `compare_images`, `compare_pdf_documents` and `compare_pdf_structure`, after both documents are built, inside the existing `try/finally` that closes them, so no PyMuPDF handle leaks (comparison-correctness "deterministic close");
  - `image_should_contain_template`, before `pages[0]`.
- The constructor stays permissive, so `Get Text From Document` and Python callers are unaffected.
- **Reference run with an empty reference.** When `reference_run` is on and the *reference* has no pages, the candidate is checked and promoted instead of failing. This repairs a baseline poisoned before this fix.
- **Page-count mismatch.**
  - `compare_images` converts the mismatch `ValueError` into an `AssertionError` "Documents have different number of pages: reference N, candidate M."
  - `DocumentRepresentation` keeps raising `ValueError`; its message gains the counts.
  - `PdfTest.compare_pdf_documents` keeps its `AssertionError` and gains the counts.
  - `Compare Pdf Structure` keeps its structural difference report, which already lists page differences and honours `ignore_page_boundaries`.
- **Promotion.** `promote_candidate_to_reference(reference, candidate, page_count=None)` raises `AssertionError` when `page_count == 0`.
  - Callers that already loaded the candidate pass its count.
  - On the missing-reference path, which loads nothing today, the caller builds the candidate's `DocumentRepresentation` with the comparison's options (DPI, paper size, envelope handling), takes the count and closes it.
- **Out of scope for promotion:**
  - `WebVisualTest` promotes a screenshot it has just decoded, so it always has one page.
  - The dashboard's review promotion copies candidates that were already compared and ingested.
- **Alternative rejected:** raising in `DocumentRepresentation.__init__`. That changes `Get Text From Document` and Python API behaviour in a patch release.

### D2 pabot screenshot links (#178)
- In `add_screenshot_to_log`, the link is `screenshot_dir / screenshot_name`, the written name.
- `uuid1()` already makes names unique across processes, so the index prefix adds nothing.
- `PABOTQUEUEINDEX` stays in use for the result writer.
- The write result is checked, and directory creation is inside the same guard: on failure the library logs `logger.warn` naming the path and logs no link.
- The other ignored write results also warn on failure: `DocumentRepresentation` page image saving and the dashboard engine's render.
- The pabot note in `DocTest/__init__.py` and in `README.md` lists `--artifacts jpg,png --artifactsinsubfolders` and `embed_screenshots=True`.

### D3 Exact template search (#183)
```python
EPS = 1e-6
match = min_val <= threshold + EPS
if match and threshold == 0:
    ys, xs = np.nonzero(res <= EPS)
    order = np.argsort(res[ys, xs], kind="stable")      # best first
    hit = None
    for i in order:                                     # usually the first one
        y, x = int(ys[i]), int(xs[i])
        if np.array_equal(img_gray[y:y + h, x:x + w], template_gray):
            hit = (x, y)
            break
    match = hit is not None
    if hit:
        top_left = hit
bottom_right = (top_left[0] + w, top_left[1] + h)       # recomputed after the choice
```
- **No cap.** A mostly blank template can have thousands of near-zero positions. Each check is a slice comparison, so 10,000 positions of a 100×100 template take well under a second, and the loop stops at the first exact one.
- Coordinates are Python `int`s.
- The failure message prints `min_val` with `.3e` next to the confidence.
- **Alternative rejected:** checking only `min_loc`. On OpenCV 5 a one-pixel-changed region can score 0.0 while the exact one scores 2.5e-7, so the exact match would be missed.

### D4 Small images and thin edge blocks (#186)
- **Full-image SSIM** (`compare_with`, before block mode):
  - uses `win_size = 7` when both sides are ≥ 7;
  - otherwise uses the largest odd value ≤ the smallest side, but at least 3;
  - an image thinner than 3 px is scored `1 - max|Δ|/255`, and its diff map is the absolute difference.
  - Today such images raise `ValueError: win_size exceeds image extent`.
- **Block mode:**
- In `block_based_ssim_comparison`, when a differing block's height or width is below 3, the slice start moves back to `max(0, end - 7)` on that axis. The block is scored on the extended window with `win_size` from the existing rule.
- If the extended slice is still thinner than 3 (the whole image is that thin), the score is `1 - max|Δ|/255`.
- Blocks ≥ 3 px are untouched, so the 24 working cases showed 0 drift in the spike.
- **Alternatives rejected:**
  - Merging the thin edge into its neighbour drifted one existing score.
  - A plain pixel check on thin blocks puts the score on another scale.

### D5 Unicode-safe image I/O (#187)
- New module `DocTest/image_io.py`:
  - `imread(path, flags=cv2.IMREAD_COLOR)` uses `np.fromfile` then `cv2.imdecode`. It returns `None` on a missing, empty or undecodable file, like `cv2.imread`, so callers keep their `None` checks. It catches `OSError`, `ValueError` and `cv2.error`.
  - `imwrite(path, image, params=())` uses `cv2.imencode` with the path's extension, then `tofile`. It returns `bool` and catches `OSError`, `ValueError` and `cv2.error`, so a bad extension, a `None` image or an unwritable directory gives `False`.
  - `read_net(path)` reads the EAST model bytes and calls `cv2.dnn.readNetFromTensorflow(bytes)` for `.pb`, falling back to `cv2.dnn.readNet(path)` for other model types.
- **Call sites switched:**
  - `DocumentRepresentation.py:1167, 1349, 1551`
  - `Ocr.py:179, 212`
  - `ResultWriter.py:197`
  - `VisualTest.py` screenshot writes
  - `WebVisualTest.py:274`
  - `doctest_dashboard/engine.py:79`
  - `doctest_dashboard/ingest.py:46`
  - any further `cv2.imread`/`imwrite` found by grep at implementation time
- `utest/test_visualtest_simple.py` mocks `cv2.imwrite`; it is changed to mock `DocTest.image_io.imwrite` or the module attribute used.
- A unit test using a temporary directory named `Bestätigung_äöü` runs on every OS. On Linux it passes trivially, on Windows it is the regression test.

### D6 Tolerance documentation (#184)
- `docs/web-visual-testing.md` (Cross-browser tolerance and Pixel budgets bullets), `docs/web-vrt-analysis.md` (its conclusion) and the `Compare Images` / `WebVisualTest` docstrings get the following:
  - the limit: a changed digit or character can pass with `ignore_antialiasing` and/or a budget;
  - the recommended order: masks for dynamic values, stable rendering, strict `threshold=0`; tolerances only for cross-browser smoke checks;
  - that `pixel_intensity_threshold` (default 20) makes changes of ≤ 20 grey levels invisible to the budgets.
- The keyword HTML docs (`docs/*.html`, built by `invoke libdoc`) are regenerated at the version bump, as for every release, so the versioned files are not overwritten with unreleased text.

## Risks / Trade-offs

- **[A user promoted 0-page baselines on purpose]** → Unlikely, since such a baseline compares nothing. The failure message says why.
- **[Mocks of `cv2.imread`/`cv2.imwrite` in user tests stop intercepting]** → Internal only; the library has no public contract on cv2 calls.
- **[EAST loading via `readNetFromTensorflow` behaves differently from `readNet`]** → The spike loaded the model this way and OCR results matched. The existing OCR tests cover it.
- **[A pabot user relied on `notimestamps` plus the prefixed link]** → pabot rewrites the plain name for both timestamped and `notimestamps` copies (6/6 links in the spike).

## Migration Plan

Patch release 0.36.1 with changelog entries per issue. No user action is needed; the docs list pabot's `--artifacts` flags and `embed_screenshots=True`.

## Open Questions

None.
