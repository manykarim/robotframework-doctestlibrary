# Tasks

## 1. Unicode-safe image I/O (#187)

- [x] 1.1 Add `DocTest/image_io.py` with `imread`, `imwrite` and `read_net` (design D5)
- [x] 1.2 Switch every `cv2.imread`/`cv2.imwrite`/`cv2.dnn.readNet` call in `DocTest/` and `doctest_dashboard/` to the helpers; update `utest/test_visualtest_simple.py`'s mock
- [x] 1.3 Unit tests: read, write and model load under a `Bestätigung_äöü` directory; a failed write returns False

## 2. Screenshot links (#178)

- [x] 2.1 Link the written screenshot name without the pabot prefix; warn and log no link when the write fails
- [x] 2.2 Warn on ignored write failures in `DocumentRepresentation` page image saving and the dashboard engine render
- [x] 2.3 Unit tests for the link with `PABOTQUEUEINDEX` set and for a failed write; pabot note in `DocTest/__init__.py` and `README.md`

## 3. Documents without pages (#161)

- [x] 3.1 Add `require_pages` and call it inside the close-guarded blocks of `compare_images`, `compare_pdf_documents`, `compare_pdf_structure` and before `pages[0]` in `image_should_contain_template`
- [x] 3.2 Page-count mismatch: counts in the `ValueError`, `AssertionError` at the `Compare Images` boundary, counts in `PdfTest`'s message
- [x] 3.3 `page_count` check in `promote_candidate_to_reference`; callers pass the count, loading the candidate with the comparison's options on the missing-reference path; an empty reference is repaired during a reference run
- [x] 3.4 Unit and Robot tests: 0-page vs 0-page in the three keywords, mismatch message, reference run with an empty candidate creates no file, a reference run repairs an empty reference, an unopenable candidate is not promoted, `Get Text From Document` on a 0-page PDF returns ""

## 4. Exact template search (#183)

- [x] 4.1 Epsilon, pixel-identity check over near-zero positions for `threshold=0.0`, raw value in the failure message (design D3)
- [x] 4.2 Unit tests: exact crops of the testdata images are found; a one-pixel-changed crop fails at 0.0 with a simulated 0.0 match value; the exact match is reported when it is not the lowest value, with int coordinates; `threshold=0.1` unchanged

## 5. Thin edge blocks (#186)

- [x] 5.1 Full-image SSIM window for images under 7 px; extend thin differing blocks to a 7 px window; pixel fallback only for images thinner than 3 px (design D4)
- [x] 5.2 Unit tests: 66×64 edge-only change fails cleanly; Beach pair at `threshold=0.6` completes; scores of blocks ≥ 3 px unchanged; 5×5 and 2×40 images fail as different without raising

## 6. Documentation (#184)

- [x] 6.1 Correct `docs/web-visual-testing.md` and `docs/web-vrt-analysis.md`: the limit, the recommended order and `pixel_intensity_threshold`
- [x] 6.2 Same statements in the `Compare Images` and `WebVisualTest` keyword docs (the HTML keyword docs are regenerated at the version bump, as for every release; release notes are written then, the repository has no CHANGELOG file)

## 7. Verification

- [x] 7.1 Rerun the issue reproductions (spike suites) against the implementation
- [x] 7.2 Full `utest`, targeted atest suites (Compare, PdfContent, TemplateDetection, ReferenceRun, PrintJobs), dashboard tests, ruff and mypy
- [x] 7.3 CI green on the pull request
