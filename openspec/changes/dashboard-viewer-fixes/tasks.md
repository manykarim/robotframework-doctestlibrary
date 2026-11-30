# Tasks

## 1. Library: small differences and score wording

- [x] 1.1 Add `_small_difference_regions(absolute_diff)` to `DocTest/VisualTest.py`: mask `absolute_diff > 0`, dilate 2 iterations without erode, external contours, boxes padded to ≥ 8×8 px and clamped, overlaps merged until stable, sorted by max grey delta then area, capped at 50 (deterministic)
- [x] 1.2 In the result-writer path, when a page is not similar and `diff_rectangles_cache` is empty, use the fallback regions for `diff_regions` and `save_candidate_with_diff`, and add the page note "N small differences below the region size were outlined individually"; leave `get_diff_rectangles` and the movement-tolerance branches unchanged
- [x] 1.3 Change the "Visual differences detected. SSIM score" log message to name the difference score (1 − SSIM)
- [x] 1.4 Unit tests in `utest/`: a 5-pixel difference gets ≥ 8×8 fallback regions and the note; an ordinary failure keeps exactly the engine's rectangles and has no note; 400 specks give ≤ 50 regions, strongest first; regions are identical across two runs; movement-tolerance outcomes are unchanged on the existing movement tests

## 2. Frontend: fit

- [x] 2.1 Rework `useViewTransform` in `ZoomPane.tsx`: remember the content's natural size and a `fitted` flag; `fit(paneWidth, paneHeight)` computes and centres; wheel, drag, `centerOn` and `actualSize` clear `fitted`; dynamic zoom floor `min(0.25, fittedScale)`
- [x] 2.2 Fit button measures the first visible pane of the current mode; double-click measures the clicked pane (pass the pane rect from `ZoomPane`)
- [x] 2.3 Refit on mode change and on primary-pane resize (`ResizeObserver` on the first visible pane, ignoring 0×0 and changes under 1 px) only while `fitted`; reset the content size and `fitted` on page change
- [x] 2.4 `SingleImageView` fits on load the same way
- [x] 2.5 CSS: inside zoom panes images keep `max-width: none`; move the side-by-side border off the image so every mode renders at natural size × scale

## 3. Frontend: labels, DPI, notice, notes

- [x] 3.1 Add a shared `formatScore` (scientific below 1e-4, `0` for zero, 6 significant digits otherwise); viewer label "Difference (1 − SSIM)" with tooltip, history column "Difference"
- [x] 3.2 Add `renderedFormat(descriptor)` using `format` or, without it, the path extension; show the header DPI chip only for `pdf`, `pcl5`, `pclxl`, `ps`; keep `dpi` in the mask editor link
- [x] 3.3 Mask editor: show the DPI banner for rendered documents or when mm, cm or pt is selected
- [x] 3.4 Zero-region notice for failing pages: blink and overlay when both images exist, the diff image only when `images.diff` exists, never highlight; disable next/previous difference for that page
- [x] 3.5 Show the current page's notes from `detail.sidecar_json.pages[n].notes` under the viewer
- [x] 3.6 Rebuild the frontend (`npm run build`), run lint and type checks

## 4. End-to-end and dashboard tests

- [x] 4.1 Extend the e2e journey: switch to side-by-side, click Fit and assert the image bounding box lies inside every pane; zoom to a non-fit level, switch mode and assert the zoom is kept; narrow the viewport while fitted and assert a refit
- [x] 4.2 E2E: a 1000×6000 capture fits a side-by-side pane and wheeling out from the fitted scale does not jump to 0.25×; a new-baseline capture larger than the pane is fitted
- [x] 4.3 E2E: a web comparison shows no DPI chip and the score as a difference in scientific notation; a PDF comparison without `format` shows the DPI chip
- [x] 4.4 E2E: a failing page without regions shows the notice (with and without a diff image) and disables region navigation; the fallback-region note is displayed

## 5. Docs and verification

- [x] 5.1 Update `docs/dashboard.md` (fit behaviour, difference score, notice for pages without regions) and the result-sidecar description of the score in the docs
- [x] 5.2 Run the full unit suite, the dashboard tests and the e2e suite locally, one suite at a time
- [x] 5.3 Re-run the two-browser web demo, ingest it and verify by hand: Fit in every mode and window size, no DPI chip, difference labels, fallback regions on the Firefox form page
- [ ] 5.4 CI green on the pull request
