# Design

## Context

- **Zoom and fit:**
  - `useViewTransform` (`frontend/src/ZoomPane.tsx`) holds one shared transform per page viewer. All panes of a mode use it, so side-by-side panes stay synchronized.
  - `PageViewer` (`ComparisonView.tsx`) calls `fitTo` once per page id, on the first image load, measuring the first `.zoom-pane` of the current mode. That mode is overlay by default: a full-width pane.
  - `fitTo` stores the resulting transform in `fitRef`. Fit and double-click call `reset()`, which replays it.
  - Side-by-side panes are about a third as wide, so the replayed transform overflows them. The e2e journey only checks that the zoom label round-trips.
  - `zoomAt` clamps to 0.25–8×, but `fitTo` doesn't, so a fitted tall page jumps to 0.25× on the first wheel event.
  - `SingleImageView` never fits.
  - `.viewer .images img { max-width: 100%; border }` beats `.zoom-content img { max-width: none }` in side-by-side, which adds a 2 px border to those images only.
- **DPI and score:**
  - `VisualTest` writes `dpi` into both descriptors for every input, including PNG screenshots.
  - Descriptors carry `format` (`pdf`, `pcl5`, `pclxl`, `ps`, `image`) since the result-coverage change, but only when the file was readable. Older results have none.
  - The page `score` is `1 − SSIM`, or `1 − max(lowest block, 0)` in block-based mode. The viewer labels it "SSIM", the history column rounds it with `toFixed(4)`, and the Robot log says "SSIM score".
- **Regions:**
  - `get_diff_rectangles` dilates and erodes the absolute difference (5 iterations each) and drops contours under 100 px².
  - The same function feeds the movement-tolerance branches (`VisualTest.py` ~665, 864, 911) as well as the result writer.
  - A Firefox capture with 5 changed pixels (maximum grey delta 32) therefore failed with `diff_regions: []`.
  - Page `notes` exist in the sidecar model, but they aren't stored in the `pages` table or exposed through the page API.

## Goals / Non-Goals

**Goals:**
- Fit always shows the whole page in the pane on screen, in every mode and at every window size.
- Every label and chip in the viewer is true for the comparison being shown.
- A failing page always gives the reviewer somewhere to look.

**Non-Goals:**
- Changing what counts as a difference: thresholds, the SSIM computation or the region-size filter for ordinary failures.
- Per-mode zoom memory.
- Database schema changes: notes are read from the stored sidecar JSON.
- Making Firefox captures deterministic. A real 5-pixel difference at threshold 0 is still a failure.

## Decisions

Each decision was drafted first and then cross-reviewed; the review changed D1, D2 and D4 and refined D3.

### D1. Fit is computed for the current pane, not replayed

- **Content size instead of a transform:** `useViewTransform` remembers the content's natural size from the first loaded image, plus a `fitted` flag.
- **`fit(paneWidth, paneHeight)`** computes `min(paneWidth / w, paneHeight / h, 1)` and centres the image.
- **Fit button:** measures the first visible `.zoom-pane` of the current mode.
- **Double-click:** measures the pane that was clicked.
- **What marks the view as moved:** wheel zoom, drag, `centerOn` (region navigation) and 100% all clear `fitted`.
- **Automatic refit:** while `fitted` is still set, the view refits when the mode changes and when the primary pane resizes. A `ResizeObserver` watches the first visible pane only, ignores 0×0 rectangles (mode unmount), and skips changes under 1 px to avoid subpixel oscillation.
- **Page change:** resets the content size and `fitted`.
- **Zoom floor:** `minScale = min(0.25, fittedScale)`, so fitting a tall capture and wheeling out stay consistent.
- **Single-image view:** uses the same fit-on-load.
- **CSS:** `.zoom-content img` takes precedence inside zoom panes (no `max-width`), and the side-by-side border moves to the pane. Every mode then shows the image at its natural size × scale.

**Alternatives:**
- *Always refit on mode switch:* discards a reviewer's deliberate 4× zoom on a region when they flip to blink to check it.
- *A transform per mode:* more state for little gain, and synchronized side-by-side panes still need one shared transform.
- *Observing all three panes:* rejected after review, because of redundant and oscillating refits.

**Review changes:** the dynamic zoom floor, marking navigation and 100% as user-adjusted, resetting on page change, single-pane observation, and covering the single-image view.

### D2. DPI chip only for rendered documents

- **When the chip shows:** the header shows the DPI only when the reference or candidate format is in the allowlist `pdf`, `pcl5`, `pclxl`, `ps`.
- **Older results:** when the format is missing, it is inferred from the path extension (`.pdf`, `.pcl`, `.pxl`, `.prn`, `.ps`, `.eps`). Anything else counts as raster.
- **Mask editor link:** keeps passing `dpi` unchanged, because unit conversion needs it.
- **Mask editor:** shows its DPI banner for rendered documents, or when the selected unit is mm, cm or pt. The editor learns the format from the comparison detail it already loads.
- **Library:** keeps writing `dpi`. Schema v1 is additive-only, and other consumers may read it.

**Alternatives:**
- *Blocklisting `image`:* shows the chip for every result without a format (all older web results). The review recommended an allowlist.
- *Stopping the library from writing `dpi` for images:* a removal from schema v1.

### D3. The score is a difference

- **Viewer:** "Difference (1 − SSIM)", with a tooltip: "0 = identical; block-based comparisons report the worst block".
- **History:** the column is "Difference".
- **Formatting:** a shared `formatScore` helper prints values below 1e-4 in scientific notation (`3.5e-7`), zero as `0`, and everything else with 6 significant digits. The same helper is used in both places.
- **Library:** the "Visual differences detected. SSIM score: …" log message becomes "difference score (1 − SSIM): …".
- **Spec:** the result-sidecar wording is corrected. No data changes.

**Alternatives:**
- *Converting back to SSIM for display:* wrong for block-based mode, and it would disagree with the `threshold`, which is also a difference.

**Review changes:** the review also noted that the grid shows no score at all, so the change only touches the viewer and the history.

### D4. Fallback regions are produced by the library, and the dashboard explains when none exist

- **Where it applies:** only in the result-writer path of `VisualTest`, when a page is not similar and `diff_rectangles_cache` is empty. `get_diff_rectangles` itself isn't touched, so movement tolerance behaves exactly as before.
- **New helper `_small_difference_regions(absolute_diff)`:**
  1. take the mask `absolute_diff > 0`;
  2. dilate 2 iterations, with no erode, so single pixels survive;
  3. find external contours;
  4. compute bounding boxes, padded to at least 8×8 px around their centre and clamped to the image;
  5. merge overlapping boxes, iterating until stable;
  6. sort by the maximum grey delta inside each box, descending, then by area;
  7. cap the list at 50.

  The result is deterministic, so the ingest group key stays stable.
- **Use of the regions:** they become the page's `diff_regions`, are passed to `save_candidate_with_diff`, so highlight mode draws them, and add a page note: "N small differences below the region size were outlined individually".
- **Dashboard notice:** a failing page with zero regions (older results, size mismatches, failures that can't be localised) shows a notice. It suggests blink and overlay when both images exist, and the diff image only when `images.diff` exists. It never suggests highlight, because nothing is drawn there. Region navigation is disabled.
- **Page notes:** read from `detail.sidecar_json.pages[n].notes` and shown under the viewer.

**Alternatives:**
- *Computing regions in the dashboard from the diff image at serve time:* leaves the highlighted candidate, thumbnails, ingest group keys and recompare out of step with the viewer. Rejected by both the draft and the review.
- *Lowering `min_contour_area` globally:* changes movement-tolerance outcomes for every user.

**Review changes:** feeding the highlighted candidate too, dilating without eroding, ordering by intensity before the cap, surfacing page notes (they weren't exposed), and a notice that adapts to the images available.

## Risks / Trade-offs

- **Noisy pages:** with many scattered specks, the 50-region cap and the merge can produce a few large boxes. This is acceptable, because the alternative is no box at all, and the note states the count.
- **Fit while measuring:** the `ResizeObserver` refits only while the view is fitted. A reviewer who zooms during a resize keeps their zoom, which is intended.
- **Format inference from extensions** can be wrong for unusual names. It only decides whether a chip is shown, and new results always carry `format`.
- **Library behaviour:** recompare and new runs produce regions where there were none before. Gating doesn't change, since the pass/fail decision doesn't use regions. The group keys of such comparisons change once.
