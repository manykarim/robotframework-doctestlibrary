# Tasks

## 1. Implementation

All in `frontend/src/MaskEditor.tsx`. Verify the group with `npm run build` (tsc) in `frontend/`.

- [x] 1.1 Lowest zoom: `fitBelowMin = fitScale * 100 < MIN_PERCENT` (compare the unrounded fit; a fit of 9.85 % counts). Compute `minPercent = min(maxPercent, fitBelowMin ? max(1, round(fitScale * 100)) : MIN_PERCENT)`, with the cap at `maxPercent` applied last. Use it for the slider's `min`, the number field's `min` and the clamp in `applyPercent`.
- [x] 1.2 Return to the fit: one function chooses a percent for every path: the slider, the number field's live `onChange` (which today calls `setUserScale` directly), and `commitScaleDraft`. When `fitBelowMin` and the chosen percent is at or below `minPercent`, it clears the stored zoom (`setUserScale(null)`, as **Fit** does), so the page is drawn at the exact fit (3.56 %, not 4 %). Otherwise it stores the percent.
- [x] 1.3 Keep the stored zoom within the page's limits: `scale = userScale === null ? min(fitScale, maxScale) : clamp(userScale, lowest, maxPercent / 100)`. `lowest` is `fitScale` when `fitBelowMin`, else `MIN_PERCENT / 100`. This covers a zoom carried to a page of another size in the same document.
- [x] 1.4 Display: both controls show `max(1, round(scale * 100))`, so a fit below 0.5 % shows 1, not 0. The number field gets `step={1}`, so its arrows don't step from an odd minimum (4, 9, 14…).
- [x] 1.5 `docs/dashboard.md` (mask editor): the lowest zoom is 10 %, or the fitted zoom when that is lower, and choosing it returns to the fit. Verify: the paragraph matches the spec requirement "Zoom limits".

## 2. Tests

All in `e2e/test_viewer_fixes.py`. Compare canvas heights, not widths, at the fit. For the 400 × 18000 page, the exact fit is 640 px tall and 4 % is 720 px. The widths, 14.2 px and 16 px, are within the suite's 2 px tolerance of each other.

- [x] 2.1 `test_mask_editor_high_dpi_zoom_stays_drawn`: at the fit, assert the slider's value equals the field's (`fitted_percent`), and both have `min` `min(10, fitted_percent)`. Home on the slider gives `min(10, fitted_percent)` instead of the fixed `10`. Verify: on current `main` the 400 × 18000 case fails at the new assertions, and after group 1 all three sizes pass.
- [x] 2.2 New test for the 400 × 18000 page, at device pixel ratio 1. From 50 %, each of these must draw the canvas 640 px tall and leave both controls at 4:
  - Home on the slider;
  - typing `4` without Enter;
  - typing `1` and pressing Tab.

  Then, from 50 %, the up arrow in the field gives 51. Verify: fails on current `main`, passes after group 1.
- [x] 2.3 New test: a two-page PDF whose page 1 is 360 × 14000 pt and page 2 is 360 × 500 pt, rendered at 72 dpi (fit about 4.6 % and 100 %). 14000 pt stays below the 14400 pt page-size limit of PDF. Set 6 % on page 1 and move to page 2. Assert page 2 is drawn at 10 % (50 px tall) and both controls show 10. Verify: fails on current `main` (drawn at 6 %), passes after 1.3.
- [x] 2.4 Typing applies live: in `test_mask_editor_scale_resizes_canvas_and_keeps_masks_panel_left`, after typing `150` key by key and before Enter, assert the canvas is 1500 px wide.
- [x] 2.5 Unchanged behavior: the rest of `test_mask_editor_scale_resizes_canvas_and_keeps_masks_panel_left` still passes unchanged. On the 1000 × 700 page it already covers:
  - Home on the slider gives 10;
  - typing `5` clamps to 10 and `450` clamps to 400;
  - a cleared field restores the zoom;
  - **Fit** returns to 90.

## 3. Verification

- [x] 3.1 Full e2e suite on Chromium passes: `npm run build` in `frontend/`, then `uv run --locked --no-build pytest e2e --browser chromium`.
- [x] 3.2 CI green on the pull request (#195).
