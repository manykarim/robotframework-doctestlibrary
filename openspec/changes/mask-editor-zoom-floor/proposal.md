# Proposal: mask-editor-zoom-floor

## Why

PR #194 added a Scale control to the mask editor: a slider, a number field and a **Fit** button. The lowest zoom is 10 %, but the automatic fit can be lower. A 400 × 18000 px page fits at 4 %, and the slider then shows 10 % while the page is drawn at 4 %. Pressing Home on the slider jumps to 10 % (more than double), so you can't get back to the fitted view with the slider. Measured on the merged code in Chromium, found in the review of #194.

The zoom behavior from #194 isn't in the `mask-editor` spec yet. This change adds it, together with the fix, so the limits are recorded and tested in one place.

## What Changes

- **The lowest zoom follows the fit when the fit is below 10 %.** The slider and the number field share that lowest value, so both show the same number as the page at the fitted zoom. Choosing the lowest value (Home on the slider, or a typed value at or below it) returns to the exact fit, the same as **Fit**. For pages that fit at 10 % or more, nothing changes.
- **Values are kept consistent.**
  - The lowest zoom never exceeds the highest (from #194's canvas size limit).
  - The controls never show less than 1 %.
  - A zoom carried to another page of the same document is kept within that page's limits.
  - The number field's arrows step by 1 %, so they don't step from an odd minimum (4, 9, 14…).
- **Docs:** `docs/dashboard.md` (mask editor) states that the lowest zoom is 10 %, or the fitted zoom when that is lower.
- **Spec:** the `mask-editor` capability gains a requirement for page zoom: the fit by default, the limits, typing a value, Fit, and resetting on a new document. It records the behavior from #194 and this fix.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `mask-editor`: adds a page zoom requirement (fit by default, lowest and highest zoom, typed values, reset on a new document).

## Impact

- **Code:** `frontend/src/MaskEditor.tsx` (how the lowest zoom is computed). No backend or library change.
- **Tests:** `e2e/test_viewer_fixes.py`.
  - The high-DPI test expects Home on the slider to give 10 % for every page size, including the 400 × 18000 page. That expectation changes to the fitted zoom, and a check that the slider and the number field agree at the fit is added.
  - New tests: returning to the exact fit, a zoom carried to a page of another size, and typed values applying live.
- **Docs:** one sentence in `docs/dashboard.md`.
