# Proposal: movement-tolerance-rework

## Why

`move_tolerance` is meant to accept content that moved a few pixels and still fail real changes. Today it does neither reliably (all reproduced on `main`):

- **#181, false passes:**
  - **Small changes.** Difference regions smaller than 100 px² are dropped. When nothing is left, both movement checks return "passed". So a new 6×6 dot, a changed price digit, an added period or a 1 px border change passes with "No difference areas detected".
  - **Changed glyphs.** A changed glyph can be "found" a few pixels away (the neighbouring "9"), so it is accepted as movement.
  - **PDF text path.** An added dot passes, and recoloured text passes as "moved 0".
  - **Extra tolerance.** `move_tolerance=5` accepts 5.75 px.
- **#182, false fails.**
  - A button moved by 2–3 px fails with `move_tolerance=5`, because each thin edge sliver is analysed alone, the search padding admits a wrong match, and three matching metrics on different scales compete.
  - Even the old `orb` method passes only 13 of 32 true moves.

On a matrix of 71 fixtures (moves of 0–8 px in every direction, sub-pixel moves, changed and moved text, the issue fixtures), the current template method passes 27 of 35 true moves and fails only 22 of 36 real changes. A spiked redesign passes 34 of 35 and fails all 36, at the same or lower runtime.

## What Changes

- **One image-based movement check** replaces the per-method matching for `move_tolerance`:
  - **Regions:** the difference rectangles are split into connected groups of changed pixels and grown to at least 8 px. When region detection leaves nothing on a failing page, the small-difference regions are checked instead of passing.
  - **Search:** each region is searched with one metric (`TM_SQDIFF_NORMED`) within ±`move_tolerance`, in both directions, on edge-padded images, so the page border doesn't clip the search; the smallest of equally good shifts wins.
  - **Acceptance:** a region counts as moved only when, at the found offset, at most 1% of its pixels lack a match within 20 grey levels in the other image's 3×3 neighbourhood, in both directions.
  - **Not movement:** an offset of 0 is "changed in place", unless the region matches within 1 grey level in a 3×3 neighbourhood (a sub-pixel move). A flat region can't be located and fails.
  - **Distance rule:** distances are compared with `move_tolerance + 0.5` (the nearest whole pixel) instead of `+ 0.75`.
- **PDF text path:**
  - When no difference rectangle remains, the small-difference regions are checked; a region without text fails.
  - When the words did not move (distance below 0.5 px) but the pixels differ (recoloured text, a dot inside a text region), the region fails as changed in place.
- **Explicit method choice:** an explicitly given `movement_detection=template` is no longer silently switched to the text path for PDFs with text. Without an explicit choice, PDFs keep the text path.
- **Deprecations:** `movement_detection=orb` and `sift` are deprecated for movement and use the new check, with a deprecation warning. Both stay available for `Image Should Contain Template`.
- **BREAKING (stricter results):** suites that passed only through these false passes now fail. No option restores the old behaviour.

## Capabilities

### New Capabilities
- `movement-tolerance`: what `move_tolerance` accepts as movement and what it rejects, on images and on PDF text.

### Modified Capabilities
- `template-detection-config`: the documented movement detection values; `orb` and `sift` are deprecated for movement.

## Impact

- **Code:**
  - `DocTest/VisualTest.py`: `_check_movement_with_images` rewritten; `_check_movement_with_text` gets the no-region and changed-in-place rules; the caller passes `absolute_diff` and respects an explicit method.
  - The old per-method movement helpers stay where `Image Should Contain Template` uses them.
- **Tests:**
  - new movement matrix tests (the issue fixtures, moves of 1–3 px, the receipt digit, the dot, PDF text cases);
  - `utest/test_movetolerance.py`: two fixtures drew multi-line text on top of static text, contrary to their own "no overlap" docstring, and are corrected.
- **Docs:** the `move_tolerance` keyword docs and README: what counts as movement, the 0.5 px rule, known limits (an object moving over a textured background or over static content).
