# Design: movement-tolerance-rework

## Context

- **When the check runs.** The movement check runs only for a page that failed the SSIM check, inside `compare_images`, with the rectangles from `get_diff_rectangles`. That function dilates and erodes the absolute difference 5× and drops contours under 100 px².
- **Two paths:**
  - `_check_movement_with_images`, for images or an explicit image method. Per rectangle it calls `find_partial_image_position`, which dispatches to template (three metrics), orb or sift.
  - `_check_movement_with_text`, for PDFs with text. It measures word positions.
- **Both return True for "no rectangles".**

The design below is the spike's tuned configuration (`scratchpad/issues/spike-B/patch.py`). It was measured on 71 fixtures and against the existing movement tests.

## Goals / Non-Goals

**Goals**
- Accept moves of up to `move_tolerance` px reliably on uniform backgrounds.
- Never accept a real change (new or removed content, changed glyphs, recolouring) as movement.
- Keep the runtime at today's level or below.

**Non-Goals**
- Objects moving over a textured background, over static content, or away from static content closer than the move distance (the vacated pixels are compared with that content). A shifted region cannot reproduce a background that did not move; that would need per-object segmentation. Documented as a known limit.
- Changing `get_diff_rectangles` or the result-writer regions.

## Decisions

### D1 Regions
- **Source.** Rectangles come from `get_diff_rectangles`. When it returns none on a failing page, `_small_difference_regions(absolute_diff)` (≥ 8×8, merged, at most 50) is used. When that is empty too, the page fails with "no difference region could be checked for movement". The caller passes `absolute_diff` to both paths.
- **Splitting.** Each rectangle is split into connected components of changed pixels (absolute difference > 20 in any channel), dilated by 2 px. Two neighbouring texts moving by different offsets are then checked separately.
  - In the spike this fixed `test_multiple_independent_movements` without changing any matrix result.
  - Merging nearby rectangles was rejected: it broke independent moves and helped nothing.
- **Minimum size.** Each region is grown to at least 8×8 px around its centre, clamped to the page.

### D2 Shift search
- Both images are padded by `tol + 2` with `BORDER_REPLICATE`.
- In both directions (ref→cand and cand→ref), the region's grayscale template is matched with `TM_SQDIFF_NORMED` inside the region grown by `tol` px.
- Of all positions within 1e-6 of the minimum, the one nearest to the region's own position wins, giving `(dx, dy)` and its distance.
- A template whose largest channel range is ≤ 4 is flat and cannot be located. A higher limit would make low-contrast cards unlocatable.

### D3 Acceptance
- **Residual definition.** The residual is the share of the region's *changed* pixels (in the region or at the offset) whose value lies more than the level outside the min–max of the other image's 3×3 neighbourhood.
  - The neighbourhood is computed on the whole page, so a region boundary through a glyph does not cut it off.
  - A region with at least 100 changed pixels may leave 2 unexplained, for anti-aliasing at glyph tips.
  - Counting only changed pixels keeps a changed digit inside a large moved block from being diluted, and keeps static neighbours or masked areas from failing a move. This addresses the review finding.
- **Offset (dx, dy) ≠ 0.** The residual is checked at level 20, the maximum over the channels.
  - The region is accepted when the residual is ≤ 1% in both directions (ref at the offset vs cand, and the reverse).
  - The best accepted direction gives the distance, and the region passes when `distance ≤ tol + 0.5`.
- **Offset 0.** The region passes only as a sub-pixel move, with the distance reported as 0.5. That needs all three:
  - the residual at level 1 is ≤ 1%;
  - the region changed by more than 20 levels somewhere;
  - its changed pixels got both darker and lighter (the smaller side is ≥ 30% of the larger; fragments of ≤ 10 changed pixels are exempt).

  Bolding, thinning and a thicker border change one way only and fail. Measured: a 1 → 2 px border has 0% balance, while 0.25–0.5 px text moves have 63–100% per glyph. Otherwise the region is "changed in place" and fails.
- **Why these numbers:**
  - Neighbourhood tolerance 20 absorbs anti-aliasing and JPEG q20–80 at non-zero offsets.
  - Tolerance 1 at offset 0 keeps a 2-level background change from passing as "sub-pixel" (#49).
  - Epsilon 0.5 rejects 5.66 px diagonals at `tol=5`.

### D4 Text path (PDFs)
- No rectangles: same fallback as D1. A small region usually holds no words and fails with "no textual elements found".
- After the word measurement, if the distance is < 0.5 px, the region's pixels are checked with the offset-0 rule of D3. If they differ, the region fails with "content changed in place".
- Larger word moves keep the text verdict. Rendering differences of moved text are what the text path exists for.

### D5 Method selection
- `compare_images` knows whether the method was chosen: the keyword argument was given, or `Set Movement Detection` was called. An import-level value keeps the earlier behaviour (PDFs with text use the text path). With it, the image path would meet the limit below on PDFs where a moved value sits next to a static label (measured on `utest/testdata/sample_1_page_moved.pdf`).
- Only an unchosen method is switched to `text` for PDFs with text on both pages.
- `orb`/`sift` log `"movement_detection=orb is deprecated for movement checks; the template method is used"` once per instance and run the new check.

### D6 Logging and results
- Per region, the log says either "moved 2.00 px (offset (2, 0))" or why it was rejected: changed in place, flat, residual a%/b%, or the distance over the tolerance.
- The output-buffer contract with the caller is unchanged (`("print", msg)` and `("screenshot", ...)` entries).

## Risks / Trade-offs

- **[Suites relied on lenient passes]** → Intended. The release note lists the new failures (small changes, changed digits, recolouring with `move_tolerance`).
- **[Thresholds were chosen on synthetic renders]** → The matrix includes JPEG q20–80, anti-aliased text and sub-pixel shifts. The existing movement tests and atest `MovementDetection.robot` run unchanged, except the corrected overlap fixtures.
- **[Moves over texture or over static content now fail]** → Documented limit; a mask or a larger region is the workaround.

## Migration Plan

Ships in 0.37.0 under "Breaking: stricter comparisons".

## Open Questions

None.
