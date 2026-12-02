# Proposal: colour-check

## Why

`Compare Images` judges pages in grayscale, so a change of colour at the same brightness is invisible (#177). A red rectangle replaced by a green one of the same grey value passes with the default `threshold=0`. Pixel budgets and `ignore_antialiasing` also count in grayscale, so they report 0 differing pixels for such a change.

A naive colour test is not usable: JPEG chroma subsampling makes 6–14% of a photo's pixels "colour-only" on a re-encode. The guarded check proposed in #177 is:

- compare Lab chroma;
- box-blur the a\*/b\* difference with a 7×7 window;
- count pixels whose chroma differs by more than 20 while the blurred grey difference stays at or below 20.

Measured in a spike:
- **Noise:** 0 pixels flagged on 52 noise pairs (JPEG q50–95 re-encodes, Chromium rendering noise, Chromium vs Firefox, PDFs at different anti-aliasing levels).
- **Real changes:** 21,513 pixels flagged for the red/green rectangle and 4,533 for a hue-rotated button.
- **Regressions:** none of 336 unit tests or 99 acceptance tests changed result.

## What Changes

- **New colour check.** It runs on every page that the grayscale comparison accepts, including pages accepted through pixel budgets, `ignore_antialiasing` or `move_tolerance`. It counts colour-only pixels on the masked page images, and the page fails when their share of the page exceeds `color_threshold` (default `0`).
- **New `Compare Images` arguments:**
  - `check_color` (default `True`) turns the check off;
  - `color_threshold` is the allowed share of colour-only pixels. It defaults to `threshold`, so default comparisons are strict and suites that accept differences with `threshold` are not broken; an explicit value decouples the two.
- **Skipped when:**
  - `check_text_content` is used;
  - a page was accepted because its differences lie in a watermark;
  - the pages are pixel-identical.
- **A colour failure is reviewable.** Its regions (outlines of the colour-only pixels), a page note and a chroma difference image go to the log, the result sidecar and the dashboard. Without them, the review would show an empty grey diff.
- **Docs:** the keyword docs and `docs/web-visual-testing.md` state that colour-only changes are caught regardless of pixel budgets, and how to opt out.
- **BREAKING (stricter results):** a page whose only change is a colour change of equal brightness, or a grayscale reference compared with a colour candidate, now fails. Opt out with `check_color=False`.

## Capabilities

### New Capabilities
- `colour-comparison`: detection of colour changes that keep brightness, and how they are reported and configured.

### Modified Capabilities
<!-- none -->

## Impact

- **Code:** `DocTest/ColourCheck.py` (new), `DocTest/VisualTest.py` (arguments, the gate after budgets/movement, the failure reporting), `scripts/wheel_baseline.json`, `scripts/keyword_surface_baseline.json` (additions).
- **Tests:**
  - the issue fixture (red/green);
  - noise immunity: a JPEG re-encode and identical renders;
  - masks exclude colour changes;
  - the opt-out, `color_threshold`, budgets that cannot override the check, the sidecar regions and note.
- **Cost:** about 126 ms per A4 page at 200 dpi, only for pages the grayscale check accepts that are not pixel-identical.
