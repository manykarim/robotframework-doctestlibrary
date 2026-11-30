# Proposal

## Why

Reviewing a real two-browser web run showed several problems in the comparison viewer that mislead reviewers:

- **Fit:** in side-by-side mode, Fit shows only 20–24% of the page.
- **DPI chip:** a "DPI 200" chip appears on screenshots, where DPI has no meaning.
- **Score label:** the score labelled "SSIM" is actually 1 − SSIM.
- **Failures without regions:** a failing page can arrive with no diff region at all, so there is nothing to outline, navigate or accept with confidence.

All four were reproduced in a browser against ingested runs.

## What Changes

- **Fit:**
  - Fit is computed from the pane that is currently on screen, instead of replaying a position measured once on first load. This covers the Fit button and double-click.
  - When the view changes mode or the pane is resized, it refits automatically, unless the reviewer has zoomed, panned or navigated since the last fit.
  - The zoom floor drops to the fitted scale, so tall pages fit.
  - The single-image view (baseline events) fits on load too.
- **DPI:**
  - The comparison header shows the rendering DPI only for rendered documents: PDF, PCL 5, PCL XL and PostScript.
  - The mask editor shows DPI only for rendered documents, or when a physical unit (mm, cm, pt) is selected.
- **Score:**
  - The page score is labelled "Difference (1 − SSIM)" in the viewer, with an explanatory tooltip.
  - The history column is labelled "Difference".
  - Very small values are no longer rounded to `0.0000`.
  - The library's log message stops calling the value an "SSIM score".
- **Small differences** (library):
  - When a page fails but every changed area is below the region-size filter, the result records fallback regions around the changed pixels: padded, merged and capped.
  - It also adds a page note saying so.
  - The highlighted candidate draws these regions too.
  - Movement-tolerance logic is unchanged.
- **Explaining failures without regions** (dashboard):
  - A failing page with no regions shows an explicit notice, pointing only to views that exist for that page.
  - The page notes recorded in the result are shown in the viewer.

## Capabilities

### New Capabilities
None.

### Modified Capabilities
- `dashboard-review`:
  - Fit is computed for the current pane and survives mode switches and resizes;
  - the score is shown as a difference;
  - the DPI is shown only for rendered documents;
  - failing pages without regions are explained;
  - page notes are shown.
- `result-sidecar`:
  - the per-page score is described correctly (1 − SSIM, or the worst block for block-based comparisons);
  - failing pages record fallback regions for differences below the region size.
- `mask-editor`: the rendering DPI is displayed for rendered documents, or when a physical unit is in use.

## Impact

- **Frontend:**
  - `frontend/src/ZoomPane.tsx`: the view transform remembers the content size, refits on demand and has a dynamic zoom floor.
  - `frontend/src/ComparisonView.tsx`: PageViewer fitting, SingleImageView, the DPI chip, score labels, history formatting, the zero-region notice and page notes.
  - `frontend/src/MaskEditor.tsx`: DPI banner visibility.
  - `frontend/src/styles.css`: side-by-side image border and max-width rules inside zoom panes.
- **Library:**
  - `DocTest/VisualTest.py`: fallback regions on failing pages without regions, the page note and the log wording.
  - `DocTest/ResultWriter.py` is unchanged; the highlighted candidate uses the same region list.
- **Tests:**
  - e2e Fit journeys: side-by-side, mode switch, resize and a tall image;
  - unit tests for the fallback regions;
  - dashboard tests for the notice and the DPI chip.
- **Data:** the sidecar schema stays at v1 and only gains data (more `diff_regions` entries and a note). There are no database or API changes; page notes are read from the stored sidecar.
