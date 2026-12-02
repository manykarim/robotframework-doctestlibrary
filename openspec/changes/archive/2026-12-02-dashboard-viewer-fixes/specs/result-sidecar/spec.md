# Spec Delta

## MODIFIED Requirements

### Requirement: Sidecar schema v1 content
The sidecar SHALL declare `schema_version: 1` and contain: keyword name, library name, overall status, reference and candidate descriptors (path, page count, rendering DPI), comparison settings (threshold, move tolerance, check_text_content, watermark, screenshot_format, ocr_engine), masks (source and resolved per-page pixel areas), per-page records (page number, status, difference score, threshold, diff regions as `{x, y, width, height}` lists, image paths), and timing (start, elapsed ms).

#### Scenario: Diff regions match the engine's rectangles
- **WHEN** a failing page produces diff rectangles via the engine's contour detection
- **THEN** the page record's `diff_regions` contains exactly those rectangles in absolute pixel coordinates of the rendered page

#### Scenario: Masked comparison records resolved masks
- **WHEN** a comparison runs with a `placeholder_file` containing a pattern mask
- **THEN** the sidecar's masks section contains both the abstract mask definition and the resolved pixel boxes per page

#### Scenario: Difference score
- **WHEN** a page is compared with whole-page SSIM 0.9998
- **THEN** the page record's score is 0.0002 (1 − SSIM), and for block-based comparisons it is 1 minus the lowest block SSIM

## ADDED Requirements

### Requirement: Small differences are outlined
When a page fails and region detection keeps no rectangle, the page record SHALL list fallback regions around the changed pixels. Each SHALL be at least 8×8 px, clamped to the page, overlapping ones merged, at most 50, the strongest first. The page SHALL carry a note naming the count. The highlighted candidate SHALL draw them. Movement-tolerance checks SHALL be unchanged.

#### Scenario: Five changed pixels
- **WHEN** a web comparison fails on 5 changed pixels whose contours are all below the region-size filter
- **THEN** `diff_regions` lists boxes covering those pixels, each at least 8×8 px, and the page notes say the small differences were outlined individually

#### Scenario: Ordinary failure
- **WHEN** a failing page produces rectangles above the region-size filter
- **THEN** `diff_regions` contains exactly those rectangles and no fallback note is added

#### Scenario: Many scattered differences
- **WHEN** a failing page has 400 separate sub-threshold specks
- **THEN** at most 50 fallback regions are recorded, starting with the largest pixel changes
