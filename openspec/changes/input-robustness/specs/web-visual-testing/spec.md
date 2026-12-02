# Spec Delta

## MODIFIED Requirements

### Requirement: Anti-aliasing tolerance
Visual comparison SHALL accept `ignore_antialiasing`: differing pixels lying on a
local intensity edge in both images are excluded from failure decisions and pixel
budgets; remaining pixels must stay within the given budgets (zero when none are
given). The documentation SHALL state that this tolerance and the pixel budgets
cannot tell a changed character from font-rendering noise, and SHALL recommend
masks, stable rendering and `threshold=0` for checking values.

#### Scenario: Cross-browser rendering passes
- **WHEN** a firefox capture is compared against a chromium-created baseline with `ignore_antialiasing=True`
- **THEN** the comparison passes although thousands of edge pixels differ

#### Scenario: Content change still fails
- **WHEN** an element was added to the page, leaving more non-edge difference pixels than the budget allows
- **THEN** the comparison fails

#### Scenario: Changed character is a documented limit
- **WHEN** one digit of a price changes and the comparison uses `ignore_antialiasing=True` with `max_diff_pixels=100`
- **THEN** the keyword documentation of `ignore_antialiasing` and of the pixel budgets states that such a change can pass, and points to masks and strict comparison for values
