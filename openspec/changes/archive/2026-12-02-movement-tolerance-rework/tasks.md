# Tasks

## 1. Image-based movement check

- [x] 1.1 Regions: rectangles or the small-difference fallback, split into connected changed-pixel groups, grown to at least 8×8 (design D1); pass `absolute_diff` from the caller
- [x] 1.2 Shift search and acceptance (design D2, D3) replacing the per-method dispatch in `_check_movement_with_images`; logging per region (D6)
- [x] 1.3 `orb`/`sift` deprecation warning for movement (D5)

## 2. Text path and method selection

- [x] 2.1 `_check_movement_with_text`: no-rectangle fallback and the changed-in-place rule for words that did not move (D4)
- [x] 2.2 An explicit `movement_detection` is not switched to `text` (D5)

## 3. Tests

- [x] 3.1 Movement matrix tests: #182 button moves (1, 2, 3 px, diagonal, 8 px), (4, 4) at tol 5, #181 dot and receipt digit at tol 1/3/10/30, independent moves, sub-pixel and JPEG cases
- [x] 3.2 PDF text cases: period, digit, dot, recolour fail; 3 pt move passes; explicit template uses the image path
- [x] 3.3 Correct the overlapping multi-line fixtures in `utest/test_movetolerance.py`; deprecation warning test

## 4. Docs and verification

- [x] 4.1 `move_tolerance` keyword docs and README: what counts as movement, the 0.5 px rule, known limits, orb/sift deprecation
- [x] 4.2 Spike fixture matrix (`evaluate.py`) against the implementation; movement unit tests; atest `MovementDetection.robot`, `Compare.robot`; ruff, mypy (matrix: 34 of 35 true moves pass, the textured-background limit fails; 36 of 36 real changes fail; median 10 ms)
- [x] 4.3 CI green on the pull request
