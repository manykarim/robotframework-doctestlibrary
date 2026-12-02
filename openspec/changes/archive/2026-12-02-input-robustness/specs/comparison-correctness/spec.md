# Spec Delta

## ADDED Requirements

### Requirement: SSIM handles small images and thin edge blocks
SSIM comparison SHALL handle images and blocks smaller than its 7 px window without raising: the full-image score SHALL use the largest odd window that fits (at least 3), and block-based SSIM SHALL score every differing block, including partial edge blocks only 1 or 2 px wide or tall. A differing block thinner than 3 px SHALL be scored on a window extended back to 7 px. Only an image thinner than 3 px SHALL use a pixel comparison. Blocks of at least 3 px SHALL keep their scores.

#### Scenario: Change in a 2 px edge strip
- **WHEN** a 66×64 image differs only in its last two columns and is compared with `block_based_ssim=${True}`, `block_size=32` and `threshold=0.05`
- **THEN** the comparison fails as different instead of raising `ZeroDivisionError`

#### Scenario: Repository photos at a high threshold
- **WHEN** `testdata/Beach_left.jpg` and `testdata/Beach_right.jpg` (450×450) are compared with `block_based_ssim=${True}` and `threshold=0.6`
- **THEN** the comparison completes with a verdict and no exception

#### Scenario: Existing block scores unchanged
- **WHEN** a pair whose edge blocks are at least 3 px is compared in block mode
- **THEN** the lowest block score equals the score before this change

#### Scenario: Image smaller than the window
- **WHEN** two 5×5 images, or two 2×40 images, that differ are compared
- **THEN** the comparison fails as different instead of raising
