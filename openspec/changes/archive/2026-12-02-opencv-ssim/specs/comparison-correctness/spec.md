# Spec Delta

## ADDED Requirements

### Requirement: SSIM matches the reference formula
The library's SSIM SHALL compute the reference structural similarity: a uniform window of `win_size` (7 by default), sample covariance, `K1=0.01`, `K2=0.03`, reflected borders and the mean over the map cropped by `(win_size - 1) // 2`. Scores SHALL match the reference implementation within 1e-9, and the threshold image that difference regions are derived from SHALL be identical. The library SHALL NOT depend on scikit-image.

#### Scenario: Golden scores of the repository photos
- **WHEN** `testdata/Beach_left.png` and `testdata/Beach_date.png` are compared in grayscale
- **THEN** SSIM is 0.970210371746 within 1e-9

#### Scenario: Small windows
- **WHEN** 5×32 and 3×32 grayscale crops of the same pair are scored with `win_size=5` and `win_size=3`
- **THEN** each score matches the value stored from the reference implementation within 1e-9

#### Scenario: Regions unchanged
- **WHEN** the repository photo pairs are compared
- **THEN** the SHA-256 of each Otsu threshold image equals the hash stored from the reference implementation
