# Design: opencv-ssim

## Context

`DocumentRepresentation` calls `skimage.metrics.structural_similarity` twice: full-page with `full=True`, and per block with `win_size` ≤ 7. Both pass `data_range=255` (`_ssim_data_range`). The input-robustness change already chooses windows of at least 3 (`_ssim_window`), so `win_size=1` never reaches SSIM.

## Goals / Non-Goals

**Goals**
- Same scores, maps, verdicts, regions and diff images as today, without scikit-image.
- Remove scikit-image (and through it scipy, networkx, imageio, tifffile, lazy-loader) from the install.

**Non-Goals**
- Block-based SSIM from the full map (the optional part of #185). It changes block scores and is left for a separate decision.
- Gaussian-weighted SSIM or other variants.

## Decisions

### D1 OpenCV implementation of scikit-image's defaults
```python
def structural_similarity(a, b, win_size=7, data_range=255.0, full=False):
    a = a.astype(np.float64); b = b.astype(np.float64)
    blur = lambda x: cv2.blur(x, (win_size, win_size), borderType=cv2.BORDER_REFLECT)
    n = win_size * win_size
    cov = n / (n - 1.0)                       # sample covariance
    ux, uy = blur(a), blur(b)
    vx = cov * (blur(a * a) - ux * ux)
    vy = cov * (blur(b * b) - uy * uy)
    vxy = cov * (blur(a * b) - ux * uy)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))
    p = (win_size - 1) // 2
    mssim = float(s[p:s.shape[0] - p, p:s.shape[1] - p].mean())
    return (mssim, s) if full else mssim
```
- `cv2.BORDER_REFLECT` equals scipy's `mode="reflect"`.
- The function validates its inputs like scikit-image and raises `ValueError` for:
  - images of different shapes;
  - an image that is not 2-D;
  - `data_range <= 0`;
  - `win_size` that is even, below 3 or larger than the smallest side.
- Inputs are cast to float64. scikit-image does the same for the uint8 images the library passes.
- **Alternative rejected:** keeping scikit-image as an optional extra. Two code paths for one formula, and no user-visible benefit.

### D2 Regions, not the raw map, are the contract
- The map differs from scikit-image's by up to 7.9e-12. Where `map * 255` sits on an integer boundary, for example 0.99999999999 vs 1.0 on identical patches, the uint8 map differs by one level.
- That map feeds only the Otsu threshold image (`thresh`), from which regions are derived.
- `VisualTest` saves the absolute difference, not the map. The threshold image was identical in all 18 spike cases.
- So the map is used as computed, with no rounding (rounding did not reproduce scikit-image's values either).
- The golden test pins the threshold image hashes.

### D3 Golden-value tests without scikit-image
`utest/test_ssim.py` stores, per pair, the score (12 decimals) and a SHA-256 of the Otsu threshold image. The values were computed with scikit-image 0.26 before removal. Pairs:
- three `testdata` photo pairs;
- one text image with a changed digit;
- block-sized crops with windows 3, 5 and 7.

The test then runs with OpenCV only.

### D4 Packaging
- `pyproject.toml` drops the four `scikit-image` markers and updates the comment.
- `uv lock` is rerun.
- `scripts/audit_resolved_versions.py` drops `scipy` and `scikit-image` from `EXPECTATIONS` and fails when either is installed in the audited environment (a new `ABSENCE` list). Stale comments go.
- The `_ssim_data_range` docstring and the `pyproject.toml` comment stop citing scikit-image and scipy.
- `scripts/compare_wheel_contents.py` adds `scikit-image` to `INTENTIONAL_REMOVALS` and drops its tightening entry.
- `scripts/wheel_baseline.json` lists `DocTest/ssim.py` in both `wheel_files` and `sdist_files`.
- The built wheel is installed with `pip --only-binary=:all:` into a fresh Python 3.15 environment, to confirm the binary-only scenario.

## Risks / Trade-offs

- **[A user's suite imports scipy or scikit-image without declaring it]** → Release note under "Breaking (environment)".
- **[Float drift on another platform or BLAS]** → The implementation uses OpenCV's box filter and NumPy elementwise maths only, with no BLAS. The golden test runs on Linux, Windows and all CI Python versions.

## Migration Plan

Ships in the next minor release (0.37.0) with a release note.

## Open Questions

None.
