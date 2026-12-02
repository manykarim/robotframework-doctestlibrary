# Proposal: opencv-ssim

## Why

scikit-image is imported for one function, `skimage.metrics.structural_similarity` (#185). It pulls in scipy, networkx, imageio, tifffile and lazy-loader: 6 packages and about 146 MB of a 381 MB base install. Its wheel availability forced the `scikit-image>=0.27.0rc1` pre-release pin for Python 3.15, and its first call in a process costs about 265 ms for the lazy scipy import.

A spike reimplemented the same formula with OpenCV in 20 lines:
- **Scores:** identical within 4.4e-14 on 18 image and PDF page pairs, and within 5.5e-13 on block-sized crops with windows 3, 5 and 7.
- **Speed:** 1.3–2.3× faster.
- **Tests:** 218 SSIM-related unit tests passed against it.

## What Changes

- **New `DocTest/ssim.py`:** `structural_similarity(a, b, win_size=7, data_range=255.0, full=False)` with scikit-image's defaults:
  - a uniform window;
  - sample covariance;
  - `K1=0.01`, `K2=0.03`;
  - reflect borders;
  - the mean taken over the map cropped by `(win_size - 1) // 2`.
- **Both call sites switched:** `DocumentRepresentation`'s full-page SSIM and block-based SSIM use the new function.
- **Regions stay identical:** the Otsu threshold image that difference regions are derived from is identical to scikit-image's for every pair measured. The saved diff image is the absolute difference, which does not involve SSIM.
- **Dependency removed:** `scikit-image` is dropped from the dependencies, along with its four version markers. `uv.lock` is updated.
- **Audit and parity:** the version audit and wheel parity gate drop the scikit-image and scipy expectations and record scikit-image as an intentional removal.
- **BREAKING (environment only):** scikit-image, scipy, networkx, imageio, tifffile and lazy-loader are no longer installed with the library. Suites that import them without declaring them must add them to their own requirements.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `comparison-correctness`: an added requirement that the library's SSIM matches the reference formula, with golden values.
- `unified-packaging`: the dependency markers no longer list scipy or scikit-image.
- `uv-tooling`: the 3.15 audit expectations no longer mention scikit-image.

## Impact

- **Code:** `DocTest/ssim.py` (new), `DocTest/DocumentRepresentation.py`.
- **Packaging:** `pyproject.toml`, `uv.lock`, `scripts/audit_resolved_versions.py`, `scripts/compare_wheel_contents.py`, `scripts/wheel_baseline.json` (new module).
- **Tests:** a golden-value test of scores and threshold images against stored scikit-image values, and `utest/test_input_robustness.py`, which imports scikit-image today.
- **Users:** smaller, faster install; identical verdicts, scores (within 1e-9), regions and saved images. Python callers of `Page.compare_with` get an SSIM map that differs from scikit-image's by at most 1e-11, so its uint8 form can differ by one level.
