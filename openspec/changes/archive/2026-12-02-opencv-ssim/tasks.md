# Tasks

## 1. Implementation

- [x] 1.1 Record golden scores and threshold-image hashes with scikit-image before removing it (design D3)
- [x] 1.2 Add `DocTest/ssim.py` (design D1) with input validation
- [x] 1.3 Switch both call sites in `DocumentRepresentation`; update the `_ssim_data_range` docstring

## 2. Packaging

- [x] 2.1 Drop scikit-image from `pyproject.toml`, relock with `uv lock`
- [x] 2.2 Update `scripts/audit_resolved_versions.py` (with the `ABSENCE` check), `scripts/compare_wheel_contents.py` and both lists in `scripts/wheel_baseline.json`
- [x] 2.3 Install the built wheel with `pip --only-binary=:all:` into a fresh Python 3.15 environment

## 3. Tests

- [x] 3.1 `utest/test_ssim.py`: golden scores and threshold hashes, input validation; replace the scikit-image call in `utest/test_input_robustness.py` with a stored value
- [x] 3.2 Full `utest`, targeted atest suites, dashboard tests, wheel parity gate and audit, ruff and mypy (the full suites ran in CI on Python 3.11 to 3.15 and Windows; the local run was stopped for low memory)

## 4. Verification

- [x] 4.1 CI green on the pull request
