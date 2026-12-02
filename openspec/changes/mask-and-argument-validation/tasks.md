# Tasks

## 1. Page scope (#162)

- [x] 1.1 `DocTest/MaskValidation.py` with `normalize_page`; page filter in `Page._process_ignore_area` and `_apply_ignore_areas_to_page`; drop the area handler's own check
- [x] 1.2 Tests: 2-page PDFs with a page-2 mask of every type (int and string page) leave page 1 compared; an unscoped mask applies to both pages; a page-2 pattern mask does not OCR page 1

## 2. Mask validation and sources (#179)

- [x] 2.1 `validate_ignore_areas` (rules, alias, hints) called from `create_abstract_ignore_areas`
- [x] 2.2 `IgnoreAreaManager`: combine sources, raise for missing/invalid files, load `.json` paths given as `mask`, raise for invalid shorthand entries
- [x] 2.3 Fix the `Compare Images` docstring examples (valid JSON, `coordinates`)
- [x] 2.4 Tests: every row of #179's table, valid repository mask files, combined sources, `.json` path as mask; update `utest/test_ignore_area_manager.py`

## 3. Unknown arguments (#180)

- [x] 3.1 Unknown-argument warning with hints in `Compare Images`, `Compare Pdf Documents` and `Compare Pdf Structure`
- [x] 3.2 Unknown `compare` facets raise `ValueError`
- [x] 3.3 Tests: misspelled options warn with the hint; documented options stay silent; unknown facet raises

## 4. Dashboard (#179)

- [x] 4.1 `validate_masks` in `doctest_dashboard/masks.py`, used by preview, recompare and save
- [x] 4.2 Dashboard tests: invalid mask gives 4xx on save and preview; a broken file still loads

## 5. Docs and verification

- [x] 5.1 Mask documentation (README / keyword docs): page scope for every type, validation errors, combined sources
- [x] 5.2 Full `utest`, dashboard tests, targeted atest suites, ruff, mypy (targeted: 420 mask and compare unit tests, 139 dashboard tests, 113 acceptance tests; the full suites run in CI)
- [ ] 5.3 CI green on the pull request
