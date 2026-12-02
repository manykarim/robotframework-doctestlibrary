# Proposal: mask-and-argument-validation

## Why

Masks and keyword arguments are taken on trust today, and a mistake in either silently changes what is compared. All cases below were reproduced on `main`:

- **#162:** the `page` of a `coordinates`, `pattern`, `word_pattern` or `line_pattern` mask is ignored. A mask meant for page 2 hides a real change on page 1, so the comparison passes. Pattern masks also OCR every page. This contradicts the existing comparison-correctness requirement that page-scoped masks apply uniformly.
- **#179:** masks are never validated:
  - `"location": "botom"` masks the whole page (a false pass);
  - `type: "coordinate"`, as written in the keyword's own docstring, is dropped;
  - an unknown `type` is dropped;
  - `unit: "inch"` is treated as px;
  - a missing `placeholder_file` is only logged;
  - `placeholder_file` together with `mask` drops `mask`. This also drops `ignore_elements` masks in `Compare Page To Baseline`;
  - a `.json` path passed as `mask` is silently dropped;
  - a bad `top:10` shorthand entry only warns.
- **#180:** misspelled keyword arguments (`treshold=`, `placeholderfile=`, `move_tolerence=`) are silently ignored, so the test runs with defaults. An unknown `compare=` facet in `Compare Pdf Documents` (`compare=struture`) compares nothing and passes.

## What Changes

- **BREAKING: masks apply only to their page (#162).** One page filter for every mask type runs before a mask is processed, and before pattern masks trigger OCR. `page` accepts a page number, a numeric string or `"all"` (the default).
- **BREAKING: invalid masks raise (#179).** Every mask is validated before any page is processed. A `ValueError` names the mask's position, its content and the problem, with a did-you-mean hint. The rules:
  - `type` is one of `area`, `coordinates`, `pattern`, `word_pattern` or `line_pattern`; `coordinate` is accepted as an alias of `coordinates`;
  - `area` needs `location` (top, bottom, left or right) and `0 ≤ percent ≤ 100`;
  - `coordinates` needs numeric `x`, `y`, `width` and `height`, and `unit` in px, mm, cm or pt;
  - pattern masks need a non-empty regex that compiles, and numeric offsets;
  - `page` must be valid.
- **Mask sources (#179):**
  - A missing or unreadable `placeholder_file`, or invalid JSON in it, raises.
  - `placeholder_file` and `mask` are combined.
  - `mask=<path>.json` loads the file, as in `Compare Pdf Documents`.
  - Invalid shorthand entries (`top:10;botom:5`) raise.
- **Docs (#179):** the `Compare Images` docstring examples are fixed: valid JSON, and `coordinates`.
- **Dashboard (#179):** preview, recompare and save validate masks with the library's validator and answer 4xx. Loading an existing file stays lenient, so broken files can still be repaired.
- **Unknown arguments (#180):**
  - `Compare Images` (and the web keywords that forward to it), `Compare Pdf Documents` and `Compare Pdf Structure` warn about unknown keyword arguments, with a did-you-mean hint. This becomes an error in a later minor release.
  - Unknown `compare=` facets in `Compare Pdf Documents` raise `ValueError`, because they cause a false pass today.

## Capabilities

### New Capabilities
- `mask-validation`: which mask definitions and mask sources the library accepts, and how invalid ones and unknown keyword arguments are reported.

### Modified Capabilities
- `comparison-correctness`: page-scoped masks apply to their page for every mask type, not only `area`.

## Impact

- **Code:**
  - `DocTest/IgnoreAreaManager.py`: sources, shorthand, file errors.
  - New `DocTest/MaskValidation.py`.
  - `DocTest/DocumentRepresentation.py`: page filter, validation call.
  - `DocTest/VisualTest.py`: unknown-argument warning, docstring.
  - `DocTest/PdfTest.py`: unknown arguments, facets.
  - `doctest_dashboard/masks.py`, `doctest_dashboard/server/routers/{engine,masks}.py`.
- **Tests:**
  - `utest/test_ignore_area_manager.py`, whose test of log-and-continue on a missing file changes;
  - new tests per mask type, page scope, source and argument;
  - dashboard tests for 4xx on invalid masks.
- **Users:** suites whose page-scoped `coordinates` or pattern masks hid changes on other pages, or whose masks are invalid, start failing with a message saying why. Release notes under "Breaking".
