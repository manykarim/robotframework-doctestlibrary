# Design: mask-and-argument-validation

## Context

- **Mask flow.** Masks reach the engine through `IgnoreAreaManager.read_ignore_areas()`, called from:
  - `DocumentRepresentation.create_abstract_ignore_areas` (library);
  - `WebVisualTest._merge_masks`;
  - the dashboard's `normalize_masks` and `load_mask_file`.
- **Page scope.** `Page._process_ignore_area` dispatches on `type`. Only the area handler reads `page`. `_apply_ignore_areas_to_page` OCRs a page for any pattern mask.
- **Arguments.** `Compare Images` pops its known options from `**kwargs` and forwards the rest to `DocumentRepresentation`, which reads only `ignore_printfactory_envelope` and `printing_papersize`.

A monkeypatch spike of the fixes passed:
- 22 reproduction cases;
- atest `Compare.robot` and `PdfContent.robot` (64/64);
- the dashboard tests (137/137);
- 520 of 524 tests in the 25 mask-related unit-test files. The 4 failures were a mock interaction and the one test of the old log-and-continue behaviour.

## Goals / Non-Goals

**Goals**
- A mask affects exactly the page it names, for every type.
- An invalid mask or mask source fails loudly with a message that says how to fix it.
- Misspelled arguments are visible.

**Non-Goals**
- Making unknown arguments an error now. Shared `&{options}` dictionaries passed to several keywords are plausible, so this warns first and becomes an error in a later minor release.
- Changing the mask schema or the editor's output (already schema-valid).

## Decisions

### D1 One page filter (#162)
- `DocTest/MaskValidation.py` provides `normalize_page(value) -> int | "all"`, which rejects `0`, negatives, booleans and words.
- `Page._process_ignore_area` returns early when `page` is not `"all"` and not `self.page_number`, before dispatching. The area handler drops its own check.
- `DocumentRepresentation._apply_ignore_areas_to_page` skips masks for other pages before deciding to OCR.

### D2 Validation in the library, not in parsing (#179)
- `validate_ignore_areas(areas) -> list` lives in `DocTest/MaskValidation.py` and implements the rules in the spec.
- It returns the masks unchanged except that the `coordinate` type becomes `coordinates`, so the result sidecar keeps the definition the caller supplied (comparison-correctness).
- It is called in `DocumentRepresentation.create_abstract_ignore_areas`.
- `read_ignore_areas` itself does not validate, so the dashboard can still load a broken file for repair.
- **Error format:**
  `Invalid mask #2 {"type": "area", "location": "botom"}: location must be one of bottom, left, right, top (did you mean 'bottom'?)`
- **Area mask without `location`.** Today it masks the whole page; now it is an error that points to `"location": "top", "percent": 100` for a deliberate full-page mask.

### D3 Mask sources (#179)
- **`IgnoreAreaManager.read_ignore_areas`:**
  - returns `file masks + mask masks` (both lists, in that order);
  - `_load_ignore_area_file` raises `FileNotFoundError`, or `ValueError` for invalid JSON, naming the file, and reads it as UTF-8;
  - in `_parse_mask`, a string that is not JSON, ends in `.json` and is an existing file is loaded as a file; one ending in `.json` that does not exist raises `FileNotFoundError`;
  - `_parse_mask_string` raises `ValueError` for malformed entries, unknown locations and non-numeric percents, instead of warning.
- `DocumentRepresentation.create_abstract_ignore_areas` passes both sources to one manager.
- **Who benefits:** `WebVisualTest._merge_masks` keeps merging element masks into `mask`, so `placeholder_file` plus `ignore_elements` now applies both.
- **Dashboard compatibility:** `load_mask_file` already checks existence first, so it is unaffected; `normalize_masks` gets loud shorthand errors, which it turns into `MaskError`.

### D4 Unknown arguments (#180)
- **Compare Images.** After `compare_images` pops its options, the remaining keys are checked against `DOCUMENT_OPTIONS = {"ignore_printfactory_envelope", "printing_papersize"}`.
  - Every other key is removed and reported in a warning such as: `Compare Images: unknown argument(s) 'treshold' (did you mean 'threshold'?) ignored`.
  - Hints come from `difflib.get_close_matches(key, known, n=1, cutoff=0.75)`, where `known` is the keyword's named parameters, the popped option names and `DOCUMENT_OPTIONS`.
  - `WebVisualTest` pops its own options before forwarding, so its unknown keys surface through `Compare Images`. The warning names `Compare Images`, because that is where the check runs.
- **PdfTest.**
  - `compare_pdf_documents` warns for keys left after its pops.
  - `compare_pdf_structure` reads with `get`, so it checks its keys against an explicit set.
- **Facets.** `compare` tokens must be in {all, metadata, signatures, text, fonts, images, structure}, or `ValueError` is raised with a hint.
- **Alternative rejected:** making `printing_papersize` and `ignore_printfactory_envelope` named parameters. That changes the keyword surface baseline for no user benefit.

### D5 Dashboard (#179)
- `doctest_dashboard/masks.py` gets `validate_masks(masks)`, which wraps `validate_ignore_areas` and turns `ValueError` into `MaskError`.
- The engine router (preview, recompare) and the masks router (save) call it where they call `validate_pattern_masks` today; that function stays as a thin alias.
- Loading stays lenient.

## Risks / Trade-offs

- **[Suites relied on a page-scoped coordinates or pattern mask hiding changes elsewhere]** → Intended. Release note under Breaking, with the fix (`page: "all"` or one mask per page).
- **[An area mask without location was used on purpose to skip a page]** → The error message gives the explicit replacement.
- **[Warnings are noisy for shared option dictionaries]** → Warning, not error, in this release.

## Migration Plan

Ships in 0.37.0 with a "Breaking" release-note section listing the masks that now fail and how to fix them.

## Open Questions

None.
