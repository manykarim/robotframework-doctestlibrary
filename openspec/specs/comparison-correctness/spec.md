# Spec: comparison-correctness

## Purpose
Correctness guarantees of the comparison keywords: boolean option coercion for LLM flags, active barcode masking, block-SSIM sensitivity to inverted content, explicit print-job errors, page-scoped masks for all document types, deterministic document-handle release, and hardened reference downloading.
## Requirements
### Requirement: LLM option flags accept Robot string booleans
`Compare Pdf Documents` SHALL interpret the `llm`, `llm_enabled`, `use_llm`, and `llm_override` keyword options with the same boolean coercion as every other boolean option (`_as_bool`), so the Robot Framework string values `False`/`false`/`no`/`0` disable the feature and `True`/`true`/`yes`/`1` enable it. The LLM MUST NOT be invoked, and an LLM verdict MUST NOT override a comparison result, when the corresponding flag coerces to false.

#### Scenario: String False disables the LLM
- **WHEN** `Compare Pdf Documents` is called with `llm=False` and `llm_override=False` passed as Robot string values on two differing PDFs
- **THEN** no LLM call is made and the keyword fails on the real difference

#### Scenario: String True enables the LLM
- **WHEN** `Compare Pdf Documents` is called with `llm=True` (string) and an LLM client is configured
- **THEN** the LLM path is invoked exactly as with `${True}`

### Requirement: contains_barcodes excludes barcode areas and checks their content
When `Compare Images` is called with `contains_barcodes=${True}`, the library SHALL detect barcodes in both documents, exclude the detected barcode areas from the visual comparison, and compare the decoded barcode values between reference and candidate. With the default `contains_barcodes=${False}` the comparison behavior SHALL be unchanged.

#### Scenario: Barcode render jitter is ignored but content is compared
- **WHEN** `Compare Images` runs with `contains_barcodes=${True}` on two documents whose only pixel difference lies inside a barcode that decodes to the same value
- **THEN** the comparison passes

#### Scenario: Differing barcode content fails
- **WHEN** `Compare Images` runs with `contains_barcodes=${True}` on two documents whose barcodes decode to different values
- **THEN** the comparison fails and the differing barcode values are reported

### Requirement: Block-based SSIM detects anti-correlated blocks
Block-based SSIM comparison SHALL treat a block's raw SSIM score (range −1…1) without absolute-value transformation, so a strongly negative block score (e.g. photometrically inverted content) fails the block similarity check. Reported block-SSIM scores SHALL remain within a sane range for negative raw scores.

#### Scenario: Inverted block fails block-based SSIM
- **WHEN** a comparison runs with `block_based_ssim=${True}` and one block of the candidate is a photometric inversion of the reference (raw block SSIM ≈ −1)
- **THEN** the block check reports the page as different

### Requirement: Print-job comparison errors are explicit
`Compare Print Jobs` SHALL raise a clear, typed error naming the unsupported value when called with a print-job type it cannot handle, and SHALL treat a property present in the reference but missing from the candidate (or vice versa) as a reported difference rather than an internal error.

#### Scenario: Unknown type raises ValueError
- **WHEN** `Compare Print Jobs` is called with type `afp` or a misspelled type
- **THEN** a `ValueError` naming the unsupported type is raised (not `UnboundLocalError`)

#### Scenario: Missing property is a difference
- **WHEN** the reference print job contains a property section the candidate lacks
- **THEN** the keyword fails with the print-jobs-differ assertion listing the missing property (not `TypeError`)

### Requirement: EAST text detection honors non-square dimensions
The EAST text extractor SHALL apply the caller-requested detector width and height without transposition, producing detection geometry consistent with the requested dimensions.

#### Scenario: Non-square EAST size
- **WHEN** text extraction runs with EAST width 320 and height 640
- **THEN** the resized detector input is 320 wide and 640 high and returned box ratios correspond to those axes

### Requirement: Sidecar mask metadata reflects the caller's mask
The JSON result sidecar's mask section SHALL record the mask definition the caller supplied, unaffected by internal processing state such as watermark handling.

#### Scenario: Watermark comparison preserves mask metadata
- **WHEN** `Compare Images` runs with `result_json=${True}`, a `mask` argument, and a `watermark_file` on documents with visual differences
- **THEN** the sidecar's `masks.mask` equals the supplied mask definition (not watermark image data)

### Requirement: Page-scoped ignore areas apply to all document types
Page-scoped ignore areas (`{"page": N, ...}`) SHALL be applied uniformly for every supported input format, including PCL and PostScript documents, and for every mask type (`area`, `coordinates`, `pattern`, `word_pattern`, `line_pattern`): a mask with `page: N` SHALL affect page N only, and a mask without `page` or with `page: "all"` SHALL affect every page. Pattern masks scoped to another page SHALL NOT trigger OCR of the current page.

#### Scenario: Page-scoped mask on PCL
- **WHEN** a `.pcl` document is compared with an area mask scoped to `page: 1`
- **THEN** the mask is applied to page 1 exactly as it would be for a PDF input

#### Scenario: Coordinates mask for page 2 leaves page 1 compared
- **WHEN** two 2-page PDFs differ only in the top-left corner of page 1 and are compared with a `coordinates` mask over that corner scoped to `page: 2`
- **THEN** the comparison fails on page 1

#### Scenario: Pattern mask for page 2 leaves page 1 compared
- **WHEN** the same PDFs differ in a date on page 1 and a `pattern` mask matching dates is scoped to `page: 2` (also as `word_pattern` and `line_pattern`, and with `page: "2"`)
- **THEN** the comparison fails on page 1

#### Scenario: Unscoped mask applies everywhere
- **WHEN** the same coordinates mask has no `page` key
- **THEN** it masks the corner on both pages and the comparison passes

### Requirement: PDF document handles are released deterministically
Every code path that opens a PDF document handle SHALL close it deterministically (context manager or try/finally), including error paths, rather than relying on garbage collection.

#### Scenario: Text keywords close their documents
- **WHEN** `PDF Should Contain Strings` runs against a PDF (passing or failing)
- **THEN** the underlying document handle is closed before the keyword returns

### Requirement: Hardened reference downloading
URL reference fetching SHALL validate the scheme of every redirect hop against the allowlist (with `ftp://` no longer allowed by default), SHALL abort a transfer as soon as the configured `max_size` is exceeded rather than after completion, and SHALL NOT accumulate temporary files from failed downloads.

#### Scenario: Redirect to disallowed scheme is rejected
- **WHEN** an allowed `https://` URL responds with a redirect to a `file://` or other non-allowlisted scheme
- **THEN** the download fails with a clear error and nothing is fetched from the redirect target

#### Scenario: Oversized download aborts early
- **WHEN** a download exceeds `max_size` mid-transfer
- **THEN** the transfer stops at the limit and the partial temp file is removed

### Requirement: Logged screenshots are never upscaled
Screenshots embedded in the Robot Framework log SHALL be constrained to at most half the log column width without being enlarged beyond their natural size. An image narrower than half the column SHALL render at its natural size; an image at least half the column wide SHALL render exactly as before (bounded to half the column). The dedicated natural-size mode (`original_size=True`) SHALL remain unbounded.

#### Scenario: Small crop renders at natural size
- **WHEN** a movement-tolerance failure logs a small diff-area crop
- **THEN** the emitted `<img>` style constrains the maximum width rather than setting a fixed width, so the crop is not upscaled

#### Scenario: Full-page screenshot is unchanged
- **WHEN** a full-page rendering or combined diff image is logged
- **THEN** it is still bounded to half the log column width

#### Scenario: Natural-size mode still unbounded
- **WHEN** a screenshot is logged with `original_size=True` (template screenshots)
- **THEN** its style still imposes no width bound

### Requirement: Every differing page is reported
When a multi-page comparison detects differences on more than one page, the library SHALL log a message for every detected difference before failing, not only the first. Each logged difference SHALL identify its page exactly once, and the comparison SHALL still fail with the unchanged message `The compared images are different.`

#### Scenario: Differences on several pages are all reported
- **WHEN** `Compare Images` compares a 3-page pair that differs on pages 1 and 3
- **THEN** the log contains a difference message for page 1 and for page 3, and the keyword fails with `The compared images are different.`

#### Scenario: Summary names the affected pages
- **WHEN** a multi-page comparison fails on more than one page
- **THEN** the log contains a leading summary line naming every affected page number

#### Scenario: Pages are not labelled twice
- **WHEN** a difference message already names its page (barcode content differences)
- **THEN** that message is logged unchanged, without an additional page prefix

#### Scenario: Single-page failure is unchanged in outcome
- **WHEN** a single-page comparison fails
- **THEN** the keyword still fails with `The compared images are different.`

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
