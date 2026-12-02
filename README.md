# robotframework-doctestlibrary
----
[Robot Framework](https://robotframework.org) DocTest library.  
Simple Automated Visual Document Testing.

See **keyword documentation** for

- [Visual Document Tests](https://manykarim.github.io/robotframework-doctestlibrary/VisualTest.html)
- [Web Visual Tests (Browser/Selenium)](https://manykarim.github.io/robotframework-doctestlibrary/WebVisualTest.html)
- [Print Job Tests](https://manykarim.github.io/robotframework-doctestlibrary/PrintJobTest.html)
- [Pdf Tests (very basic)](https://manykarim.github.io/robotframework-doctestlibrary/PdfTest.html)
- [Ai Keywords (optional)](https://manykarim.github.io/robotframework-doctestlibrary/Ai.html)

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest

*** Test Cases ***
Compare two Images and highlight differences
    Compare Images    Reference.jpg    Candidate.jpg
```

[Optional LLM for image comparison](https://manykarim.github.io/robotframework-doctestlibrary/Ai.html)

```RobotFramework
*** Settings ***
Library    DocTest.Ai
Library    DocTest.VisualTest
Library    DocTest.PdfTest

*** Test Cases ***
Review Visual Differences With LLM
    Compare Images With LLM    Reference.pdf    Candidate.pdf    llm_override=${True}

Extract Text From Document With LLM
    ${text}=    Get Text With LLM    Candidate.pdf    prompt=Return text and table contents
    Log    ${text}

Image Should Contain Object With LLM
    Image Should Contain    Candidate.png    Missing product logo

Count Items With LLM
    ${count}=    Get Item Count From Image    Candidate.png    item_description=number of pallets
    Should Be True    ${count} >= 0
```

[![DocTest Library presentation at robocon.io 2021](https://img.youtube.com/vi/qmpwlQoJ-nE/0.jpg)](https://youtu.be/qmpwlQoJ-nE "DocTest Library presentation at robocon.io 2021")

# Installation instructions

```bash
pip install --upgrade robotframework-doctestlibrary              # core library
pip install --upgrade robotframework-doctestlibrary[ai]          # + LLM-assisted comparisons
pip install --upgrade robotframework-doctestlibrary[dashboard]   # + visual review dashboard & mask editor
pip install --upgrade robotframework-doctestlibrary[all]         # ai + dashboard
```

What each install brings:

| Install | Adds | Notes |
|---|---|---|
| *(base)* | `VisualTest`, `PdfTest`, `PrintJobTests`, **`WebVisualTest`** | Web visual testing needs **no extra dependencies** — it drives the Browser Library or SeleniumLibrary you already use. |
| `[ai]` | LLM-assisted comparison keywords | Configure via `DOCTEST_LLM_*`. |
| `[dashboard]` | `doctest-dashboard` web app (review, baselines, mask editor) | The CLI stub is always present; the extra brings its server dependencies. |
| `[browser]` | `robotframework-browser` | Convenience: one-liner for web testing with Playwright (run `rfbrowser init` afterwards). |
| `[selenium]` | `robotframework-seleniumlibrary` | Convenience: one-liner for web testing with Selenium. |
| `[all]` | ai + dashboard | Web drivers stay an explicit choice. |

## Development setup (contributors)

The project is managed with [uv](https://docs.astral.sh/uv/) — one `pyproject.toml`, one lockfile:

```bash
uv sync --all-extras        # full dev environment (library, dashboard, test tooling)
uv run invoke tests         # unit + acceptance suites
uv run invoke multipython   # validate dependency resolution on Python 3.11–3.15
uv run pytest e2e --browser chromium   # dashboard end-to-end journeys
cd frontend && npm install && npm run build   # build the dashboard web UI once
```

## Optional LLM-Assisted Comparisons

You can optionally rely on a large language model to review detected differences and
decide whether a comparison should pass. This path is fully opt-in; nothing changes
for users who skip these dependencies.

1. Install the optional extra only when needed:
   ```bash
   pip install "robotframework-doctestlibrary[ai]"
   ```
   The extra supports [pydantic-ai](https://ai.pydantic.dev/) 1.107.7 up to (excluding) 3.0, so both
   the 1.x and 2.x series work. With the default `openai` provider, requests always use the
   Chat Completions API, so OpenAI-compatible endpoints configured via `DOCTEST_LLM_BASE_URL`
   (e.g. OpenRouter or a local server) keep working with pydantic-ai 2.x.
2. Create a `.env` file at the repository root (values here override existing environment variables):
   ```ini
   # OpenAI-compatible endpoints
   OPENAI_API_KEY=sk-...
   DOCTEST_LLM_MODEL=gpt-5,gpt-4o
   DOCTEST_LLM_VISION_MODEL=gpt-5-mini,gpt-4o-mini
   ```
   Azure OpenAI deployments can be configured with:
   ```ini
   AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com/
   AZURE_OPENAI_API_KEY=...
   AZURE_OPENAI_DEPLOYMENT=gpt-4o
   AZURE_OPENAI_API_VERSION=2024-06-01
   DOCTEST_LLM_PROVIDER=azure
   ```
   See `.env.example` for a combined template covering both providers.
3. Use the dedicated keywords (or pass `llm_enabled=${True}` to existing ones):

   ```RobotFramework
   *** Test Cases ***
   Review Visual Differences With LLM
       Compare Images With LLM    Reference.pdf    Candidate.pdf    llm_override=${True}

   Review Pdf Structure With LLM
       Compare Pdf Documents With LLM    reference.pdf    candidate.pdf    compare=structure
   ```

Set `llm_override=${True}` when an LLM approval should override SSIM/DeepDiff failures.
Without the override flag the AI feedback is logged for investigation while the original
assertion result is preserved.

Pass `llm_prompt=` (or the specialty variants `llm_visual_prompt=` / `llm_pdf_prompt=`) to
customise the prompt sent to the model for a particular comparison.

Python 3.11 or newer is supported. Tested with Python 3.11/3.12/3.13/3.14/3.15 on Linux and Windows.
Python 3.10 reached end of life; on 3.10, pin `robotframework-doctestlibrary<0.35`, the last release line that supports it.

## Install robotframework-doctestlibrary

### Installation via `pip` from PyPI (recommended)

* `pip install --upgrade robotframework-doctestlibrary`

### Installation via `pip` from GitHub

* `pip install git+https://github.com/manykarim/robotframework-doctestlibrary.git`  

or

* `git clone https://github.com/manykarim/robotframework-doctestlibrary.git`
* `cd robotframework-doctestlibrary`
* `pip install -e .`

## Install dependencies

Install Tesseract, Ghostscript, GhostPCL, ImageMagick binaries and barcode libraries (libdmtx, zbar) on your system.
<br>Hint: Since `0.2.0` Ghostscript, GhostPCL and ImageMagick are only needed for rendering `.ps` and `.pcl`files.
<br> Rendering and content parsing of `.pdf` is done via `MuPDF`
<br>In the future there might be a separate pypi package for `.pcl` and `.ps` files to get rid of those dependencies.

Linux
```bash
apt-get install imagemagick tesseract-ocr ghostscript libdmtx0b libzbar0
```

Windows
 * https://github.com/UB-Mannheim/tesseract/wiki
 * https://ghostscript.com/releases/gsdnld.html
 * https://ghostscript.com/releases/gpcldnld.html
 * https://imagemagick.org/script/download.php


## Some special instructions for Windows 

### GhostPCL executable (only needed for `.pcl` support)
The library finds GhostPCL as `pcl6`, `gpcl6win64`, `gpcl6win32` or `gpcl6`, so the Windows executable `gpcl6win64.exe` can be used as it is.
Keep it in its installation folder next to `gpcl6dll64.dll`: a copy without that DLL cannot start, and rendering then fails with a clear error.

### Add tesseract, ghostscript and imagemagick to system path in windows (only needed for OCR, `.pcl` and `.ps` support)
* C:\Program Files\ImageMagick-7.0.10-Q16-HDRI
* C:\Program Files\Tesseract-OCR
* C:\Program Files\gs\gs9.53.1\bin
* C:\Program Files\gs\ghostpcl-9.53.1-win64

(The folder names and versions on your system might be different)

That means: When you open the CMD shell you can run the commands
* `magick.exe`
* `tesseract.exe`
* `gswin64.exe`
* `gpcl6win64.exe` (or `pcl6.exe`)

successfully from any folder/location

### Windows error message regarding pylibdmtx

[How to solve ImportError for pylibdmtx](https://github.com/NaturalHistoryMuseum/pylibdmtx/#windows-error-message)

If you see an ugly `ImportError` when importing `pylibdmtx` on
Windows you will most likely need the [Visual C++ Redistributable Packages for
Visual Studio 2013](https://www.microsoft.com/en-US/download/details.aspx?id=40784). Install `vcredist_x64.exe` if using 64-bit Python, `vcredist_x86.exe` if using 32-bit Python.

## ImageMagick

The library might return the error `File could not be converted by ImageMagick to OpenCV Image: <path to the file>` when comparing PDF files.
This is due to ImageMagick permissions. Verify this as follows with the `sample.pdf` in the `testdata` directory:
```bash
convert sample.pdf sample.jpg 
convert-im6.q16: attempt to perform an operation not allowed by the security policy
```

Solution is to copy the `policy.xml` from the repository to the ImageMagick installation directory.

## Docker

You can also use the [docker images](https://github.com/manykarim/robotframework-doctestlibrary/packages) or create your own Docker Image
`docker build -t robotframework-doctest .`
Afterwards you can, e.g., start the container and run the povided examples like this:
* Windows
  * `docker run -t -v "%cd%":/opt/test -w /opt/test robotframework-doctest robot atest/Compare.robot`
* Linux
  * `docker run -t -v $PWD:/opt/test -w /opt/test robotframework-doctest robot atest/Compare.robot`

## Gitpod.io
[![Open in Gitpod](https://gitpod.io/button/open-in-gitpod.svg)](https://gitpod.io/#https://github.com/manykarim/robotframework-doctestlibrary)  
Try out the library using [Gitpod](https://gitpod.io/#https://github.com/manykarim/robotframework-doctestlibrary)

# Web-App Visual Testing (Browser Library & SeleniumLibrary)

`DocTest.WebVisualTest` adds baseline-driven visual regression testing for web
apps on top of the comparison engine. It captures pages and elements through the
**Browser Library** or **SeleniumLibrary** session your suite already runs — no
extra dependency, the library you imported is auto-detected:

```robotframework
*** Settings ***
Library    Browser
Library    DocTest.WebVisualTest    result_json=true

*** Test Cases ***
Checkout Page Looks Right
    New Page    https://shop.example.com/checkout
    Compare Page To Baseline       checkout
    Compare Element To Baseline    id=price-table    checkout-prices
```

- **Baselines managed for you**: first run stores the capture as
  `visual_baselines/checkout.png` (passes with a warning); later runs compare
  against it. Update via `--variable REFERENCE_RUN:True` or by accepting in the
  review dashboard. In CI, `on_missing_baseline=fail` makes a missing baseline
  fail instead, so a mistyped name never passes.
- **Flake resistance**: failing comparisons recapture and recompare until
  `retry_timeout` (default 3s) expires; Browser captures disable animations and
  normalize device pixel ratio (`scale=css`).
- **Full engine available**: every `Compare Images` option works — masks,
  thresholds, move tolerance, OCR pattern masks.

See [docs/web-visual-testing.md](./docs/web-visual-testing.md) for the full guide.

# Visual Review Dashboard & Mask Editor

The **doctest-dashboard** (shipped with the `[dashboard]` extra) is a locally runnable web app to review comparison results outside of `log.html`:

- browse runs and failing comparisons with diff thumbnails
- diff viewer with side-by-side / overlay / blink / swipe modes and next/previous-difference navigation
- **accept** a difference → the candidate is promoted to the new reference (plain file copy, git-diffable, SHA-256 audit trail)
- **reject** a difference → export a bug-data ZIP (reference + candidate + diffs + metadata)
- **visual mask editor** for coordinate, area, and text-pattern masks with live preview — including one-click *create mask from diff region* and instant re-comparison of past runs with the adjusted masks

Quick start:

```bash
pip install robotframework-doctestlibrary[dashboard]   # wheels include the web UI
doctest-dashboard serve                                 # open http://127.0.0.1:8008
doctest-dashboard ingest results/output.xml
```

Run your suites with the machine-readable sidecar enabled so the dashboard gets per-page data:

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest    result_json=true    take_screenshots=true    screenshot_format=png
```

Or switch sidecars on for every DocTest library of a run, including the print-job keywords, from the command line:

```bash
robot --variable DOCTEST_RESULT_JSON:True tests/
```

An explicit `result_json` on a library import still wins, also when it is false.

See the full guide in [docs/dashboard.md](./docs/dashboard.md) for the review workflow, mask editor usage, team mode, and the API.

# Examples

Have a look at  
* [Visual Comparison Tests](./atest/Compare.robot)
* [PDF Content Tests](./atest/PdfContent.robot)
* [Print Job Tests](./atest/PrintJobs.robot)
* [AI-Assisted Tests](./atest/LLM.robot)

for more examples.

### Testing with [Robot Framework](https://robotframework.org)

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest

*** Test Cases ***
Compare two Images and highlight differences
    Compare Images    Reference.jpg    Candidate.jpg
```

### Use masks/placeholders to exclude parts from visual comparison

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest

*** Test Cases ***
Compare two Images and ignore parts by using masks
    Compare Images    Reference.jpg    Candidate.jpg    placeholder_file=masks.json

Compare two PDF Docments and ignore parts by using masks
    Compare Images    Reference.jpg    Candidate.jpg    placeholder_file=masks.json

Compare two Farm images with date pattern
    Compare Images    Reference.jpg    Candidate.jpg    placeholder_file=testdata/pattern_mask.json

Compare two Farm images with area mask as list
    ${top_mask}    Create Dictionary    page=1    type=area    location=top    percent=10
    ${bottom_mask}    Create Dictionary    page=all    type=area    location=bottom    percent=10
    ${masks}    Create List    ${top_mask}    ${bottom_mask}
    Compare Images    Reference.jpg    Candidate.jpg    mask=${masks}

Compare two Farm images with area mask as string
    Compare Images    Reference.jpg    Candidate.jpg    mask=top:10;bottom:10

```
#### Different Mask Types to Ignore Parts When Comparing
##### Areas, Coordinates, Text Patterns

Text pattern matching levels: `word_pattern` matches single words; `line_pattern` matches whole text lines (anchored, use `.*…​.*` to match anywhere); `pattern` matches single words — and when the regex contains whitespace it is searched anywhere within each line, masking **exactly the words the match span covers**. So `Robot Framework` masks just that phrase wherever it occurs, while `.*Robot Framework.*` extends the match over the whole line and masks all of it. Matching is case-sensitive; add `(?i)` for case-insensitive.
```python
[
    {
    "page": "all",
    "name": "Date Pattern",
    "type": "pattern",
    "pattern": ".*[0-9]{2}-[a-zA-Z]{3}-[0-9]{4}.*"
    },
    {
    "page": "1",
    "name": "Top Border",
    "type": "area",
    "location": "top",
    "percent":  5
    },
    {
    "page": "1",
    "name": "Left Border",
    "type": "area",
    "location": "left",
    "percent":  5
    },
    {
    "page": 1,
    "name": "Top Rectangle",
    "type": "coordinates",
    "x": 0,
    "y": 0,
    "height": 10,
    "width": 210,
    "unit": "mm"
    }
]
```

##### Page scope, sources and validation

- `page` limits every mask type to that page: a number (`1`) or numeric string (`"1"`). Without `page`, or with `"page": "all"`, the mask applies to every page.
- `placeholder_file` and `mask` can be combined; both sets of masks apply. `mask` also accepts the path of a `.json` mask file.
- Masks are checked before comparing. A misspelled or incomplete mask fails the keyword with a message naming the mask and the problem, for example:

  ```
  Invalid mask #1 {"type": "area", "location": "botom"}: location must be one of bottom, left, right, top (did you mean 'bottom'?)
  ```

  The same applies to a missing or invalid mask file and to an invalid `top:10` shorthand entry. `"type": "coordinate"` is accepted as `coordinates`.
- An unknown keyword argument (for example `treshold=0.1`) is reported as a warning naming the closest known argument, and `Compare Pdf Documents` rejects an unknown `compare=` facet.

##### Creating and editing masks visually

The companion **doctest-dashboard** ships a visual mask editor with live preview of coordinate, area, and pattern masks — including one-click mask creation from detected diff regions and instant re-comparison of past runs with the adjusted masks. It reads and writes the exact JSON schema shown above. See [docs/dashboard.md](./docs/dashboard.md) for the full guide.

> **Deprecation note:** the tkinter tool `utilities/mask_editor.py` is superseded by the dashboard's mask editor and will be removed in a future release. It only supports pixel-based coordinate masks.

##### Machine-readable results for review tooling

Enable `result_json=true` on `DocTest.VisualTest` / `DocTest.PdfTest` / `DocTest.WebVisualTest`, or set `${DOCTEST_RESULT_JSON}` to true for all DocTest libraries, to write a JSON sidecar per comparison into `{OUTPUT_DIR}/doctest_results/` (statuses, difference scores (1 − SSIM), diff regions, resolved masks, per-page renderings). The dashboard — and any other tooling — ingests these for review, accept/reject baseline management, and mask maintenance:

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest    result_json=true    take_screenshots=true    screenshot_format=png
```

### Accept visual different by checking move distance or text content

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest

*** Test Cases ***
Accept if parts are moved up to 20 pixels by pure visual check
    Compare Images    Reference.jpg    Candidate.jpg    move_tolerance=20

Accept if parts are moved up to 20 pixels by reading PDF Data
    Compare Images    Reference.pdf    Candidate.pdf    move_tolerance=20    get_pdf_content=${true}

Accept differences if text content is the same via OCR
    Compare Images    Reference.jpg    Candidate.jpg    check_text_content=${true}

Accept differences if text content is the same from PDF Data
    Compare Images    Reference.pdf    Candidate.pdf    check_text_content=${true}    get_pdf_content=${true}
```

#### Colour changes

The comparison is done in grayscale, so a colour change of equal brightness (red replaced by a green of the same grey value) would pass it. A colour check runs after it and fails such pages, also when a pixel budget, `ignore_antialiasing` or `move_tolerance` accepted the grayscale differences. It is immune to JPEG and rendering noise; 1–2 px thin coloured lines are below its resolution. It is skipped with watermark handling and when `check_text_content` accepted the page. The allowed share of colour-changed pixels, `color_threshold`, defaults to `threshold`: strict by default, and as tolerant as the comparison when `threshold` is raised.

```RobotFramework
*** Test Cases ***
Allow a small share of colour changes
    Compare Images    Reference.png    Candidate.png    color_threshold=0.01

Turn the colour check off
    Compare Images    Reference.png    Candidate.png    check_color=${False}
```

#### What counts as movement

With `move_tolerance=N`, a page that differs passes only when every changed region is content that moved by at most N pixels (compared to the nearest whole pixel, so `(4, 4)` = 5.66 px fails with `N=5`):

- each group of changed pixels is located in the other image within N pixels;
- the content at that offset must reproduce the changed pixels; a changed digit, an added dot, a recoloured element or a thicker line is never accepted as movement, even when a similar shape lies a few pixels away;
- moves below one pixel are accepted when the anti-aliasing just shifted (one edge darker, the other lighter);
- small changes are checked too: a page never passes because its differences were too small to analyse.

PDFs with text use the text positions (`movement_detection=text`, the default for them) unless a method is given to `Compare Images` or set with `Set Movement Detection`. Known limits of the image check: an object moving over a textured background, over static content, or away from static content closer than the move distance cannot be explained by one shift and fails; mask such areas instead.

`movement_detection=orb` and `sift` are deprecated for movement checks and use the same check as `template` (they stay available for `Image Should Contain Template`).

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest   movement_detection=template

*** Test Cases ***
Accept if parts are moved up to 20 pixels by pure visual check
    Compare Images    Reference.jpg    Candidate.jpg    move_tolerance=20
```

#### Detection method for template matching

`movement_detection` only affects moved-object detection. The detection method
used by `Image Should Contain Template` is configured separately with
`template_detection` (`template`, `orb` or `sift`), so it does not have to be
repeated on every call:

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest   template_detection=sift

*** Test Cases ***
Find a logo using SIFT without repeating the detection argument
    Image Should Contain Template    document.pdf    logo.png
```

An explicit `detection` argument still wins for a single call. The
`Set Template Detection` keyword changes the default for the remainder of the
current test — the library uses Robot Framework's default `TEST` scope, so use
the import argument above to set it for a whole suite. Note that the `sift` and
`orb` methods ignore `threshold` and their return value contains no
`confidence` key.

### Options for taking additional screenshots, screenshot format and render resolution

Take additional screenshots or reference and candidate file.

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest   take_screenshots=${true}    screenshot_format=png
```
Take diff screenshots to highlight differences

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest   show_diff=${true}    DPI=300
```

### Experimental usage of Open CV East Text Detection to improve OCR

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest

*** Test Cases ***
Compare two Farm images with date pattern and east detection
    Compare Images    Reference.jpg    Candidate.jpg    placeholder_file=masks.json    ocr_engine=east
```

EAST recognizes each detected text region separately, so its accuracy depends on the Tesseract
language model more than full-page OCR does. Linux packages (`tesseract-ocr-eng`) and recent Windows
installers (5.5.3+) ship the small `tessdata_fast` model, which can misread text in busy images
(e.g. `XBCDEFCHI` instead of `ABCDEFGHI`). For best EAST results, replace `eng.traineddata` in your
`tessdata` folder with the one from [tessdata_best](https://github.com/tesseract-ocr/tessdata_best).

### Check content of PDF files

```RobotFramework
*** Settings ***
Library    DocTest.PdfTest

*** Test Cases ***
Check if list of strings exists in PDF File
    @{strings}=    Create List    First String    Second String
    PDF Should Contain Strings    ${strings}    Candidate.pdf
    
Compare two PDF Files and only check text content
    Compare Pdf Documents    Reference.pdf    Candidate.pdf    compare=text

Compare two  PDF Files and only check text content and metadata
    Compare Pdf Documents    Reference.pdf    Candidate.pdf    compare=text,metadata
    
Compare two  PDF Files and check all possible content
    Compare Pdf Documents    Reference.pdf    Candidate.pdf
```

### Ignoring dynamic fields in PDF comparisons

Both `Compare Pdf Documents` and `Compare Pdf Structure` now share the same helper options for masking boilerplate data:

- `mask` accepts inline JSON/dicts, Robot lists, or a path to a JSON file generated by the screenshot tooling. Add `unit=pt` when coordinates are already expressed in PDF points.
- `text_mask_patterns` lets you provide one or more regular expressions (string or `@{list}`) to drop matching lines from both PDFs before diffing. This is handy for timestamps, order numbers, etc.
- `ignore_ligatures=${True}` normalises glyphs such as `ﬁ`/`ﬂ` to their ASCII representation so small font engine differences do not fail the comparison.

```RobotFramework
*** Settings ***
Library    DocTest.PdfTest

*** Test Cases ***
Compare invoices while ignoring IDs
    ${mask}=    Set Variable    {"pages":[{"page":1,"rectangles":[{"left":410,"top":36,"right":560,"bottom":78}],"unit":"pt"}]}
    Compare Pdf Structure    ${CURDIR}/baseline.pdf    ${CURDIR}/candidate.pdf    mask=${mask}
    ...    text_mask_patterns=\\bINV-\d{6}\\b    ignore_ligatures=${True}    position_tolerance=5
```

### Normalizing special characters in PDF comparisons

PDFs may contain special Unicode characters that look identical to standard ASCII but fail string comparisons. Common examples include non-breaking spaces (`\u00A0`) instead of regular spaces, or typographic dashes (`\u2013`, `\u2014`) instead of hyphens.

Use the `character_replacements` parameter to normalize these characters:

```RobotFramework
*** Settings ***
# Apply character replacements to all keywords in the test suite
Library    DocTest.PdfTest    character_replacements={'\u00A0': ' '}
Library    DocTest.VisualTest    character_replacements={'\u00A0': ' ', '\u2013': '-'}

*** Test Cases ***
PDF comparison with normalized whitespace
    Compare Pdf Documents    reference.pdf    candidate.pdf    compare=text
    ...    character_replacements={'\u00A0': ' '}

Check PDF contains text with normalized characters
    PDF Should Contain Strings    Expected Text    candidate.pdf
    ...    character_replacements={'\u00A0': ' '}

Structure comparison with character normalization
    Compare Pdf Structure    reference.pdf    candidate.pdf
    ...    character_replacements={'\u00A0': ' ', '\u2013': '-'}
```

For `VisualTest` text extraction keywords that use assertion operators, use the `Set Character Replacements` keyword:

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest

*** Test Cases ***
Get text with normalized characters
    Set Character Replacements    {'\u00A0': ' '}
    ${text}=    Get Text    document.pdf    ==    Expected text
    Set Character Replacements    ${NONE}    # Clear when done
```

Common character replacements:
| Character | Unicode | Description | Replacement |
|-----------|---------|-------------|-------------|
| ` ` | `\u00A0` | Non-breaking space | ` ` (regular space) |
| `–` | `\u2013` | En dash | `-` (hyphen) |
| `—` | `\u2014` | Em dash | `-` (hyphen) |
| `‐` | `\u2010` | Unicode hyphen | `-` (hyphen) |

### Comparing PDFs with different page layouts (font/size changes)

When comparing PDF documents where font or size changes cause text to reflow across pages, use the `ignore_page_boundaries` option to compare only text content and order, ignoring page structure:

```RobotFramework
*** Settings ***
Library    DocTest.PdfTest

*** Test Cases ***
Compare PDFs ignoring page breaks due to font change
    [Documentation]    Reference has 2 pages, candidate has 3 pages due to larger font
    ...                Both contain identical text in the same order
    Compare Pdf Structure    reference.pdf    candidate_larger_font.pdf
    ...    ignore_page_boundaries=${True}

Compare PDF Documents with cross-page text matching
    Compare Pdf Documents    reference.pdf    candidate.pdf
    ...    compare=structure    ignore_page_boundaries=${True}
```

For finer control over what gets compared, use the `check_geometry` and `check_block_count` options:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ignore_page_boundaries` | `${False}` | Flatten text across all pages and compare only content and order. Automatically disables geometry and block count checks. |
| `check_geometry` | `${True}` | When `${False}`, skip line position/size comparison. Useful when layout differs but text matches. |
| `check_block_count` | `${True}` | When `${False}`, skip block count validation per page. Useful when text blocks are merged/split differently. |

```RobotFramework
*** Settings ***
Library    DocTest.PdfTest

*** Test Cases ***
Compare PDF content only (ignore positions)
    [Documentation]    Same text content, but positions differ due to formatting
    Compare Pdf Structure    reference.pdf    reformatted.pdf
    ...    check_geometry=${False}

Compare PDF without block structure validation
    [Documentation]    Text blocks may be merged or split differently
    Compare Pdf Structure    reference.pdf    candidate.pdf
    ...    check_block_count=${False}

Pure content comparison (most flexible)
    [Documentation]    Only compare that text content and order match
    Compare Pdf Structure    reference.pdf    candidate.pdf
    ...    check_geometry=${False}    check_block_count=${False}
```

**Note:** When comparisons fail, a single summary warning is shown at the top of `log.html` (e.g., "Comparison failed: 5 difference(s) found"). Individual differences are logged as INFO messages within the keyword output for detailed inspection without cluttering the log summary.

### Ignore Watermarks for Visual Comparisons
Store the watermark in a separate B/W image or PDF.
<br>
Watermark area needs to be filled with black color.
<br>
Watermark content will be subtracted from Visual Comparison result.

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest

*** Test Cases ***
Compare two Images and ignore jpg watermark
    Compare Images    Reference.jpg    Candidate.jpg    watermark_file=Watermark.jpg

Compare two Images and ignore pdf watermark
    Compare Images    Reference.pdf    Candidate.pdf    watermark_file=Watermark.pdf

Compare two Images and ignore watermark folder
    Compare Images    Reference.pdf    Candidate.pdf    watermark_file=${CURDIR}${/}watermarks
```

Watermarks can also be passed on Library import. This setting will apply to all Test Cases in Test Suite

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest   watermark_file=${CURDIR}${/}watermarks

*** Test Cases ***
Compare two Images and ignore watermarks
    Compare Images    Reference.jpg    Candidate.jpg
```

### Get Text From Documents or Images

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest

*** Test Cases ***
Get Text Content And Compare
    ${text}    Get Text From Document    Reference.pdf
    List Should Contain Value    ${text}    Test String
```

### Get Barcodes From Documents or Images

```RobotFramework
*** Settings ***
Library    DocTest.VisualTest

*** Test Cases ***
Get Text Content And Compare
    ${text}    Get Barcodes From Document    reference.jpg
    List Should Contain Value    ${text}    123456789
```

### Compare print jobs (PCL and PostScript)

`Compare Images` renders `.pcl` files with GhostPCL and `.ps` files with Ghostscript and compares them visually.
A render that fails, produces no pages, or produces a different number of pages than the PCL job contains raises an error instead of passing.
PCL jobs that do not set their own page size are rendered on A4; use `printing_papersize=letter` for Letter.

`Compare Print Jobs` compares the print settings of two jobs without rendering them:

| Type | Supported jobs | Compared properties |
|---|---|---|
| `pcl` | PCL 5 and PCL XL (PCL 6), with or without PJL | page count, language, and per page: paper format, paper source, orientation, duplex, copies |
| `ps` | DSC and non-DSC PostScript, with or without PJL | page count, PJL commands, header comments, requested features (e.g. `*Duplex`), page comments, trailer |

Values that change on every run of the same job are ignored by default: the DSC comments `CreationDate`, `Title`, `For`, `Routing`, `Invocation` and the PJL values `NAME`, `JOBNAME`, `USERNAME`, `USERID`, `HOSTID`, `HOSTNAME`, `LHOSTID`, `LHOSTJOBID`, `UPN`, `DATE`, `TIME`.
Use `ignore_properties` to ignore more.
Page counts of PostScript jobs without `%%Page` comments are determined with Ghostscript.

With `${DOCTEST_RESULT_JSON}` set to true, `Compare Print Jobs`, `Compare Print Job Tickets`, `Compare Print Job Text` and `Compare Print Job Ink Coverage` write a result sidecar for the review dashboard. Its findings are grouped per page, and each document records its detected format (`pcl5`, `pclxl`, `ps`, `pdf`).

```RobotFramework
*** Settings ***
Library    DocTest.PrintJobTests
Library    DocTest.VisualTest

*** Test Cases ***
Compare print settings of two PCL jobs
    Compare Print Jobs    pcl    reference.pcl    candidate.pcl

Compare print settings of two PostScript jobs, ignoring the driver version
    Compare Print Jobs    ps    reference.ps    candidate.ps    ignore_properties=Creator

Check single print settings
    ${print_job}    Get Pcl Print Job    candidate.pcl
    ${tray}    Create Dictionary    page=1    property=paper_source    value=7
    Check Print Job Property    ${print_job}    pcl_commands    ${tray}
    Check Print Job Property    ${print_job}    page_count    2

Visually compare a PCL job that sets no page size, rendered on Letter
    Compare Images    reference.pcl    candidate.pcl    printing_papersize=letter
```

### Assert and compare print settings (job tickets)

`Get Print Job Ticket` returns the settings every page of a PCL 5, PCL XL or PostScript job prints with: PJL defaults, overridden by the job's own commands, carried forward from page to page.
Values are normalized, so jobs in different printer languages can be compared:

| Setting | Values |
|---|---|
| `paper_size` | `A4`, `A3`, `A5`, `Letter`, `Legal`, `Executive`, `Ledger`, ... or `<w>x<h>mm` |
| `orientation` | `portrait`, `landscape`, `reverse_portrait`, `reverse_landscape` |
| `duplex` | `simplex`, `long_edge`, `short_edge` |
| `copies` | number of copies |
| `input_tray`, `output_bin`, `media_type` | generic names where the language defines them (`auto`, `manual`, `envelope`, `plain`, ...), otherwise the raw value with its language, e.g. `pcl5:4` or `ps:Tray2` |

A setting the job leaves to the printer is `unspecified`, and it counts as different from any concrete value.
For PostScript, the settings the job actually requests are read with Ghostscript when it is installed; otherwise the DSC comments are used.
A `mapping` (dictionary or JSON file) gives printer-specific trays, bins and media your own names, so they compare across languages.

```RobotFramework
*** Settings ***
Library    DocTest.PrintJobTests

*** Test Cases ***
Statement prints duplex on A4
    Print Job Ticket Should Contain    statement.pcl    duplex=long_edge    paper_size=A4

First page is taken from the letterhead tray
    Print Job Ticket Should Contain    statement.pcl    page=1    input_tray=pcl5:4

Print settings did not change
    Compare Print Job Tickets    reference.pcl    candidate.pcl

PostScript migration prints like the PCL original
    ${trays}    Create Dictionary    pcl5:4=letterhead    ps:Tray2=letterhead
    ${mapping}    Create Dictionary    input_tray=${trays}
    Compare Print Job Tickets    original.pcl    migrated.ps    ignore_properties=pjl,resolution,color_mode    mapping=${mapping}
```

A failing comparison lists every difference, e.g. `page 3: input_tray pcl5:4 → auto`.

### Compare the text and content of print jobs

`Get Print Job Text` returns the text of a PCL 5, PCL XL or PostScript job (or a PDF), page by page in reading order.

Text drawn with fonts a driver downloaded usually has character codes that are not characters, so reading it directly gives garbage such as `!"#$%&`. Every page is therefore read with the first of these methods that can decode it:

| Method | Used for |
|---|---|
| `direct` | Fonts whose codes are real characters. Fonts that look re-encoded are accepted only when OCR confirms them. |
| `font_match` | PCL XL TrueType fonts the driver downloaded, identified by their character widths against installed fonts and the fonts in `font_dirs`. |
| `glyph_vote` | Other downloaded fonts. Each glyph shape is mapped to a character by OCR majority vote. |
| `ocr` | Pages without a usable text layer, e.g. raster output. The page is read in its best orientation. |

When two jobs are compared, glyphs with the same shape decode to the same character in both. Jobs from the same driver are therefore compared exactly, even where OCR is involved.

Jobs from different drivers or languages (PCL against PostScript, or a job against its source PDF) depend on the decoding quality. A failing comparison reports the method and confidence of each page, and `similarity` accepts near matches.

OCR uses Tesseract's English model, so accented letters decoded by OCR lose their accents.

```RobotFramework
*** Settings ***
Library    DocTest.PrintJobTests

*** Test Cases ***
Invoice shows the right total
    Print Job Should Contain Text    invoice.pcl    Invoice #: 123    Total
    Get Print Job Text    invoice.pcl    1    contains    Total

Text did not change
    Compare Print Job Text    reference.pcl    candidate.pcl    ignore_patterns=Date: .*

Print job matches its PDF source
    Compare Print Job Text    invoice.pdf    invoice.pcl    similarity=0.98

Ink and colour
    Compare Print Job Ink Coverage    reference.pcl    candidate.pcl    tolerance=0.001
    Print Job Should Be Monochrome    statement.pcl

Keep a PDF of the job
    ${pdf}    Convert Print Job To Pdf    invoice.pcl
```

A failing text comparison lists the changed lines, e.g. `page 2: - Total: 12.00` and `page 2: + Total: 13.00`.

`Get Print Job Content` returns per page:
- the text lines, method and confidence;
- a text fingerprint and an image fingerprint;
- the ink coverage;
- the job (UEL/PJL section) the page belongs to.

It also returns the renderer and its version. Every render logs the renderer version, and comparing a job with a PDF made by another Ghostscript version logs a warning, because renderer versions can differ in output. Fingerprints depend on the renderer version too.

#### Print job text in other languages

OCR reads English unless told otherwise. Pass `ocr_language` with the Tesseract language codes of the document, joined by `+` for several languages:

```RobotFramework
*** Test Cases ***
German invoice
    Print Job Should Contain Text    rechnung.pcl    Größe    Summe 214,68 €    ocr_language=deu

Mixed languages
    Compare Print Job Text    reference.pcl    candidate.pcl    ocr_language=deu+fra+eng

Chinese statement
    Get Print Job Text    statement.ps    assertion_operator=contains    assertion_expected=合计    ocr_language=chi_sim
```

Languages and scripts:
- **Which code to use:** the language alone (`deu`) reads best. Add `+eng` when the document mixes in English.
- **Missing models:** a model that is not installed for Tesseract is downloaded once into a cache. It comes from a pinned commit of [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast) and is verified against SHA-256 checksums shipped with the library.
  - The cache is `%LOCALAPPDATA%\DocTest\tessdata` on Windows and `~/.cache/doctest/tessdata` elsewhere. Set `DOCTEST_TESSDATA_DIR` to use another folder.
  - Set `DOCTEST_OCR_DOWNLOAD=0` to forbid downloads, for example in offline CI. Then install the models instead (`apt install tesseract-ocr-deu`, or copy `deu.traineddata` into Tesseract's `tessdata` folder). A missing model fails the keyword with an error naming it.
- **Right-to-left text:** Hebrew and Arabic lines are returned in logical order.
- **Combining marks:** Thai and Indic marks stay with their letters.
- **CJK spacing:** no spaces are inserted between Chinese or Japanese characters, and comparisons ignore spaces next to them.
- **OCR method:** pages in scripts glyph voting cannot decode (Chinese, Japanese, Hebrew, Arabic, Indic scripts, Thai) are read by whole-page OCR.
- **Wrong language warning:** a page read with English OCR at low confidence logs a warning suggesting `ocr_language`.

#### Fonts of print jobs

`Get Print Job Fonts` lists the fonts a job uses and whether each renders and decodes faithfully:

```RobotFramework
*** Test Cases ***
All fonts are available
    ${fonts}    Get Print Job Fonts    statement.ps    font_dirs=${CURDIR}/fonts
    FOR    ${font}    IN    @{fonts}
        Should Not Be Equal    ${font}[status]    substituted    ${font}[name]: ${font}[hint]
    END
```

Each entry has a `name`, `origin`, `format`, `status`, `detail` and `hint`. The cases that need action:
- **`substituted`:** a PostScript job names a font it does not include, and Ghostscript cannot find it. Ghostscript renders the text with a substitute, for example Courier instead of Calibri, so pixel comparisons against a real printer differ.
  - Pass the folder containing the font as `font_dirs` (also accepted by the text keywords and `Convert Print Job To Pdf`).
  - The hint names the installed font file when there is one. Ghostscript does not always find installed fonts by itself.
- **`unidentified`:** a PCL XL driver downloaded a TrueType font that no installed font matches, so its text is read with OCR instead of exactly.
  - Install the font the document was printed with, or pass its folder as `font_dirs`.
  - Arial, Times New Roman, Verdana, Georgia and Trebuchet MS from the free Microsoft core fonts (`ttf-mscorefonts-installer`) decode Windows driver output exactly on Linux, in every tested language.
  - Liberation Sans/Serif only decode ASCII text this way. Calibri, Cambria, Segoe UI and Tahoma need the original fonts.
  - Monospace fonts cannot be identified by their widths.
- **`missing`:** a PCL XL job selects a printer-resident font GhostPCL does not have. Rendering fails with an error naming the font.

The text keywords log the same hints as warnings when a font limits the result.

### Using pabot to run tests in parallel

Document Testing can be run in parallel using [pabot](https://pabot.org/).
Screenshots are written to each process's own output folder, so pass `--artifacts` and `--artifactsinsubfolders` to let pabot copy them next to the merged `log.html` and rewrite the links. The default timestamped artifact names work.

```
pabot --testlevelsplit --processes 8 --artifacts png,jpg,pdf,xml --artifactsinsubfolders /path/to/your/tests/
```

Alternatively, `Library    DocTest.VisualTest    embed_screenshots=True` embeds the screenshots in the log and needs no artifact copying.

### Visual Testing of Web Applications

I experimented a bit and tried to use this library for Visual Testing of Web Applications.  
Please have a look at this pilot example [here](https://github.com/manykarim/robotframework-doctestlibrary/blob/main/atest/Browser.robot)

# Development

Feel free to create issues or pull requests.  
I'm always happy for any feedback.

## Core team

In order of appearance.

  * Many Kasiriha
  * April Wang

## Contributors

This project is community driven and becomes a reality only through the work of all the people who contribute.
