# print-job-fonts Specification

## Purpose

Tells testers which fonts a PCL 5, PCL XL or PostScript job uses, whether each is available to render and decode the job faithfully, and what to install or configure when one is not. It also uses fonts the tester provides.

## Requirements

### Requirement: The fonts of a print job are listed
`Get Print Job Fonts` SHALL return one entry per font a job uses. Each entry has:
- `name`: the job's font name, or the original name a driver records for an embedded font;
- `origin`: `embedded`, `downloaded`, `resident` or `referenced`;
- `format`;
- `glyphs`: the number of downloaded glyphs, where known;
- `status`, `detail` and `hint`.

The keyword SHALL accept `font_dirs` like the text keywords.

#### Scenario: Windows PostScript driver job
- **WHEN** the fonts of a job printed through the Windows PostScript driver with Arial are listed
- **THEN** one entry is named `Arial`, origin `embedded`, status `available`

#### Scenario: PDF input
- **WHEN** the fonts of a PDF are listed
- **THEN** embedded fonts have status `available` and fonts that are not embedded have origin `referenced`

### Requirement: Every font has a status and an actionable hint
`status` SHALL be one of:
- `available`;
- `substituted`;
- `missing`;
- `identified` (a downloaded font matched to an installed font file);
- `unidentified`.

`detail` SHALL say what the status rests on. `hint` SHALL say what the tester can do when the status limits rendering or text, and SHALL be empty otherwise.

#### Scenario: PCL XL driver job
- **WHEN** the fonts of `testdata/invoice_diff_format.pcl` are listed on a system with Arial installed
- **THEN** its two downloaded TrueType fonts have status `identified`, and the detail names the matched font files

### Requirement: Fonts the renderer substitutes are reported
For PostScript jobs:
- a font the job names, but neither includes nor lets the renderer find, SHALL be reported `substituted`, with the substitute named;
- a font the renderer could not substitute SHALL be reported `missing`.

The hint SHALL say to install the font or pass the directory containing it as `font_dirs`.

#### Scenario: Calibri named but not embedded
- **WHEN** the fonts of a PostScript job that selects `Calibri` without embedding it are listed and no font directory provides Calibri
- **THEN** `Calibri` has status `substituted`, the detail names the substitute, and the hint mentions `font_dirs`

### Requirement: Standard PostScript fonts are available
The renderer's own fonts for the 35 base PostScript fonts SHALL be reported `available`, with the font used named in the detail. For example, Helvetica is rendered with Nimbus Sans.

#### Scenario: Standard font
- **WHEN** the fonts of a PostScript job that selects `Helvetica` are listed
- **THEN** `Helvetica` has status `available`

### Requirement: Configured font directories are used for rendering PostScript
When `font_dirs` is given, converting or reading a PostScript job SHALL let the renderer find, in those directories and by their PostScript names, fonts the job names but does not include. Conversions with different `font_dirs` SHALL not share cached results.

#### Scenario: Font provided by a directory
- **WHEN** a PostScript job selecting `Consolas` is read with `font_dirs` pointing at a directory containing `consola.ttf`
- **THEN** `Get Print Job Fonts` reports `Consolas` as `available`, and the converted PDF embeds Consolas instead of a substitute

### Requirement: Unidentified downloaded fonts give a reason
A downloaded PCL XL TrueType font that cannot be matched to an installed font SHALL be reported `unidentified`, with one of these reasons:
- no installed font matches its character widths;
- it is a monospace font, whose widths cannot identify it;
- too few glyphs were downloaded.

#### Scenario: Monospace font
- **WHEN** a PCL XL job downloads glyphs of a monospace TrueType font
- **THEN** the font is `unidentified` with the reason that it is monospace

### Requirement: Unidentified downloaded fonts produce a hint and a warning
The hint for an unidentified downloaded font SHALL say:
- that its text is read with OCR;
- that installing the font the document was printed with, or passing its folder as `font_dirs`, makes the text exact;
- that the free Microsoft core fonts provide Arial, Times New Roman, Courier New, Verdana, Georgia and Trebuchet MS.

Text keywords that decode a page with OCR because of such a font SHALL log the hint as a warning, once per font and call.

#### Scenario: Arial not installed
- **WHEN** the text of `testdata/invoice_diff_format.pcl` is read with no font directory that contains a matching font
- **THEN** the text is still returned, and a warning names the unidentified fonts and gives the hint

### Requirement: A downloaded font is identified only when its widths prove it
A downloaded PCL XL font SHALL be identified with an installed font only when all of these hold:
- its widths agree with that font's widths at one common scale;
- that scale is a plausible font-unit scale (1000, 1024, 2048, 4096 or the installed font's own units per em);
- one glyph-id offset applies to all glyphs.

Glyph ids beyond an installed font's width table SHALL use its last width, as TrueType defines.

#### Scenario: Narrow variant rejected
- **WHEN** a font downloaded from Arial Bold is matched against installed fonts that include Arial Narrow Bold but not Arial Bold
- **THEN** it is not identified as Arial Narrow Bold

### Requirement: Doubtful glyphs of an identified font are decoded by OCR
A glyph whose own width disagrees with the identified font, or whose character differs between equally good matches, SHALL be decoded by OCR instead of from the font.

#### Scenario: Equally good candidates disagree
- **WHEN** a downloaded font matches two installed fonts equally well, and they map one glyph to different characters
- **THEN** that glyph is decoded by OCR and the others from the fonts

### Requirement: Unavailable printer-resident fonts are named in rendering errors
When rendering a PCL job fails because the job selects a printer-resident font the renderer does not provide, the error SHALL name the selected font names that the job did not download.

#### Scenario: PCL XL job selecting Futura
- **WHEN** a PCL XL job selecting the resident font `Futura` is rendered
- **THEN** the error says the job selects printer font `Futura`, which the renderer does not provide

### Requirement: Glyphs positioned one by one keep their ink boxes
Text drawn glyph by glyph at explicit positions SHALL decode every glyph. No glyph SHALL be treated as a space because of spacing the PDF reader infers.

#### Scenario: PCL 5 bitmap soft font with absolute positioning
- **WHEN** a PCL 5 job prints "größeren" with each glyph of a bitmap soft font positioned separately
- **THEN** the text reads `größeren`, not `gr ßeren`
