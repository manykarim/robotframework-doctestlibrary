# print-job-text-languages Specification

## Purpose

Reads the text of print jobs in any language and script: the OCR language is selectable, missing language models are provisioned safely, and decoding, line assembly and comparison respect right-to-left lines, combining marks, CJK text and ligatures.

## Requirements

### Requirement: The OCR language is selectable
`Get Print Job Text`, `Print Job Should Contain Text`, `Compare Print Job Text` and `Get Print Job Content` SHALL accept an `ocr_language` argument. Its value is one or more Tesseract language codes joined by `+` (for example `deu`, `deu+eng`, `chi_sim`), or a Tesseract script model (`script/Latin`). Every OCR step of the call SHALL use it. Without it, OCR SHALL use English. A value that is not a well-formed language list SHALL fail the keyword with an error naming the value.

#### Scenario: German text read by OCR
- **WHEN** the text of a raster-only PCL job printing "Grüße aus München" is read with `ocr_language=deu`
- **THEN** the text contains `Grüße aus München`

#### Scenario: Several languages
- **WHEN** a page with German, French and English lines is read with `ocr_language=deu+fra+eng`
- **THEN** each line keeps its accents

#### Scenario: Malformed language
- **WHEN** a keyword is called with `ocr_language=deu;rm`
- **THEN** it fails with an error naming `deu;rm` as an invalid OCR language

### Requirement: Installed language models are used first
When OCR is first needed in a call, the library SHALL check that every requested language model is available to Tesseract. Installed models SHALL be used without any download. Installed and downloaded models SHALL be usable together in one language list.

#### Scenario: Installed model
- **WHEN** `ocr_language=eng` is requested and `eng` is installed
- **THEN** no download is attempted

#### Scenario: Installed and downloaded models combined
- **WHEN** `ocr_language=deu+eng` is requested, `eng` is installed and `deu` is not
- **THEN** OCR uses both models after `deu` is provisioned

### Requirement: Missing language models are downloaded and verified
When automatic downloads are allowed, a missing model listed in the manifest shipped with the library SHALL be downloaded:
- over HTTPS from a pinned commit of `tesseract-ocr/tessdata_fast`;
- into a user cache directory, overridable with `DOCTEST_TESSDATA_DIR`.

It SHALL be used only after its size and SHA-256 match the manifest, and no process SHALL ever see a partial file. A model is downloaded once per cache.

#### Scenario: Model downloaded on first use
- **WHEN** `deu` is requested, is not installed, and downloads are allowed
- **THEN** `deu` is downloaded once into the cache, verified, and used; a second call does not download again

#### Scenario: Corrupted download
- **WHEN** a downloaded model does not match its manifest size or SHA-256
- **THEN** it is discarded, never used, and the keyword fails naming the model

### Requirement: Language model downloads can be disabled
Automatic downloads SHALL be disabled when the environment variable `DOCTEST_OCR_DOWNLOAD` is `0`, `false` or `no`.

#### Scenario: Downloads disabled
- **WHEN** `DOCTEST_OCR_DOWNLOAD=0` and `ocr_language=deu` is requested without the model installed
- **THEN** no download is attempted

### Requirement: Unavailable language models fail with guidance
When a requested model is missing and cannot be provisioned, the keyword SHALL fail as soon as the job needs OCR, before any OCR result is used. Jobs whose text needs no OCR SHALL not need the model. The error SHALL name the missing models and say how to install them or enable the download. Models not in the manifest SHALL never be downloaded.

#### Scenario: Downloads disabled and model missing
- **WHEN** `DOCTEST_OCR_DOWNLOAD=0` and `ocr_language=deu` is requested without the model installed
- **THEN** the keyword fails with an error naming `deu` and how to install it

#### Scenario: Unknown model
- **WHEN** `ocr_language=xyz` is requested for a job that needs OCR and no model `xyz` is installed
- **THEN** the keyword fails naming `xyz` as an unavailable language, without a download attempt

#### Scenario: Job without OCR
- **WHEN** `ocr_language=deu` is requested for a job whose fonts carry real characters and `deu` is not installed
- **THEN** the text is returned and no model is checked or downloaded

### Requirement: Right-to-left lines are returned in logical order
A line whose strong characters are mostly Hebrew or Arabic SHALL be returned in logical order. Runs of left-to-right words and numbers inside it SHALL keep their own order.

#### Scenario: Hebrew read by OCR
- **WHEN** a raster-only page of Hebrew text containing the number `2026-0815` is read with `ocr_language=heb`
- **THEN** the words are in logical order and the number reads `2026-0815`

### Requirement: Combining marks stay with their letters
A combining mark SHALL follow the letter it belongs to and SHALL never be separated from it by a space.

#### Scenario: Thai text layer
- **WHEN** the text of a Windows PostScript-driver job printing Thai is read
- **THEN** vowel and tone marks follow their consonants without spaces in between

### Requirement: CJK characters are not separated by inferred spaces
No space SHALL be returned between two Han, Hiragana or Katakana characters, unless the document prints a space glyph there.

#### Scenario: Chinese read by page OCR
- **WHEN** a raster-only page of Chinese text is read with `ocr_language=chi_sim`
- **THEN** consecutive Chinese characters are not separated by spaces

### Requirement: Compatibility characters are returned as plain characters
Arabic and Hebrew presentation forms, f-ligatures and CJK compatibility or radical characters SHALL be returned as their plain characters.

#### Scenario: Japanese radicals
- **WHEN** a job's font maps a glyph to the Kangxi radical `⾷`
- **THEN** the returned text contains `食`

### Requirement: Scripts that glyph voting cannot decode are read by page OCR
When the OCR language includes a script whose glyphs do not map one-to-one to characters, or whose OCR does not separate words, pages that need OCR SHALL be read by whole-page OCR rather than per-glyph voting. These scripts include Han, Hiragana, Katakana, Hebrew, Arabic, the Indic scripts, Thai, Lao, Khmer and Myanmar.

#### Scenario: Hindi without a usable text layer
- **WHEN** a PostScript job printing Hindi whose fonts have no character mapping is read with `ocr_language=hin`
- **THEN** the page is read by page OCR and its text contains the Hindi words

### Requirement: Font text confirmed by page OCR is kept
On a page read by page OCR whose fonts all carry plausible characters, those characters SHALL be returned (method `direct`) when they agree with the page OCR. Otherwise the page OCR text SHALL be returned (method `ocr`).

#### Scenario: Chinese with a text layer confirmed by OCR
- **WHEN** a job whose Type3 fonts carry the real Chinese characters is read with `ocr_language=chi_sim`
- **THEN** the page reports method `direct` and returns the font's characters

### Requirement: Font characters the OCR language cannot read are not overruled
When a font's characters must be confirmed by OCR, characters in a script the OCR language does not cover SHALL not count as evidence for or against the font. A font with no evidence against it SHALL be decoded from its own characters.

#### Scenario: Cyrillic text layer with English OCR
- **WHEN** a PostScript job whose Type3 fonts carry real Cyrillic characters is read with the default English OCR
- **THEN** the Cyrillic text is returned unchanged

### Requirement: Ligature glyphs decode to their letters
A downloaded glyph that draws an f-ligature (`ff`, `fi`, `fl`, `ffi`, `ffl`) SHALL decode to the letters it represents when OCR reads them.

#### Scenario: fi ligature without a character mapping
- **WHEN** a job prints "five" with an `fi` ligature glyph whose code has no character mapping
- **THEN** the text contains `five`

### Requirement: Text comparisons ignore spacing artifacts of CJK text
`Compare Print Job Text` and `Print Job Should Contain Text` SHALL ignore spaces next to Han, Hiragana or Katakana characters. They SHALL compare compatibility characters as their plain characters.

#### Scenario: OCR spacing in Chinese
- **WHEN** a job whose page reads `我能 吞下` is compared with one whose page reads `我能吞下`
- **THEN** the texts are reported equal

### Requirement: Users are told when the OCR language is likely wrong
When a page read with the default English OCR has a mean OCR confidence below 0.8, or contains undecodable characters, the keyword SHALL log a warning. The warning SHALL suggest setting `ocr_language`.

#### Scenario: Russian page with English OCR
- **WHEN** a raster-only Russian page is read without `ocr_language`
- **THEN** a warning suggests setting `ocr_language`, for example `rus`
