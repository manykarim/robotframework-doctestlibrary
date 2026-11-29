"""Unit tests for print-job text in other languages and scripts (OCR language, models, bidi, CJK, marks)."""

import difflib
import hashlib
import io
import logging
import os
from pathlib import Path
from unittest import mock

import pymupdf
import pytest

import DocTest.PrintJobContent as content_module
import DocTest.TesseractModels as models
from DocTest.PrintJobContent import (
    GlyphTable,
    Glyph,
    OcrSettings,
    align_word,
    build_lines,
    claim_vote,
    compare_text,
    logical_order,
    logical_word_order,
    normalize_lines,
    plain_forms,
    read_contents,
    tesseract_available,
    text_contains,
)
from DocTest.PrintJobParsing import find_ghostpcl, find_ghostscript

FIXTURES = Path(__file__).parent / "testdata" / "printjobs"
HAS_GS = find_ghostscript() is not None
HAS_PCL = find_ghostpcl() is not None
HAS_OCR = tesseract_available()
needs_gs = pytest.mark.skipif(not HAS_GS, reason="Ghostscript is not installed")
needs_pcl = pytest.mark.skipif(not HAS_PCL, reason="GhostPCL is not installed")
needs_ocr = pytest.mark.skipif(not HAS_OCR, reason="Tesseract is not installed")


def fixture(name):
    return str(FIXTURES / name)


@pytest.fixture(autouse=True)
def fresh_cache():
    content_module._conversions.clear()
    yield
    content_module._conversions.clear()


# --------------------------------------------------------------------------
# 1. languages, scripts and models
# --------------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [(None, "eng"), ("", "eng"), (" deu ", "deu"), ("deu+eng", "deu+eng"),
                                             ("chi_sim", "chi_sim"), ("script/Latin", "script/Latin"),
                                             ("uzb_cyrl+rus", "uzb_cyrl+rus")])
def test_valid_ocr_languages(value, expected):
    assert models.parse_language(value) == expected


@pytest.mark.parametrize("value", ["deu;rm", "DEU", "de", "deu+", "../eng", "deu eng", "-l eng"])
def test_invalid_ocr_languages_are_rejected(value):
    with pytest.raises(AssertionError, match="not a valid OCR language"):
        models.parse_language(value)


def test_language_scripts():
    assert models.language_scripts("eng") == {"Latin"}
    assert models.language_scripts("deu+rus") == {"Latin", "Cyrillic"}
    assert models.language_scripts("jpn") == {"Han", "Hiragana", "Katakana"}
    assert models.language_scripts("script/HanS") == {"Han"}
    assert OcrSettings("chi_sim").page_ocr and OcrSettings("heb").page_ocr and OcrSettings("hin").page_ocr
    assert not OcrSettings("deu+fra").page_ocr and not OcrSettings("rus").page_ocr
    assert not OcrSettings("kor").page_ocr      # Hangul OCR inserts spaces between syllables: glyph voting


def test_char_scripts():
    assert [models.char_script(c) for c in "aЖωדع中かカ한अก"] == [
        "Latin", "Cyrillic", "Greek", "Hebrew", "Arabic", "Han", "Hiragana", "Katakana", "Hangul",
        "Devanagari", "Thai"]
    assert models.char_script("1") is None and models.char_script(".") is None


@pytest.fixture
def model_store(tmp_path, monkeypatch):
    """A fake system tessdata directory with eng, a cache directory and a manifest with deu."""
    system = tmp_path / "system"
    system.mkdir()
    (system / "eng.traineddata").write_bytes(b"eng model")
    cache = tmp_path / "cache"
    payload = b"deu model bytes"
    manifest = {"repository": "tesseract-ocr/tessdata_fast", "commit": "abc",
                "models": {"deu": [len(payload), hashlib.sha256(payload).hexdigest()],
                           "script/Latin": [len(payload), hashlib.sha256(payload).hexdigest()]}}
    monkeypatch.setenv("DOCTEST_TESSDATA_DIR", str(cache))
    monkeypatch.delenv("DOCTEST_OCR_DOWNLOAD", raising=False)
    monkeypatch.setattr(models, "installed_models", lambda tessdata_dir=None: (str(system), frozenset({"eng"})))
    monkeypatch.setattr(models, "manifest", lambda: manifest)
    served = {"payload": payload, "urls": []}

    def fake_open(url, timeout=None):
        served["urls"].append(url)
        return io.BytesIO(served["payload"])

    monkeypatch.setattr(models, "_open_url", fake_open)
    return system, cache, served


def test_installed_models_need_no_cache(model_store):
    _system, cache, served = model_store
    assert models.ensure_models("eng") is None
    assert not served["urls"] and not cache.exists()


def test_missing_model_is_downloaded_once_and_installed_ones_copied(model_store):
    _system, cache, served = model_store
    assert models.ensure_models("deu+eng") == str(cache)
    assert (cache / "deu.traineddata").read_bytes() == b"deu model bytes"
    assert (cache / "eng.traineddata").read_bytes() == b"eng model"
    assert served["urls"] == [f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/{models.MODEL_COMMIT}/deu.traineddata"]
    assert models.ensure_models("deu") == str(cache)
    assert len(served["urls"]) == 1
    assert not [p for p in cache.iterdir() if p.suffix == ".part"]


@pytest.mark.parametrize("payload", [b"deu model bytez", b"deu model bytes and more", b"short"])
def test_corrupt_downloads_are_discarded(model_store, payload):
    _system, cache, served = model_store
    served["payload"] = payload
    with pytest.raises(models.OcrModelError, match="'deu' could not be downloaded"):
        models.ensure_models("deu")
    assert not (cache / "deu.traineddata").exists()
    assert not [p for p in cache.iterdir() if p.suffix == ".part"]


def test_script_models_are_downloaded_into_their_subdirectory(model_store):
    _system, cache, served = model_store
    assert models.ensure_models("script/Latin") == str(cache)
    assert (cache / "script" / "Latin.traineddata").read_bytes() == b"deu model bytes"
    assert served["urls"] == [
        f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/{models.MODEL_COMMIT}/script/Latin.traineddata"]
    assert not [p for p in cache.rglob("*.part")]


def test_downloads_can_be_disabled(model_store, monkeypatch):
    _system, _cache, served = model_store
    monkeypatch.setenv("DOCTEST_OCR_DOWNLOAD", "0")
    with pytest.raises(models.OcrModelError, match="'deu' is not installed and automatic downloads are disabled"):
        models.ensure_models("deu")
    assert not served["urls"]


def test_unknown_models_are_never_downloaded(model_store):
    _system, _cache, served = model_store
    with pytest.raises(models.OcrModelError, match="'xyz' is not installed and is not a known"):
        models.ensure_models("xyz")
    assert not served["urls"]


def test_packaged_manifest_pins_official_models():
    manifest = models.manifest()
    assert manifest["repository"] == models.MODEL_REPOSITORY and manifest["commit"] == models.MODEL_COMMIT
    assert {"eng", "deu", "fra", "rus", "chi_sim", "jpn", "heb", "ara", "hin"} <= set(manifest["models"])
    size, digest = manifest["models"]["deu"]
    assert size > 100000 and len(digest) == 64


def test_tesseract_environment_is_scoped(monkeypatch):
    monkeypatch.setenv("TESSDATA_PREFIX", "before")
    with models.tesseract_environment("C:/with space/tessdata"):
        assert os.environ["TESSDATA_PREFIX"] == "C:/with space/tessdata"
    assert os.environ["TESSDATA_PREFIX"] == "before"
    monkeypatch.delenv("TESSDATA_PREFIX")
    with models.tesseract_environment(None):
        assert "TESSDATA_PREFIX" not in os.environ
    with models.tesseract_environment("x"):
        pass
    assert "TESSDATA_PREFIX" not in os.environ


def test_cache_directory_defaults(monkeypatch):
    monkeypatch.delenv("DOCTEST_TESSDATA_DIR", raising=False)
    assert models.cache_directory().replace("\\", "/").lower().endswith("tessdata")
    monkeypatch.setenv("DOCTEST_TESSDATA_DIR", "/somewhere")
    assert models.cache_directory() == "/somewhere"


# --------------------------------------------------------------------------
# 2. lines in logical order, marks, CJK and compatibility forms
# --------------------------------------------------------------------------

def test_hebrew_visual_line_in_logical_order():
    logical = "חשבונית מס׳ 2026-0815 מתאריך 28.11.2026: סה״כ 214.68 ₪"
    visual = "₪ 214.68 כ״הס :28.11.2026 ךיראתמ 2026-0815 ׳סמ תינובשח"
    assert logical_order(visual) == logical


def test_latin_words_inside_hebrew_keep_their_order():
    assert logical_order("Invoice No דואמ בר םלוע םולש") == "שלום עולם רב מאוד Invoice No"


def test_left_to_right_lines_are_unchanged():
    assert logical_order("Total: 214.68 €") == "Total: 214.68 €"


def test_ocr_words_of_right_to_left_lines():
    words = ["₪", "214.68", "סה״כ", "28.11.2026:", "מתאריך", "2026-0815", "מס׳", "חשבונית"]
    assert " ".join(logical_word_order(words)) == "חשבונית מס׳ 2026-0815 מתאריך 28.11.2026: סה״כ 214.68 ₪"
    assert logical_word_order(["Invoice", "No."]) == ["Invoice", "No."]


def _items(text, x=0.0, advance=10.0, size=10.0, gaps=()):
    items = []
    for k, ch in enumerate(text):
        x += gaps[k] if k < len(gaps) else 0
        items.append((ch, (x, 100.0), advance, (1.0, 0.0), size))
        x += advance
    return items


def test_combining_marks_stay_with_their_letter():
    # Thai: the mark is drawn after its consonant but positioned before the next one ends
    items = [("ส", (0, 100), 10, (1, 0), 10), ("ั", (2, 100), 0, (1, 0), 10), ("ต", (10, 100), 10, (1, 0), 10),
             ("ว", (20, 100), 10, (1, 0), 10), ("์", (24, 100), 0, (1, 0), 10)]
    assert build_lines(items) == ["สัตว์"]


def test_no_inferred_spaces_between_cjk_characters():
    gaps = (0, 5, 5, 5)
    assert build_lines(_items("北京上海", gaps=gaps)) == ["北京上海"]
    assert build_lines(_items("Total sum", gaps=(0,) * 9)) == ["Total sum"]
    assert build_lines(_items("いろ はに")) == ["いろ はに"]   # a space glyph is kept


def test_compatibility_characters_become_plain():
    assert plain_forms("⾷べる") == "食べる"
    assert plain_forms("ﬁve") == "five"
    assert plain_forms("ﻻ") == "لا"     # Arabic lam-alef ligature -> lam, alef
    assert plain_forms("Größe ½ ²") == "Größe ½ ²"     # other compatibility characters are left alone


def test_comparisons_ignore_spaces_next_to_cjk():
    assert normalize_lines(["我能 吞下", "合计 214.68 元"]) == ["我能吞下", "合计214.68元"]
    reference = content_module.PrintJobContent("a", None, None, [_page(["我能吞下玻璃"])])
    candidate = content_module.PrintJobContent("b", None, None, [_page(["我能 吞下 玻璃"])])
    assert compare_text(reference, candidate) == []
    assert text_contains(candidate, ["吞下玻璃", "我能 吞下"]) == []


def _page(lines, method="direct", confidence=1.0):
    return content_module.PageContent(1, 0, lines, method, confidence, content_module.text_fingerprint(lines))


# --------------------------------------------------------------------------
# 3. decoding decisions
# --------------------------------------------------------------------------

@pytest.mark.parametrize("word, count, expected", [
    ("five", 4, ["f", "i", "v", "e"]), ("five", 3, ["fi", "v", "e"]), ("office", 4, ["o", "ffi", "c", "e"]),
    ("flat", 3, ["fl", "a", "t"]), ("five", 2, None), ("fifi", 3, None), ("abc", 2, None)])
def test_align_word(word, count, expected):
    assert align_word(word, count) == expected


def test_claims_in_scripts_the_ocr_language_cannot_read_are_no_evidence():
    latin = frozenset({"Latin"})
    assert claim_vote("Б", "6", latin) is None
    assert claim_vote("Ж", "X", latin) is None
    assert claim_vote("Б", "Б", frozenset({"Latin", "Cyrillic"})) is True
    assert claim_vote("Б", "В", frozenset({"Cyrillic"})) is False
    assert claim_vote("é", "e", latin) is True and claim_vote("a", "b", latin) is False


def _glyph(char, x, top, font="F", shape=None, height=10.0):
    return Glyph(0, font, ord(char), "", shape or f"s:{char}", (x, 100.0), 6.0, (1.0, 0.0), height, True, int(x),
                 (x, 100.0 - top, x + 5, 100.0), False)


def _resolve(words, rises):
    """Glyphs for ``words`` with every look-alike drawn at ``rises[char]``; votes say ``I`` for each."""
    glyphs, table, x = [], GlyphTable(), 0.0
    shapes = {}
    for word in words:
        for ch in word:
            shape = shapes.setdefault((ch, rises.get(ch)), f"s{len(shapes)}")
            glyphs.append(_glyph(ch, x, rises.get(ch, 7.0), shape=shape))
            table.vote(shape, "I" if ch in "Il" else ch)
            x += 6.0
        x += 6.0
    job = mock.Mock(pages=[glyphs])
    decided = content_module._resolve_look_alikes([job], [{"F": "vote"}], table)[(0, 0)]
    return "".join(decided.get(i, table.resolve(g.shape)[0]) for i, g in enumerate(glyphs))


def test_word_initial_look_alikes_are_decided_by_height():
    rises = {"I": 7.0, "l": 7.6, "B": 7.0, "D": 7.0, "E": 7.0, "b": 7.6, "d": 7.6, "h": 7.6}
    assert _resolve(["les", "Item", "BED", "bdh"], rises) == "lesItemBEDbdh"


def test_look_alikes_drawn_alike_keep_the_vote():
    rises = {"I": 7.0, "l": 7.0, "B": 7.0, "b": 7.0}
    assert _resolve(["les", "Bb"], rises).startswith("Ies")


def test_font_text_confirmed_by_page_ocr():
    glyphs = [_glyph(c, 6.0 * k, 7.0) for k, c in enumerate("北京和上海")]
    for g in glyphs:
        g.char = {ord(c): c for c in "北京和上海"}[g.code]
    confirmed = content_module._confirmed_font_text(glyphs, content_module.PageText(["北京 和上 海"], "ocr", 0.9))
    assert (confirmed.lines, confirmed.method) == (["北京和上海"], "direct")
    rejected = content_module._confirmed_font_text(glyphs, content_module.PageText(["完全不同的"], "ocr", 0.9))
    assert rejected.method == "ocr"


def test_low_confidence_english_ocr_suggests_a_language(caplog):
    contents = [content_module.PrintJobContent("job.pcl", None, None, [_page(["Cbe ma"], "ocr", 0.55)])]
    with caplog.at_level(logging.WARNING, logger=content_module.__name__):
        content_module._warn_on_language(contents, OcrSettings())
        content_module._warn_on_language(contents, OcrSettings("rus"))
    assert len([r for r in caplog.records if "set ocr_language" in r.message]) == 1


# --------------------------------------------------------------------------
# 4. jobs
# --------------------------------------------------------------------------

@needs_pcl
@needs_ocr
def test_glyphs_positioned_one_by_one_keep_their_ink_boxes():
    page = read_contents([fixture("content_softfont_positioned.pcl")])[0].pages[0]
    assert page.lines == ["STATE TASTE TEST SEAT EAST"]


@needs_gs
@needs_ocr
def test_cyrillic_font_text_is_not_overruled_by_english_ocr():
    page = read_contents([fixture("content_type3_cyrillic.ps")])[0].pages[0]
    assert page.lines == ["ТАСТЕ ТЕСТ"]


@needs_gs
def test_invalid_language_fails_before_reading(tmp_path):
    with pytest.raises(AssertionError, match="'deu;rm' is not a valid OCR language"):
        read_contents([fixture("content_date_a.ps")], ocr_language="deu;rm")


@needs_gs
def test_text_layer_jobs_need_no_language_model(monkeypatch):
    monkeypatch.setattr(models, "ensure_models", mock.Mock(side_effect=AssertionError("must not be called")))
    page = read_contents([fixture("content_date_a.ps")], ocr_language="deu")[0].pages[0]
    assert "Date: 2026-11-28" in page.lines


def _image_only_pdf(path, lines, fontname="helv", fontsize=20):
    """A PDF whose page shows ``lines`` only as an image (no text layer)."""
    with pymupdf.open() as source:
        page = source.new_page(width=595, height=842)
        y = 100
        for line in lines:
            page.insert_text((60, y), line, fontname=fontname, fontsize=fontsize)
            y += fontsize * 2
        pixmap = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
    with pymupdf.open() as target:
        target.new_page(width=595, height=842).insert_image(pymupdf.Rect(0, 0, 595, 842), pixmap=pixmap)
        target.save(path)
    return str(path)


def _with_model(language):
    """Skip when the model is unavailable for reasons outside the test (no network locally)."""
    try:
        models.ensure_models(language)
    except models.OcrModelError as exc:
        if os.environ.get("CI") or "could not be downloaded" not in str(exc):
            raise
        pytest.skip(f"model {language} unavailable: {exc}")


@needs_ocr
def test_german_page_ocr(tmp_path):
    _with_model("deu")
    pdf = _image_only_pdf(tmp_path / "deu.pdf", ["Grüße aus München", "Größe 12, Stück für Stück"])
    page = read_contents([pdf], ocr_language="deu")[0].pages[0]
    assert page.method == "ocr"
    assert page.lines == ["Grüße aus München", "Größe 12, Stück für Stück"]


@needs_ocr
def test_chinese_page_ocr_has_no_spaces_between_characters(tmp_path):
    _with_model("chi_sim")
    expected = "北京和上海是中国的大城市"
    pdf = _image_only_pdf(tmp_path / "chi.pdf", [expected], fontname="china-s", fontsize=32)
    text = read_contents([pdf], ocr_language="chi_sim")[0].text().strip()
    assert " " not in text
    assert difflib.SequenceMatcher(None, expected, text).ratio() >= 0.8
