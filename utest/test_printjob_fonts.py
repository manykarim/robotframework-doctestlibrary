"""Unit tests for print-job fonts: identification of downloaded fonts, the font report and font feedback."""

import logging
import shutil
import struct
from pathlib import Path
from unittest import mock

import pymupdf
import pytest

import DocTest.PrintJobContent as content_module
import DocTest.PrintJobFonts as fonts_module
import DocTest.PrintJobTests as keywords
from DocTest.PrintJobContent import XlFont, convert_print_job, match_font, read_contents
from DocTest.PrintJobFonts import read_fonts
from DocTest.PrintJobParsing import find_ghostpcl, find_ghostscript, pclxl_resident_fonts

FIXTURES = Path(__file__).parent / "testdata" / "printjobs"
SAMPLES = Path(__file__).parent.parent / "testdata"
HAS_GS = find_ghostscript() is not None
HAS_PCL = find_ghostpcl() is not None
needs_gs = pytest.mark.skipif(not HAS_GS, reason="Ghostscript is not installed")
needs_pcl = pytest.mark.skipif(not HAS_PCL, reason="GhostPCL is not installed")


def fixture(name):
    return str(FIXTURES / name)


def sample(name):
    return str(SAMPLES / name)


@pytest.fixture(autouse=True)
def fresh_caches():
    content_module._conversions.clear()
    content_module._xl_matches.clear()
    content_module._candidate_cache.clear()
    yield
    content_module._conversions.clear()
    content_module._xl_matches.clear()
    content_module._candidate_cache.clear()


# --------------------------------------------------------------------------
# identification of downloaded PCL XL fonts
# --------------------------------------------------------------------------

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _truetype(path, characters, advances, units=2048, metrics=None, glyph_count=None):
    """A minimal TrueType file (cmap, head, hhea, hmtx, maxp): glyph k+1 draws characters[k]."""
    widths = [500] + list(advances)
    metrics = len(widths) if metrics is None else metrics
    head = bytearray(54)
    struct.pack_into(">IIIIHH", head, 0, 0x00010000, 0x00010000, 0, 0x5F0F3CF5, 0, units)
    hhea = bytearray(36)
    struct.pack_into(">I", hhea, 0, 0x00010000)
    struct.pack_into(">H", hhea, 34, metrics)
    hmtx = b"".join(struct.pack(">Hh", width, 0) for width in widths[:metrics]) + b"\0\0" * (len(widths) - metrics)
    maxp = struct.pack(">IH", 0x00005000, glyph_count or len(widths))
    codes = sorted((ord(ch), gid) for gid, ch in enumerate(characters, start=1))
    segments = codes + [(0xFFFF, 0)]
    count = len(segments)
    ends = b"".join(struct.pack(">H", cp) for cp, _ in segments)
    deltas = b"".join(struct.pack(">h", ((gid - cp + 0x8000) & 0xFFFF) - 0x8000 if cp != 0xFFFF else 1)
                      for cp, gid in segments)
    subtable = struct.pack(">HHHHHHH", 4, 16 + 8 * count, 0, 2 * count, 0, 0, 0) + ends + b"\0\0" + ends \
        + deltas + b"\0\0" * count
    cmap = struct.pack(">HHHHI", 0, 1, 3, 1, 12) + subtable
    tables = {b"cmap": cmap, b"head": bytes(head), b"hhea": bytes(hhea), b"hmtx": hmtx, b"maxp": maxp}
    offset = 12 + 16 * len(tables)
    directory, body = b"", b""
    for tag, data in sorted(tables.items()):
        directory += struct.pack(">4sIII", tag, 0, offset + len(body), len(data))
        body += data + b"\0" * (-len(data) % 4)
    Path(path).write_bytes(struct.pack(">IHHHH", 0x00010000, len(tables), 0, 0, 0) + directory + body)
    return str(path)


def _widths(characters):
    return [600 + 37 * (k % 11) + (ord(ch) % 7) * 13 for k, ch in enumerate(characters)]


def _download(characters, widths, text, per_em=1000, units=2048):
    """A downloaded font as a driver sends it: glyph ids of the original font, widths in ``per_em`` units."""
    font = XlFont("F0", True)
    for code, ch in enumerate(dict.fromkeys(c for c in text if c in characters), start=33):
        gid = characters.index(ch) + 1
        font.glyphs[code] = (gid, round(widths[gid - 1] * per_em / units))
    return font


def test_downloaded_font_is_identified_with_its_characters(tmp_path):
    widths = _widths(LETTERS)
    path = _truetype(tmp_path / "sans.ttf", LETTERS, widths)
    match = match_font(_download(LETTERS, widths, "Invoice Total 2026"), [path])
    assert match.identified and match.files == [path]
    assert "".join(match.chars[g] for g, _ in _download(LETTERS, widths, "InvoceTal206").glyphs.values()) \
        == "InvoceTal206"


def test_narrow_variant_is_not_an_identification(tmp_path):
    widths = _widths(LETTERS)
    narrow = _truetype(tmp_path / "narrow.ttf", LETTERS, [round(w * 0.82) for w in widths])
    match = match_font(_download(LETTERS, widths, "Invoice Total 2026"), [narrow])
    assert not match.identified and "no installed font matches" in match.reason


def test_monospace_and_short_downloads_give_reasons(tmp_path):
    path = _truetype(tmp_path / "mono.ttf", LETTERS, [1229] * len(LETTERS))
    mono = match_font(_download(LETTERS, [1229] * len(LETTERS), "Invoice Total 2026"), [path])
    assert not mono.identified and "monospace" in mono.reason
    few = match_font(_download(LETTERS, _widths(LETTERS), "Ab"), [path])
    assert not few.identified and "too few" in few.reason


def test_glyphs_equally_good_candidates_disagree_on_are_left_to_ocr(tmp_path):
    widths = _widths(LETTERS)
    first = _truetype(tmp_path / "a.ttf", LETTERS, widths)
    swapped = LETTERS.replace("x", "#")          # same widths, glyph of "x" maps to another character
    second = _truetype(tmp_path / "b.ttf", swapped, widths)
    font = _download(LETTERS, widths, "Invoice Total 2026 x")
    match = match_font(font, [first, second])
    assert match.identified and len(match.candidates) == 2
    x_glyph = LETTERS.index("x") + 1
    assert match.chars[x_glyph] is None
    assert match.chars[LETTERS.index("I") + 1] == "I"


def test_glyphs_beyond_the_width_table_use_its_last_width(tmp_path):
    widths = [1200] * len(LETTERS)
    widths[:11] = _widths(LETTERS[:11])          # glyphs 1-11 vary; glyph 12, the last in hmtx, and all after: 1200
    path = _truetype(tmp_path / "short.ttf", LETTERS, widths, metrics=13)
    face = content_module._read_candidate(path)[0]
    assert face.table[len(LETTERS)] == pytest.approx(1200 / 2048)
    match = match_font(_download(LETTERS, widths, "ABCDEFGHIJKLz9"), [path])
    assert match.identified and match.chars[LETTERS.index("z") + 1] == "z"


def test_zero_width_space_glyph_decodes(tmp_path):
    characters = LETTERS + " "
    widths = _widths(LETTERS) + [569]
    path = _truetype(tmp_path / "sans.ttf", characters, widths)
    font = _download(characters, widths, LETTERS[:40])
    space = characters.index(" ") + 1
    font.glyphs[max(font.glyphs) + 1] = (space, 0)        # drivers send spaces with zero width
    match = match_font(font, [path])
    assert match.chars[space] == " "


@pytest.mark.skipif(not content_module._font_files(content_module.platform_font_dirs()),
                    reason="no installed fonts")
def test_driver_sample_without_matching_fonts_is_unidentified(tmp_path):
    data = Path(sample("invoice_diff_format.pcl")).read_bytes()
    with mock.patch.object(content_module, "platform_font_dirs", return_value=[]):
        downloads = content_module.xl_downloads(data, [str(tmp_path)])
    assert [d.name for d in downloads] == ["F0", "F1"]
    assert all(not d.match.identified and "no installed font matches" in d.match.reason for d in downloads)


# --------------------------------------------------------------------------
# the font report
# --------------------------------------------------------------------------

@needs_gs
def test_postscript_font_named_but_missing_is_substituted():
    entries = {e.name: e for e in read_fonts(fixture("content_missing_font.ps"))}
    calibri = entries["Calibri"]
    if calibri.status == "available":      # the renderer found an installed Calibri
        pytest.skip("Calibri is installed for Ghostscript")
    assert (calibri.origin, calibri.status) == ("referenced", "substituted")
    assert "rendered with" in calibri.detail and "font_dirs" in calibri.hint


@needs_gs
def test_standard_postscript_fonts_are_available():
    entries = read_fonts(fixture("content_date_a.ps"))
    assert [(e.name, e.status) for e in entries] == [("Helvetica", "available")]


def test_windows_driver_fonts_are_named_by_their_original_name():
    data = (b"%!PS-Adobe-3.0\n/TT476t00 Type42DictBegin [<00010000>] def\n"
            b"AddFontInfoBegin\n/OrigFontName <417269616C> def\nAddFontInfoEnd\nType42DictEnd\n")
    assert fonts_module._postscript_formats(data) == {"Arial": "Type 42"}


def test_postscript_names_from_dsc_and_findfont():
    data = (b"%!PS-Adobe-3.0\n%%DocumentNeededResources: font Times-Roman\n%%+ font Futura-Bold\n%%EndComments\n"
            b"/Courier findfont 10 scalefont setfont\n/Helvetica 12 selectfont\n")
    assert fonts_module._postscript_names(data) == ["Times-Roman", "Futura-Bold", "Courier", "Helvetica"]


@needs_pcl
def test_pcl5_soft_fonts_and_typefaces():
    entries = read_fonts(sample("invoice.pcl"))
    assert {(e.origin, e.format, e.status) for e in entries} == {("downloaded", "bitmap", "available")}
    assert all(e.glyphs for e in entries)
    data = b"\x1bE\x1b(s1p12v0s0b16602T\x1b(s0p10h3b4099T Text\x0c\x1bE"
    names = [e.name for e in fonts_module._pcl5_fonts(data)]
    assert names == ["Arial", "Courier"]


@needs_pcl
def test_pclxl_resident_font_the_renderer_lacks_is_missing_and_named_in_errors():
    assert pclxl_resident_fonts(Path(fixture("content_pclxl_resident_futura.pcl")).read_bytes()) == ["Futura"]
    entries = read_fonts(fixture("content_pclxl_resident_futura.pcl"))
    assert [(e.name, e.origin, e.status) for e in entries] == [("Futura", "resident", "missing")]
    with pytest.raises(AssertionError, match="printer font\\(s\\) 'Futura'"):
        convert_print_job(fixture("content_pclxl_resident_futura.pcl"))


@needs_pcl
def test_pclxl_downloads_without_matching_fonts_are_unidentified(tmp_path):
    with mock.patch.object(content_module, "platform_font_dirs", return_value=[]):
        entries = read_fonts(sample("invoice_diff_format.pcl"), [str(tmp_path)])
    assert [(e.name, e.origin, e.format, e.status) for e in entries] == [
        ("F0", "downloaded", "TrueType", "unidentified"), ("F1", "downloaded", "TrueType", "unidentified")]
    assert "Microsoft core fonts" in entries[0].hint and "font_dirs" in entries[0].hint


def test_pdf_fonts():
    entries = read_fonts(fixture("content_pages.pdf"))
    assert [(e.name, e.origin, e.status) for e in entries] == [("Helvetica", "referenced", "substituted")]


# --------------------------------------------------------------------------
# font directories for rendering, warnings, keyword
# --------------------------------------------------------------------------

def _installed_truetype():
    for path in content_module._font_files(content_module.platform_font_dirs()):
        if path.lower().endswith(".ttf"):
            names = fonts_module._postscript_names_of(path)
            if names and any(n.isascii() and " " not in n for n in names):
                return path, next(n for n in sorted(names) if n.isascii() and " " not in n)
    return None, None


@needs_gs
def test_font_dirs_let_ghostscript_render_named_fonts(tmp_path):
    path, name = _installed_truetype()
    if not path:
        pytest.skip("no installed TrueType font")
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    shutil.copy(path, fonts / Path(path).name)
    real = next(n for n in _real_names(path) if n.casefold() == name)
    job = tmp_path / "named.ps"
    job.write_bytes(b"%!PS-Adobe-3.0\n%%Pages: 1\n%%EndComments\n%%Page: 1 1\n/" + real.encode()
                    + b" findfont 14 scalefont setfont 72 720 moveto (Invoice 214.68) show showpage\n%%EOF\n")
    with_dirs = convert_print_job(job, font_dirs=[str(fonts)])
    without = convert_print_job(job)
    assert with_dirs.pdf != without.pdf
    with pymupdf.open(with_dirs.pdf) as doc:
        assert any(real in (font[3] or "") for font in doc[0].get_fonts())
    entries = {e.name: e for e in read_fonts(job, [str(fonts)])}
    assert entries[real].status == "available"


def _real_names(path):
    data = Path(path).read_bytes()
    tables = content_module._sfnt_tables(data, 0)
    start = tables[b"name"][0]
    count, strings = struct.unpack_from(">HH", data, start + 2)
    for k in range(count):
        platform, _e, _l, name_id, length, at = struct.unpack_from(">HHHHHH", data, start + 6 + 12 * k)
        if name_id == 6:
            raw = data[start + strings + at:start + strings + at + length]
            yield raw.decode("utf-16-be") if platform in (0, 3) else raw.decode("latin-1")


@needs_gs
def test_text_keywords_warn_about_substituted_fonts(caplog):
    with caplog.at_level(logging.WARNING, logger=content_module.__name__):
        read_contents([fixture("content_missing_font.ps")])
    substituted = [r.message for r in caplog.records if "Calibri" in r.message]
    if not substituted and any("Loading Calibri" in line for line in
                               convert_print_job(fixture("content_missing_font.ps")).log.splitlines()):
        pytest.skip("Calibri is installed for Ghostscript")
    assert len(substituted) == 1 and "font_dirs" in substituted[0]


@needs_pcl
def test_text_keywords_warn_about_unidentified_fonts(caplog, tmp_path):
    with mock.patch.object(content_module, "platform_font_dirs", return_value=[]), \
            mock.patch.object(content_module, "_vote_page"), \
            caplog.at_level(logging.WARNING, logger=content_module.__name__):
        try:
            read_contents([sample("invoice_diff_format.pcl")], [str(tmp_path)])
        except AssertionError:
            pass      # without OCR votes the page cannot be decoded; the warnings come first
    warnings = [r.message for r in caplog.records if "could not be identified" in r.message]
    assert [w.split("'")[1] for w in warnings] == ["F0", "F1"]


@needs_gs
def test_get_print_job_fonts_keyword():
    fonts = keywords.get_print_job_fonts(fixture("content_date_a.ps"))
    assert fonts == [{"name": "Helvetica", "origin": "referenced", "format": "", "glyphs": None,
                      "status": "available", "detail": "standard PostScript font provided by the renderer",
                      "hint": ""}]
