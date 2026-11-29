"""Unit tests for print-job content: text extraction, comparison, ink, colour and PDF form."""

import logging
import os
import struct
import subprocess
import time
from pathlib import Path
from unittest import mock

import pymupdf
import pytest
from assertionengine import AssertionOperator

import DocTest.PrintJobContent as content_module
import DocTest.PrintJobParsing as parsing
import DocTest.PrintJobTests as keywords
from DocTest.PrintJobContent import (
    XL_EMBEDDED_DATA,
    GlyphTable,
    Renderer,
    claim_vote,
    compare_text,
    convert_print_job,
    font_claim_is_suspicious,
    font_match_pages,
    ink_coverage,
    job_membership,
    normalize_lines,
    read_contents,
    read_glyphs,
    read_pclxl_text,
    tesseract_available,
    warn_on_renderer_mismatch,
)
from DocTest.PrintJobParsing import find_ghostpcl, find_ghostscript, iter_pclxl, split_jobs

FIXTURES = Path(__file__).parent / "testdata" / "printjobs"
SAMPLES = Path(__file__).parent.parent / "testdata"

HAS_GS = find_ghostscript() is not None
HAS_PCL = find_ghostpcl() is not None
HAS_OCR = tesseract_available()
needs_gs = pytest.mark.skipif(not HAS_GS, reason="Ghostscript is not installed")
needs_pcl = pytest.mark.skipif(not HAS_PCL, reason="GhostPCL is not installed")
needs_ocr = pytest.mark.skipif(not HAS_OCR, reason="Tesseract is not installed")


def fixture(name):
    return str(FIXTURES / name)


def sample(name):
    return str(SAMPLES / name)


def text_of(path, **kwargs):
    return read_contents([path], **kwargs)[0]


@pytest.fixture(autouse=True)
def fresh_cache():
    content_module._conversions.clear()
    yield
    content_module._conversions.clear()


# --------------------------------------------------------------------------
# 2. conversion and renderer version
# --------------------------------------------------------------------------

def _completed(args, out=b"", err=b"", code=0):
    return subprocess.CompletedProcess(args, code, out, err)


def test_renderer_version_reads_ghostscript_version():
    parsing._RENDERER_VERSIONS.clear()
    with mock.patch.object(parsing.subprocess, "run", side_effect=lambda a, **k: _completed(a, b"10.08.0\n")):
        assert parsing.renderer_version("gs-fake") == "10.08.0"


def test_renderer_version_reads_ghostpcl_usage_text():
    parsing._RENDERER_VERSIONS.clear()

    def fake(args, **kwargs):
        if args[1] == "--version":
            return _completed(args, err=b"Unrecognized switch: --version\n", code=1)
        return _completed(args, b"Usage: gpcl6 [option* file]+...\nVersion: 9.56.1\nLanguages: PJL PCL PCLXL\n")

    with mock.patch.object(parsing.subprocess, "run", side_effect=fake):
        assert parsing.renderer_version("pcl-fake") == "9.56.1"


def test_renderer_version_never_fails():
    parsing._RENDERER_VERSIONS.clear()
    with mock.patch.object(parsing.subprocess, "run", side_effect=OSError("missing")):
        assert parsing.renderer_version("broken-fake") == "unknown"


@needs_pcl
def test_render_log_names_renderer_and_version(caplog):
    from DocTest.DocumentRepresentation import DocumentRepresentation

    with caplog.at_level(logging.INFO):
        DocumentRepresentation(fixture("pcl5_one_page.pcl"), dpi=50)
    version = parsing.renderer_version(find_ghostpcl())
    assert any("with GhostPCL " + version in r.getMessage() for r in caplog.records)


def test_run_specific_metadata_is_normalized(tmp_path):
    def pdf(stamp, uuid, file_id):
        return (b"%PDF-1.7\n1 0 obj\n<< /CreationDate (D:" + stamp + b"Z00'00') /ModDate (D:" + stamp
                + b"Z00'00') >>\nendobj\n2 0 obj\n<< /Length 120 >>\nstream\n<?xpacket begin='x'?>"
                b"<xmp:CreateDate>2026-11-28T20:19:55Z</xmp:CreateDate><xmpMM:DocumentID>uuid:" + uuid
                + b"</xmpMM:DocumentID><?xpacket end='w'?>\nendstream\nendobj\ntrailer\n<< /ID [<" + file_id
                + b"><" + file_id + b">] >>\n%%EOF\n")

    first, second = tmp_path / "a.pdf", tmp_path / "b.pdf"
    first.write_bytes(pdf(b"20261128201955", b"1b9a8c2e-0000-11ef-8a2b-0242ac120002", b"247448A98C6BE65E"))
    second.write_bytes(pdf(b"20261128201957", b"6f0e4d1a-0000-11ef-9c3d-0242ac120002", b"D49EE1E454CDD43B"))
    sizes = (first.stat().st_size, second.stat().st_size)
    for path in (first, second):
        content_module._normalize_metadata(path, ("job", "GhostPCL", "9.56.1", "a4"))
    assert first.read_bytes() == second.read_bytes()
    assert (first.stat().st_size, second.stat().st_size) == sizes
    assert b"2026" not in first.read_bytes()


@needs_pcl
def test_conversion_is_reproducible():
    first = Path(convert_print_job(sample("invoice.pcl")).pdf).read_bytes()
    content_module._conversions.clear()
    time.sleep(1.1)   # renderers that ignore -dOmitInfoDate would write another time
    second = convert_print_job(sample("invoice.pcl"))
    assert Path(second.pdf).read_bytes() == first
    assert second.page_count == 1


@needs_pcl
def test_conversion_of_empty_job_fails():
    with pytest.raises(AssertionError, match="no pages"):
        convert_print_job(fixture("empty.pcl"))


@needs_pcl
def test_conversion_is_cached():
    with mock.patch.object(content_module, "run_print_job_renderer",
                           wraps=content_module.run_print_job_renderer) as run:
        convert_print_job(fixture("pcl5_two_pages.pcl"))
        convert_print_job(fixture("pcl5_two_pages.pcl"))
    assert run.call_count == 1


def _pdf_with_producer(path, producer):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Page 1")
    doc.set_metadata({"producer": producer})
    doc.save(path)
    return str(path)


def test_warns_when_baseline_comes_from_another_renderer_version(tmp_path, caplog):
    pdf = _pdf_with_producer(tmp_path / "baseline.pdf", "GPL Ghostscript 9.56.1")
    job = tmp_path / "job.pcl"
    job.write_bytes(b"")
    with mock.patch.object(content_module, "renderer_for", return_value=Renderer("GhostPCL", "x", "10.08.0")), \
            caplog.at_level(logging.WARNING):
        message = warn_on_renderer_mismatch(pdf, str(job))
    assert message and "9.56.1" in message and "10.08.0" in message
    assert any("9.56.1" in r.getMessage() for r in caplog.records)


def test_no_warning_for_other_producers(tmp_path, caplog):
    pdf = _pdf_with_producer(tmp_path / "baseline.pdf", "Microsoft: Print To PDF")
    job = tmp_path / "job.pcl"
    job.write_bytes(b"")
    with mock.patch.object(content_module, "renderer_for", return_value=Renderer("GhostPCL", "x", "10.08.0")), \
            caplog.at_level(logging.WARNING):
        assert warn_on_renderer_mismatch(pdf, str(job)) is None
    assert not caplog.records


def test_compare_images_checks_renderer_versions():
    from DocTest.VisualTest import VisualTest

    with mock.patch("DocTest.VisualTest.warn_on_renderer_mismatch") as warn:
        VisualTest().compare_images(sample("invoice.pdf"), sample("invoice.pdf"))
    warn.assert_called_once()


# --------------------------------------------------------------------------
# 3. glyph model and lines
# --------------------------------------------------------------------------

def _shapes(path):
    with pymupdf.open(convert_print_job(path).pdf) as doc:
        glyphs = read_glyphs(doc, 0, {})
    return glyphs, {g.shape for g in glyphs if g.type3}


@needs_pcl
@needs_gs
def test_glyph_shapes_identify_drivers():
    invoice, shapes = _shapes(sample("invoice.pcl"))
    _, no_logo = _shapes(sample("invoice_no_logo.pcl"))
    _, postscript = _shapes(sample("invoice.ps"))
    assert shapes and shapes == no_logo
    assert not shapes & postscript
    assert all(g.box[3] - g.box[1] > 0 for g in invoice if not g.blank and g.box is not None)
    assert sum(g.box is not None for g in invoice if not g.blank) >= 0.9 * sum(not g.blank for g in invoice)


@needs_pcl
@needs_gs
@pytest.mark.parametrize("name, lines", [("pcl5_two_pages.pcl", (["Page one"], ["Page two"])),
                                         ("ps_09_two_pages.ps", (["Page 1"], ["Page 2"]))])
def test_resident_fonts_are_read_directly(name, lines):
    content = text_of(fixture(name))
    assert [p.lines for p in content.pages] == list(lines)
    assert {(p.method, p.confidence) for p in content.pages} == {("direct", 1.0)}


def test_codes_numbered_by_first_use_are_suspicious():
    def glyph(code, seq):
        return content_module.Glyph(0, "F", code, "x", "s", (0, 0), 1, (1, 0), 1, False, seq, None, False)

    assert font_claim_is_suspicious([glyph(c, i) for i, c in enumerate([1, 2, 3, 4, 5, 2, 6])])
    assert not font_claim_is_suspicious([glyph(ord(c), i) for i, c in enumerate("Invoice")])


def test_claim_votes_tolerate_accents_and_look_alikes():
    assert claim_vote("ü", "u") is True
    assert claim_vote("l", "I") is True
    assert claim_vote("A", "n") is False
    assert claim_vote("!", "n") is False
    assert claim_vote("€", "-") is None


# --------------------------------------------------------------------------
# 4. glyph table and voting
# --------------------------------------------------------------------------

@needs_pcl
@needs_ocr
def test_driver_soft_fonts_are_decoded_by_vote():
    page = text_of(sample("invoice.pcl")).pages[0]
    text = "\n".join(page.lines)
    assert {"Invoice #: 123", "Item Price", "Total: $385.00"} <= set(page.lines)
    assert page.method == "glyph_vote" and page.confidence >= 0.9
    assert '"#$%&' not in text


@needs_pcl
@needs_ocr
def test_shared_table_decodes_same_driver_identically():
    invoice, no_logo = read_contents([sample("invoice.pcl"), sample("invoice_no_logo.pcl")])
    assert invoice.pages[0].lines == no_logo.pages[0].lines


def test_glyph_table_majority():
    table = GlyphTable()
    for char in "llI":
        table.vote("s", char)
    assert table.resolve("s") == ("l", True)
    assert table.resolve("unknown") == ("�", False)
    assert table.settled("s")


@needs_gs
@needs_ocr
def test_honest_type3_names_are_confirmed():
    page = text_of(fixture("content_type3_names.ps")).pages[0]
    assert page.lines == ["STATE TASTE TEST SEAT EAST"]
    assert page.method == "direct"


@needs_pcl
@needs_ocr
def test_raster_page_is_read_by_page_ocr():
    page = text_of(fixture("content_raster.pcl")).pages[0]
    assert page.method == "ocr"
    assert page.lines == ["TASTE TEST"]


@needs_pcl
@needs_ocr
def test_upside_down_raster_page_is_read_in_its_orientation():
    page = text_of(sample("invoice_letterformat.pcl")).pages[0]
    text = "\n".join(page.lines)
    assert page.method == "ocr"
    assert "Invoice #: 123" in text and "Total: $385.00" in text


@needs_pcl
def test_missing_ocr_fails_only_for_pages_that_need_it():
    def missing(*args, **kwargs):
        raise content_module.pytesseract.TesseractNotFoundError()

    with mock.patch.object(content_module.pytesseract, "image_to_boxes", missing), \
            mock.patch.object(content_module.pytesseract, "image_to_data", missing):
        with pytest.raises(AssertionError, match=r"Page 1 of .*invoice\.pcl.*Tesseract"):
            read_contents([sample("invoice.pcl")])
        assert text_of(fixture("pcl5_two_pages.pcl")).pages[0].lines == ["Page one"]


# --------------------------------------------------------------------------
# 5. PCL XL font matching
# --------------------------------------------------------------------------

def _xl_section(path):
    return next(s for s in split_jobs(Path(path).read_bytes()) if s.language == "PCLXL").data


def test_embedded_data_is_opt_in():
    data = _xl_section(sample("invoice_diff_format.pcl"))
    plain = list(iter_pclxl(data))
    with_data = list(iter_pclxl(data, with_data=True))
    assert [op for op, _ in with_data if op != XL_EMBEDDED_DATA] == [op for op, _ in plain]
    assert any(op == XL_EMBEDDED_DATA for op, _ in with_data)


def test_downloaded_truetype_characters_are_read():
    fonts, pages = read_pclxl_text(_xl_section(sample("invoice_diff_format.pcl")))
    assert len(pages) == 1
    downloaded = {name: f for name, f in fonts.items() if f.glyphs}
    assert downloaded and all(f.truetype for f in downloaded.values())
    assert all(advance is not None for f in downloaded.values() for _gid, advance in f.glyphs.values())


ARIAL = [p for p in content_module._font_files(content_module.platform_font_dirs())
         if Path(p).name.lower() in ("arial.ttf", "arialn.ttf")]


@pytest.mark.skipif(not ARIAL, reason="Arial is not installed")
def test_driver_truetype_fonts_match_installed_arial():
    pages = font_match_pages(Path(sample("invoice_diff_format.pcl")).read_bytes(), [])
    assert pages[0].method == "font_match"
    assert "Invoice #: 123" in pages[0].lines
    assert "Payment Method Check #" in pages[0].lines


def _synthetic_truetype(path, characters):
    """A minimal TrueType file (head, hhea, hmtx, cmap): glyph k+1 is characters[k], with varied widths."""
    units = 2048
    advances = [500] + [600 + 37 * (k % 11) + (ord(ch) % 7) * 13 for k, ch in enumerate(characters)]
    head = bytearray(54)
    struct.pack_into(">IIIIHH", head, 0, 0x00010000, 0x00010000, 0, 0x5F0F3CF5, 0, units)
    hhea = bytearray(36)
    struct.pack_into(">I", hhea, 0, 0x00010000)
    struct.pack_into(">H", hhea, 34, len(advances))
    hmtx = b"".join(struct.pack(">Hh", advance, 0) for advance in advances)
    codes = sorted((ord(ch), gid) for gid, ch in enumerate(characters, start=1))
    segments = codes + [(0xFFFF, 0)]
    count = len(segments)
    ends = b"".join(struct.pack(">H", cp) for cp, _ in segments)
    starts = b"".join(struct.pack(">H", cp) for cp, _ in segments)
    deltas = b"".join(struct.pack(">h", ((gid - cp + 0x8000) & 0xFFFF) - 0x8000 if cp != 0xFFFF else 1)
                      for cp, gid in segments)
    subtable = struct.pack(">HHHHHHH", 4, 16 + 8 * count, 0, 2 * count, 0, 0, 0) + ends + b"\0\0" + starts \
        + deltas + b"\0\0" * count
    cmap = struct.pack(">HHHHI", 0, 1, 3, 1, 12) + subtable
    tables = {b"cmap": cmap, b"head": bytes(head), b"hhea": bytes(hhea), b"hmtx": hmtx}
    offset = 12 + 16 * len(tables)
    directory, body = b"", b""
    for tag, data in sorted(tables.items()):
        directory += struct.pack(">4sIII", tag, 0, offset + len(body), len(data))
        body += data + b"\0" * (-len(data) % 4)
    Path(path).write_bytes(struct.pack(">IHHHH", 0x00010000, len(tables), 0, 0, 0) + directory + body)
    faces = content_module._read_candidate(str(path))
    assert faces and all(ch in faces[0].chars.values() for ch in characters)
    return faces[0]


def _xl(tag, fmt, value):
    return bytes([tag]) + struct.pack("<" + fmt, value)


def _xl_array(values, kind=0xC8, fmt="B"):
    return bytes([kind, 0xC1]) + struct.pack("<H", len(values)) + struct.pack(f"<{len(values)}{fmt}", *values)


def _attr(attribute):
    return bytes([0xF8, attribute])


def _synthetic_pclxl(face, text):
    """A one-page PCL XL job that downloads the glyphs of ``text`` from ``face`` as TrueType class-1 characters."""
    gid_of = {ch: gid for gid, ch in face.chars.items()}
    name = list(b"TESTFONT")
    out = bytearray(b") HP-PCL XL;2;0\n")
    out += _xl_array(name) + _attr(0xA8) + _xl(0xC0, "B", 0) + _attr(0xA9) + bytes([0x4F])          # BeginFontHeader
    header = bytes([0, 0, 2, 0x0E, 1, 0, 0, len(text)])                                                   # TrueType
    out += _xl(0xC1, "H", len(header)) + _attr(0xA7) + bytes([0x50]) + b"\xfa" + struct.pack("<I", len(header))
    out += header + bytes([0x51])                                                                          # EndFontHeader
    out += _xl_array(name) + _attr(0xA8) + bytes([0x52])                                                   # BeginChar
    for code, ch in enumerate(dict.fromkeys(text), start=32):
        gid = gid_of[ch]
        advance = round(face.advances.get(gid, 0.5) * 2048)
        char = bytes([1, 1]) + struct.pack(">HhHH", 6, 0, advance, gid)
        out += _xl(0xC1, "H", code) + _attr(0xA2) + _xl(0xC1, "H", len(char)) + _attr(0xA3) + bytes([0x53])
        out += b"\xfa" + struct.pack("<I", len(char)) + char
    out += bytes([0x54])                                                                                   # EndChar
    out += _xl(0xC0, "B", 0) + _attr(0x28) + _xl(0xC0, "B", 2) + _attr(0x25) + bytes([0x43])              # BeginPage
    out += _xl_array(name) + _attr(0xA8) + _xl(0xC5, "f", 48.0) + _attr(0xA6) + _xl(0xC1, "H", 590) + _attr(0xAA)
    out += bytes([0x6F])                                                                                   # SetFont
    codes = {ch: code for code, ch in enumerate(dict.fromkeys(text), start=32)}
    out += bytes([0xD1]) + struct.pack("<HH", 300, 300) + _attr(0x4C) + bytes([0x6B])                    # SetCursor
    spacing = [round(face.advances.get(gid_of[ch], 0.5) * 48) for ch in text]
    out += _xl_array([codes[ch] for ch in text]) + _attr(0xAB)
    out += _xl_array(spacing, 0xC9, "H") + _attr(0xAF) + bytes([0xA8])                                   # Text
    out += bytes([0x44])                                                                                   # EndPage
    return b"\x1b%-12345X@PJL ENTER LANGUAGE=PCLXL\r\n" + bytes(out) + b"\x1b%-12345X"


def test_synthetic_pclxl_font_matches_through_font_dirs(tmp_path):
    face = _synthetic_truetype(tmp_path / "synthetic.ttf", "HeloWrd123 ")
    data = _synthetic_pclxl(face, "Hello World 123")
    with mock.patch.object(content_module, "platform_font_dirs", return_value=[]):
        pages = font_match_pages(data, [str(tmp_path)])
        assert pages[0].method == "font_match"
        assert pages[0].lines == ["Hello World 123"]
        assert font_match_pages(data, [str(tmp_path / "empty")]) == {}


@pytest.mark.skipif(not (ARIAL and HAS_PCL and HAS_OCR), reason="needs Arial, GhostPCL and Tesseract")
def test_unmatched_pclxl_fonts_fall_back_to_glyph_vote(tmp_path):
    with mock.patch.object(content_module, "platform_font_dirs", return_value=[]):
        page = text_of(sample("invoice_diff_format.pcl"), font_dirs=[str(tmp_path)]).pages[0]
    assert page.method == "glyph_vote"
    page = text_of(sample("invoice_diff_format.pcl")).pages[0]
    assert page.method == "font_match" and any("Invoice" in line for line in page.lines)


# --------------------------------------------------------------------------
# 6. content model, ink and colour
# --------------------------------------------------------------------------

@needs_pcl
@needs_ocr
def test_pages_belong_to_their_jobs():
    content = read_contents([fixture("content_two_jobs.pcl")], fingerprints=True)[0]
    assert [p.job for p in content.pages] == [0, 1]
    assert all(p.image_fingerprint and len(p.image_fingerprint) == 64 for p in content.pages)
    assert content.as_dict()["pages"][1]["job"] == 1


def test_unassignable_pages_have_no_job(caplog):
    with caplog.at_level(logging.WARNING):
        assert job_membership(Path(fixture("content_two_jobs.pcl")), 3) == [None, None, None]
    assert any("could not be assigned" in r.getMessage() for r in caplog.records)


@needs_pcl
def test_identical_jobs_have_identical_fingerprints():
    first = read_contents([fixture("pcl5_two_pages.pcl")], fingerprints=True)[0]
    second = read_contents([fixture("pcl5_two_pages.pcl")], fingerprints=True)[0]
    assert [(p.text_fingerprint, p.image_fingerprint) for p in first.pages] == \
        [(p.text_fingerprint, p.image_fingerprint) for p in second.pages]
    assert first.pages[0].text_fingerprint != first.pages[1].text_fingerprint


@needs_pcl
def test_ink_coverage_sees_the_removed_logo():
    with_logo = ink_coverage(convert_print_job(sample("invoice.pcl")))
    without = ink_coverage(convert_print_job(sample("invoice_no_logo.pcl")))
    assert len(with_logo) == len(without) == 1
    assert with_logo[0]["c"] - without[0]["c"] > 0.001
    if parsing.renderer_version(find_ghostpcl()) == "10.08.0":
        assert with_logo[0]["c"] == pytest.approx(0.0594, abs=0.001)
        assert without[0]["c"] == pytest.approx(0.0569, abs=0.001)


@needs_pcl
@needs_gs
def test_colour_pages_are_found():
    assert content_module.coloured_pages(sample("invoice.pcl")) == []
    assert content_module.coloured_pages(fixture("content_red_page2.ps")) == [2]
    assert content_module.coloured_pages(fixture("content_red_page2.ps"), page=1) == []


# --------------------------------------------------------------------------
# 7. text comparison
# --------------------------------------------------------------------------

def test_normalization():
    import re

    assert normalize_lines(["  Total:   12.00 ", "", "Date: 1", "TOTAL"], [re.compile("Date")], False) == \
        ["total: 12.00", "total"]


def _compare(reference, candidate, **kwargs):
    ref, cand = read_contents([reference, candidate])
    return compare_text(ref, cand, **kwargs)


@needs_gs
def test_volatile_lines_can_be_ignored():
    assert _compare(fixture("content_date_a.ps"), fixture("content_date_b.ps"), ignore_patterns=["Date: .*"]) == []
    report = _compare(fixture("content_date_a.ps"), fixture("content_date_b.ps"))
    assert "page 1: - Date: 2026-11-28" in report and "page 1: + Date: 2026-11-29" in report


@needs_gs
def test_changed_total_is_reported_as_lines():
    report = _compare(fixture("content_total_a.ps"), fixture("content_total_b.ps"))
    assert "page 2: - Total: 12.00" in report and "page 2: + Total: 13.00" in report
    assert not any(line.startswith("page 1") for line in report)


@needs_gs
def test_similarity_threshold():
    assert _compare(fixture("content_near_a.ps"), fixture("content_near_b.ps"), similarity=0.99) == []
    report = _compare(fixture("content_near_a.ps"), fixture("content_near_b.ps"))
    assert any("similarity 0.99" in line for line in report)


@needs_gs
def test_page_count_difference():
    report = _compare(fixture("ps_01_minimal_dsc.ps"), fixture("ps_09_two_pages.ps"))
    assert "page count 1 → 2" in report and "page 2: only in the candidate" in report


@needs_pcl
@needs_ocr
def test_same_driver_image_only_change_passes():
    assert _compare(sample("invoice.pcl"), sample("invoice_no_logo.pcl")) == []


@needs_pcl
@needs_ocr
def test_same_driver_one_character_change_is_one_line():
    report = _compare(sample("invoice.pcl"), fixture("content_invoice_one_char.pcl"))
    removed = [line for line in report if line.startswith("page 1: - ")]
    added = [line for line in report if line.startswith("page 1: + ")]
    assert len(removed) == len(added) == 1
    assert "Invoice" in removed[0]


@needs_gs
def test_print_job_against_pdf():
    assert _compare(fixture("ps_09_two_pages.ps"), fixture("content_pages.pdf")) == []


# --------------------------------------------------------------------------
# 8. keywords
# --------------------------------------------------------------------------

@needs_gs
def test_get_print_job_text_keyword():
    assert keywords.get_print_job_text(fixture("ps_09_two_pages.ps")) == "Page 1\fPage 2"
    assert keywords.get_print_job_text(fixture("ps_09_two_pages.ps"), page=2) == "Page 2"
    contains = AssertionOperator["contains"]
    keywords.get_print_job_text(fixture("ps_09_two_pages.ps"), 1, contains, "Page 1")
    with pytest.raises(AssertionError):
        keywords.get_print_job_text(fixture("ps_09_two_pages.ps"), 1, contains, "Page 2")


@needs_gs
def test_print_job_should_contain_text_keyword():
    keywords.print_job_should_contain_text(fixture("content_total_a.ps"), "Invoice 1001", "Total: 12.00")
    keywords.print_job_should_contain_text(fixture("content_total_a.ps"), r"Total: \d+\.\d\d", page=2, regex=True)
    with pytest.raises(AssertionError, match="Credit note"):
        keywords.print_job_should_contain_text(fixture("content_total_a.ps"), "Total", "Credit note")
    with pytest.raises(AssertionError, match="Total: 12.00"):
        keywords.print_job_should_contain_text(fixture("content_total_a.ps"), "Total: 12.00", page=1)


@needs_gs
def test_compare_print_job_text_keyword():
    keywords.compare_print_job_text(fixture("content_date_a.ps"), fixture("content_date_b.ps"),
                                    ignore_patterns="Date: .*")
    with pytest.raises(AssertionError, match="page 2: \\+ Total: 13.00"):
        keywords.compare_print_job_text(fixture("content_total_a.ps"), fixture("content_total_b.ps"))
    keywords.compare_print_job_text(fixture("content_total_a.ps"), fixture("content_total_b.ps"), similarity=0.9)


@needs_pcl
def test_get_print_job_content_keyword():
    content = keywords.get_print_job_content(fixture("pcl5_two_pages.pcl"))
    assert content["page_count"] == 2 and content["renderer"] == "GhostPCL"
    assert content["pages"][0]["lines"] == ["Page one"] and content["pages"][0]["ink"]["k"] > 0


@needs_pcl
def test_convert_print_job_to_pdf_keyword(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = keywords.convert_print_job_to_pdf(sample("invoice.pcl"))
    assert Path(path) == tmp_path / "invoice.pdf"
    with pymupdf.open(path) as doc:
        assert doc.page_count == 1
    explicit = keywords.convert_print_job_to_pdf(sample("invoice.pcl"), str(tmp_path / "out" / "x.pdf"))
    assert Path(explicit).read_bytes() == Path(path).read_bytes()


@needs_pcl
def test_ink_and_colour_keywords():
    keywords.compare_print_job_ink_coverage(sample("invoice.pcl"), sample("invoice.pcl"))
    with pytest.raises(AssertionError, match="page 1: C"):
        keywords.compare_print_job_ink_coverage(sample("invoice.pcl"), sample("invoice_no_logo.pcl"), tolerance=0.001)
    keywords.print_job_should_be_monochrome(sample("invoice.pcl"))


@needs_gs
def test_monochrome_keyword_names_coloured_pages():
    with pytest.raises(AssertionError, match="page\\(s\\) 2"):
        keywords.print_job_should_be_monochrome(fixture("content_red_page2.ps"))
    keywords.print_job_should_be_monochrome(fixture("content_red_page2.ps"), page=1)


def test_keyword_list_arguments_accept_one_string():
    assert keywords._string_list("Date: 1, 2") == ["Date: 1, 2"]
    assert keywords._string_list(["a", "b"]) == ["a", "b"]
    assert keywords._string_list(None) == []
    assert os.path.basename(keywords._local(fixture("empty.pcl"))) == "empty.pcl"
