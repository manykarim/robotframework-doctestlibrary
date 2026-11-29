"""Regenerate the print-job fixtures in this directory.

The fixtures are small, synthetic and free of personal data. They cover the
false-pass cases of the print-job keywords (see the OpenSpec change
``fix-print-job-false-passes``). Run from the repository root:

    python utest/testdata/printjobs/make_fixtures.py
"""

import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
E = b"\x1b"
UEL = E + b"%-12345X"


def pcl5(*pages, setup=b"&l26a0O"):
    """A PCL 5 job: reset, page setup, one form-feed terminated text per page."""
    body = E + b"E" + E + setup
    for page in pages:
        body += page + b"\x0c"
    return body + E + b"E"


def ps(pages=1, header=b"", setup=b"", page_setup=b"", trailer=b"", first=b"%!PS-Adobe-3.0"):
    lines = [first, b"%%Title: invoice", b"%%Creator: fixture generator",
             b"%%Pages: " + str(pages).encode(), b"%%BoundingBox: 0 0 595 842"]
    out = b"\n".join(lines) + b"\n" + header + b"%%EndComments\n%%BeginProlog\n/x {} def\n%%EndProlog\n"
    out += setup
    for n in range(1, pages + 1):
        out += b"%%Page: " + b"%d %d" % (n, n) + b"\n" + page_setup
        out += b"/Helvetica findfont 12 scalefont setfont 72 720 moveto (Page %d) show showpage\n" % n
    return out + b"%%Trailer\n" + trailer + b"%%EOF\n"


def feature(key, option, code=b"% feature code"):
    return b"%%BeginFeature: *" + key + b" " + option + b"\n" + code + b"\n%%EndFeature\n"


def ps_text(*pages, extra=None, font=b"Helvetica"):
    """A PostScript job showing lines of text in a named font; ``extra`` maps page numbers to extra code."""
    out = [b"%!PS-Adobe-3.0", b"%%Pages: " + str(len(pages)).encode(), b"%%EndComments"]
    for number, lines in enumerate(pages, start=1):
        out += [b"%%Page: " + b"%d %d" % (number, number), b"/" + font + b" findfont 12 scalefont setfont"]
        y = 760
        for line in lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("latin-1")
            out.append(b"72 %d moveto (" % y + escaped + b") show")
            y -= 18
        if extra and number in extra:
            out.append(extra[number])
        out.append(b"showpage")
    return b"\n".join(out + [b"%%EOF", b""])


# 5x7 block letters, drawn as PCL raster graphics or as a PostScript Type3 font
BLOCK_LETTERS = {
    "A": ["..#..", ".#.#.", "#...#", "#...#", "#####", "#...#", "#...#"],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
}


def pcl_raster_text(word, scale=16):
    """A PCL 5 page that prints ``word`` only as raster graphics (no text layer)."""
    body = E + b"E" + E + b"&l26A" + E + b"*t300R" + E + b"*p300x400Y" + E + b"*r1A"
    for r in range(7):
        bits = []
        for ch in word:
            bits += [c == "#" for c in BLOCK_LETTERS.get(ch, ["....."] * 7)[r]] + [False]
        line = [b for b in bits for _ in range(scale)]
        row = bytes(sum(1 << (7 - k) for k in range(8) if i + k < len(line) and line[i + k])
                    for i in range(0, len(line), 8))
        body += (E + b"*b%dW" % len(row) + row) * scale
    return body + E + b"*rB" + b"\x0c" + E + b"E"


def ps_type3_text(text, names=None):
    """A PostScript job showing ``text`` with a Type3 bitmap font of block letters.

    ``names`` maps letters to the glyph names the font gives them; by default
    each glyph is named after its letter (honest names).
    """
    names = names or {letter: letter for letter in BLOCK_LETTERS}
    glyphs = " ".join(
        f"/{names[letter]} <{''.join(f'{sum(1 << (7 - k) for k, c in enumerate(row) if c == chr(35)):02X}' for row in rows)}> def"
        for letter, rows in sorted(BLOCK_LETTERS.items()))
    encoding = " ".join(f"Encoding {ord(letter)} /{names[letter]} put" for letter in sorted(BLOCK_LETTERS))
    return ("%!PS-Adobe-3.0\n%%Pages: 1\n%%EndComments\n"
            "/BlockFont 10 dict begin /FontType 3 def /FontMatrix [0.1 0 0 0.1 0 0] def /FontBBox [0 0 5 7] def\n"
            "/Encoding 256 array def 0 1 255 { Encoding exch /.notdef put } for\n"
            f"Encoding 32 /space put {encoding}\n"
            f"/Glyphs 8 dict def Glyphs begin {glyphs} end\n"
            "/BuildGlyph { exch begin dup /space eq { pop 6 0 setcharwidth } "
            "{ 6 0 0 0 5 7 setcachedevice Glyphs exch get 5 7 true [1 0 0 -1 0 7] 5 -1 roll imagemask } "
            "ifelse end } bind def\n"
            "/BuildChar { 1 index /Encoding get exch get 1 index /BuildGlyph get exec } bind def\n"
            "currentdict end /BlockFont exch definefont pop\n"
            f"%%Page: 1 1\n/BlockFont findfont 40 scalefont setfont 72 700 moveto ({text}) show showpage\n"
            "%%EOF\n").encode("ascii")


def pcl5_softfont_text(text, scale=10):
    """A PCL 5 page printing ``text`` with a bitmap soft font of block letters.

    Like Windows drivers, the font numbers its characters in order of first
    use and every glyph is positioned on its own.
    """
    codes = {}
    for ch in text:
        if ch != " " and ch not in codes:
            codes[ch] = 33 + len(codes)
    width, height, advance = 5 * scale, 7 * scale, 6 * scale
    header = bytearray(64)
    struct.pack_into(">HBB", header, 0, 64, 0, 2)                 # size, format 0 (bitmap), 8-bit font
    struct.pack_into(">HHH", header, 6, height, advance, height)  # baseline, cell width, cell height
    header[13] = 1                                                # proportional
    struct.pack_into(">HH", header, 16, 4 * advance, 4 * height)  # pitch, height (quarter dots)
    header[48:64] = b"Block letters   "
    body = E + b"E" + E + b"&l26A" + E + b"*c1D" + E + b")s64W" + bytes(header)
    for ch, code in codes.items():
        rows = []
        for row in BLOCK_LETTERS[ch]:
            bits = [c == "#" for c in row for _ in range(scale)]
            packed = bytes(sum(1 << (7 - k) for k in range(8) if i + k < len(bits) and bits[i + k])
                           for i in range(0, len(bits), 8))
            rows += [packed] * scale
        descriptor = struct.pack(">BBBBBBhhHHh", 4, 0, 14, 1, 0, 0, 0, height, width, height, 4 * advance)
        data = b"".join(rows)
        body += E + b"*c%dE" % code + E + b"(s%dW" % (len(descriptor) + len(data)) + descriptor + data
    body += E + b"(1X"
    x = 300
    for ch in text:
        if ch != " ":
            body += E + b"*p%dx600Y" % x + bytes([codes[ch]])
        x += advance
    return body + b"\x0c" + E + b"E"


def pclxl_resident_font_job(font_name, text):
    """A one-page PCL XL job that selects a printer-resident font by name and prints ``text`` with it."""
    def attr(attribute):
        return bytes([0xF8, attribute])

    def ubyte_array(values):
        return bytes([0xC8, 0xC1]) + struct.pack("<H", len(values)) + bytes(values)

    session = b"\xc0\x00\xf8\x86" b"\xd1\x58\x02\x58\x02\xf8\x89" b"\xc0\x00\xf8\x8f" b"\x41"
    page = b"\xc0\x00" + attr(0x28) + b"\xc0\x02" + attr(0x25) + b"\x43"
    set_font = (ubyte_array(font_name.ljust(16).encode("latin-1")) + attr(0xA8) + b"\xc5" + struct.pack("<f", 40.0)
                + attr(0xA6) + b"\xc1" + struct.pack("<H", 629) + attr(0xAA) + b"\x6f")
    cursor = b"\xd1" + struct.pack("<HH", 600, 1200) + attr(0x4C) + b"\x6b"
    show = ubyte_array(text.encode("latin-1")) + attr(0xAB) + b"\xa8"
    return (UEL + b"@PJL ENTER LANGUAGE=PCLXL\r\n" + b") HP-PCL XL;2;0\n" + session + page + set_font + cursor + show
            + b"\x44" + b"\x42" + UEL)


def pdf_text(*pages):
    """A minimal PDF showing one line of Helvetica text per page."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", None]
    kids = []
    for text in pages:
        stream = b"BT /F1 12 Tf 72 760 Td (" + text.encode("latin-1") + b") Tj ET"
        page_id, content_id = len(objects) + 1, len(objects) + 2
        objects.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents %d 0 R "
                       b"/Resources << /Font << /F1 %d 0 R >> >> >>" % (content_id, 2 * len(pages) + 3))
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        kids.append(b"%d 0 R" % page_id)
    objects[1] = b"<< /Type /Pages /Kids [" + b" ".join(kids) + b"] /Count %d >>" % len(pages)
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)


OUT = HERE


def write(name, data):
    (OUT / name).write_bytes(data)


def main(out_dir=HERE):
    global OUT
    OUT = Path(out_dir)
    # --- PCL 5 -------------------------------------------------------------
    write("pcl5_one_page.pcl", pcl5(b"Page one"))
    write("pcl5_two_pages.pcl", pcl5(b"Page one", b"Page two"))
    # bitmap soft-font character whose data contains form-feed bytes,
    # then landscape on page 2
    glyph = bytes([4, 0, 14, 1, 0, 0, 0, 0, 0, 8, 0, 8, 0, 8]) + bytes(
        [0x0C, 0x3C, 0x0C, 0x0C, 0x7E, 0x0C, 0x0C, 0x00])
    softfont = (E + b"E" + E + b"&l26a0O" + E + b"*c1D" + E + b"*c65E"
                + E + b"(s%dW" % len(glyph) + glyph
                + b"Page one\x0c" + E + b"&l1O" + b"Page two\x0c" + E + b"E")
    write("pcl5_softfont_ff.pcl", softfont)
    write("pcl5_tray7.pcl", pcl5(b"Page one", setup=b"&l26a7h0O"))
    write("pcl5_no_pagesize.pcl", E + b"E" + b"Hello, no page size set\x0c" + E + b"E")
    write("pcl5_letter.pcl", pcl5(b"Letter page", setup=b"&l2a0O"))
    write("pcl5_no_formfeed.pcl", E + b"E" + E + b"&l26A" + b"Text without trailing form feed" + E + b"E")
    write("empty.pcl", b"")

    # --- PCL XL -------------------------------------------------------------
    xl = (REPO_ROOT / "testdata" / "invoice_diff_format.pcl").read_bytes()
    header_end = xl.index(b"\n", xl.index(b") HP-PCL XL")) + 1
    write("pclxl_scrambled.pcl", xl[:header_end] + bytes(b ^ 0x5A for b in xl[header_end:]))
    # BeginPage MediaSize A4 (enum 2) -> Letter (enum 0)
    media_a4 = b"\xc0\x02\xf8\x25"
    assert xl.count(media_a4) == 1, "fixture source changed"
    write("pclxl_letter.pcl", xl.replace(media_a4, b"\xc0\x00\xf8\x25"))

    # --- PostScript shape variants -------------------------------------------
    write("ps_01_minimal_dsc.ps", ps())
    write("ps_02_setup_features.ps", ps(setup=b"%%BeginSetup\n" + feature(b"PageSize", b"A4")
                                         + feature(b"Duplex", b"DuplexNoTumble") + b"%%EndSetup\n"))
    write("ps_03_pagesetup_feature.ps", ps(page_setup=b"%%BeginPageSetup\n"
                                            + feature(b"InputSlot", b"Tray2") + b"%%EndPageSetup\n"))
    write("ps_04_no_prolog.ps", b"%!PS-Adobe-3.0\n%%Pages: 1\n%%EndComments\n%%Page: 1 1\n"
          b"/Helvetica findfont 12 scalefont setfont 72 720 moveto (Page 1) show showpage\n%%Trailer\n%%EOF\n")
    write("ps_05_crlf.ps", ps().replace(b"\n", b"\r\n"))
    write("ps_05b_cr.ps", ps().replace(b"\n", b"\r"))
    write("ps_06_pjl_wrapped.ps", UEL + b"@PJL JOB NAME=\"invoice\"\r\n@PJL SET DUPLEX=ON\r\n"
          b"@PJL SET COPIES=2\r\n@PJL ENTER LANGUAGE=POSTSCRIPT\r\n" + ps()
          + UEL + b"@PJL EOJ\r\n" + UEL)
    write("ps_07_no_dsc_two_pages.ps", b"%!PS\n" + b"".join(
        b"/Helvetica findfont 12 scalefont setfont 72 720 moveto (Page %d) show showpage\n" % n
        for n in (1, 2)))
    write("ps_08_pages_atend.ps", ps(header=b"").replace(b"%%Pages: 1", b"%%Pages: (atend)")
          .replace(b"%%Trailer\n", b"%%Trailer\n%%Pages: 1\n"))
    write("ps_09_two_pages.ps", ps(pages=2))
    write("ps_10_epsf.ps", ps(first=b"%!PS-Adobe-3.0 EPSF-3.0"))
    write("ps_11_ps_adobe_2.ps", ps(first=b"%!PS-Adobe-2.0"))
    write("ps_12_no_final_newline.ps", ps().rstrip(b"\n"))
    nested = (b"%%BeginDocument: logo.eps\n%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\n"
              b"%%Pages: 1\n%%EndComments\n%%Page: 1 1\n0 0 moveto 10 10 lineto stroke\n%%EOF\n"
              b"%%EndDocument\n")
    write("ps_13_nested_document.ps", ps(page_setup=nested))
    binary = b"%%BeginBinary: 12\n%%Page: 9 9\x0c\x00\n%%EndBinary\n"
    write("ps_14_binary_data.ps", ps(page_setup=binary))

    # --- PostScript comparison pairs ------------------------------------------
    write("ps_a4.ps", ps())
    write("ps_letter.ps", ps().replace(b"%%BoundingBox: 0 0 595 842", b"%%BoundingBox: 0 0 612 792"))
    write("ps_duplex_notumble.ps", ps(setup=b"%%BeginSetup\n" + feature(b"Duplex", b"DuplexNoTumble") + b"%%EndSetup\n"))
    write("ps_duplex_tumble.ps", ps(setup=b"%%BeginSetup\n" + feature(b"Duplex", b"DuplexTumble") + b"%%EndSetup\n"))
    def run(job, user):
        return (UEL + b'@PJL JOB NAME="' + job + b'"\r\n@PJL SET USERNAME="' + user + b'"\r\n'
                b'@PJL SET JOBNAME="' + job + b'"\r\n@PJL SET DUPLEX=ON\r\n@PJL ENTER LANGUAGE=POSTSCRIPT\r\n')
    write("ps_run_a.ps", run(b"job-1", b"alice") + ps(header=b"%%CreationDate: D:20260101120000\n"))
    write("ps_run_b.ps", run(b"job-2", b"bob")
          + ps(header=b"%%CreationDate: D:20261127093000\n").replace(b"%%Title: invoice", b"%%Title: invoice (2)"))
    write("ps_creator_a.ps", ps())
    write("ps_creator_b.ps", ps().replace(b"%%Creator: fixture generator", b"%%Creator: fixture generator 2.0"))

    # --- job tickets (print-job-ticket) -------------------------------------
    def pjl(*lines, language=b"PCL"):
        return UEL + b"".join(b"@PJL " + line + b"\r\n" for line in lines) + b"@PJL ENTER LANGUAGE=" + language + b"\r\n"

    write("ticket_pjl_letter_pcl_a4.pcl",
          pjl(b"SET PAPER=LETTER") + E + b"E" + E + b"&l26A" + b"Page one\x0c" + E + b"E" + UEL)
    write("ticket_pjl_letter_reset.pcl",
          pjl(b"SET PAPER=LETTER") + E + b"E" + E + b"&l26A" + b"Page one\x0c" + E + b"E"
          + b"Page two\x0c" + E + b"E" + UEL)
    write("ticket_duplex_once.pcl", pcl5(b"Page one", b"Page two", setup=b"&l26a1S"))
    write("ticket_duplex_page1_only.pcl", E + b"E" + E + b"&l26a1S" + b"Page one\x0c"
          + E + b"&l0S" + b"Page two\x0c" + E + b"E")
    for tray in (2, 4, 6):
        write(f"ticket_tray{tray}.pcl", pcl5(b"Page one", setup=b"&l26a%dH" % tray))
    write("ticket_bin2.pcl", pcl5(b"Page one", setup=b"&l26a2G"))
    media = b"dLetterhead"
    write("ticket_media_name.pcl", E + b"E" + E + b"&l26A" + E + b"&n%dW" % len(media) + media
          + b"Page one\x0c" + E + b"E")
    write("ticket_pjl_duplex_short.pcl",
          pjl(b"SET DUPLEX=ON", b"SET BINDING=SHORTEDGE") + E + b"E" + b"Page one\x0c" + E + b"E" + UEL)
    write("ticket_run_a.pcl", pjl(b'SET JOBNAME="job-1"', b'SET USERNAME="alice"', b"SET RESOLUTION=600")
          + pcl5(b"Page one") + UEL)
    write("ticket_run_b.pcl", pjl(b'SET JOBNAME="job-2"', b'SET USERNAME="bob"', b"SET RESOLUTION=600")
          + pcl5(b"Page one") + UEL)
    # PCL XL: portrait A4, duplex vertical binding, 2 copies (little-endian binding)
    xl_page = (b"\xc0\x00\xf8\x28" b"\xc0\x02\xf8\x25" b"\xc0\x01\xf8\x35" b"\x43"
               b"\xc1\x02\x00\xf8\x31" b"\x44")
    write("ticket_pclxl_duplex_copies.pcl",
          pjl(language=b"PCLXL") + b") HP-PCL XL;2;0\n" + xl_page + UEL)
    write("ticket_ps_inputslot_tray2.ps", ps(setup=b"%%BeginSetup\n" + feature(b"InputSlot", b"Tray2") + b"%%EndSetup\n"))
    write("ticket_ps_dsc_letter_code_a4.ps", ps(setup=b"%%BeginSetup\n" + feature(
        b"PageSize", b"Letter", b"<< /PageSize [595 842] >> setpagedevice") + b"%%EndSetup\n"))
    write("ticket_ps_custom_size.ps", ps(setup=b"<< /PageSize [600 800] >> setpagedevice\n"))
    write("ticket_ps_duplex_code.ps", ps(setup=b"<< /Duplex true /Tumble false >> setpagedevice\n"))
    write("ticket_ps_mid_job_changes.ps", ps(
        pages=3, setup=b"<< /PageSize [595 842] /Duplex true /Tumble false /NumCopies 2 /MediaPosition 1 >> setpagedevice\n")
        .replace(b"%%Page: 3 3\n", b"%%Page: 3 3\n<< /PageSize [612 792] /Duplex false >> setpagedevice\n"))

    # --- page content (print-job-content) ----------------------------------
    invoice = (REPO_ROOT / "testdata" / "invoice.pcl").read_bytes()
    # a text run of the "Invoice #: 123" line, drawn with the driver's soft font;
    # one character code is replaced by another code of the same font
    assert invoice[16227:16233] == b'"#$%&\'', "fixture source changed"
    write("content_invoice_one_char.pcl", invoice[:16229] + b"&" + invoice[16230:])
    write("content_date_a.ps", ps_text(["Statement", "Date: 2026-11-28", "Balance: 120.00"]))
    write("content_date_b.ps", ps_text(["Statement", "Date: 2026-11-29", "Balance: 120.00"]))
    write("content_total_a.ps", ps_text(["Invoice 1001", "Items: 3"], ["Subtotal: 10.08", "Total: 12.00"]))
    write("content_total_b.ps", ps_text(["Invoice 1001", "Items: 3"], ["Subtotal: 10.08", "Total: 13.00"]))
    near = ["The quick brown fox jumps over the lazy dog near the river bank.",
            "Payment is due within thirty days of the invoice date shown above.",
            "Please quote the customer number 40417 with every payment you make.",
            "Thank you for your business and the trust you place in our service."]
    write("content_near_a.ps", ps_text(near))
    write("content_near_b.ps", ps_text(near[:2] + [near[2].replace("40417", "40411")] + near[3:]))
    write("content_red_page2.ps", ps_text(["Page one is black"], ["Page two has a red box"],
                                          extra={2: b"1 0 0 setrgbcolor 72 500 200 100 rectfill"}))
    write("content_raster.pcl", pcl_raster_text("TASTE TEST"))
    write("content_type3_names.ps", ps_type3_text("STATE TASTE TEST SEAT EAST"))
    write("content_pages.pdf", pdf_text("Page 1", "Page 2"))
    # a renderable PCL XL session: Measure inch, 600 units, BeginSession, one empty A4 page, EndSession
    xl_session = (b") HP-PCL XL;2;0\n" b"\xc0\x00\xf8\x86" b"\xd1\x58\x02\x58\x02\xf8\x89" b"\xc0\x00\xf8\x8f"
                  b"\x41" b"\xc0\x00\xf8\x28\xc0\x02\xf8\x25\x43" b"\x44" b"\x42")
    write("content_two_jobs.pcl", pjl() + pcl5(b"Page one") + UEL + pjl(language=b"PCLXL") + xl_session + UEL)

    # --- fonts and languages (print-job-fonts-and-languages) ----------------
    # at this size MuPDF infers spaces between the separately positioned glyphs
    write("content_softfont_positioned.pcl", pcl5_softfont_text("STATE TASTE TEST SEAT EAST", scale=4))
    # Cyrillic glyph names on shapes that look like Latin letters: OCR in English cannot confirm them
    write("content_type3_cyrillic.ps", ps_type3_text("TASTE TEST", {"A": "uni0410", "E": "uni0415",
                                                                    "S": "uni0421", "T": "uni0422"}))
    write("content_missing_font.ps", ps_text(["Invoice 2026-0815", "Total: 214.68"], font=b"Calibri"))
    write("content_pclxl_resident_futura.pcl", pclxl_resident_font_job("Futura", "Invoice 214.68"))


if __name__ == "__main__":
    main()
