"""Fonts of print jobs: which fonts a job uses and whether each renders and decodes faithfully.

PostScript: fonts the job includes, fonts it only names (DSC comments,
``findfont``), and what Ghostscript did with the named ones (its output says
which it substituted). PCL XL: downloaded fonts with their identification
against installed fonts, and printer-resident fonts selected by name. PCL 5:
downloaded soft fonts and resident typefaces. PDF: embedded and referenced fonts.
"""

import logging
import os
import re
import struct
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pymupdf

from DocTest.PrintJobContent import (
    SUBSTITUTED_FONT_HINT,
    UNIDENTIFIED_FONT_HINT,
    _font_files,
    _sfnt_tables,
    convert_print_job,
    platform_font_dirs,
    renderer_loaded_fonts,
    renderer_substitutions,
    xl_downloads,
)
from DocTest.PrintJobParsing import PclXlError, iter_pcl5, pclxl_resident_fonts, split_jobs

logger = logging.getLogger(__name__)

# The 35 base PostScript fonts every PostScript printer (and Ghostscript) provides
BASE_FONTS = frozenset("""
AvantGarde-Book AvantGarde-BookOblique AvantGarde-Demi AvantGarde-DemiOblique Bookman-Demi Bookman-DemiItalic
Bookman-Light Bookman-LightItalic Courier Courier-Bold Courier-BoldOblique Courier-Oblique Helvetica
Helvetica-Bold Helvetica-BoldOblique Helvetica-Narrow Helvetica-Narrow-Bold Helvetica-Narrow-BoldOblique
Helvetica-Narrow-Oblique Helvetica-Oblique NewCenturySchlbk-Bold NewCenturySchlbk-BoldItalic
NewCenturySchlbk-Italic NewCenturySchlbk-Roman Palatino-Bold Palatino-BoldItalic Palatino-Italic Palatino-Roman
Symbol Times-Bold Times-BoldItalic Times-Italic Times-Roman ZapfChancery-MediumItalic ZapfDingbats""".split())

# Common HP typeface numbers (PCL 5 ``ESC ( s # T``)
PCL_TYPEFACES = {0: "Line Printer", 3: "Courier", 4099: "Courier", 4101: "CG Times", 4102: "Letter Gothic",
                 4148: "Univers", 16602: "Arial", 16686: "Symbol", 16901: "Times New Roman", 31402: "Wingdings"}

_PCL5_FORMATS = {0: "bitmap", 20: "bitmap", 10: "Intellifont", 11: "Intellifont", 15: "TrueType", 16: "TrueType"}


@dataclass
class FontEntry:
    name: str
    origin: str                  # embedded, downloaded, resident, referenced
    format: str = ""
    glyphs: Optional[int] = None
    status: str = "available"    # available, substituted, missing, identified, unidentified
    detail: str = ""
    hint: str = ""

    def as_dict(self) -> Dict:
        return asdict(self)


def read_fonts(path, font_dirs: Sequence[str] = ()) -> List[FontEntry]:
    """The fonts a print job (or PDF) uses, with how each was resolved."""
    source = Path(path)
    if not source.is_file():
        raise AssertionError(f"The file {source} does not exist.")
    font_dirs = [str(d) for d in font_dirs]
    if source.suffix.lower() == ".pdf":
        return _pdf_fonts(source)
    data = source.read_bytes()
    entries: List[FontEntry] = []
    for segment in split_jobs(data):
        if segment.language == "POSTSCRIPT":
            entries += _postscript_fonts(source, segment.data, font_dirs)
        elif segment.language == "PCL5":
            entries += _pcl5_fonts(segment.data)
    if any(segment.language == "PCLXL" for segment in split_jobs(data)):
        entries += _pclxl_fonts(source, data, font_dirs)
    if not split_jobs(data) or all(s.language is None for s in split_jobs(data)):
        if source.suffix.lower() == ".ps":
            entries += _postscript_fonts(source, data, font_dirs)
    if not entries:
        entries = _converted_fonts(source, font_dirs)
    return _unique(entries)


def _converted_fonts(source: Path, font_dirs: Sequence[str]) -> List[FontEntry]:
    """Fonts of the converted PDF, for jobs that define their fonts without naming them."""
    try:
        conversion = convert_print_job(source, font_dirs=font_dirs)
    except AssertionError:
        return []
    entries = []
    for number, entry in enumerate(_pdf_fonts(conversion.pdf), start=1):
        if entry.format == "Type3":
            entry.name = f"Type 3 font {number}"
            entry.detail = "defined in the job without a name"
        entries.append(entry)
    return entries


def _unique(entries: List[FontEntry]) -> List[FontEntry]:
    seen: Dict[Tuple[str, str], FontEntry] = {}
    for entry in entries:
        seen.setdefault((entry.name, entry.origin), entry)
    return list(seen.values())


# --------------------------------------------------------------------------
# PostScript
# --------------------------------------------------------------------------

_NAME = rb"[^\s/\[\]{}()<>%]+"
_FONT_NAME = re.compile(rb"/FontName\s*/(" + _NAME + rb")")
_ORIGINAL_NAME = re.compile(rb"/OrigFontName\s*<([0-9A-Fa-f]+)>")
_FINDFONT = re.compile(rb"/(" + _NAME + rb")\s+(?:findfont|(?:[\d.]+|\[[^\]]*\])\s+selectfont)\b")
_DSC_FONTS = re.compile(rb"^%%(?:DocumentNeededResources|DocumentNeededFonts|IncludeResource|IncludeFont|\+)"
                        rb"\s*:?\s*(.*)$", re.MULTILINE)
_SUPPLIED = re.compile(rb"^%%(?:DocumentSuppliedResources|DocumentSuppliedFonts|BeginResource|BeginFont|\+)"
                       rb"\s*:?\s*(?:font\s+)?(" + _NAME + rb")", re.MULTILINE)
_FONT_TYPE = re.compile(rb"/FontType\s+(\d+)")
_DRIVER_FONT = re.compile(r"^TT[0-9A-Fa-f]+t\d+$")   # Windows driver's internal names; /OrigFontName has the real one
_FORMATS = {b"1": "Type 1", b"3": "Type 3", b"42": "Type 42", b"0": "Type 0"}


def _decode(name: bytes) -> str:
    return name.decode("latin-1")


def _postscript_formats(data: bytes) -> Dict[str, str]:
    """Fonts defined in the job, with their format."""
    defined: Dict[str, str] = {}
    for match in _FONT_NAME.finditer(data):
        window = data[max(0, match.start() - 3000):match.end() + 3000]
        kind = _FONT_TYPE.search(window)
        defined.setdefault(_decode(match.group(1)), _FORMATS.get(kind.group(1), "Type " + _decode(kind.group(1)))
                           if kind else "")
    for match in _ORIGINAL_NAME.finditer(data):   # Windows PostScript driver: the font's own name
        try:
            name = bytes.fromhex(match.group(1).decode()).decode("latin-1")
        except ValueError:
            continue
        window = data[max(0, match.start() - 200000):match.start()]
        cid = window.rfind(b"CIDT42Begin") > window.rfind(b"Type42DictBegin")
        defined.setdefault(name, "CID Type 42" if cid else "Type 42")
    return defined


def _postscript_names(data: bytes) -> List[str]:
    """Fonts the job names (DSC comments and findfont/selectfont), in order of appearance."""
    names: Dict[str, None] = {}
    for match in _DSC_FONTS.finditer(data):
        words = match.group(1).split()
        for k, word in enumerate(words):
            if k > 0 and words[k - 1] == b"font":
                names.setdefault(_decode(word), None)
    for match in _FINDFONT.finditer(data):
        names.setdefault(_decode(match.group(1)), None)
    return list(names)


def _postscript_fonts(source: Path, data: bytes, font_dirs: Sequence[str]) -> List[FontEntry]:
    defined = _postscript_formats(data)
    has_original_names = bool(_ORIGINAL_NAME.search(data))
    supplied = {_decode(m.group(1)) for m in _SUPPLIED.finditer(data)}
    entries = [FontEntry(name, "embedded", fmt, status="available", detail="included in the job")
               for name, fmt in defined.items()]
    try:
        log = convert_print_job(source, font_dirs=font_dirs).log
        failure = ""
    except AssertionError as exc:
        log, failure = str(exc), str(exc)
    substitutions = renderer_substitutions(log)
    loaded = renderer_loaded_fonts(log)
    named = [n for n in _postscript_names(data) if n not in defined and n not in supplied]
    for requested in substitutions:
        if not any(requested == n or requested.startswith(n) for n in named):
            named.append(requested)
    for name in named:
        alias = next((r for r in substitutions if r == name or r.startswith(name)), None)
        if alias is not None:
            substitute = substitutions[alias]
            detail = f"neither included nor found; rendered with {substitute}" + (
                f" (as {alias})" if alias != name else "")
            entries.append(FontEntry(name, "referenced", status="substituted", detail=detail,
                                     hint=_substitution_hint(alias)))
        elif name in loaded:
            entries.append(FontEntry(name, "referenced", status="available",
                                     detail=f"provided by the renderer from {loaded[name]}"))
        elif name in BASE_FONTS:
            entries.append(FontEntry(name, "referenced", status="available",
                                     detail="standard PostScript font provided by the renderer"))
        elif failure:
            entries.append(FontEntry(name, "referenced", status="missing", detail=f"rendering failed: {failure[:200]}",
                                     hint=SUBSTITUTED_FONT_HINT))
        elif not (has_original_names and _DRIVER_FONT.match(name)):
            # no renderer message: the job defines the font with its own procedures
            entries.append(FontEntry(name, "embedded", status="available", detail="defined in the job"))
    return entries


def _substitution_hint(name: str) -> str:
    installed = installed_font_file(name)
    if installed:
        return (f"The font is installed at {installed}: pass font_dirs={os.path.dirname(installed)} "
                f"to render the job with it.")
    return SUBSTITUTED_FONT_HINT


def installed_font_file(postscript_name: str, dirs: Optional[Sequence[str]] = None) -> Optional[str]:
    """An installed font file whose PostScript name is ``postscript_name``, if any."""
    wanted = postscript_name.casefold()
    for path in _font_files(dirs if dirs is not None else platform_font_dirs()):
        if wanted in _postscript_names_of(path):
            return path
    return None


@lru_cache(maxsize=4096)
def _postscript_names_of(path: str) -> frozenset:
    """PostScript names (name ID 6) of the faces in a TrueType/OpenType file, casefolded."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        offsets = list(struct.unpack_from(f">{struct.unpack_from('>I', data, 8)[0]}I", data, 12)) \
            if data[:4] == b"ttcf" else [0]
        names = set()
        for offset in offsets:
            tables = _sfnt_tables(data, offset)
            if b"name" not in tables:
                continue
            start = tables[b"name"][0]
            count, strings = struct.unpack_from(">HH", data, start + 2)
            for k in range(count):
                platform, _encoding, _language, name_id, length, at = struct.unpack_from(
                    ">HHHHHH", data, start + 6 + 12 * k)
                if name_id != 6:
                    continue
                raw = data[start + strings + at:start + strings + at + length]
                names.add((raw.decode("utf-16-be", "replace") if platform in (0, 3) else raw.decode("latin-1"))
                          .casefold())
        return frozenset(names)
    except (OSError, struct.error, ValueError):
        return frozenset()


# --------------------------------------------------------------------------
# PCL XL and PCL 5
# --------------------------------------------------------------------------

def _pclxl_fonts(source: Path, data: bytes, font_dirs: Sequence[str]) -> List[FontEntry]:
    entries: List[FontEntry] = []
    try:
        downloads = xl_downloads(data, font_dirs)
    except (PclXlError, ValueError) as exc:
        logger.info("PCL XL fonts of %s could not be read: %s", source, exc)
        downloads = []
    for download in downloads:
        glyphs = len(download.font.glyphs)
        if download.match is None:
            entries.append(FontEntry(download.name, "downloaded", "bitmap", glyphs, "available",
                                     "bitmap font: its text is read with OCR"))
        elif download.match.identified:
            entries.append(FontEntry(download.name, "downloaded", "TrueType", glyphs, "identified",
                                     "matches " + ", ".join(download.match.files[:3])))
        else:
            entries.append(FontEntry(download.name, "downloaded", "TrueType", glyphs, "unidentified",
                                     download.match.reason, UNIDENTIFIED_FONT_HINT))
    try:
        resident = pclxl_resident_fonts(data)
    except (PclXlError, ValueError):
        resident = []
    if resident:
        failure = ""
        try:
            convert_print_job(source)
        except AssertionError as exc:
            failure = str(exc)
        for name in resident:
            if failure and "error code -945" in failure:
                entries.append(FontEntry(name, "resident", status="missing",
                                         detail="printer font the renderer does not provide",
                                         hint="The job relies on a font installed in the printer; the renderer "
                                              "cannot render it."))
            else:
                entries.append(FontEntry(name, "resident", status="available",
                                         detail="printer font, rendered with the renderer's resident font"))
    return entries


def _pcl5_fonts(data: bytes) -> List[FontEntry]:
    entries: List[FontEntry] = []
    soft: Dict[str, FontEntry] = {}
    current_id = ""
    typefaces: Dict[int, None] = {}
    for token in iter_pcl5(data):
        if token[0] != "cmd":
            continue
        command = token[1]
        key = (command.parameter, command.group, command.terminator.upper())
        if key == ("*", "c", "D"):
            current_id = command.value
        elif key == (")", "s", "W") and command.payload_offset >= 0:
            header = data[command.payload_offset:command.payload_offset + command.payload]
            if len(header) >= 64:
                name = header[48:64].decode("latin-1").rstrip(" \x00") or f"Font {current_id}"
                fmt = _PCL5_FORMATS.get(header[2], f"format {header[2]}")
                detail = ("bitmap soft font: its text is read with OCR" if fmt == "bitmap"
                          else f"downloaded {fmt} soft font")
                soft[current_id] = FontEntry(name, "downloaded", fmt, 0, "available", detail)
        elif key == ("(", "s", "W") and current_id in soft:
            soft[current_id].glyphs = (soft[current_id].glyphs or 0) + 1
        elif key in (("(", "s", "T"), (")", "s", "T")):
            try:
                typefaces.setdefault(int(float(command.value)), None)
            except ValueError:
                pass
    entries += soft.values()
    for typeface in typefaces:
        name = PCL_TYPEFACES.get(typeface, f"Typeface {typeface}")
        entries.append(FontEntry(name, "resident", status="available",
                                 detail=f"printer typeface {typeface}, rendered with the renderer's closest "
                                        f"resident font"))
    return entries


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------

def _pdf_fonts(source: Path) -> List[FontEntry]:
    entries: List[FontEntry] = []
    with pymupdf.open(source) as doc:
        for page in doc:
            for _xref, ext, kind, base, name, *_ in page.get_fonts(full=True):
                font = re.sub(r"^[A-Z]{6}\+", "", base or name)
                if ext and ext != "n/a":
                    entries.append(FontEntry(font, "embedded", kind, status="available", detail="embedded"))
                elif kind == "Type3":
                    entries.append(FontEntry(font, "embedded", kind, status="available", detail="Type 3 font"))
                else:
                    entries.append(FontEntry(font, "referenced", kind, status="substituted",
                                             detail="not embedded: readers render it with a substitute",
                                             hint=SUBSTITUTED_FONT_HINT))
    return _unique(entries)
