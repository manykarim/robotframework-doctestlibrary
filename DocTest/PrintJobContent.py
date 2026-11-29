"""Content of print jobs: text, ink coverage, page fingerprints and PDF form.

A PCL 5, PCL XL or PostScript job is converted once to PDF with Ghostscript's
``pdfwrite`` device (byte-reproducible with ``-dOmitInfoDate -dOmitID
-dOmitXMP`` and a deterministic document ID); text, glyph shapes, page images and fingerprints are read from
that PDF with PyMuPDF.

Text drawn with fonts a driver downloaded often carries character codes that
are not characters: drivers number glyphs in order of first use, so the
converted text reads ``!"#$%&`` or control codes. Text is therefore taken from
the first method of this chain that can decode it:

1. ``direct``: fonts whose codes are real characters. Fonts that look
   re-encoded (Type3 fonts, codes numbered in order of first use) are
   accepted only when OCR evidence confirms them; fonts with control codes
   go to voting.
2. ``font_match``: downloaded PCL XL TrueType fonts identified by their
   advance widths against installed or configured fonts.
3. ``glyph_vote``: each glyph shape is mapped to a character by OCR majority
   vote. One table is shared by the jobs of a comparison, so identical shapes
   decode identically in both.
4. ``ocr``: whole-page OCR, in the best-reading orientation, for pages without
   a usable text layer, and for pages in scripts that glyph voting cannot
   decode (CJK, right-to-left, Indic, Thai and similar).

OCR uses the call's language (``OcrSettings``); missing language models are
provisioned by ``DocTest.TesseractModels``.
"""

import atexit
import difflib
import hashlib
import logging
import os
import re
import shutil
import statistics
import struct
import tempfile
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import pymupdf
import pytesseract

from DocTest.DocumentRepresentation import (
    require_rendered_pages,
    run_print_job_renderer,
    structural_pcl_page_count,
)
from DocTest.TesseractModels import (
    DEFAULT_LANGUAGE,
    PAGE_OCR_SCRIPTS,
    char_script,
    ensure_models,
    language_scripts,
    parse_language,
    tesseract_environment,
)
from DocTest.PrintJobParsing import (
    XL_BEGIN_PAGE,
    XL_EMBEDDED_DATA,
    XL_END_PAGE,
    PclPages,
    PclXlError,
    find_ghostpcl,
    find_ghostscript,
    iter_pclxl,
    read_pcl5_pages,
    read_pclxl_pages,
    read_postscript,
    renderer_version,
    split_jobs,
)

logger = logging.getLogger(__name__)

PRINT_JOB_SUFFIXES = (".pcl", ".ps")
UNKNOWN_CHAR = "\ufffd"

VOTE_DPI = 300
ORIENTATION_DPI = 100
FINGERPRINT_DPI = 36
MONOCHROME_DPI = 72
CLAIM_AGREEMENT = 0.9          # share of OCR votes that must confirm a claimed encoding
CLAIM_MIN_VOTES = 12           # votes needed before a claimed encoding is decided
SETTLED_VOTES = 3              # votes after which a glyph shape needs no more OCR
MAJORITY = 2 / 3
FONT_MATCH_AGREEMENT = 0.95
FONT_MATCH_MIN_GLYPHS = 6
COLOUR_SPREAD = 16             # max-min over R, G, B above which a pixel is coloured
COLOUR_PIXEL_SHARE = 0.0001    # share of coloured pixels above which a page is coloured


class OcrUnavailableError(AssertionError):
    """A page needs OCR, but Tesseract cannot be run."""


@dataclass
class OcrSettings:
    """The OCR language of one call; its models are provisioned when OCR is first needed."""
    language: str = DEFAULT_LANGUAGE
    tessdata: Optional[str] = None
    prepared: bool = False

    @classmethod
    def for_language(cls, language: Optional[str]) -> "OcrSettings":
        return cls(parse_language(language))

    def prepare(self) -> None:
        if not self.prepared:
            try:
                self.tessdata = ensure_models(self.language)
            except (FileNotFoundError, PermissionError) as exc:
                raise OcrUnavailableError(f"Tesseract could not be started: {exc}") from exc
            self.prepared = True

    @property
    def scripts(self):
        return language_scripts(self.language)

    @property
    def page_ocr(self) -> bool:
        """True when the language reads a script that glyph voting cannot decode."""
        return bool(self.scripts & PAGE_OCR_SCRIPTS)


def _image_to_data(image: np.ndarray, psm: int, ocr: OcrSettings) -> Dict[str, list]:
    """Tesseract word data of an image in the call's language."""
    ocr.prepare()
    try:
        with tesseract_environment(ocr.tessdata):
            return pytesseract.image_to_data(image, lang=ocr.language, config=f"--psm {psm} --oem 1",
                                             output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractNotFoundError as exc:
        raise OcrUnavailableError(str(exc)) from exc


# --------------------------------------------------------------------------
# Conversion to PDF
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Renderer:
    name: str
    command: str
    version: str


@dataclass
class Conversion:
    source: Path
    pdf: Path
    renderer: Optional[Renderer]
    page_count: int
    log: str = ""                # the renderer's output (font loading and substitution messages)
    font_dirs: Tuple[str, ...] = ()


def renderer_for(path: Path) -> Optional[Renderer]:
    """The renderer for a print job, or None for a PDF."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return None
    if suffix == ".pcl":
        command = find_ghostpcl()
        if not command:
            raise AssertionError("No pcl6 executable found in path. Please install ghostPCL")
        return Renderer("GhostPCL", command, renderer_version(command))
    if suffix == ".ps":
        command = find_ghostscript()
        if not command:
            raise AssertionError("No ghostscript executable found in path. Please install ghostscript")
        return Renderer("Ghostscript", command, renderer_version(command))
    raise AssertionError(f"{path} is not a print job (.pcl, .ps) or a PDF file.")


def _renderer_args(renderer: Renderer, paper: str, device: str, output: str, source: Path,
                   font_dirs: Sequence[str] = ()) -> List[str]:
    args = [renderer.command]
    if renderer.name == "GhostPCL":
        args.append(f"-J@PJL DEFAULT PAPER={paper.upper()}")
    else:
        args += ["-dSAFER", f"-sPAPERSIZE={paper.lower()}"]
        if font_dirs:   # fonts the job names but does not include are looked up here by PostScript name
            args.append("-sFONTPATH=" + os.pathsep.join(str(d) for d in font_dirs))
    return args + ["-dNOPAUSE", "-dBATCH", f"-sDEVICE={device}", f"-sOutputFile={output}", str(source)]


_DETERMINISTIC_PDF = ["-dOmitInfoDate", "-dOmitID", "-dOmitXMP"]
_CACHE_SIZE = 16
_conversions: "OrderedDict[Tuple, Conversion]" = OrderedDict()
_work_dir: Optional[str] = None


def _private_dir() -> str:
    global _work_dir
    if _work_dir is None or not os.path.isdir(_work_dir):
        _work_dir = tempfile.mkdtemp(prefix="doctest-printjob-")
        atexit.register(shutil.rmtree, _work_dir, True)
    return tempfile.mkdtemp(dir=_work_dir)


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


_TRAILER_ID = re.compile(rb"/ID\s*\[\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\]")
_XMP_PACKET = re.compile(rb"<\?xpacket begin.*?<\?xpacket end[^>]*>", re.DOTALL)
_XMP_TIME = re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)?")
_XMP_UUID = re.compile(rb"uuid:([0-9A-Fa-f-]{36})")
_PDF_DATE = re.compile(rb"/(CreationDate|ModDate)\s*\(D:([0-9Z+\-']+)\)")


def _normalize_metadata(pdf: Path, key: Tuple) -> None:
    """Make the run-specific metadata of a converted PDF deterministic.

    Older renderers (GhostPCL 9.x) ignore ``-dOmitID``, ``-dOmitInfoDate`` and
    ``-dOmitXMP``: they write a random trailer /ID, creation dates and an XMP
    packet with times and UUIDs. These are replaced by values derived from
    the job and renderer, each with the same length, so the stream lengths
    and cross-reference offsets stay valid.
    """
    data = pdf.read_bytes()
    seed = hashlib.sha256(repr(key).encode("utf-8")).hexdigest().upper().encode("ascii") * 2

    def trailer_id(match: "re.Match[bytes]") -> bytes:
        first, second = match.group(1), match.group(2)
        return match.group(0).replace(first, seed[:len(first)], 1).replace(second, seed[:len(second)], 1)

    def zero_digits(value: bytes) -> bytes:
        return re.sub(rb"\d", b"0", value)

    def xmp_packet(match: "re.Match[bytes]") -> bytes:
        packet = _XMP_TIME.sub(lambda m: zero_digits(m.group(0)), match.group(0))
        return _XMP_UUID.sub(lambda m: b"uuid:" + re.sub(rb"[0-9A-Fa-f]", b"0", m.group(1)), packet)

    fixed = _TRAILER_ID.sub(trailer_id, data)
    fixed = _XMP_PACKET.sub(xmp_packet, fixed)
    fixed = _PDF_DATE.sub(lambda m: m.group(0).replace(m.group(2), zero_digits(m.group(2))), fixed)
    if fixed != data:
        pdf.write_bytes(fixed)


def convert_print_job(path, paper: str = "a4", font_dirs: Sequence[str] = ()) -> Conversion:
    """Convert a print job to a reproducible PDF (cached per content, renderer and font directories).

    ``font_dirs`` let Ghostscript find fonts a PostScript job names but does
    not include; GhostPCL renders with its own resident fonts.
    """
    source = Path(path)
    if not source.is_file():
        raise AssertionError(f"The file {source} does not exist.")
    renderer = renderer_for(source)
    if renderer is None:
        with pymupdf.open(source) as doc:
            return Conversion(source, source, None, doc.page_count)
    font_dirs = tuple(str(d) for d in font_dirs) if renderer.name == "Ghostscript" else ()
    key = (_digest(source), renderer.command, renderer.version, paper.lower(), font_dirs)
    cached = _conversions.get(key)
    if cached is not None and cached.pdf.is_file():
        _conversions.move_to_end(key)
        return Conversion(source, cached.pdf, cached.renderer, cached.page_count, cached.log, font_dirs)
    directory = _private_dir()
    pdf = Path(directory) / (source.stem + ".pdf")
    args = _renderer_args(renderer, paper, "pdfwrite", str(pdf), source, font_dirs)
    args[-1:-1] = _DETERMINISTIC_PDF
    output = run_print_job_renderer(args, renderer.name, source)
    if pdf.is_file():
        _normalize_metadata(pdf, (key[0], renderer.name, renderer.version, key[3]))
    page_count = 0
    if pdf.is_file() and pdf.stat().st_size:
        try:
            with pymupdf.open(pdf) as doc:
                page_count = doc.page_count
        except (RuntimeError, ValueError):
            page_count = 0
    if renderer.name == "GhostPCL":
        expected = structural_pcl_page_count(source)
        if expected == 0:   # pdfwrite emits a blank page for a job without pages
            page_count = 0
        require_rendered_pages(page_count, renderer.name, source, output)
        if expected is not None and expected != page_count:
            raise AssertionError(
                f"Rendering {source} produced {page_count} page(s), but its PCL command stream contains "
                f"{expected} page(s). The document may be corrupt or not fully rendered.")
    else:
        require_rendered_pages(page_count, renderer.name, source, output)
    conversion = Conversion(source, pdf, renderer, page_count, output, font_dirs)
    _conversions[key] = conversion
    while len(_conversions) > _CACHE_SIZE:
        _, old = _conversions.popitem(last=False)
        shutil.rmtree(old.pdf.parent, ignore_errors=True)
    return conversion


_GS_PRODUCER = re.compile(r"GPL Ghostscript (\S+)")


def ghostscript_producer_version(pdf_path) -> Optional[str]:
    """The Ghostscript version named in a PDF's Producer, if it was made by Ghostscript."""
    try:
        with pymupdf.open(pdf_path) as doc:
            producer = (doc.metadata or {}).get("producer") or ""
    except (RuntimeError, ValueError, OSError):
        return None
    match = _GS_PRODUCER.search(producer)
    return match.group(1) if match else None


def warn_on_renderer_mismatch(first, second) -> Optional[str]:
    """Warn when a Ghostscript-made PDF is compared with a job rendered by another version.

    Returns the warning text, or None. The comparison result is not affected.
    """
    if not all(isinstance(p, (str, os.PathLike)) for p in (first, second)):
        return None
    paths = [Path(first), Path(second)]
    pdfs = [p for p in paths if p.suffix.lower() == ".pdf"]
    jobs = [p for p in paths if p.suffix.lower() in PRINT_JOB_SUFFIXES]
    if len(pdfs) != 1 or len(jobs) != 1:
        return None
    baseline = ghostscript_producer_version(pdfs[0])
    if baseline is None:
        return None
    try:
        renderer = renderer_for(jobs[0])
    except AssertionError:
        return None
    if renderer is None or renderer.version in ("unknown", baseline):
        return None
    message = (f"{pdfs[0]} was produced by Ghostscript {baseline}, but {jobs[0]} is rendered with "
               f"{renderer.name} {renderer.version}. Renderer versions can differ in output.")
    logger.warning(message)
    return message


# --------------------------------------------------------------------------
# Glyphs
# --------------------------------------------------------------------------

@dataclass
class Glyph:
    page: int                    # 0-based page index within its job
    font: str                    # PyMuPDF font name, e.g. "Type3 (15 0 R)"
    code: int
    char: str                    # what the font claims ("" when it claims nothing)
    shape: str                   # identity of the glyph's drawing
    origin: Tuple[float, float]
    advance: float               # width along the baseline
    direction: Tuple[float, float]
    height: float                # extent across the baseline, page units
    type3: bool
    seq: int
    box: Optional[Tuple[float, float, float, float]]  # ink box in page coordinates, None when unmeasurable
    blank: bool                  # draws nothing (a space)


@dataclass
class FontInfo:
    name: str
    type3: bool
    shapes: Dict[int, str] = field(default_factory=dict)


def _type3_font(doc, xref: int, name: str) -> FontInfo:
    """Shape identities (hash of each glyph's drawing procedure) of a Type3 font."""
    info = FontInfo(name, True)
    kind, encoding = doc.xref_get_key(xref, "Encoding")
    differences = ""
    if kind == "xref":
        differences = doc.xref_get_key(int(encoding.split()[0]), "Differences")[1]
    elif kind == "dict":
        differences = doc.xref_get_key(xref, "Encoding/Differences")[1]
    names: Dict[int, str] = {}
    code = 0
    for token in re.findall(r"/[^\s/\[\]<>()]+|-?\d+", differences or ""):
        if token.startswith("/"):
            names[code] = token[1:]
            code += 1
        else:
            code = int(token)
    kind, procs = doc.xref_get_key(xref, "CharProcs")
    procs_xref = int(procs.split()[0]) if kind == "xref" else None
    for code, glyph_name in names.items():
        if procs_xref is not None:
            kind, value = doc.xref_get_key(procs_xref, glyph_name)
        else:
            kind, value = doc.xref_get_key(xref, f"CharProcs/{glyph_name}")
        if kind == "xref":
            stream = doc.xref_stream(int(value.split()[0])) or b""
            info.shapes[code] = "t3:" + hashlib.sha256(stream).hexdigest()
    return info


# TEXT_INHIBIT_SPACES: MuPDF otherwise adds an empty space at the origin of the next glyph when glyphs
# are positioned one by one, and that space would take the glyph's ink box
_BOX_FLAGS = (pymupdf.TEXT_ACCURATE_BBOXES | pymupdf.TEXT_PRESERVE_WHITESPACE
              | pymupdf.TEXT_PRESERVE_LIGATURES | pymupdf.TEXT_INHIBIT_SPACES)


def _ink_boxes(page) -> Dict[Tuple[float, float], List[Tuple[float, float, float, float]]]:
    """Ink boxes of the page's characters (from their outlines), keyed by rounded origin."""
    boxes: Dict[Tuple[float, float], List[Tuple[float, float, float, float]]] = defaultdict(list)
    for block in page.get_text("rawdict", flags=_BOX_FLAGS)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for char in span["chars"]:
                    ox, oy = char["origin"]
                    boxes[(round(ox, 1), round(oy, 1))].append(tuple(char["bbox"]))
    return boxes


def read_glyphs(doc, page_index: int, fonts: Dict[str, FontInfo]) -> List[Glyph]:
    """Glyphs of a page in drawing order, with their font, code, shape identity and ink box."""
    page = doc[page_index]
    for xref, _ext, kind, _base, _name, _enc, *_ in page.get_fonts(full=True):
        key = f"Type3 ({xref} 0 R)"
        if kind == "Type3" and key not in fonts:
            fonts[key] = _type3_font(doc, xref, key)
    boxes = _ink_boxes(page)
    glyphs: List[Glyph] = []
    for span in page.get_texttrace():
        name = span["font"]
        info = fonts.get(name)
        type3 = info is not None and info.type3
        dx, dy = span.get("dir", (1.0, 0.0))
        size = float(span.get("size", 0) or 0)
        for unicode_value, code, origin, bbox in span["chars"]:
            found = boxes.get((round(origin[0], 1), round(origin[1], 1)))
            box = found.pop(0) if found else None
            if type3:
                assert info is not None
                shape = info.shapes.get(code) or f"t3:{name}:{code}"
            else:
                shape = f"font:{name}:{code}"
            advance = abs((bbox[2] - bbox[0]) * dx + (bbox[3] - bbox[1]) * dy)
            if box is not None:
                width, height = box[2] - box[0], box[3] - box[1]
                blank = width < 0.05 or height < 0.05
                across = abs(height * dx) + abs(width * dy)
            else:
                blank, across = False, 0.0
            char = chr(unicode_value) if 0 < unicode_value < 0x110000 else ""
            glyphs.append(Glyph(page_index, name, code, char, shape, (origin[0], origin[1]), advance, (dx, dy),
                                across if across > 0.05 else size, type3, span.get("seqno", 0),
                                None if blank else box, blank))
    return glyphs


def measurable(glyphs: Sequence[Glyph]) -> bool:
    """Whether most drawn glyphs of a page have a measurable ink box (needed for voting)."""
    drawn = [g for g in glyphs if not g.blank]
    return bool(drawn) and sum(g.box is not None for g in drawn) >= 0.5 * len(drawn)


def _plausible(char: str) -> bool:
    if not char or char == UNKNOWN_CHAR:
        return False
    category = unicodedata.category(char)
    return (category[0] != "C" and category not in ("Zl", "Zp")) or char == "\t"


def _first_use_codes(glyphs: Iterable[Glyph]) -> List[int]:
    seen: Dict[int, None] = {}
    for glyph in sorted(glyphs, key=lambda g: g.seq):
        seen.setdefault(glyph.code, None)
    return list(seen)


def font_claim_is_suspicious(glyphs: Sequence[Glyph]) -> bool:
    """True when a font's own text cannot be trusted without OCR evidence.

    Type3 fonts and fonts whose codes were numbered in order of first use
    (driver re-encoding) look like real text but are not.
    """
    if any(g.type3 for g in glyphs):
        return True
    codes = _first_use_codes(glyphs)
    run = min(len(codes), 8)
    return run >= 4 and all(codes[i + 1] == codes[i] + 1 for i in range(run - 1))


_CONFUSABLE = str.maketrans({"I": "l", "|": "l", "1": "l", "i": "l", "O": "o", "0": "o"})


def _base_char(char: str) -> str:
    stripped = "".join(c for c in unicodedata.normalize("NFKD", char) if not unicodedata.combining(c))
    return stripped.translate(_CONFUSABLE).casefold()


_LATIN = frozenset({"Latin"})


def claim_vote(claimed: str, read: str, scripts: frozenset = _LATIN) -> Optional[bool]:
    """Whether an OCR reading supports a font's claimed character; None when OCR cannot tell.

    Only letters and digits are evidence; accents and look-alike characters
    (``I``/``l``/``1``, ``O``/``0``) count as agreement. A letter of a script
    the OCR language (``scripts``) does not read is no evidence either way.
    """
    script = char_script(claimed) if len(claimed) == 1 else None
    if script is not None and script != "Latin":
        if script not in scripts:
            return None
        return _base_char(claimed) == _base_char(read)
    base_claimed, base_read = _base_char(claimed), _base_char(read)
    claimed_alnum = base_claimed[:1].isascii() and base_claimed[:1].isalnum()
    read_alnum = base_read[:1].isascii() and base_read[:1].isalnum()
    if not claimed_alnum and not read_alnum:
        return None
    return base_claimed == base_read


# --------------------------------------------------------------------------
# Shared glyph table and OCR voting
# --------------------------------------------------------------------------

class GlyphTable:
    """OCR votes per glyph shape, shared by all jobs of one keyword call."""

    def __init__(self) -> None:
        self.votes: Dict[str, Counter] = defaultdict(Counter)

    def vote(self, shape: str, char: str) -> None:
        self.votes[shape][char] += 1

    def settled(self, shape: str) -> bool:
        counter = self.votes.get(shape)
        if not counter:
            return False
        total = sum(counter.values())
        return total >= SETTLED_VOTES and counter.most_common(1)[0][1] / total >= MAJORITY

    def resolve(self, shape: str) -> Tuple[str, bool]:
        """The voted character of a shape and whether the vote is a clear majority."""
        counter = self.votes.get(shape)
        if not counter:
            return UNKNOWN_CHAR, False
        char, count = counter.most_common(1)[0]
        return char, count / sum(counter.values()) >= MAJORITY


@dataclass
class _Raster:
    """A page rendered in grey and turned by ``turns`` quarter turns counterclockwise."""
    image: np.ndarray
    matrix: "pymupdf.Matrix"     # page coordinates -> pixels of the unturned rendering
    width: int                   # of the unturned rendering
    height: int
    turns: int

    def point(self, x: float, y: float) -> Tuple[float, float]:
        p = pymupdf.Point(x, y) * self.matrix
        if self.turns == 1:
            return p.y, self.width - 1 - p.x
        if self.turns == 2:
            return self.width - 1 - p.x, self.height - 1 - p.y
        if self.turns == 3:
            return self.height - 1 - p.y, p.x
        return p.x, p.y

    def box(self, box: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        corners = [self.point(x, y) for x in (box[0], box[2]) for y in (box[1], box[3])]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        return int(min(xs)), int(min(ys)), int(np.ceil(max(xs))), int(np.ceil(max(ys)))


def _render(page, dpi: int, turns: int = 0) -> _Raster:
    zoom = dpi / 72
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False)
    image = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    matrix = page.rotation_matrix * pymupdf.Matrix(zoom, zoom)
    return _Raster(np.ascontiguousarray(np.rot90(image, turns)), matrix, pix.width, pix.height, turns % 4)


def _ink(image: np.ndarray, box: Tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = box
    h, w = image.shape
    region = image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    return float((255 - region.astype(np.int32)).sum()) if region.size else 0.0


def _reading_turns(page, glyphs: Sequence[Glyph]) -> int:
    """Quarter turns that make the page's dominant text direction read left to right."""
    directions: Counter = Counter()
    origin = pymupdf.Point(0, 0) * page.rotation_matrix
    for glyph in glyphs:
        d = pymupdf.Point(*glyph.direction) * page.rotation_matrix - origin
        directions[(round(d.x), round(d.y))] += 1
    if not directions:
        return 0
    return {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}.get(directions.most_common(1)[0][0], 0)


def _ocr_word_boxes(image: np.ndarray, ocr: OcrSettings) -> List[Tuple[str, int, int, int, int]]:
    """OCR words with their boxes (x0, y0, x1, y1) in image pixels."""
    data = _image_to_data(image, 11, ocr)
    words = []
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        if word and float(data["conf"][i]) >= 0:
            x, y = data["left"][i], data["top"][i]
            words.append((word, x, y, x + data["width"][i], y + data["height"][i]))
    return words


def tesseract_available() -> bool:
    try:
        pytesseract.get_tesseract_version()
        return True
    except (pytesseract.TesseractNotFoundError, OSError):
        return False


LIGATURES = ("ffi", "ffl", "ff", "fi", "fl")


def align_word(word: str, count: int) -> Optional[List[str]]:
    """The characters of an OCR word for each of ``count`` glyphs, or None when they do not align.

    A word with as many characters as glyphs gives one character per glyph; a
    word with one or two characters more aligns when it contains exactly one
    f-ligature of that length, which one ligature glyph draws.
    """
    if len(word) == count:
        return list(word)
    for ligature in LIGATURES:
        if len(word) - count == len(ligature) - 1 and word.count(ligature) == 1:
            at = word.index(ligature)
            return list(word[:at]) + [ligature] + list(word[at + len(ligature):])
    return None


def _vote_page(page, glyphs: List[Glyph], table: GlyphTable, claims: Dict[str, Counter], ocr: OcrSettings) -> None:
    """OCR one page and add votes for its glyph shapes and claimed encodings."""
    raster = _render(page, VOTE_DPI, _reading_turns(page, glyphs))
    measured = [(g, raster.box(g.box)) for g in glyphs if g.box is not None]
    blank = {i for i, (_g, box) in enumerate(measured) if _ink(raster.image, box) < 255 * 2}
    centres = [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) for _g, box in measured]
    readings: Dict[int, List[str]] = defaultdict(list)
    for word, x0, y0, x1, y1 in _ocr_word_boxes(raster.image, ocr):
        # a word read with as many characters as there are glyphs in its box gives each glyph a vote
        inside = sorted((i for i, (cx, cy) in enumerate(centres)
                         if i not in blank and x0 - 2 <= cx <= x1 + 2 and y0 - 2 <= cy <= y1 + 2),
                        key=lambda i: centres[i][0])
        chars = align_word(word, len(inside))
        if chars is not None:
            for index, char in zip(inside, chars, strict=True):
                readings[index].append(char)
    for index in blank:
        readings[index].append(" ")
    for glyph in glyphs:
        if glyph.blank:
            table.vote(glyph.shape, " ")
    for index, chars in readings.items():
        for char in chars:
            _count_vote(measured[index][0], char, table, claims, ocr)
    _reread_words(raster, measured, readings, table, claims, ocr)


def _count_vote(glyph: Glyph, char: str, table: GlyphTable, claims: Dict[str, Counter], ocr: OcrSettings) -> None:
    table.vote(glyph.shape, char)
    if glyph.char:
        verdict = claim_vote(glyph.char, char, ocr.scripts)
        if verdict is not None:
            claims[glyph.font][verdict] += 1


def _reread_words(raster: _Raster, measured: List[Tuple[Glyph, Tuple[int, int, int, int]]],
                  readings: Dict[int, List[str]], table: GlyphTable, claims: Dict[str, Counter],
                  ocr: OcrSettings) -> None:
    """Read again, in word context, the words containing glyphs the page OCR did not read.

    Character-level OCR skips some glyphs (a lone ``j`` or ``i``). Those words
    are cut out, stacked into one image and read with one OCR call; a word read
    with exactly as many characters as it has glyphs gives its unread glyphs
    their vote.
    """
    words: List[List[int]] = []
    previous: Optional[Glyph] = None
    for index, (glyph, _box) in enumerate(measured):     # drawing order follows the text runs
        if readings.get(index) == [" "]:
            words.append([])
            previous = None
            continue
        if previous is not None and words and words[-1] and _same_word(previous, glyph):
            words[-1].append(index)
            previous = glyph
            continue
        words.append([index])
        previous = glyph
    unread = {measured[i][0].shape for w in words for i in w if not table.votes.get(measured[i][0].shape)}
    pending = [w for w in words if w and any(measured[i][0].shape in unread for i in w)]
    if not pending:
        return
    crops = []
    for word in pending:
        x0 = min(measured[i][1][0] for i in word) - 4
        y0 = min(measured[i][1][1] for i in word) - 4
        x1 = max(measured[i][1][2] for i in word) + 4
        y1 = max(measured[i][1][3] for i in word) + 4
        h, w = raster.image.shape
        crops.append(raster.image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)])
    gap = max(c.shape[0] for c in crops)
    strip = np.full((sum(c.shape[0] + gap for c in crops) + gap, max(c.shape[1] for c in crops) + 2 * gap), 255,
                    np.uint8)
    rows = []
    y = gap
    for crop in crops:
        strip[y:y + crop.shape[0], gap:gap + crop.shape[1]] = crop
        rows.append((y - gap // 2, y + crop.shape[0] + gap // 2))
        y += crop.shape[0] + gap
    data = _image_to_data(strip, 6, ocr)
    texts: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        if not word:
            continue
        centre = data["top"][i] + data["height"][i] / 2
        row = next((k for k, (top, bottom) in enumerate(rows) if top <= centre < bottom), None)
        if row is not None:
            texts[row].append((data["left"][i], word))
    for row, word in enumerate(pending):
        line = "".join(w for _, w in sorted(texts.get(row, [])))
        chars = align_word(line, len(word))
        if chars is not None:
            for index, char in zip(word, chars, strict=True):
                if measured[index][0].shape in unread:
                    _count_vote(measured[index][0], char, table, claims, ocr)


# --------------------------------------------------------------------------
# Pages and lines
# --------------------------------------------------------------------------

@dataclass
class PageText:
    lines: List[str]
    method: str
    confidence: float


_CJK = "⺀-⿟　-〿぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯"
_CJK_CHAR = re.compile(f"[{_CJK}]")
_CJK_GAP = re.compile(f"(?<=[{_CJK}]) +(?=[{_CJK}])")
_CJK_SPACE = re.compile(f"(?<=[{_CJK}]) +| +(?=[{_CJK}])")
# presentation forms, f-ligatures, CJK radicals and compatibility ideographs
_COMPATIBILITY = re.compile("[⺀-⿟豈-﫿ﬀ-ﭏﭐ-﷿ﹰ-﻾]+")
_NUMBER_SEPARATORS = ".,:/-+%"


def plain_forms(text: str) -> str:
    """Compatibility characters (presentation forms, ligatures, CJK radicals) as plain characters."""
    return _COMPATIBILITY.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)


def _is_mark(char: str) -> bool:
    return bool(char) and all(unicodedata.category(c) in ("Mn", "Mc", "Me") for c in char)


def _strong(char: str) -> Optional[str]:
    kind = unicodedata.bidirectional(char[:1]) if char else ""
    return "R" if kind in ("R", "AL") else "L" if kind == "L" else None


def is_right_to_left(text: str) -> bool:
    """True when most strong characters of ``text`` are right-to-left (Hebrew, Arabic, ...)."""
    counts = Counter(_strong(c) for c in text)
    return counts["R"] > counts["L"]


def _left_to_right(cluster: str) -> bool:
    return unicodedata.bidirectional(cluster[:1]) in ("L", "EN", "AN")


def logical_order(line: str) -> str:
    """A visual (left-to-right) line in logical order when it is right-to-left.

    The line is reversed by character clusters (a letter with its marks); runs
    of left-to-right letters and of numbers with their inner separators keep
    their order. This is a simplified form of the Unicode bidi algorithm for
    single-level right-to-left lines.
    """
    if not is_right_to_left(line):
        return line
    clusters: List[str] = []
    for char in line:
        if clusters and _is_mark(char):
            clusters[-1] += char
        else:
            clusters.append(char)
    clusters.reverse()
    out: List[str] = []
    i, n = 0, len(clusters)
    while i < n:
        if not _left_to_right(clusters[i]):
            out.append(clusters[i])
            i += 1
            continue
        j = i
        while j + 1 < n:
            following = clusters[j + 1]
            if _left_to_right(following):
                j += 1
            elif j + 2 < n and _left_to_right(clusters[j + 2]) and (
                    following in _NUMBER_SEPARATORS
                    or (following == " " and _strong(clusters[j]) == "L" and _strong(clusters[j + 2]) == "L")):
                j += 2
            else:
                break
        out.extend(reversed(clusters[i:j + 1]))
        i = j + 1
    return "".join(out)


def logical_word_order(words: Sequence[str]) -> List[str]:
    """Words of a visual line (each word in logical order, as OCR returns them) in logical order."""
    if not is_right_to_left("".join(words)):
        return list(words)
    reversed_words = list(reversed(words))
    out: List[str] = []
    i = 0
    while i < len(reversed_words):
        if any(_strong(c) == "L" for c in reversed_words[i]):
            j = i
            while j + 1 < len(reversed_words) and any(_strong(c) == "L" for c in reversed_words[j + 1]):
                j += 1
            out.extend(reversed(reversed_words[i:j + 1]))
            i = j + 1
        else:
            out.append(reversed_words[i])
            i += 1
    return out


def build_lines(items: Sequence[Tuple[str, Tuple[float, float], float, Tuple[float, float], float]]) -> List[str]:
    """Group (char, origin, advance, direction, height) items into reading-order lines.

    Items come in drawing order: a combining mark joins the character drawn
    before it. Right-to-left lines are returned in logical order, no space is
    inferred between CJK characters, and compatibility characters are
    returned as plain characters.
    """
    merged: List[Tuple] = []
    for item in items:
        if merged and _is_mark(item[0]) and merged[-1][3] == item[3]:
            merged[-1] = (merged[-1][0] + item[0],) + tuple(merged[-1][1:])
        else:
            merged.append(tuple(item))
    groups: Dict[Tuple[float, float], List] = defaultdict(list)
    for char, (x, y), advance, (dx, dy), height in merged:
        direction = (round(dx, 1), round(dy, 1))
        u, v = x * dx + y * dy, -x * dy + y * dx
        groups[direction].append((v, u, advance, height, char))
    lines: List[str] = []
    for direction in sorted(groups, key=lambda d: (d != (1.0, 0.0), d)):
        entries = sorted(groups[direction])
        heights = [e[3] for e in entries if e[3] > 0]
        tolerance = 0.5 * (statistics.median(heights) if heights else 1.0)
        rows: List[List] = []
        for entry in entries:
            if rows and abs(entry[0] - rows[-1][0][0]) <= tolerance:
                rows[-1].append(entry)
            else:
                rows.append([entry])
        for row in rows:
            row.sort(key=lambda e: e[1])
            text, previous = [], None
            for v, u, advance, height, char in row:
                if previous is not None:
                    gap = u - (previous[1] + previous[2])
                    if gap > 0.25 * max(height, previous[3], 1e-6) and not char.isspace() \
                            and not previous[4].isspace() \
                            and not (_CJK_CHAR.match(previous[4][-1:]) and _CJK_CHAR.match(char[:1])):
                        text.append(" ")
                text.append(char)
                previous = (v, u, advance, height, char)
            line = re.sub(r"\s+", " ", "".join(text)).strip()
            if line:
                lines.append(plain_forms(logical_order(line)))
    return lines


def _ocr_words(image: np.ndarray, ocr: OcrSettings) -> Tuple[List[str], List[float]]:
    """Lines and word confidences (0..1) of an image, by Tesseract's layout analysis."""
    data = _image_to_data(image, 4, ocr)
    rows: Dict[Tuple[int, int, int], List[Tuple[int, str]]] = defaultdict(list)
    confidences: List[float] = []
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        conf = float(data["conf"][i])
        if not word or conf < 0:
            continue
        rows[(data["block_num"][i], data["par_num"][i], data["line_num"][i])].append((data["left"][i], word))
        confidences.append(conf / 100)
    lines = []
    for _, words in sorted(rows.items()):
        line = " ".join(logical_word_order([w for _, w in sorted(words)]))
        lines.append(plain_forms(_CJK_GAP.sub("", line)))
    return lines, confidences


def _orientation_score(confidences: Sequence[float]) -> float:
    return sum(c for c in confidences if c >= 0.6)


def _ocr_page(page, ocr: OcrSettings) -> PageText:
    """Whole-page OCR in the orientation in which the page reads best."""
    probe = _render(page, ORIENTATION_DPI)
    best_turns, best_score = 0, -1.0
    for turns in range(4):
        _, confidences = _ocr_words(np.ascontiguousarray(np.rot90(probe.image, turns)), ocr)
        score = _orientation_score(confidences)
        if score > best_score:
            best_turns, best_score = turns, score
        if turns == 0 and confidences and statistics.mean(confidences) >= 0.85 and len(confidences) >= 5:
            break
    lines, confidences = _ocr_words(_render(page, VOTE_DPI, best_turns).image, ocr)
    return PageText(lines, "ocr", round(statistics.mean(confidences), 3) if confidences else 1.0)


# --------------------------------------------------------------------------
# PCL XL font matching
# --------------------------------------------------------------------------

_XL = {"SetFont": 0x6F, "SetCursor": 0x6B, "SetCursorRel": 0x6C, "Text": 0xA8,
       "BeginFontHeader": 0x4F, "ReadFontHeader": 0x50, "BeginChar": 0x52, "ReadChar": 0x53}
_XL_FONT_NAME, _XL_CHAR_CODE, _XL_CHAR_SIZE = 0xA8, 0xA2, 0xA6
_XL_TEXT_DATA, _XL_X_SPACING, _XL_POINT = 0xAB, 0xAF, 0x4C


def _xl_name(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, bytes)):
        return bytes(int(v) & 0xFF for v in value).decode("latin-1")
    return str(value)


def _xl_codes(value) -> List[int]:
    if isinstance(value, str):
        return list(value.encode("latin-1"))
    if isinstance(value, (list, tuple, bytes)):
        return [int(v) for v in value]
    return []


@dataclass
class XlFont:
    name: str
    truetype: bool = False
    glyphs: Dict[int, Tuple[int, Optional[int]]] = field(default_factory=dict)  # code -> (glyph id, advance)


@dataclass
class XlRun:
    font: str
    codes: List[int]
    x: float
    y: float
    spacing: Optional[List[float]]   # advance after each character, user units
    size: float


def _read_char(data: bytes) -> Optional[Tuple[int, Optional[int]]]:
    """Glyph id and advance width of a downloaded TrueType character.

    PCL XL Feature Reference, character data format 1 (TrueType), big-endian:
    class 0: format, class, size(2), glyph id(2); class 1: ..., left side
    bearing(2), advance width(2), glyph id(2); class 2 adds top side bearing
    and advance height before the glyph id.
    """
    if len(data) < 6 or data[0] != 1:
        return None
    klass = data[1]
    if klass == 0:
        return struct.unpack_from(">H", data, 4)[0], None
    if klass == 1 and len(data) >= 10:
        advance, glyph_id = struct.unpack_from(">HH", data, 6)
        return glyph_id, advance
    if klass == 2 and len(data) >= 14:
        advance = struct.unpack_from(">H", data, 6)[0]
        return struct.unpack_from(">H", data, 12)[0], advance
    return None


def read_pclxl_text(data: bytes) -> Tuple[Dict[str, XlFont], List[List[XlRun]]]:
    """Downloaded fonts and per-page text runs of one PCL XL section."""
    fonts: Dict[str, XlFont] = {}
    pages: List[List[XlRun]] = []
    runs: List[XlRun] = []
    font, size = "", 0.0
    x = y = 0.0
    pending: Optional[Tuple[int, Dict[int, object]]] = None
    header_font: Optional[str] = None
    header = bytearray()
    for operator, attributes in iter_pclxl(data, with_data=True):
        if operator == XL_EMBEDDED_DATA:
            blob = attributes[0]
            assert isinstance(blob, bytes)
            if pending and pending[0] == _XL["ReadChar"] and header_font in fonts:
                char = _read_char(blob)
                code = pending[1].get(_XL_CHAR_CODE)
                if char is not None and isinstance(code, int):
                    fonts[header_font].glyphs[code] = char
            elif pending and pending[0] == _XL["ReadFontHeader"] and header_font in fonts:
                header += blob
                if len(header) >= 5:
                    fonts[header_font].truetype = header[4] == 1   # font scaling technology: TrueType
            continue
        pending = (operator, attributes)
        if operator == _XL["BeginFontHeader"]:
            header_font, header = _xl_name(attributes.get(_XL_FONT_NAME, "")), bytearray()
            fonts.setdefault(header_font, XlFont(header_font))
        elif operator == _XL["BeginChar"]:
            header_font = _xl_name(attributes.get(_XL_FONT_NAME, ""))
            fonts.setdefault(header_font, XlFont(header_font))
        elif operator == _XL["SetFont"]:
            font = _xl_name(attributes.get(_XL_FONT_NAME, font))
            char_size = attributes.get(_XL_CHAR_SIZE)
            size = float(char_size) if isinstance(char_size, (int, float)) else size
        elif operator in (_XL["SetCursor"], _XL["SetCursorRel"]):
            point = attributes.get(_XL_POINT)
            if isinstance(point, tuple) and len(point) == 2:
                if operator == _XL["SetCursor"]:
                    x, y = float(point[0]), float(point[1])
                else:
                    x, y = x + float(point[0]), y + float(point[1])
        elif operator == _XL["Text"]:
            codes = _xl_codes(attributes.get(_XL_TEXT_DATA))
            spacing = attributes.get(_XL_X_SPACING)
            steps = [float(s) for s in spacing] if isinstance(spacing, list) and len(spacing) == len(codes) else None
            runs.append(XlRun(font, codes, x, y, steps, size))
            if steps is not None:
                x += sum(steps)
        elif operator == XL_BEGIN_PAGE:
            runs = []
        elif operator == XL_END_PAGE:
            pages.append(runs)
            runs = []
    return fonts, pages


@dataclass
class CandidateFont:
    path: str
    advances: Dict[int, float]   # glyph id -> advance (em fraction)
    chars: Dict[int, str]        # glyph id -> character
    table: np.ndarray = field(default_factory=lambda: np.zeros(0))  # advance by glyph id, NaN when unmapped
    units: int = 1000            # units per em


@dataclass
class FontMatch:
    """How a downloaded PCL XL font was identified among installed fonts.

    ``candidates`` are the equally good identifications (empty when the font
    is not identified, see ``reason``); ``chars`` maps each downloaded glyph id
    to its character, or to None when its width or the candidates disagree.
    """
    candidates: List[CandidateFont]
    chars: Dict[int, Optional[str]]
    score: float
    reason: str = ""
    advances: Dict[int, float] = field(default_factory=dict)   # glyph id -> advance (em fraction), best match

    @property
    def identified(self) -> bool:
        return bool(self.candidates)

    @property
    def files(self) -> List[str]:
        return list(dict.fromkeys(c.path for c in self.candidates))


_candidate_cache: Dict[str, List[CandidateFont]] = {}


def platform_font_dirs() -> List[str]:
    dirs = []
    if os.name == "nt":
        dirs.append(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(os.path.join(local, "Microsoft", "Windows", "Fonts"))
    else:
        dirs += ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"),
                 os.path.expanduser("~/.local/share/fonts"), "/Library/Fonts",
                 os.path.expanduser("~/Library/Fonts"), "/System/Library/Fonts"]
    return [d for d in dirs if os.path.isdir(d)]


def _font_files(dirs: Iterable[str]) -> List[str]:
    files = []
    for directory in dirs:
        for root, _subdirs, names in os.walk(directory):
            for name in names:
                if name.lower().endswith((".ttf", ".ttc", ".otf")):
                    files.append(os.path.join(root, name))
    return sorted(set(files))


def _sfnt_tables(data: bytes, offset: int) -> Dict[bytes, Tuple[int, int]]:
    count = struct.unpack_from(">H", data, offset + 4)[0]
    tables = {}
    for k in range(count):
        tag, _checksum, start, length = struct.unpack_from(">4sIII", data, offset + 12 + 16 * k)
        tables[tag] = (start, length)
    return tables


def _cmap_glyph_chars(data: bytes, start: int) -> Dict[int, str]:
    """Glyph id -> character from a Unicode cmap subtable (format 12 preferred, else 4)."""
    count = struct.unpack_from(">H", data, start + 2)[0]
    subtables = {}
    for k in range(count):
        platform, encoding, offset = struct.unpack_from(">HHI", data, start + 4 + 8 * k)
        subtables[(platform, encoding)] = start + offset
    chars: Dict[int, str] = {}
    for key in ((3, 10), (0, 4), (0, 6), (3, 1), (0, 3), (0, 1), (0, 0)):
        if key not in subtables:
            continue
        sub = subtables[key]
        fmt = struct.unpack_from(">H", data, sub)[0]
        if fmt == 12:
            groups = struct.unpack_from(">I", data, sub + 12)[0]
            for g in range(groups):
                first, last, gid = struct.unpack_from(">III", data, sub + 16 + 12 * g)
                for cp in range(first, min(last, 0x10FFFF) + 1):
                    chars.setdefault(gid + cp - first, chr(cp))
            return chars
        if fmt == 4:
            segments = struct.unpack_from(">H", data, sub + 6)[0] // 2
            ends = struct.unpack_from(f">{segments}H", data, sub + 14)
            starts = struct.unpack_from(f">{segments}H", data, sub + 16 + 2 * segments)
            deltas = struct.unpack_from(f">{segments}h", data, sub + 16 + 4 * segments)
            ranges_at = sub + 16 + 6 * segments
            ranges = struct.unpack_from(f">{segments}H", data, ranges_at)
            for j in range(segments):
                for cp in range(starts[j], min(ends[j], 0xFFFE) + 1):
                    if ranges[j] == 0:
                        gid = (cp + deltas[j]) & 0xFFFF
                    else:
                        at = ranges_at + 2 * j + ranges[j] + 2 * (cp - starts[j])
                        gid = struct.unpack_from(">H", data, at)[0]
                        gid = (gid + deltas[j]) & 0xFFFF if gid else 0
                    if gid:
                        chars.setdefault(gid, chr(cp))
            return chars
    return chars


def _read_candidate(path: str) -> List[CandidateFont]:
    """Advance widths and characters by glyph id of each TrueType face in a font file."""
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:4] == b"ttcf":
        faces = struct.unpack_from(">I", data, 8)[0]
        offsets = list(struct.unpack_from(f">{faces}I", data, 12))
    else:
        offsets = [0]
    candidates = []
    for offset in offsets:
        tables = _sfnt_tables(data, offset)
        if not all(t in tables for t in (b"head", b"hhea", b"hmtx", b"cmap")):
            continue
        units = struct.unpack_from(">H", data, tables[b"head"][0] + 18)[0] or 1000
        metrics = struct.unpack_from(">H", data, tables[b"hhea"][0] + 34)[0]
        raw = np.frombuffer(data, dtype=">u2", count=2 * metrics, offset=tables[b"hmtx"][0])
        table = raw[0::2].astype(float) / units
        glyph_count = struct.unpack_from(">H", data, tables[b"maxp"][0] + 4)[0] if b"maxp" in tables else 0
        if glyph_count > len(table) and len(table):
            # glyphs beyond the hmtx width table share its last width (TrueType)
            table = np.concatenate([table, np.full(glyph_count - len(table), table[-1])])
        table[table <= 0] = np.nan
        chars = _cmap_glyph_chars(data, tables[b"cmap"][0])
        if chars:
            advances = {gid: float(table[gid]) for gid in chars if gid < len(table) and not np.isnan(table[gid])}
            candidates.append(CandidateFont(f"{path}#{offset}" if len(offsets) > 1 else path, advances, chars, table,
                                            units))
    return candidates


def _candidates(path: str) -> List[CandidateFont]:
    if path not in _candidate_cache:
        try:
            _candidate_cache[path] = _read_candidate(path)
        except (OSError, struct.error, ValueError, IndexError):  # unreadable or unsupported fonts are skipped
            _candidate_cache[path] = []
    return _candidate_cache[path]


def _agreement(glyph_ids: np.ndarray, widths: np.ndarray, candidate: CandidateFont,
               offset: int) -> Tuple[Optional[np.ndarray], float]:
    """Per glyph, whether its advance agrees with the candidate's at one common scale; and that scale."""
    ids = glyph_ids + offset
    inside = (ids >= 0) & (ids < len(candidate.table))
    installed = np.full(len(ids), np.nan)
    installed[inside] = candidate.table[ids[inside]]
    valid = ~np.isnan(installed)
    if valid.sum() < max(FONT_MATCH_MIN_GLYPHS, 0.9 * len(ids)):
        return None, 0.0
    scale = float(np.median(widths[valid] / installed[valid]))
    agree = valid & (np.abs(widths - scale * np.nan_to_num(installed)) <= np.maximum(1.0, 0.01 * widths))
    return agree, scale


def _match_score(glyph_ids: np.ndarray, widths: np.ndarray, candidate: CandidateFont, offset: int) -> float:
    """Share of downloaded glyphs whose advance agrees with the candidate's (up to one common scale)."""
    agree, _scale = _agreement(glyph_ids, widths, candidate, offset)
    return 0.0 if agree is None else float(agree.sum()) / len(glyph_ids)


FONT_MATCH_UNITS = (1000, 1024, 2048, 4096)   # units per em drivers express downloaded widths in
FONT_MATCH_TIE = 0.02


def _plausible_scale(scale: float, candidate: CandidateFont) -> bool:
    """A scale of downloaded widths to the candidate's that is a font unit, not a narrow or wide variant."""
    return any(abs(scale - units) <= 0.01 * units for units in FONT_MATCH_UNITS + (candidate.units,))


def match_font(font: XlFont, candidates: Sequence[str]) -> FontMatch:
    """Identify the installed font a downloaded PCL XL TrueType font was made from, by its advance widths.

    Only plausible unit scales count, so a narrow variant of the font does not
    match. A glyph decodes to a character only when its own width agrees and
    all equally good candidates give it the same character.
    """
    downloaded = {gid: adv for gid, adv in font.glyphs.values() if adv is not None}
    if len(downloaded) < FONT_MATCH_MIN_GLYPHS:
        return FontMatch([], {}, 0.0, f"only {len(downloaded)} glyphs were downloaded, too few to identify it")
    if len(set(downloaded.values())) < 3:
        return FontMatch([], {}, 0.0, "it is a monospace font, whose widths cannot identify it")
    glyph_ids = np.array(sorted(downloaded), dtype=np.int64)
    widths = np.array([downloaded[g] for g in glyph_ids], dtype=float)
    found: List[Tuple[float, CandidateFont, int, np.ndarray]] = []
    for candidate in (c for path in candidates for c in _candidates(path)):
        for offset in range(-4, 5):
            agree, scale = _agreement(glyph_ids, widths, candidate, offset)
            if agree is None:
                continue
            score = float(agree.sum()) / len(glyph_ids)
            if score >= FONT_MATCH_AGREEMENT and _plausible_scale(scale, candidate):
                found.append((score, candidate, offset, agree))
    if not found:
        return FontMatch([], {}, 0.0, "no installed font matches its character widths")
    best = max(f[0] for f in found)
    top = [f for f in found if f[0] >= best - FONT_MATCH_TIE]
    chars: Dict[int, Optional[str]] = {}
    for k, gid in enumerate(glyph_ids):
        # a zero-width glyph (a space the driver advances over itself) has no width to check
        options = {candidate.chars.get(int(gid) + offset) if agree[k] or widths[k] == 0 else None
                   for _score, candidate, offset, agree in top}
        chars[int(gid)] = options.pop() if len(options) == 1 else None
    top.sort(key=lambda f: -f[0])
    _score, first, shift, _agree = top[0]
    advances = {int(gid): float(first.table[gid + shift]) for gid in glyph_ids
                if 0 <= gid + shift < len(first.table) and not np.isnan(first.table[gid + shift])}
    return FontMatch([f[1] for f in top], chars, best, "", advances)


@dataclass
class XlDownload:
    """A font downloaded in a PCL XL section, with its identification."""
    section: int
    name: str
    font: XlFont
    match: Optional[FontMatch]     # None for bitmap fonts


_xl_matches: "OrderedDict[Tuple, List[XlDownload]]" = OrderedDict()


def xl_downloads(data: bytes, font_dirs: Sequence[str]) -> List[XlDownload]:
    """The fonts downloaded by the PCL XL sections of a job, identified against installed fonts (cached)."""
    key = (hashlib.sha256(data).hexdigest(), tuple(font_dirs))
    if key in _xl_matches:
        _xl_matches.move_to_end(key)
        return _xl_matches[key]
    result: List[XlDownload] = []
    candidates: Optional[List[str]] = None
    for section, segment in enumerate(split_jobs(data)):
        if segment.language != "PCLXL":
            continue
        try:
            fonts, _pages = read_pclxl_text(segment.data)
        except PclXlError as exc:
            logger.info("PCL XL fonts could not be read: %s", exc)
            continue
        for name, font in fonts.items():
            if not font.glyphs:
                continue
            match = None
            if font.truetype:
                if candidates is None:
                    candidates = _font_files(list(font_dirs) + platform_font_dirs())
                match = match_font(font, candidates)
            result.append(XlDownload(section, name, font, match))
    _xl_matches[key] = result
    while len(_xl_matches) > _CACHE_SIZE:
        _xl_matches.popitem(last=False)
    return result


def font_match_pages(data: bytes, font_dirs: Sequence[str]) -> Dict[int, PageText]:
    """Text of PCL XL pages whose downloaded fonts decode every glyph, by job page index."""
    result: Dict[int, PageText] = {}
    downloads = xl_downloads(data, font_dirs)
    offset = 0
    for section, segment in enumerate(split_jobs(data)):
        counts = PclPages()
        if segment.language == "PCL5":
            read_pcl5_pages(segment.data, counts)
            offset += counts.page_count
            continue
        if segment.language != "PCLXL":
            continue
        try:
            fonts, pages = read_pclxl_text(segment.data)
        except PclXlError as exc:
            logger.info("PCL XL text could not be read for font matching: %s", exc)
            return result
        matches = {d.name: d.match for d in downloads if d.section == section}
        for index, runs in enumerate(pages):
            used = {run.font for run in runs if run.codes}
            downloaded = used & set(matches)
            if not downloaded or any(matches[name] is None or not matches[name].identified for name in downloaded):
                continue
            items = []
            decoded = True
            for run in runs:
                match = matches.get(run.font)
                x = run.x
                for k, code in enumerate(run.codes):
                    step = run.spacing[k] if run.spacing is not None else 0.55 * run.size
                    width = step
                    if match is not None:
                        glyph_id = fonts[run.font].glyphs.get(code, (None, None))[0]
                        char = match.chars.get(glyph_id) if glyph_id is not None else None
                        if char is None:
                            decoded = False
                            break
                        width = match.advances.get(glyph_id, 0.55) * run.size
                    else:
                        char = chr(code)
                    items.append((char, (x, run.y), min(width, step) if step > 0 else width, (1.0, 0.0), run.size))
                    x += step
                if not decoded:
                    break
            if decoded:
                score = min(matches[name].score for name in downloaded)
                result[offset + index] = PageText(build_lines(items), "font_match", round(score, 3))
        offset += len(pages)
    return result


# --------------------------------------------------------------------------
# Job content
# --------------------------------------------------------------------------

@dataclass
class PageContent:
    number: int
    job: Optional[int]
    lines: List[str]
    method: str
    confidence: float
    text_fingerprint: str
    image_fingerprint: Optional[str] = None
    ink: Optional[Dict[str, float]] = None

    def as_dict(self) -> Dict:
        return {"number": self.number, "job": self.job, "lines": list(self.lines), "method": self.method,
                "confidence": self.confidence, "text_fingerprint": self.text_fingerprint,
                "image_fingerprint": self.image_fingerprint, "ink": dict(self.ink) if self.ink else None}


@dataclass
class PrintJobContent:
    source: str
    renderer: Optional[str]
    renderer_version: Optional[str]
    pages: List[PageContent]

    def as_dict(self) -> Dict:
        return {"source": self.source, "renderer": self.renderer, "renderer_version": self.renderer_version,
                "page_count": len(self.pages), "pages": [p.as_dict() for p in self.pages]}

    def text(self, page: Optional[int] = None) -> str:
        if page is not None:
            return "\n".join(self.page(page).lines)
        return "\f".join("\n".join(p.lines) for p in self.pages)

    def page(self, number: int) -> PageContent:
        if not 1 <= number <= len(self.pages):
            raise AssertionError(f"{self.source} has {len(self.pages)} page(s); page {number} does not exist.")
        return self.pages[number - 1]


def text_fingerprint(lines: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(normalize_lines(lines)).encode("utf-8")).hexdigest()


def image_fingerprint(page) -> str:
    """256-bit difference hash of the page rendered at 36 dpi, as hex."""
    image = _render(page, FINGERPRINT_DPI).image
    small = cv2.resize(image, (17, 16), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def _section_page_counts(path: Path) -> Optional[List[int]]:
    if path.suffix.lower() == ".pdf":
        return None
    data = path.read_bytes()
    counts: List[int] = []
    for segment in split_jobs(data):
        if segment.language is None or not segment.data:
            continue
        pages = PclPages()
        try:
            if segment.language == "PCL5":
                read_pcl5_pages(segment.data, pages)
            elif segment.language == "PCLXL":
                read_pclxl_pages(segment.data, pages)
            elif segment.language == "POSTSCRIPT":
                pages.page_count = read_postscript(segment.data).page_count or 0
            else:
                return None
        except (PclXlError, ValueError):
            return None
        if pages.overlay_macro:
            return None
        counts.append(pages.page_count)
    return counts or None


def job_membership(path: Path, page_count: int) -> List[Optional[int]]:
    """The index of the job each page belongs to, or None for all pages when unknown."""
    counts = _section_page_counts(path)
    if counts is None:
        return [0 if path.suffix.lower() == ".pdf" else None] * page_count
    if sum(counts) != page_count:
        logger.warning("Pages of %s could not be assigned to its jobs: the jobs contain %s page(s), "
                       "the conversion produced %s.", path, sum(counts), page_count)
        return [None] * page_count
    membership: List[Optional[int]] = []
    for index, count in enumerate(counts):
        membership += [index] * count
    return membership


UNIDENTIFIED_FONT_HINT = (
    "Its text is read with OCR. Install the font the document was printed with, or pass its folder as "
    "font_dirs, to read the text exactly. Arial, Times New Roman, Courier New, Verdana, Georgia and Trebuchet MS "
    "are freely available as the Microsoft core fonts (for example the package ttf-mscorefonts-installer).")
SUBSTITUTED_FONT_HINT = ("Install the font, or pass the folder that contains it as font_dirs, to render the job "
                         "with the real font.")


def unidentified_font_message(source, download: "XlDownload") -> str:
    reason = download.match.reason if download.match is not None else "it is a bitmap font"
    return (f"Font '{download.name}' downloaded by {source} ({len(download.font.glyphs)} glyphs) could not be "
            f"identified: {reason}. {UNIDENTIFIED_FONT_HINT}")


_SUBSTITUTING = re.compile(r"^Substituting font (\S+) for (\S+?)\.?\s*$", re.MULTILINE)
_LOADING = re.compile(r"^Loading (\S+) font from (\S+?)\.\.\.", re.MULTILINE)


def renderer_substitutions(log: str) -> Dict[str, str]:
    """Fonts Ghostscript substituted while rendering (requested name -> substitute), from its output."""
    return {requested: substitute for substitute, requested in _SUBSTITUTING.findall(log or "")}


def renderer_loaded_fonts(log: str) -> Dict[str, str]:
    """Fonts Ghostscript loaded while rendering (font name -> file), from its output."""
    return dict(_LOADING.findall(log or ""))


@dataclass
class _JobGlyphs:
    conversion: Conversion
    doc: "pymupdf.Document"
    fonts: Dict[str, FontInfo]
    pages: List[List[Glyph]]
    font_match: Dict[int, PageText]
    warnings: List[str] = field(default_factory=list)


def _open_job(path: Path, font_dirs: Sequence[str]) -> _JobGlyphs:
    conversion = convert_print_job(path, font_dirs=font_dirs)
    doc = pymupdf.open(conversion.pdf)
    fonts: Dict[str, FontInfo] = {}
    pages = [read_glyphs(doc, index, fonts) for index in range(doc.page_count)]
    matched: Dict[int, PageText] = {}
    warnings: List[str] = []
    if path.suffix.lower() == ".pcl":
        try:
            data = path.read_bytes()
            matched = font_match_pages(data, font_dirs)
            warnings += [unidentified_font_message(path, d) for d in xl_downloads(data, font_dirs)
                         if d.match is not None and not d.match.identified]
        except (PclXlError, ValueError) as exc:
            logger.info("Font matching skipped for %s: %s", path, exc)
    for requested, substitute in renderer_substitutions(conversion.log).items():
        warnings.append(f"Font '{requested}' used by {path} is neither embedded nor found and was rendered with "
                        f"'{substitute}' instead. {SUBSTITUTED_FONT_HINT}")
    return _JobGlyphs(conversion, doc, fonts, pages, matched, warnings)


def read_contents(paths: Sequence, font_dirs: Optional[Sequence[str]] = None,
                  fingerprints: bool = False, ink: bool = False,
                  ocr_language: Optional[str] = None) -> List[PrintJobContent]:
    """Read the content of several jobs with one shared glyph table, OCR in ``ocr_language`` (English)."""
    ocr = OcrSettings.for_language(ocr_language)
    font_dirs = list(font_dirs or [])
    jobs = [_open_job(Path(p), font_dirs) for p in paths]
    try:
        for warning in dict.fromkeys(w for job in jobs for w in job.warnings):
            logger.warning(warning)
        return _decode(jobs, fingerprints, ink, ocr)
    finally:
        for job in jobs:
            job.doc.close()


PAGE_CLAIM_AGREEMENT = 0.75    # agreement of a page's font text with its page OCR to keep the font text
LOW_OCR_CONFIDENCE = 0.8


def _without_spaces(lines: Sequence[str]) -> str:
    return "".join("".join(lines).split())


def _decode(jobs: List[_JobGlyphs], fingerprints: bool, ink: bool, ocr: Optional[OcrSettings] = None) \
        -> List[PrintJobContent]:
    ocr = ocr or OcrSettings()
    table = GlyphTable()
    claims: Dict[Tuple[int, str], Counter] = defaultdict(Counter)

    # classify fonts per job: trusted (direct), claimed (needs confirmation), undecodable (vote)
    status: List[Dict[str, str]] = []
    for job in jobs:
        by_font: Dict[str, List[Glyph]] = defaultdict(list)
        for index, page_glyphs in enumerate(job.pages):
            if index in job.font_match:
                continue
            for glyph in page_glyphs:
                by_font[glyph.font].append(glyph)
        job_status = {}
        for name, glyphs in by_font.items():
            if not all(_plausible(g.char) or g.char == " " for g in glyphs):
                job_status[name] = "vote"
            elif font_claim_is_suspicious(glyphs):
                job_status[name] = "claimed"
            else:
                job_status[name] = "direct"
        status.append(job_status)

    # pages read by whole-page OCR: no text layer, glyphs that need OCR but have no measurable shape,
    # or glyphs that need OCR in a script glyph voting cannot decode
    page_ocr: List[Set[int]] = []
    for job_index, job in enumerate(jobs):
        page_ocr.append({index for index, glyphs in enumerate(job.pages) if index not in job.font_match and (
            not glyphs or ((not measurable(glyphs) or ocr.page_ocr)
                           and any(status[job_index].get(g.font) != "direct" for g in glyphs)))})

    def needs_ocr(job_index: int, page_index: int) -> bool:
        job = jobs[job_index]
        if page_index in job.font_match or page_index in page_ocr[job_index]:
            return False
        for glyph in job.pages[page_index]:
            kind = status[job_index].get(glyph.font)
            if kind == "claimed" and sum(claims[(job_index, glyph.font)].values()) < CLAIM_MIN_VOTES:
                return True
            if kind == "vote" and not table.settled(glyph.shape):
                return True
        return False

    def decide_claims() -> None:
        for (job_index, name), counter in claims.items():
            if status[job_index].get(name) != "claimed":
                continue
            total = sum(counter.values())
            if total >= CLAIM_MIN_VOTES:
                status[job_index][name] = "direct" if counter[True] / total >= CLAIM_AGREEMENT else "vote"

    ocr_failure: Optional[OcrUnavailableError] = None
    for job_index, job in enumerate(jobs):
        for page_index, glyphs in enumerate(job.pages):
            if not needs_ocr(job_index, page_index):
                continue
            job_claims: Dict[str, Counter] = defaultdict(Counter)
            try:
                _vote_page(job.doc[page_index], glyphs, table, job_claims, ocr)
            except OcrUnavailableError as exc:
                ocr_failure = exc
                break
            for name, counter in job_claims.items():
                claims[(job_index, name)].update(counter)
            decide_claims()
    # undecided claims: decide with the evidence there is; without any evidence against it, a claim stands
    for (job_index, name), counter in claims.items():
        if status[job_index].get(name) == "claimed" and sum(counter.values()):
            total = sum(counter.values())
            status[job_index][name] = "direct" if counter[True] / total >= CLAIM_AGREEMENT else "vote"
    if ocr_failure is None:
        for job_status in status:
            for name, kind in job_status.items():
                if kind == "claimed":
                    job_status[name] = "direct"

    look_alikes = _resolve_look_alikes(jobs, status, table)
    contents: List[PrintJobContent] = []
    for job_index, job in enumerate(jobs):
        conversion = job.conversion
        membership = job_membership(conversion.source, conversion.page_count)
        inks = ink_coverage(conversion) if ink else None
        pages: List[PageContent] = []
        for page_index, glyphs in enumerate(job.pages):
            number = page_index + 1
            if page_index in job.font_match:
                text = job.font_match[page_index]
            elif page_index in page_ocr[job_index]:
                try:
                    text = _ocr_page(job.doc[page_index], ocr)
                except OcrUnavailableError as exc:
                    raise OcrUnavailableError(
                        f"Page {number} of {conversion.source} has no usable text layer and needs OCR, but "
                        f"Tesseract is not available: {exc}") from exc
                text = _confirmed_font_text(glyphs, text)
            else:
                text = _page_text(job_index, number, conversion.source, glyphs, status, table, ocr_failure,
                                  look_alikes.get((job_index, page_index), {}))
            pages.append(PageContent(
                number, membership[page_index], text.lines, text.method, text.confidence,
                text_fingerprint(text.lines),
                image_fingerprint(job.doc[page_index]) if fingerprints else None,
                inks[page_index] if inks else None))
        renderer = conversion.renderer
        contents.append(PrintJobContent(str(conversion.source), renderer.name if renderer else None,
                                        renderer.version if renderer else None, pages))
    _warn_on_language(contents, ocr)
    return contents


def _confirmed_font_text(glyphs: List[Glyph], text: PageText) -> PageText:
    """The page's own font text when all its characters are plausible and the page OCR confirms it."""
    if not glyphs or not all(_plausible(g.char) or g.char == " " for g in glyphs):
        return text
    claimed = build_lines([(g.char, g.origin, g.advance, g.direction, g.height) for g in glyphs])
    agreement = difflib.SequenceMatcher(None, _without_spaces(claimed), _without_spaces(text.lines),
                                        autojunk=False).ratio()
    if agreement >= PAGE_CLAIM_AGREEMENT:
        return PageText(claimed, "direct", round(agreement, 3))
    return text


def _warn_on_language(contents: Sequence["PrintJobContent"], ocr: OcrSettings) -> None:
    if ocr.language != DEFAULT_LANGUAGE:
        return
    doubtful = [f"{content.source} page {page.number}" for content in contents for page in content.pages
                if page.method in ("ocr", "glyph_vote")
                and (page.confidence < LOW_OCR_CONFIDENCE or any(UNKNOWN_CHAR in line for line in page.lines))]
    if doubtful:
        logger.warning(
            "OCR read %s with low confidence or undecodable characters using English. If the document is not "
            "(only) English, set ocr_language to its Tesseract language(s), for example deu, fra, rus, chi_sim "
            "or deu+eng.", ", ".join(doubtful[:5]) + (" and more" if len(doubtful) > 5 else ""))


LOOK_ALIKES = frozenset("Il1|")
_CAPITALS = frozenset("BDEFHKLMNPRTUVWXYZ")
_ASCENDERS = frozenset("bdhk")


def _same_word(previous: Glyph, glyph: Glyph) -> bool:
    (px, py), (dx, dy) = previous.origin, previous.direction
    u = (glyph.origin[0] - px) * dx + (glyph.origin[1] - py) * dy
    v = -(glyph.origin[0] - px) * dy + (glyph.origin[1] - py) * dx
    height = max(glyph.height, previous.height, 1e-6)
    return (glyph.direction == previous.direction and abs(v) <= 0.2 * height
            and -0.3 * height <= u - previous.advance <= 0.3 * height)


def _rise(glyph: Glyph) -> Optional[float]:
    """Top of the glyph's ink above its baseline, as a share of the font size."""
    if glyph.box is None or glyph.height <= 0:
        return None
    (ox, oy), (dx, dy) = glyph.origin, glyph.direction
    x0, y0, x1, y1 = glyph.box
    top = min(-(x - ox) * dy + (y - oy) * dx for x in (x0, x1) for y in (y0, y1))
    return -top / glyph.height


def _resolve_look_alikes(jobs: List["_JobGlyphs"], status: List[Dict[str, str]],
                         table: GlyphTable) -> Dict[Tuple[int, int], Dict[int, str]]:
    """Decide voted look-alikes (I, l, 1, |) by their neighbours in each word.

    OCR confuses these shapes constantly, and fonts may even draw ``I`` and
    ``l`` identically. The letters around each occurrence tell: ``l`` after a
    lowercase letter (``Total``), ``1`` next to digits. At the start of a word
    before a lowercase letter (``Item`` or ``les``) the glyph's height decides,
    compared with the font's capitals and ascenders; when the font draws them
    alike, the OCR vote stands. Returns, per (job, page), glyph index -> character.
    """
    def char_of(job_index: int, glyph: Glyph) -> str:
        if status[job_index].get(glyph.font) == "direct":
            return glyph.char
        counter = table.votes.get(glyph.shape)
        return counter.most_common(1)[0][0] if counter else UNKNOWN_CHAR

    decided: Dict[Tuple[int, int], Dict[int, str]] = defaultdict(dict)
    for job_index, job in enumerate(jobs):
        heights: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"cap": [], "asc": []})
        for glyphs in job.pages:
            for glyph in glyphs:
                char, rise = char_of(job_index, glyph), _rise(glyph)
                if rise is not None and char in _CAPITALS:
                    heights[glyph.font]["cap"].append(rise)
                elif rise is not None and char in _ASCENDERS:
                    heights[glyph.font]["asc"].append(rise)
        for page_index, glyphs in enumerate(job.pages):
            chars = [char_of(job_index, g) for g in glyphs]
            for i, glyph in enumerate(glyphs):
                if status[job_index].get(glyph.font) == "direct" or chars[i] not in LOOK_ALIKES:
                    continue
                left = chars[i - 1] if i > 0 and _same_word(glyphs[i - 1], glyph) else " "
                right = chars[i + 1] if i + 1 < len(glyphs) and _same_word(glyph, glyphs[i + 1]) else " "
                if left.islower():
                    decided[(job_index, page_index)][i] = "l"
                elif left.isdigit() or (not left.isalpha() and right.isdigit()):
                    decided[(job_index, page_index)][i] = "1"
                elif not left.isalpha() and right.islower():
                    reference, rise = heights[glyph.font], _rise(glyph)
                    if reference["cap"] and reference["asc"] and rise is not None:
                        cap, ascender = statistics.median(reference["cap"]), statistics.median(reference["asc"])
                        if abs(ascender - cap) > 0.02:
                            decided[(job_index, page_index)][i] = "I" if abs(rise - cap) < abs(rise - ascender) \
                                else "l"
    return decided


def _page_text(job_index: int, number: int, source: Path, glyphs: List[Glyph], status: List[Dict[str, str]],
               table: GlyphTable, ocr_failure: Optional[OcrUnavailableError],
               look_alikes: Optional[Dict[int, str]] = None) -> PageText:
    items = []
    voted = confident = 0
    for index, glyph in enumerate(glyphs):
        kind = status[job_index].get(glyph.font, "vote")
        if kind == "claimed" and ocr_failure is not None:
            raise OcrUnavailableError(
                f"Page {number} of {source} uses fonts whose text must be confirmed with OCR, but Tesseract is "
                f"not available: {ocr_failure}")
        if kind == "direct":
            char = glyph.char
        else:
            if ocr_failure is not None:
                raise OcrUnavailableError(
                    f"Page {number} of {source} uses downloaded fonts that can only be decoded with OCR, but "
                    f"Tesseract is not available: {ocr_failure}")
            char, sure = table.resolve(glyph.shape)
            char = (look_alikes or {}).get(index, char)
            voted += 1
            confident += sure
        items.append((char, glyph.origin, glyph.advance, glyph.direction, glyph.height))
    lines = build_lines(items)
    if not voted:
        return PageText(lines, "direct", 1.0)
    if not confident and not any(ch.strip(UNKNOWN_CHAR + " ") for line in lines for ch in line):
        raise AssertionError(f"The text of page {number} of {source} could not be decoded.")
    return PageText(lines, "glyph_vote", round(confident / voted, 3))


# --------------------------------------------------------------------------
# Ink coverage and colour
# --------------------------------------------------------------------------

_INKCOV = re.compile(r"^\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+CMYK OK", re.MULTILINE)


def ink_coverage(conversion: Conversion) -> List[Dict[str, float]]:
    """Per-page CMYK pixel coverage (fractions of the page area) from Ghostscript's inkcov device."""
    renderer = conversion.renderer
    source = conversion.source
    if renderer is None:
        command = find_ghostscript()
        if not command:
            raise AssertionError("No ghostscript executable found in path. Please install ghostscript")
        renderer = Renderer("Ghostscript", command, renderer_version(command))
    args = _renderer_args(renderer, "a4", "inkcov", "-", source, conversion.font_dirs)
    output = run_print_job_renderer(args, renderer.name, source)
    values = [{"c": float(c), "m": float(m), "y": float(y), "k": float(k)} for c, m, y, k in _INKCOV.findall(output)]
    require_rendered_pages(len(values), renderer.name, source, output)
    if len(values) != conversion.page_count:
        raise AssertionError(f"Ink coverage of {source} was measured for {len(values)} page(s), but the job has "
                             f"{conversion.page_count}.")
    return values


def coloured_pages(path, page: Optional[int] = None) -> List[int]:
    """Numbers of the pages whose rendered pixels contain colour."""
    conversion = convert_print_job(path)
    coloured = []
    with pymupdf.open(conversion.pdf) as doc:
        numbers = [page] if page is not None else range(1, doc.page_count + 1)
        for number in numbers:
            if not 1 <= number <= doc.page_count:
                raise AssertionError(f"{path} has {doc.page_count} page(s); page {number} does not exist.")
            pix = doc[number - 1].get_pixmap(dpi=MONOCHROME_DPI, colorspace=pymupdf.csRGB, alpha=False)
            rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(np.int16)
            spread = rgb.max(axis=2) - rgb.min(axis=2)
            if np.count_nonzero(spread > COLOUR_SPREAD) > COLOUR_PIXEL_SHARE * spread.size:
                coloured.append(number)
    return coloured


def ink_differences(reference: List[Dict[str, float]], candidate: List[Dict[str, float]],
                    tolerance: float) -> List[str]:
    differences = []
    if len(reference) != len(candidate):
        differences.append(f"page count {len(reference)} → {len(candidate)}")
    for number, (ref, cand) in enumerate(zip(reference, candidate, strict=False), start=1):
        for channel in ("c", "m", "y", "k"):
            if abs(ref[channel] - cand[channel]) > tolerance:
                differences.append(f"page {number}: {channel.upper()} {ref[channel]:.5f} → {cand[channel]:.5f}")
    return differences


# --------------------------------------------------------------------------
# Text comparison
# --------------------------------------------------------------------------

def _comparable(text: str) -> str:
    """Whitespace collapsed, no spaces next to CJK characters, compatibility characters as plain ones."""
    return _CJK_SPACE.sub("", plain_forms(re.sub(r"\s+", " ", text).strip()))


def normalize_lines(lines: Sequence[str], ignore_patterns: Sequence["re.Pattern"] = (),
                    case_sensitive: bool = True) -> List[str]:
    result = []
    for line in lines:
        line = _comparable(line)
        if not line or any(p.search(line) for p in ignore_patterns):
            continue
        result.append(line if case_sensitive else line.casefold())
    return result


def pair_pages(reference: Sequence[PageContent], candidate: Sequence[PageContent]) \
        -> List[Tuple[Optional[int], Optional[int]]]:
    """Page pairs (reference index, candidate index) to compare; None marks an unmatched page.

    Pairs by position; content-based alignment can replace this function.
    """
    count = max(len(reference), len(candidate))
    return [(i if i < len(reference) else None, i if i < len(candidate) else None) for i in range(count)]


def _describe(page: PageContent) -> str:
    if page.method in ("direct",):
        return page.method
    return f"{page.method}, confidence {page.confidence:.2f}"


def compare_text(reference: PrintJobContent, candidate: PrintJobContent, ignore_patterns: Sequence[str] = (),
                 case_sensitive: bool = True, similarity: float = 1.0,
                 pairing: Callable = pair_pages) -> List[str]:
    """Differences between the page texts of two jobs, as report lines."""
    if not 0 <= similarity <= 1:
        raise ValueError(f"similarity must be between 0 and 1, got {similarity}")
    patterns = [re.compile(p) for p in ignore_patterns]
    report: List[str] = []
    if len(reference.pages) != len(candidate.pages):
        report.append(f"page count {len(reference.pages)} → {len(candidate.pages)}")
    for ref_index, cand_index in pairing(reference.pages, candidate.pages):
        if ref_index is None or cand_index is None:
            index = ref_index if ref_index is not None else cand_index
            assert index is not None
            side = "reference" if ref_index is not None else "candidate"
            report.append(f"page {index + 1}: only in the {side}")
            continue
        ref_page, cand_page = reference.pages[ref_index], candidate.pages[cand_index]
        ref_lines = normalize_lines(ref_page.lines, patterns, case_sensitive)
        cand_lines = normalize_lines(cand_page.lines, patterns, case_sensitive)
        if ref_lines == cand_lines:
            continue
        ratio = difflib.SequenceMatcher(None, "\n".join(ref_lines), "\n".join(cand_lines), autojunk=False).ratio()
        if similarity < 1 and ratio >= similarity:
            continue
        label = f"page {ref_index + 1}" if ref_index == cand_index else f"page {ref_index + 1}/{cand_index + 1}"
        report.append(f"{label}: similarity {ratio:.3f} (reference: {_describe(ref_page)}; "
                      f"candidate: {_describe(cand_page)})")
        for line in difflib.ndiff(ref_lines, cand_lines):
            if line.startswith(("- ", "+ ")):
                report.append(f"{label}: {line}")
    return report


def text_contains(content: PrintJobContent, expected: Sequence[str], page: Optional[int] = None,
                  regex: bool = False) -> List[str]:
    """The expected values not found in the job's text (or the text of one page)."""
    pages = [content.page(page)] if page is not None else content.pages
    texts = ["\n".join(normalize_lines(p.lines)) for p in pages]
    missing = []
    for value in expected:
        if regex:
            pattern = re.compile(value, re.MULTILINE)
            found = any(pattern.search(t) for t in texts)
        else:
            needle = _comparable(value)
            found = any(needle in t for t in texts)
        if not found:
            missing.append(value)
    return missing
