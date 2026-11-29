import logging
import os
import re
import shutil
from pathlib import Path
from pprint import pformat
from typing import Any, Dict, List, Optional, Union
from assertionengine import AssertionOperator, verify_assertion
from deepdiff import DeepDiff
from robot.api import logger as robot_logger
from robot.api.deco import keyword, not_keyword
from robot.libraries.BuiltIn import BuiltIn, RobotNotRunningError
from robot.utils import is_truthy
from DocTest.Downloader import is_url, download_file_from_url
from DocTest.PrintJobContent import (coloured_pages, compare_text, convert_print_job, ink_coverage,
                                     ink_differences, read_contents, text_contains, warn_on_renderer_mismatch)
from DocTest.PrintJobFonts import read_fonts
from DocTest.PrintJobParsing import count_postscript_pages, read_pcl_pages, read_postscript
from DocTest.PrintJobTicket import read_ticket, ticket_differences, ticket_mismatches
from DocTest.ResultWriter import RESULT_LOG_PREFIX, ComparisonResultWriter, result_json_enabled, robot_variable

logger = logging.getLogger(__name__)

ROBOT_AUTO_KEYWORDS = False

# Values that differ on every run of the same job (DSC comments and PJL
# variables / key=value attributes); compared case-insensitively.
DEFAULT_IGNORED_PROPERTIES = (
    "CreationDate", "Title", "For", "Routing", "Invocation",
    "NAME", "JOBNAME", "USERNAME", "USERID", "HOSTID", "HOSTNAME",
    "LHOSTID", "LHOSTJOBID", "UPN", "DATE", "TIME",
)

_PJL_PAIR = re.compile(r'\b([A-Za-z][A-Za-z0-9_:]*)\s*=\s*("[^"]*"|\S+)')
_EMPTY_PJL = re.compile(r"(?i)^@PJL(\s+(SET|DEFAULT))?$")


class PrintJob(object):


    def __init__(self, jobtype, properties):
        self.jobtype = jobtype
        self.properties = properties

@not_keyword
def chop(text, prefix=None, suffix=None):
    if prefix is not None:
        text=re.sub(prefix, '', text)
    if suffix is not None:
        text=re.sub(suffix, '', text)
    return text


def _read_bytes(filename):
    if is_url(filename):
        filename = download_file_from_url(filename)
    with open(filename, "rb") as f:
        return filename, f.read()


@keyword
def get_pcl_print_job(filename):
    """
    Parses a pcl file and returns a PrintJob object.

    ``filename`` is a pcl file. It can be a local file or a url.

    Both PCL 5 and PCL XL (PCL 6) jobs are supported, including jobs that
    contain several PJL-delimited sections. The returned properties are:

    - ``pcl_commands``: page-setup commands per page, as dictionaries with
      ``page``, ``property`` and ``value``. The properties are
      ``paper_format``, ``paper_source``, ``page_orientation``, ``duplex``
      and ``copies``. Values are reported as the job states them: PCL 5
      command values (e.g. paper format ``26`` for A4), PCL XL attribute
      values (e.g. media size ``2`` for A4) and duplex ``simplex``,
      ``duplex_horizontal`` or ``duplex_vertical`` for PCL XL.
    - ``page_count``: number of pages the job prints.
    - ``language``: page-description language of every section
      (``PCL5`` or ``PCLXL``).
    """
    _, data = _read_bytes(filename)
    pages = read_pcl_pages(data)
    return PrintJob('pcl', [
        {'property': 'pcl_commands', 'value': pages.commands},
        {'property': 'page_count', 'value': pages.page_count},
        {'property': 'language', 'value': pages.languages},
    ])

@keyword
def get_postscript_print_job(filename):
    """
    Parses a postscript file and returns a PrintJob object.

    ``filename`` is a postscript file. It can be a local file or a url.

    Jobs wrapped in PJL, with any line endings and with or without the
    optional DSC sections are supported. The returned properties are:

    - ``pjl_commands``: the ``@PJL`` lines around the job.
    - ``header``: the header comments (``Version`` holds the ``%!`` line).
    - ``features``: requested document features, e.g. ``*Duplex``.
    - ``pages``: page comments and page features per page.
    - ``trailer``: the trailer comments.
    - ``page_count``: number of pages. A job without ``%%Page`` comments
      is interpreted with Ghostscript to count its pages; without
      Ghostscript such a job raises an error.
    """
    path, data = _read_bytes(filename)
    job = read_postscript(data)
    page_count = job.page_count
    if page_count is None:
        page_count = count_postscript_pages(path)

    properties = []
    properties.append({'property':'pjl_commands', 'value':job.pjl_commands})
    properties.append({'property':'header', 'value':job.header})
    properties.append({'property':'features', 'value':job.features})
    properties.append({'property':'pages', 'value':job.pages})
    properties.append({'property':'trailer', 'value':job.trailer})
    properties.append({'property':'page_count', 'value':page_count})
    postscript_printjob = PrintJob('postscript', properties)
    return postscript_printjob

@keyword
def compare_print_jobs(type, reference_file, test_file, ignore_properties: Union[List[str], str, None] = None):
    """Compares several print job metadata/properties of ``reference_file`` and ``test_file``.

        ``type`` can either be ``pcl`` or ``ps`` (postscript).

        The compared properties depend on the ``type``.

            PCL (PCL 5 and PCL XL)

                - Paper Source
                - Copies
                - Duplex
                - Page Orientation
                - Paper Format
                - Page Count
                - Language

            Postscript

                - PJL Commands
                - Header
                - Features
                - Pages
                - Trailer
                - Page Count

        Values that change on every run of the same job are ignored by
        default: the DSC comments ``CreationDate``, ``Title``, ``For``,
        ``Routing`` and ``Invocation``, and the PJL values ``NAME``,
        ``JOBNAME``, ``USERNAME``, ``USERID``, ``HOSTID``, ``HOSTNAME``,
        ``LHOSTID``, ``LHOSTJOBID``, ``UPN``, ``DATE`` and ``TIME``.

        ``ignore_properties`` names further properties to ignore: a list or
        a comma-separated string of property groups (e.g. ``trailer``), DSC
        comment or feature names (e.g. ``Creator``, ``*InputSlot``) or PJL
        variables. Names are matched case-insensitively and extend the
        defaults.

        Result is passed if all properties are equal.

        ``reference_file`` and ``test_file`` may be .ps or .pcl files


        With ``${DOCTEST_RESULT_JSON}`` set to true, the keyword writes a result sidecar for the review dashboard, with its findings grouped per page.

        Examples:
        | `Compare Print Jobs`    pcl    reference.pcl    candidate.pcl    #Performs a property comparison of both files
        | `Compare Print Jobs`    ps    reference.ps    candidate.ps    #Performs a property comparison of both files
        | `Compare Print Jobs`    ps    reference.ps    candidate.ps    ignore_properties=Creator,trailer    #Also ignores the Creator comment and the trailer


        """
    if type=='ps':
        reference_print_job = get_postscript_print_job(reference_file)
        test_print_job = get_postscript_print_job(test_file)
    elif type=='pcl':
        reference_print_job = get_pcl_print_job(reference_file)
        test_print_job = get_pcl_print_job(test_file)
    else:
        raise ValueError(
            f"Unsupported print job type '{type}'. Supported types are: 'pcl', 'ps'."
        )
    differences = property_differences(reference_print_job, test_print_job, ignore_properties)
    _write_print_job_result("Compare Print Jobs", reference_file, test_file,
                            {"type": type, "ignore_properties": ignore_properties},
                            property_facets(differences))
    if differences:
        raise AssertionError('The compared print jobs are different.')


def _normalize_name(name):
    return str(name).strip().lstrip("*").lower()


def _ignored_names(ignore_properties):
    names = set(_normalize_name(n) for n in DEFAULT_IGNORED_PROPERTIES)
    if ignore_properties:
        if isinstance(ignore_properties, str):
            ignore_properties = ignore_properties.split(",")
        names.update(_normalize_name(n) for n in ignore_properties if str(n).strip())
    return names


def _filter_pjl(line, ignored):
    filtered = _PJL_PAIR.sub(
        lambda m: "" if _normalize_name(m.group(1)) in ignored else m.group(0), line)
    filtered = re.sub(r"\s+", " ", filtered).strip()
    return None if _EMPTY_PJL.match(filtered) else filtered


def _filter_entry(entry, ignored):
    if isinstance(entry, dict):
        name = entry.get("property", entry.get("feature"))
        if name is not None and _normalize_name(name) in ignored:
            return None
        return entry
    if isinstance(entry, str) and entry.upper().startswith("@PJL"):
        return _filter_pjl(entry, ignored)
    return entry


def _apply_ignores(properties, ignored):
    result = []
    for item in properties:
        if _normalize_name(item["property"]) in ignored:
            continue
        value = item["value"]
        if isinstance(value, list):
            value = [e for e in (_filter_entry(e, ignored) for e in value) if e is not None]
        result.append({"property": item["property"], "value": value})
    return result


def _as_list(value):
    return value if isinstance(value, list) else [value]


def compare_properties(reference_print_job, test_print_job, ignore_properties=None):
    if property_differences(reference_print_job, test_print_job, ignore_properties):
        raise AssertionError('The compared print jobs are different.')


@not_keyword
def property_differences(reference_print_job, test_print_job, ignore_properties=None) -> List[Dict]:
    """Differing properties of two print jobs, as ``{file, property, value}``
    dictionaries (``file`` is ``reference``, ``test`` or ``both``); logged as well."""
    properties_are_equal = True
    list_difference = []
    ignored = _ignored_names(ignore_properties)
    reference_properties = _apply_ignores(reference_print_job.properties, ignored)
    test_properties = _apply_ignores(test_print_job.properties, ignored)
    robot_logger.info("Reference File:")
    robot_logger.info(pformat(reference_properties))

    robot_logger.info("Candidate File:")
    robot_logger.info(pformat(test_properties))

    robot_logger.info(pformat(DeepDiff(reference_properties, test_properties, verbose_level=2)))
    for reference_property_item in reference_properties:
        test_property_item = next((item for item in test_properties if item["property"] == reference_property_item["property"]), None)
        if test_property_item is None:
            properties_are_equal = False
            for x in _as_list(reference_property_item['value']):
                list_difference.append({'file':'reference', 'property':reference_property_item['property'], 'value':x})
            continue
        if reference_property_item['value']!=test_property_item['value']:
            properties_are_equal = False
            reference_values = _as_list(reference_property_item['value'])
            test_values = _as_list(test_property_item['value'])
            before = len(list_difference)

            for x in reference_values:
                if x not in test_values:
                    list_difference.append({'file':'reference', 'property':reference_property_item['property'], 'value':x})

            for x in test_values:
                if x not in reference_values:
                    list_difference.append({'file':'test', 'property':test_property_item['property'], 'value':x})

            if len(list_difference) == before:
                list_difference.append({'file':'both', 'property':reference_property_item['property'],
                                        'value':'same entries in a different order or multiplicity'})

    reference_property_names = {item["property"] for item in reference_properties}
    for test_property_item in test_properties:
        if test_property_item["property"] not in reference_property_names:
            properties_are_equal = False
            for x in _as_list(test_property_item['value']):
                list_difference.append({'file':'test', 'property':test_property_item['property'], 'value':x})

    if not properties_are_equal:
        robot_logger.info(pformat(list_difference))
    return list_difference

@keyword
def check_print_job_property(print_job, property, value):
    """Checks if one specific ``property`` of a ``print_job`` file has an expected ``value``.

        ``print_job`` is a print job returned by `Get Pcl Print Job` or
        `Get Postscript Print Job`.

        The possible ``property`` depends on the type of the print job.

            PCL

                - pcl_commands (Paper Source, Copies, Duplex, Page Orientation, Paper Format per page)
                - page_count
                - language

            Postscript

                - pjl_commands
                - header
                - features
                - pages
                - trailer
                - page_count

        For list properties the check passes if ``value`` is one of the
        entries. For ``page_count`` the check passes if the count equals
        ``value``.

        Examples:

        | ${value1} =     Create Dictionary     page=1     property=copies     value=1
        | ${value2} =     Create Dictionary     page=1     property=paper_source     value=2
        | `Check Print Job Property`     ${pcl_print_job}     pcl_commands     ${value1}
        | `Check Print Job Property`     ${pcl_print_job}     pcl_commands     ${value2}
        | `Check Print Job Property`     ${pcl_print_job}     page_count     2

        | ${value1} =     Create Dictionary     property=Copyright     value=ExampleCompany Inc.
        | ${value2} =     Create Dictionary     property=LanguageLevel     value=2
        | `Check Print Job Property`     ${postscript_print_job}     header     ${value1}
        | `Check Print Job Property`     ${postscript_print_job}     header     ${value2}

        """

    test_property_item = next((item for item in print_job.properties if item["property"] == property), None)
    if not test_property_item:
        raise AssertionError('The property does not exist:', property, value)
    actual = test_property_item['value']
    matches = value in actual if isinstance(actual, list) else str(value) == str(actual)
    if not matches:
        robot_logger.info(f"Expected property: {property}\n\nExpected value:\n{pformat(value)}\n\nActual value:\n{pformat(test_property_item['value'])}")
        raise AssertionError('The print job property check failed.')

def _ticket(print_job, mapping=None):
    if isinstance(print_job, dict):
        return print_job
    path, data = _read_bytes(print_job)
    return read_ticket(path, data, mapping).as_dict()


@keyword
def get_print_job_ticket(print_job, mapping: Union[Dict, str, None] = None):
    """Returns the normalized print settings ("job ticket") of a PCL 5, PCL XL or PostScript job.

    ``print_job`` is a print file (local path or url).

    The ticket is a dictionary:

    - ``languages``: page-description languages of the job (``PCL5``, ``PCLXL``, ``POSTSCRIPT``)
    - ``page_count``: number of pages
    - ``job``: ``resolution`` and ``color_mode``
    - ``pjl``: every PJL ``SET``/``DEFAULT`` variable of the job
    - ``pages``: one entry per page with ``paper_size``, ``orientation``, ``duplex``,
      ``copies``, ``input_tray``, ``output_bin`` and ``media_type``, plus the
      ``sources`` and ``raw`` values each setting was taken from
    - ``settings_source``: which inputs were used; for PostScript it states
      whether the page-device requests could be read with Ghostscript

    Each page shows the settings in effect when it prints: PJL defaults,
    overridden by the commands of the page-description language, carried
    forward from page to page until changed or reset.

    Values are normalized so jobs in different languages are comparable:
    paper sizes as names (``A4``, ``Letter``, ...) or ``<w>x<h>mm``,
    orientation ``portrait``/``landscape``/``reverse_portrait``/``reverse_landscape``,
    duplex ``simplex``/``long_edge``/``short_edge``. Trays, bins and media use
    generic names where the language defines them (``auto``, ``manual``,
    ``envelope``) and otherwise a language-qualified raw value such as
    ``pcl5:4`` or ``ps:Tray2``. A setting the job leaves to the printer is
    ``unspecified``.

    ``mapping`` translates printer-specific values into your own names: a
    dictionary or the path of a JSON file with the sections ``input_tray``,
    ``output_bin`` and ``media_type``, e.g.
    ``{"input_tray": {"pcl5:4": "drawer2", "ps:Tray2": "drawer2"}}``.

    Examples:
    | ${ticket}    `Get Print Job Ticket`    invoice.pcl
    | Should Be Equal    ${ticket}[pages][0][duplex]    long_edge
    """
    return _ticket(print_job, mapping)


@keyword
def compare_print_job_tickets(reference, candidate, ignore_properties: Union[List[str], str, None] = None,
                              mapping: Union[Dict, str, None] = None):
    """Compares the normalized print settings of two print jobs, page by page.

    ``reference`` and ``candidate`` are print files (or tickets returned by
    `Get Print Job Ticket`). They may use different languages, e.g. a PCL 5
    job and its PostScript or PCL XL rendition.

    Compared are the page count, ``resolution``, ``color_mode``, every PJL
    variable and all page settings. The keyword fails with one line per
    difference, e.g. ``page 3: input_tray tray2 → tray1``.

    The run-specific PJL values ignored by `Compare Print Jobs` are ignored
    here too. ``ignore_properties`` names more: settings (``input_tray``),
    ``pjl`` for all PJL variables, or single PJL variables.

    Different drivers emit different PJL, so cross-language comparisons
    usually ignore the job-level values:

    With ``${DOCTEST_RESULT_JSON}`` set to true, the keyword writes a result sidecar for the review dashboard, with its findings grouped per page.

    Examples:
    | `Compare Print Job Tickets`    reference.pcl    candidate.pcl
    | `Compare Print Job Tickets`    invoice.pcl    invoice.ps    ignore_properties=pjl,resolution,color_mode
    """
    reference_ticket = _ticket(reference, mapping)
    candidate_ticket = _ticket(candidate, mapping)
    robot_logger.info("Reference ticket:\n" + pformat(reference_ticket))
    robot_logger.info("Candidate ticket:\n" + pformat(candidate_ticket))
    differences = ticket_differences(reference_ticket, candidate_ticket, _ignored_names(ignore_properties))
    _write_print_job_result("Compare Print Job Tickets", reference, candidate,
                            {"ignore_properties": ignore_properties,
                             "mapping": mapping if isinstance(mapping, str) else (None if mapping is None else "dict")},
                            findings_facets("ticket", differences))
    if differences:
        robot_logger.info("\n".join(differences))
        shown = differences[:20]
        if len(differences) > 20:
            shown.append(f"... and {len(differences) - 20} more")
        raise AssertionError("The compared print job tickets are different:\n" + "\n".join(shown))


@keyword
def print_job_ticket_should_contain(print_job, page: Optional[int] = None,
                                    mapping: Union[Dict, str, None] = None, **expected):
    """Checks expected print settings of a print job without a reference file.

    ``print_job`` is a print file or a ticket from `Get Print Job Ticket`.
    Name the expected settings as arguments: page settings (``paper_size``,
    ``orientation``, ``duplex``, ``copies``, ``input_tray``, ``output_bin``,
    ``media_type``) are checked on every page, or only on ``page``; job
    settings (``resolution``, ``color_mode``, ``page_count``) on the job.
    Values are compared case-insensitively.

    Examples:
    | `Print Job Ticket Should Contain`    statement.pcl    duplex=long_edge    paper_size=A4
    | `Print Job Ticket Should Contain`    statement.pcl    page=1    input_tray=auto
    """
    if not expected:
        raise ValueError("Name at least one expected setting, e.g. duplex=long_edge.")
    ticket = _ticket(print_job, mapping)
    mismatches = ticket_mismatches(ticket, expected, page)
    if mismatches:
        raise AssertionError("The print job ticket does not contain the expected settings:\n"
                             + "\n".join(mismatches))


# --------------------------------------------------------------------------
# Page content: text, ink coverage, PDF form
# --------------------------------------------------------------------------

_PAGE_PREFIX = re.compile(r"^page (\d+)(?:/(\d+))?:\s*")


def _facet(facet: str, page: Optional[int], lines: List[str], data: Dict) -> Dict:
    where = f"page {page}" if page is not None else "job"
    count = len(lines)
    description = lines[0] if count == 1 else f"{where}: {count} differences"
    return {"facet": facet, "description": description, "details": "\n".join(lines),
            "data": dict(data, page=page)}


@not_keyword
def findings_facets(facet: str, findings: List[str]) -> List[Dict]:
    """Group report lines into one facet per page (``page N: …``; for pages
    paired as ``page N/M:`` the reference page counts) and one job-level facet."""
    pages: Dict[int, List[str]] = {}
    job: List[str] = []
    for line in findings:
        match = _PAGE_PREFIX.match(line)
        if match:
            pages.setdefault(int(match.group(1)), []).append(line)
        else:
            job.append(line)
    facets = [_facet(facet, None, job, {"differences": job})] if job else []
    for page in sorted(pages):
        facets.append(_facet(facet, page, pages[page], {"differences": pages[page]}))
    return facets


def _property_line(difference: Dict) -> str:
    value = difference.get("value")
    if isinstance(value, dict) and "property" in value:
        return f"{difference.get('file')}: {value.get('property')} = {value.get('value')}"
    return f"{difference.get('file')}: {difference.get('property')} = {value}"


@not_keyword
def property_facets(differences: List[Dict]) -> List[Dict]:
    """Group property differences by the page their value names; the rest
    (page count, language, job-level comments) forms the job-level facet."""
    pages: Dict[int, List[Dict]] = {}
    job: List[Dict] = []
    for difference in differences:
        value = difference.get("value")
        page = value.get("page") if isinstance(value, dict) else None
        if page is not None and str(page).isdigit():
            pages.setdefault(int(page), []).append(difference)
        else:
            job.append(difference)
    facets = []
    if job:
        facets.append(_facet("properties", None, [_property_line(d) for d in job], {"differences": job}))
    for page in sorted(pages):
        facets.append(_facet("properties", page, [_property_line(d) for d in pages[page]],
                             {"differences": pages[page]}))
    return facets


def _input_descriptor(original, local: Optional[str] = None) -> Dict:
    """Descriptor of a compared input: no path for a ticket dictionary, the
    URL for a downloaded input (with its local copy when one was made)."""
    if isinstance(original, dict):
        return {"path": None}
    if is_url(str(original)):
        return {"path": local, "url": str(original)}
    return {"path": str(local or original)}


def _write_print_job_result(keyword_name: str, reference, candidate, settings: Dict, facets: List[Dict],
                            local=(None, None)) -> None:
    """Write the sidecar of a print-job comparison when ``${DOCTEST_RESULT_JSON}`` is true."""
    if not result_json_enabled(None):
        return
    output_dir = robot_variable("${OUTPUT DIR}")
    writer = ComparisonResultWriter(Path(output_dir) if output_dir else Path.cwd(), keyword=keyword_name,
                                    library="DocTest.PrintJobTests",
                                    pabot_index=robot_variable("${PABOTQUEUEINDEX}"))
    rel_path = writer.write(status="FAIL" if facets else "PASS",
                            reference=_input_descriptor(reference, local[0]),
                            candidate=_input_descriptor(candidate, local[1]),
                            settings=settings, facets=facets,
                            notes=["Print-job comparisons record their findings as facets."])
    robot_logger.info(f"{RESULT_LOG_PREFIX} {rel_path}")


def _local(print_job) -> str:
    return download_file_from_url(print_job) if is_url(print_job) else str(print_job)


def _string_list(value) -> List[str]:
    """A list argument that also accepts a single string (one item, never split)."""
    if value is None or value == "":
        return []
    if isinstance(value, (str, os.PathLike)):
        return [str(value)]
    return [str(part) for part in value]


@keyword
def get_print_job_text(print_job, page: Optional[int] = None,
                       assertion_operator: Optional[AssertionOperator] = None, assertion_expected: Any = None,
                       message: Optional[str] = None, font_dirs: Union[List[str], str, None] = None,
                       ocr_language: Optional[str] = None):
    """Returns the text of a PCL 5, PCL XL or PostScript job (or a PDF), optionally asserting it.

    ``print_job`` is a print file (local path or url). The text is returned
    line by line in reading order; pages are separated by a form feed
    (``\\f``). With ``page``, only the text of that page (1-based) is returned.

    Text drawn with fonts the driver downloaded is decoded first, because
    drivers number their characters arbitrarily. Every page is read with the
    first method that can decode it:

    - ``direct``: fonts whose character codes are real characters;
    - ``font_match``: PCL XL TrueType fonts identified by their character
      widths against installed fonts and the fonts in ``font_dirs``;
    - ``glyph_vote``: each glyph shape mapped to a character by OCR majority vote;
    - ``ocr``: whole-page OCR, for pages without a usable text layer and for
      pages in scripts glyph voting cannot decode (Chinese, Japanese, Hebrew,
      Arabic, Indic scripts, Thai, ...).

    `Get Print Job Content` reports the method and a confidence per page.
    Decoding with OCR needs Tesseract; without it such pages fail with an
    error instead of returning undecoded characters.

    Right-to-left lines are returned in logical order, and combining marks
    stay with their letters. A warning is logged when a font limits the result,
    for example a downloaded font no installed font matches (see
    `Get Print Job Fonts`).

    ``ocr_language`` is the language OCR reads, as Tesseract language codes
    joined by ``+`` (default ``eng``), for example ``deu``, ``deu+eng``,
    ``fra``, ``rus`` or ``chi_sim``. A model that is not installed is
    downloaded once into a cache (see the library documentation, section
    "Print job text in other languages"); set ``DOCTEST_OCR_DOWNLOAD=0`` to
    forbid downloads.

    ``assertion_operator`` and ``assertion_expected`` check the text with the
    library's assertion operators (``==``, ``contains``, ``matches``, ...).

    Examples:
    | ${text}    `Get Print Job Text`    invoice.pcl
    | `Get Print Job Text`    invoice.pcl    1    contains    Total
    | `Get Print Job Text`    invoice.pcl    font_dirs=${CURDIR}/fonts
    | `Get Print Job Text`    rechnung.pcl    assertion_operator=contains    assertion_expected=Größe    ocr_language=deu
    """
    content = read_contents([_local(print_job)], _string_list(font_dirs), ocr_language=ocr_language)[0]
    text = content.text(int(page) if page is not None else None)
    return verify_assertion(text, assertion_operator, assertion_expected, message or "")


@keyword
def print_job_should_contain_text(print_job, *expected: str, page: Optional[int] = None, regex: bool = False,
                                  font_dirs: Union[List[str], str, None] = None, ocr_language: Optional[str] = None):
    """Checks that the text of a print job contains every expected string.

    The text is read as in `Get Print Job Text`, with whitespace collapsed.
    Without ``page`` every expected string may be on any page; with ``page``
    it must be on that page. With ``regex=True`` the expected values are
    regular expressions. The keyword fails naming every value not found.
    Spaces next to Chinese or Japanese characters are ignored, and
    compatibility characters (ligatures, presentation forms) match their
    plain characters.

    ``ocr_language`` is the language OCR reads, as Tesseract language codes
    joined by ``+`` (default ``eng``), for example ``deu``, ``deu+eng``,
    ``fra``, ``rus`` or ``chi_sim``. A model that is not installed is
    downloaded once into a cache (see the library documentation, section
    "Print job text in other languages"); set ``DOCTEST_OCR_DOWNLOAD=0`` to
    forbid downloads.

    Examples:
    | `Print Job Should Contain Text`    invoice.pcl    Invoice    Total
    | `Print Job Should Contain Text`    invoice.pcl    Total: \\\\$\\\\d+\\\\.\\\\d\\\\d    page=1    regex=True
    """
    if not expected:
        raise ValueError("Name at least one expected text.")
    content = read_contents([_local(print_job)], _string_list(font_dirs), ocr_language=ocr_language)[0]
    missing = text_contains(content, expected, int(page) if page is not None else None, is_truthy(regex))
    if missing:
        where = f"page {page} of " if page is not None else ""
        raise AssertionError(f"The text of {where}{print_job} does not contain: " + ", ".join(missing))


@keyword
def compare_print_job_text(reference, candidate, ignore_patterns: Union[List[str], str, None] = None,
                           case_sensitive: bool = True, similarity: float = 1.0,
                           font_dirs: Union[List[str], str, None] = None, ocr_language: Optional[str] = None):
    """Compares the text of two print jobs page by page.

    ``reference`` and ``candidate`` are PCL 5, PCL XL or PostScript jobs or
    PDF documents, in any combination: a job can be compared with the PDF it
    was printed from, or with its rendition in another printer language.

    Both jobs are decoded together (see `Get Print Job Text`): glyphs with the
    same shape decode to the same character in both, so jobs from the same
    driver are compared exactly even where OCR is involved. Jobs from different
    drivers or languages share no glyph shapes; their comparison depends on the
    decoding quality, which the report states per page.

    Before comparing, lines are stripped, whitespace is collapsed and empty
    lines are dropped. Lines matching any regular expression in
    ``ignore_patterns`` are dropped on both sides. ``case_sensitive=False``
    ignores letter case. A page pair whose similarity ratio (0..1) is at least
    ``similarity`` counts as equal (default ``1``: exact). Spaces next to
    Chinese or Japanese characters are ignored, and compatibility characters
    are compared as their plain characters.

    ``ocr_language`` is the language OCR reads, as Tesseract language codes
    joined by ``+`` (default ``eng``), for example ``deu``, ``deu+eng``,
    ``fra``, ``rus`` or ``chi_sim``. A model that is not installed is
    downloaded once into a cache (see the library documentation, section
    "Print job text in other languages"); set ``DOCTEST_OCR_DOWNLOAD=0`` to
    forbid downloads.

    The keyword fails with the differing lines, e.g. ``page 2: - Total: 12.00``
    and ``page 2: + Total: 13.00``, each page's similarity and decoding method,
    and a differing page count.

    With ``${DOCTEST_RESULT_JSON}`` set to true, the keyword writes a result sidecar for the review dashboard, with its findings grouped per page.

    Examples:
    | `Compare Print Job Text`    reference.pcl    candidate.pcl
    | `Compare Print Job Text`    reference.pcl    candidate.pcl    ignore_patterns=Date: .*
    | `Compare Print Job Text`    invoice.pdf    invoice.pcl    similarity=0.98
    """
    reference_path, candidate_path = _local(reference), _local(candidate)
    warn_on_renderer_mismatch(reference_path, candidate_path)
    ref_content, cand_content = read_contents([reference_path, candidate_path], _string_list(font_dirs),
                                              ocr_language=ocr_language)
    robot_logger.info("Reference text:\n" + ref_content.text().replace("\f", "\n--- page break ---\n"))
    robot_logger.info("Candidate text:\n" + cand_content.text().replace("\f", "\n--- page break ---\n"))
    report = compare_text(ref_content, cand_content, _string_list(ignore_patterns), is_truthy(case_sensitive),
                          float(similarity))
    _write_print_job_result("Compare Print Job Text", reference, candidate,
                            {"ignore_patterns": _string_list(ignore_patterns),
                             "case_sensitive": is_truthy(case_sensitive), "similarity": float(similarity),
                             "font_dirs": _string_list(font_dirs), "ocr_language": ocr_language},
                            findings_facets("text", report), local=(reference_path, candidate_path))
    if report:
        shown = report[:20]
        if len(report) > 20:
            shown.append(f"... and {len(report) - 20} more")
        raise AssertionError("The compared print job texts are different:\n" + "\n".join(shown))


@keyword
def get_print_job_content(print_job, font_dirs: Union[List[str], str, None] = None,
                          ocr_language: Optional[str] = None):
    """Returns the content of a print job page by page, as a dictionary.

    - ``source``, ``renderer``, ``renderer_version``, ``page_count``
    - ``pages``: one entry per page with
      - ``number`` and ``job``: the index of the job (UEL/PJL section) the page
        belongs to, or ``None`` when it cannot be told;
      - ``lines``, ``method`` and ``confidence`` (see `Get Print Job Text`);
      - ``text_fingerprint``: a hash of the page's normalized text;
      - ``image_fingerprint``: a 256-bit difference hash of the rendered page;
      - ``ink``: cyan, magenta, yellow and black coverage (fractions of the page area).

    Fingerprints are equal for pages with the same text or the same look and
    can be used to find pages again in another job. They depend on the renderer
    version.

    ``ocr_language`` is the language OCR reads, as Tesseract language codes
    joined by ``+`` (default ``eng``), for example ``deu``, ``deu+eng``,
    ``fra``, ``rus`` or ``chi_sim``. A model that is not installed is
    downloaded once into a cache (see the library documentation, section
    "Print job text in other languages"); set ``DOCTEST_OCR_DOWNLOAD=0`` to
    forbid downloads.

    Example:
    | ${content}    `Get Print Job Content`    statement.pcl
    | Should Be Equal    ${content}[pages][0][method]    direct
    """
    return read_contents([_local(print_job)], _string_list(font_dirs), fingerprints=True, ink=True,
                         ocr_language=ocr_language)[0].as_dict()


@keyword
def convert_print_job_to_pdf(print_job, output: Optional[str] = None,
                             font_dirs: Union[List[str], str, None] = None):
    """Converts a PCL or PostScript job to PDF and returns the PDF's path.

    The conversion is reproducible: the same job converted with the same
    renderer version gives a byte-identical file. The PDF can be used with
    ``PdfTest`` or kept as a baseline. Its producer names the Ghostscript
    version; comparing a job with a PDF from another version logs a warning.

    ``output`` is the path of the PDF. By default it is ``<stem>.pdf`` in the
    Robot Framework output directory.

    ``font_dirs`` are folders where Ghostscript looks for fonts a PostScript
    job names without including them; without them such fonts are rendered
    with a substitute (see `Get Print Job Fonts`).

    Example:
    | ${pdf}    `Convert Print Job To Pdf`    invoice.pcl
    | `Compare Pdf Documents`    reference.pdf    ${pdf}    compare=text
    """
    source = Path(_local(print_job))
    if source.suffix.lower() == ".pdf":
        raise AssertionError(f"{source} is already a PDF document.")
    conversion = convert_print_job(source, font_dirs=_string_list(font_dirs))
    if output is None:
        try:
            output_dir = BuiltIn().get_variable_value("${OUTPUT_DIR}", os.getcwd())
        except RobotNotRunningError:
            output_dir = os.getcwd()
        output = os.path.join(output_dir, source.stem + ".pdf")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    shutil.copyfile(conversion.pdf, output)
    robot_logger.info(f"Converted {source} to {output} ({conversion.page_count} page(s)).")
    return str(output)


@keyword
def get_print_job_fonts(print_job, font_dirs: Union[List[str], str, None] = None):
    """Returns the fonts a print job (or PDF) uses, with how each is resolved, as a list of dictionaries.

    Each entry has:
    - ``name``: the font's name in the job (for fonts a Windows driver
      includes, the original font name; downloaded PCL fonts are often only
      numbered, such as ``F0``);
    - ``origin``: ``embedded`` (included in the job), ``downloaded`` (a PCL
      soft font or PCL XL font), ``resident`` (a printer font selected by
      name or typeface number) or ``referenced`` (a PostScript font named but
      not included);
    - ``format``: ``Type 1``, ``Type 3``, ``Type 42``, ``TrueType``, ``bitmap``, ...;
    - ``glyphs``: the number of downloaded glyphs, where known;
    - ``status``:
      - ``available``: rendered and decoded as the job intends;
      - ``substituted``: rendered with another font, so the output differs from a printer that has the font;
      - ``missing``: the renderer could not render it;
      - ``identified``: a downloaded font matched to an installed font, so its text is exact;
      - ``unidentified``: a downloaded font no installed font matches, so its text is read with OCR;
    - ``detail``: what the status rests on (the substitute, the matched font files, or why a font is unidentified);
    - ``hint``: what to do about a font whose status limits rendering or
      text, for example the folder of an installed font to pass as
      ``font_dirs``; empty otherwise.

    ``font_dirs`` are folders with additional fonts. They are used to render
    PostScript jobs and to identify downloaded PCL XL fonts.

    Arial, Times New Roman, Courier New, Verdana, Georgia and Trebuchet MS are
    freely available as the Microsoft core fonts, which makes the text of
    Windows PCL XL jobs exact on Linux too.

    Examples:
    | ${fonts}    `Get Print Job Fonts`    invoice.ps
    | FOR    ${font}    IN    @{fonts}
    |     Should Not Be Equal    ${font}[status]    substituted    ${font}[name]: ${font}[hint]
    | END
    """
    fonts = [entry.as_dict() for entry in read_fonts(_local(print_job), _string_list(font_dirs))]
    robot_logger.info("Fonts of " + str(print_job) + ":\n" + "\n".join(
        f"{f['name']} ({f['origin']}, {f['format'] or '-'}): {f['status']} - {f['detail']}" for f in fonts))
    return fonts


@keyword
def compare_print_job_ink_coverage(reference, candidate, tolerance: float = 0.005):
    """Compares the cyan, magenta, yellow and black coverage of two print jobs, page by page.

    Coverage is the share of the page area each colorant covers, measured
    with Ghostscript's ``inkcov`` device. The keyword fails when a channel of
    a page differs by more than ``tolerance`` (default ``0.005``), or when the
    page counts differ, e.g. ``page 1: K 0.05938 → 0.05690`` for a removed logo.

    With ``${DOCTEST_RESULT_JSON}`` set to true, the keyword writes a result sidecar for the review dashboard, with its findings grouped per page.

    Example:
    | `Compare Print Job Ink Coverage`    reference.pcl    candidate.pcl    tolerance=0.001
    """
    reference_path, candidate_path = _local(reference), _local(candidate)
    reference_ink = ink_coverage(convert_print_job(reference_path))
    candidate_ink = ink_coverage(convert_print_job(candidate_path))
    robot_logger.info(f"Reference ink coverage: {reference_ink}\nCandidate ink coverage: {candidate_ink}")
    differences = ink_differences(reference_ink, candidate_ink, float(tolerance))
    _write_print_job_result("Compare Print Job Ink Coverage", reference, candidate, {"tolerance": float(tolerance)},
                            findings_facets("ink", differences), local=(reference_path, candidate_path))
    if differences:
        raise AssertionError("The ink coverage of the print jobs is different:\n" + "\n".join(differences))


@keyword
def print_job_should_be_monochrome(print_job, page: Optional[int] = None):
    """Checks that a print job (or one page of it) prints without colour.

    A page prints in colour when its rendered pixels contain colours other
    than black, white and grey. The keyword fails naming every coloured page.

    Example:
    | `Print Job Should Be Monochrome`    statement.pcl
    | `Print Job Should Be Monochrome`    statement.pcl    page=2
    """
    coloured = coloured_pages(_local(print_job), int(page) if page is not None else None)
    if coloured:
        raise AssertionError(f"{print_job} prints in colour on page(s) {', '.join(map(str, coloured))}.")


def printTable(myDict, colList=None):
   """ Pretty print a list of dictionaries (myDict) as a dynamically sized table.
   If column names (colList) aren't specified, they will show in random order.
   Author: Thierry Husson - Use it as you want but don't blame me.
   """
   if type(myDict) is not list:
       myDict = [myDict]
   if not colList:
       colList = list(myDict[0].keys() if myDict else [])
   myList = [colList] # 1st row = header
   for item in myDict:
       myList.append([str(item[col] if item[col] is not None else '') for col in colList])
   colSize = [max(map(len,col)) for col in zip(*myList, strict=False)]
   formatStr = ' | '.join(["{{:<{}}}".format(i) for i in colSize])
   myList.insert(1, ['-' * i for i in colSize]) # Seperating line
   for item in myList:
       robot_logger.info(formatStr.format(*item))
