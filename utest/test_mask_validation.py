"""Masks apply to their page (#162), invalid masks fail loudly (#179) and
unknown keyword arguments are reported (#180)."""
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf
import pytest

from DocTest.DocumentRepresentation import DocumentRepresentation, Page
from DocTest.MaskValidation import normalize_page, validate_ignore_areas
from DocTest.PdfTest import PdfTest
from DocTest.VisualTest import VisualTest

ROOT = Path(__file__).parent.parent


def _visual(tmp_path):
    vt = VisualTest()
    vt.output_directory = tmp_path
    vt.reference_run = False
    return vt


def _two_page_pdf(path, corner_text):
    doc = pymupdf.open()
    for index in range(2):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 300), f"Page {index + 1} body", fontsize=14)
        if index == 0:
            page.insert_text((20, 30), corner_text, fontsize=10)
    doc.save(str(path))
    doc.close()
    return str(path)


@pytest.fixture
def pdf_pair(tmp_path):
    return (_two_page_pdf(tmp_path / "ref.pdf", "Printed 2026-12-01"),
            _two_page_pdf(tmp_path / "cand.pdf", "Printed 2026-12-02"))


CORNER = {"type": "coordinates", "x": 0, "y": 0, "width": 600, "height": 120, "unit": "px"}
DATE = r"\d{4}-\d{2}-\d{2}"
LINE_DATE = r".*\d{4}-\d{2}-\d{2}.*"   # "pattern" masks match from the start of a line


# --- #162 page scope --------------------------------------------------------

@pytest.mark.parametrize("mask", [
    dict(CORNER, page=2),
    dict(CORNER, page="2"),
    {"type": "pattern", "pattern": LINE_DATE, "page": 2},
    {"type": "word_pattern", "pattern": DATE, "page": 2},
    {"type": "line_pattern", "pattern": "Printed.*", "page": "2"},
    {"type": "area", "location": "top", "percent": 15, "page": 2},
])
def test_mask_for_page_two_leaves_page_one_compared(tmp_path, pdf_pair, mask):
    with pytest.raises(AssertionError, match="different"):
        _visual(tmp_path).compare_images(*pdf_pair, mask=mask)


@pytest.mark.parametrize("mask", [
    dict(CORNER, page=1),
    dict(CORNER),
    dict(CORNER, page="all"),
    {"type": "pattern", "pattern": LINE_DATE, "page": 1},
])
def test_mask_for_page_one_or_all_pages_hides_the_change(tmp_path, pdf_pair, mask):
    _visual(tmp_path).compare_images(*pdf_pair, mask=mask)


def test_page_scope_with_streamed_pages(tmp_path, pdf_pair):
    vt = _visual(tmp_path)
    with pytest.raises(AssertionError, match="different"):
        vt.compare_images(*pdf_pair, mask=dict(CORNER, page=2), stream_documents=True)
    vt.compare_images(*pdf_pair, mask=dict(CORNER, page=1), stream_documents=True)


def test_pattern_mask_of_another_page_does_not_ocr(tmp_path):
    image = tmp_path / "page.png"
    cv2.imwrite(str(image), np.full((50, 50, 3), 255, np.uint8))
    with patch.object(Page, "apply_ocr") as ocr:
        DocumentRepresentation(str(image), ignore_area={"type": "pattern", "pattern": "x", "page": 2})
    ocr.assert_not_called()


# --- #179 validation and sources ----------------------------------------------

@pytest.fixture
def header_pair(tmp_path):
    ref = np.full((300, 400, 3), 255, np.uint8)
    cv2.putText(ref, "Body text stays the same", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cand = ref.copy()
    cv2.putText(ref, "2026-12-01 10:00", (20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(cand, "2026-12-02 11:30", (20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    paths = (tmp_path / "header_ref.png", tmp_path / "header_cand.png")
    for path, image in zip(paths, (ref, cand), strict=True):
        cv2.imwrite(str(path), image)
    return tuple(str(path) for path in paths)


@pytest.mark.parametrize("mask,message", [
    ({"type": "area", "location": "botom", "percent": 10}, "did you mean 'bottom'"),
    ({"type": "area", "percent": 10}, "location"),
    ({"type": "areaa", "location": "top"}, "did you mean 'area'"),
    (dict(CORNER, unit="inch"), "unit must be one of"),
    (dict(CORNER, width="wide"), "width must be a number"),
    ({"type": "pattern", "pattern": "[0-9"}, "invalid regular expression"),
    ({"type": "pattern", "pattern": ""}, "non-empty"),
    (dict(CORNER, page="first"), "page must be"),
    (dict(CORNER, page=0), "page must be"),
    ({"type": "area", "location": "top", "percent": 120}, "percent"),
])
def test_invalid_masks_raise_naming_the_problem(tmp_path, header_pair, mask, message):
    with pytest.raises(ValueError, match="Invalid mask #1") as error:
        _visual(tmp_path).compare_images(*header_pair, mask=mask)
    assert message in str(error.value)


def test_documented_coordinate_alias_masks_the_header(tmp_path, header_pair):
    mask = {"page": 1, "type": "coordinate", "x": 0, "y": 0, "width": 400, "height": 30}
    _visual(tmp_path).compare_images(*header_pair, mask=mask)
    assert mask["type"] == "coordinate"   # the caller's definition is not rewritten


def test_missing_mask_file_is_reported(tmp_path, header_pair):
    with pytest.raises(FileNotFoundError, match="does_not_exist.json"):
        _visual(tmp_path).compare_images(*header_pair, placeholder_file=str(tmp_path / "does_not_exist.json"))


def test_mask_file_and_inline_mask_are_both_applied(tmp_path, header_pair):
    ref, cand = header_pair
    changed = cv2.imread(cand)
    cv2.putText(changed, "x", (380, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(cand, changed)
    bottom = tmp_path / "bottom.json"
    bottom.write_text(json.dumps([{"page": "all", "type": "area", "location": "bottom", "percent": 10}]))
    vt = _visual(tmp_path)
    vt.compare_images(ref, cand, placeholder_file=str(bottom), mask="top:10")
    with pytest.raises(AssertionError):
        vt.compare_images(ref, cand, placeholder_file=str(bottom))


def test_mask_file_given_as_mask(tmp_path, header_pair):
    top = tmp_path / "top.json"
    top.write_text(json.dumps([{"type": "area", "location": "top", "percent": 10}]))
    _visual(tmp_path).compare_images(*header_pair, mask=str(top))


def test_invalid_shorthand_entry_raises(tmp_path, header_pair):
    with pytest.raises(ValueError, match="botom"):
        _visual(tmp_path).compare_images(*header_pair, mask="top:10;botom:5")


def test_mask_files_of_the_repository_are_valid():
    checked = 0
    for path in list((ROOT / "testdata").rglob("*.json")) + list((ROOT / "utest" / "testdata").rglob("*.json")):
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        entries = content if isinstance(content, list) else [content]
        if entries and all(isinstance(entry, dict) and "type" in entry for entry in entries):
            validate_ignore_areas(entries)
            checked += 1
    assert checked >= 5


def test_validation_returns_copies_and_keeps_extra_keys():
    masks = [{"name": "Header", "type": "coordinate", "x": 1, "y": 2, "width": 3, "height": 4}]
    validated = validate_ignore_areas(masks)
    assert validated[0]["type"] == "coordinates" and validated[0]["name"] == "Header"
    assert masks[0]["type"] == "coordinate"


@pytest.mark.parametrize("value,expected", [
    (None, "all"), ("all", "all"), ("ALL", "all"), (2, 2), ("3", 3), (" 4 ", 4),
])
def test_page_values(value, expected):
    assert normalize_page(value) == expected


@pytest.mark.parametrize("value", [0, -1, "0", "-1", "first", True, 1.5])
def test_invalid_page_values(value):
    with pytest.raises(ValueError):
        normalize_page(value)


def test_invalid_mask_leaves_no_document_open(tmp_path, pdf_pair):
    with patch.object(DocumentRepresentation, "load_document") as load:
        with pytest.raises(ValueError):
            DocumentRepresentation(pdf_pair[0], ignore_area={"type": "areaa"}, stream_pages=True)
    load.assert_not_called()


# --- #180 unknown arguments ---------------------------------------------------

def _warnings(logger):
    return " ".join(str(call.args[0]) for call in logger.warn.call_args_list)


def test_misspelled_arguments_are_reported_with_a_suggestion(tmp_path, header_pair):
    with patch("DocTest.VisualTest.robot_logger") as logger:
        with pytest.raises(AssertionError):
            _visual(tmp_path).compare_images(*header_pair, treshold=0.5, placeholderfile="mask.json")
    text = _warnings(logger)
    assert "'treshold' (did you mean 'threshold'?)" in text
    assert "'placeholderfile' (did you mean 'placeholder_file'?)" in text


def test_documented_options_stay_silent(tmp_path, header_pair):
    with patch("DocTest.VisualTest.robot_logger") as logger:
        _visual(tmp_path).compare_images(
            header_pair[0], header_pair[0], name="same", printing_papersize="a4",
            tesseract_config="--psm 6", max_diff_pixels=10, llm_provider="openai",
        )
    assert "unknown argument" not in _warnings(logger)


def test_unknown_compare_facet_raises(pdf_pair):
    pdf = PdfTest()
    with pytest.raises(ValueError, match="did you mean 'structure'"):
        pdf.compare_pdf_documents(*pdf_pair, compare="struture")


def test_pdf_keywords_report_unknown_arguments(pdf_pair):
    pdf = PdfTest()
    with patch("DocTest.PdfTest.robot_logger") as logger:
        with pytest.raises(AssertionError):
            pdf.compare_pdf_documents(*pdf_pair, compare="text", mask_fil="x.json")
        try:
            pdf.compare_pdf_structure(pdf_pair[0], pdf_pair[0], position_tolerence=5)
        except AssertionError:
            pass
    text = _warnings(logger)
    assert "Compare Pdf Documents: unknown argument(s) 'mask_fil'" in text
    assert "'position_tolerence' (did you mean 'position_tolerance'?)" in text
