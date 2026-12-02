"""move_tolerance accepts moved content and rejects real changes (#181, #182)."""
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf
import pytest

from DocTest import MovementCheck
from DocTest.VisualTest import VisualTest


def _visual(tmp_path, **options):
    vt = VisualTest(**options)
    vt.output_directory = tmp_path
    vt.reference_run = False
    return vt


def _write(tmp_path, name, image):
    path = tmp_path / name
    cv2.imwrite(str(path), image)
    return str(path)


def _passes(tmp_path, reference, candidate, tolerance, **options):
    vt = _visual(tmp_path)
    try:
        vt.compare_images(_write(tmp_path, "ref.png", reference), _write(tmp_path, "cand.png", candidate),
                          move_tolerance=tolerance, **options)
        return True
    except AssertionError:
        return False


def button(dx=0, dy=0, border=1):
    image = np.full((160, 300, 3), 255, np.uint8)
    cv2.rectangle(image, (20 + dx, 50 + dy), (180 + dx, 100 + dy), (235, 235, 235), -1)
    cv2.rectangle(image, (20 + dx, 50 + dy), (180 + dx, 100 + dy), (200, 200, 200), border)
    cv2.putText(image, "Pick", (70 + dx, 83 + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return image


def receipt(price="19.99", dx=0, thickness=2):
    image = np.full((220, 420, 3), 255, np.uint8)
    for index, line in enumerate(["Order #10442", "Widget x 2", "Shipping", f"Total  {price} EUR"]):
        cv2.putText(image, line, (20 + dx, 45 + index * 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (30, 30, 30), thickness, cv2.LINE_AA)
    return image


def subpixel_text(shift):
    """Text rendered at 4x and downsampled, shifted by a fraction of a pixel."""
    big = np.full((80 * 4, 420 * 4, 3), 255, np.uint8)
    cv2.putText(big, "Total 19.99 EUR", (int((20 + shift) * 4), 50 * 4), cv2.FONT_HERSHEY_SIMPLEX,
                3.6, (30, 30, 30), 8, cv2.LINE_AA)
    return cv2.resize(big, (420, 80), interpolation=cv2.INTER_AREA)


# --- #182 moves within the tolerance pass ------------------------------------

@pytest.mark.parametrize("dx,dy", [(1, 0), (2, 0), (3, 0), (2, 2), (0, 3)])
def test_small_moves_pass(tmp_path, dx, dy):
    assert _passes(tmp_path, button(), button(dx, dy), 5)


@pytest.mark.parametrize("dx,dy", [(8, 0), (4, 4)])
def test_moves_beyond_the_tolerance_fail(tmp_path, dx, dy):
    """(4, 4) is 5.66 px: over a tolerance of 5 (no more 0.75 px slack)."""
    assert not _passes(tmp_path, button(), button(dx, dy), 5)


def test_subpixel_move_passes(tmp_path):
    assert _passes(tmp_path, subpixel_text(0), subpixel_text(0.25), 3)


def test_independent_moves_pass(tmp_path):
    reference = np.full((200, 400, 3), 255, np.uint8)
    candidate = reference.copy()
    for image, (a, b) in ((reference, (0, 0)), (candidate, (2, 3))):
        cv2.putText(image, "Left block", (20 + a, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(image, "Right block", (220, 140 + b), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    assert _passes(tmp_path, reference, candidate, 5)


# --- #181 real changes fail ---------------------------------------------------

def test_new_dot_fails(tmp_path):
    reference = np.full((200, 300, 3), 255, np.uint8)
    candidate = reference.copy()
    cv2.rectangle(candidate, (150, 100), (155, 105), (0, 0, 0), -1)
    assert not _passes(tmp_path, reference, candidate, 1)


@pytest.mark.parametrize("tolerance", [3, 10, 30])
def test_changed_digit_fails(tmp_path, tolerance):
    assert not _passes(tmp_path, receipt("19.99"), receipt("19.98"), tolerance)


def test_added_period_fails(tmp_path):
    assert not _passes(tmp_path, receipt("19.99"), receipt("19.99."), 3)


def test_changed_digit_inside_a_moved_block_fails(tmp_path):
    """Only changed pixels count, so a large moved block cannot dilute the digit."""
    assert not _passes(tmp_path, receipt("19.99"), receipt("19.98", dx=3), 5)
    assert _passes(tmp_path, receipt("19.99"), receipt("19.99", dx=3), 5)


@pytest.mark.parametrize("reference,candidate", [
    (lambda: receipt(), lambda: receipt(thickness=3)),   # bolder text
    (lambda: receipt(thickness=3), lambda: receipt()),   # thinner text
    (lambda: button(), lambda: button(border=2)),        # thicker border
])
def test_one_pixel_edits_are_not_subpixel_moves(tmp_path, reference, candidate):
    assert not _passes(tmp_path, reference(), candidate(), 5)


def test_colour_change_in_place_fails(tmp_path):
    candidate = button()
    candidate[51:100, 21:180] = (180, 120, 60)
    assert not _passes(tmp_path, button(), candidate, 5)


def test_no_region_left_fails_with_a_message(tmp_path):
    reference = np.full((200, 300, 3), 255, np.uint8)
    candidate = reference.copy()
    candidate[100, 100] = 0
    vt = _visual(tmp_path)
    with patch("DocTest.VisualTest.robot_logger") as logger:
        with pytest.raises(AssertionError):
            vt.compare_images(_write(tmp_path, "a.png", reference), _write(tmp_path, "b.png", candidate),
                              move_tolerance=2)
    assert "No difference areas detected" not in str(logger.info.call_args_list)


# --- module level ---------------------------------------------------------------

def test_regions_are_split_and_grown():
    changed = np.zeros((100, 100), bool)
    changed[10:12, 10:12] = True
    changed[10:12, 60:62] = True
    boxes = MovementCheck.split_regions(changed, [{"x": 0, "y": 0, "width": 100, "height": 100}])
    assert len(boxes) == 2
    assert all(x1 - x0 >= 8 and y1 - y0 >= 8 for x0, y0, x1, y1 in boxes)


def test_flat_region_cannot_be_located():
    reference = np.full((40, 40, 3), 200, np.uint8)
    candidate = reference.copy()
    candidate[10:30, 10:30] = 203
    verdict = MovementCheck.locate(reference, candidate, np.ones((40, 40), bool), (10, 10, 30, 30), 3)
    assert not verdict.moved and "flat" in verdict.reason


# --- PDF text path ----------------------------------------------------------------

def _pdf(path, total="19.99", dx=0, dot=False, color=(0, 0, 0)):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72 + dx, 100), "Order 10442", fontsize=12)
    page.insert_text((72 + dx, 130), f"Total {total} EUR", fontsize=12, color=color)
    if dot:
        page.draw_rect(pymupdf.Rect(300, 300, 301.5, 301.5), color=(0, 0, 0), fill=(0, 0, 0))
    doc.save(str(path))
    doc.close()
    return str(path)


@pytest.mark.parametrize("candidate,expected", [
    (dict(total="19.99."), False),
    (dict(total="19.98"), False),
    (dict(dot=True), False),
    (dict(color=(0.8, 0, 0)), False),
    (dict(dx=3), True),
])
def test_pdf_text_movement(tmp_path, candidate, expected):
    reference = _pdf(tmp_path / "ref.pdf")
    changed = _pdf(tmp_path / "cand.pdf", **candidate)
    vt = _visual(tmp_path)
    try:
        vt.compare_images(reference, changed, move_tolerance=10)
        passed = True
    except AssertionError:
        passed = False
    assert passed is expected


def _logged(logger):
    return " ".join(str(call.args[0]) for call in logger.info.call_args_list)


def test_explicit_template_method_uses_the_image_check_for_pdfs(tmp_path):
    reference = _pdf(tmp_path / "ref.pdf")
    moved = _pdf(tmp_path / "cand.pdf", dx=3)
    with patch("DocTest.VisualTest.robot_logger") as logger:
        _visual(tmp_path).compare_images(reference, moved, move_tolerance=10, movement_detection="template")
    assert "Image-based movement check" in _logged(logger)
    with patch("DocTest.VisualTest.robot_logger") as logger:
        _visual(tmp_path).compare_images(reference, moved, move_tolerance=10)
    assert "Text-based movement check" in _logged(logger)


def test_orb_and_sift_are_deprecated_for_movement(tmp_path):
    vt = _visual(tmp_path, movement_detection="sift")
    with patch("DocTest.VisualTest.robot_logger") as logger:
        for _ in range(2):
            vt.compare_images(_write(tmp_path, "a.png", button()), _write(tmp_path, "b.png", button(2, 0)),
                              move_tolerance=5)
    warnings = [str(call.args[0]) for call in logger.warn.call_args_list if "deprecated" in str(call.args[0])]
    assert len(warnings) == 1
