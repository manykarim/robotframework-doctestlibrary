"""Colour changes at the same brightness fail the comparison (#177)."""
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from DocTest import ColourCheck
from DocTest.VisualTest import VisualTest

TESTDATA = Path(__file__).parent.parent / "testdata"
RED, GREEN = (0, 0, 255), (0, 130, 0)   # BGR, both grey value 76


def _visual(tmp_path, **options):
    vt = VisualTest(**options)
    vt.output_directory = tmp_path
    vt.reference_run = False
    return vt


def _pair(tmp_path, reference, candidate):
    paths = (tmp_path / "ref.png", tmp_path / "cand.png")
    for path, image in zip(paths, (reference, candidate), strict=True):
        cv2.imwrite(str(path), image)
    return tuple(str(path) for path in paths)


def _rectangles(colour_ref=RED, colour_cand=GREEN, box=((50, 50), (250, 150))):
    reference = np.full((200, 300, 3), 255, np.uint8)
    candidate = reference.copy()
    cv2.rectangle(reference, *box, colour_ref, -1)
    cv2.rectangle(candidate, *box, colour_cand, -1)
    return reference, candidate


def _passes(vt, *pair, **options):
    try:
        vt.compare_images(*pair, **options)
        return True
    except AssertionError:
        return False


def test_red_replaced_by_green_of_equal_brightness_fails(tmp_path):
    pair = _pair(tmp_path, *_rectangles())
    with pytest.raises(AssertionError):
        _visual(tmp_path).compare_images(*pair)


def test_budgets_do_not_hide_a_colour_change(tmp_path):
    reference, candidate = _rectangles()
    candidate[10:13, 10:20] = 0          # 30 grayscale-changed pixels elsewhere
    pair = _pair(tmp_path, reference, candidate)
    vt = _visual(tmp_path)
    assert not _passes(vt, *pair, max_diff_pixels=100)
    assert _passes(vt, *pair, max_diff_pixels=100, check_color=False)


def test_keyword_and_library_opt_out(tmp_path):
    pair = _pair(tmp_path, *_rectangles())
    assert _passes(_visual(tmp_path), *pair, check_color=False)
    assert _passes(_visual(tmp_path, check_color=False), *pair)
    assert not _passes(_visual(tmp_path, check_color=False), *pair, check_color=True)


def test_color_threshold_is_a_share_of_the_page(tmp_path):
    # a 50x24 px rectangle in a 300x200 image: 2% of the page
    pair = _pair(tmp_path, *_rectangles(box=((100, 80), (149, 103))))
    vt = _visual(tmp_path)
    assert _passes(vt, *pair, color_threshold=0.05)
    assert not _passes(vt, *pair, color_threshold=0.01)


@pytest.mark.parametrize("value", [-0.1, 1.5])
def test_color_threshold_outside_zero_to_one_raises(tmp_path, value):
    pair = _pair(tmp_path, *_rectangles())
    with pytest.raises(ValueError, match="color_threshold"):
        _visual(tmp_path).compare_images(*pair, color_threshold=value)


def test_masked_colour_change_passes(tmp_path):
    pair = _pair(tmp_path, *_rectangles())
    mask = {"type": "coordinates", "x": 40, "y": 40, "width": 220, "height": 120}
    assert _passes(_visual(tmp_path), *pair, mask=mask)


def test_moved_coloured_element_is_not_a_colour_change(tmp_path):
    background = (120, 120, 120)
    reference = np.full((200, 300, 3), background, np.uint8)
    candidate = reference.copy()
    cv2.rectangle(reference, (50, 50), (150, 120), (40, 40, 200), -1)
    cv2.rectangle(candidate, (53, 50), (153, 120), (40, 40, 200), -1)
    assert _passes(_visual(tmp_path), *_pair(tmp_path, reference, candidate), move_tolerance=5)


def test_watermark_handling_skips_the_check(tmp_path):
    pair = _pair(tmp_path, *_rectangles())
    assert _passes(_visual(tmp_path), *pair, ignore_watermarks=True)


def test_jpeg_reencode_has_no_colour_only_pixels():
    photo = cv2.imread(str(TESTDATA / "Beach_left.jpg"))
    ok, encoded = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 70])
    reencoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    assert ok and int(ColourCheck.colour_only_mask(photo, reencoded).sum()) == 0


def test_identical_images_skip_the_check(tmp_path):
    reference, _ = _rectangles()
    with patch("DocTest.VisualTest.chroma_difference") as chroma:
        _visual(tmp_path).compare_images(*_pair(tmp_path, reference, reference))
    chroma.assert_not_called()


def test_colour_failure_is_reviewable_in_the_sidecar(tmp_path):
    pair = _pair(tmp_path, *_rectangles())
    vt = _visual(tmp_path, result_json=True)
    with pytest.raises(AssertionError):
        vt.compare_images(*pair)
    sidecar_path = next(path for path in (tmp_path / "doctest_results").glob("*.json") if path.name != "run.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    page = sidecar["pages"][0]
    assert page["status"] == "FAIL"
    assert any("changed colour at the same brightness" in note for note in page["notes"])
    assert page["diff_regions"]
    region = page["diff_regions"][0]
    assert 40 <= region["x"] <= 60 and region["width"] >= 150
    diff = cv2.imread(str(tmp_path / page["images"]["diff"]), cv2.IMREAD_GRAYSCALE)
    assert int(diff.max()) > 0
    assert sidecar["settings"]["check_color"] is True and sidecar["settings"]["color_threshold"] == 0.0


def test_color_threshold_follows_threshold(tmp_path):
    """Suites that accept differences with threshold accept colour ones alike."""
    beach = (str(TESTDATA / "Beach_left.jpg"), str(TESTDATA / "Beach_right.jpg"))
    vt = _visual(tmp_path)
    assert _passes(vt, *beach, threshold=0.05)
    assert not _passes(vt, *beach, threshold=0.05, color_threshold=0)
