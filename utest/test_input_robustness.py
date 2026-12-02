"""Inputs that used to pass, crash or lose output silently.

#161 documents without pages, #178 screenshot links under pabot,
#183 exact template search, #186 SSIM on small images and thin edge blocks,
#187 image files under non-ASCII paths.
"""
import re
import shutil
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf
import pytest
from skimage import metrics

from DocTest import image_io
from DocTest.DocumentRepresentation import DocumentRepresentation, Page
from DocTest.PdfTest import PdfTest
from DocTest.VisualTest import VisualTest

TESTDATA = Path(__file__).parent.parent / "testdata"
EMPTY_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n"
)


def _pdf(path, pages):
    doc = pymupdf.open()
    for index in range(pages):
        doc.new_page().insert_text((72, 72), f"page {index + 1}")
    doc.save(str(path))
    doc.close()
    return str(path)


def _empty_pdf(path):
    Path(path).write_bytes(EMPTY_PDF)
    return str(path)


def _visual(tmp_path, **options):
    vt = VisualTest(**options)
    vt.output_directory = tmp_path
    vt.reference_run = False
    return vt


# --- #187 image files under non-ASCII paths ---------------------------------

@pytest.fixture
def unicode_dir(tmp_path):
    folder = tmp_path / "Bestätigung_äöü"
    folder.mkdir()
    return folder


def test_image_round_trip_under_non_ascii_folder(unicode_dir):
    image = np.zeros((20, 30, 3), np.uint8)
    cv2.circle(image, (15, 10), 6, (0, 0, 255), -1)
    for name in ("bild.png", "bild.jpg"):
        assert image_io.imwrite(unicode_dir / name, image)
        loaded = image_io.imread(unicode_dir / name)
        assert loaded is not None and loaded.shape == image.shape
    assert np.array_equal(image_io.imread(unicode_dir / "bild.png"), image)
    gray = image_io.imread(unicode_dir / "bild.png", cv2.IMREAD_GRAYSCALE)
    assert gray.ndim == 2


def test_imread_and_imwrite_keep_opencvs_contract(tmp_path):
    (tmp_path / "empty.png").write_bytes(b"")
    (tmp_path / "junk.png").write_bytes(b"not an image")
    assert image_io.imread(tmp_path / "missing.png") is None
    assert image_io.imread(tmp_path / "empty.png") is None
    assert image_io.imread(tmp_path / "junk.png") is None
    image = np.zeros((5, 5, 3), np.uint8)
    assert image_io.imwrite(tmp_path / "no_such_dir" / "a.png", image) is False
    assert image_io.imwrite(tmp_path / "a.unknown", image) is False
    assert image_io.imwrite(tmp_path / "a.png", None) is False


def test_east_model_loads_from_non_ascii_folder(unicode_dir):
    model = Path(__file__).parent.parent / "DocTest" / "data" / "frozen_east_text_detection.pb"
    if not model.is_file():
        pytest.skip("EAST model not present")
    copy = unicode_dir / model.name
    shutil.copyfile(model, copy)
    net = image_io.read_net(copy)
    assert not net.empty()


def test_compare_images_under_non_ascii_folder(tmp_path, unicode_dir):
    image = np.full((40, 60, 3), 255, np.uint8)
    assert image_io.imwrite(unicode_dir / "ref.png", image)
    _visual(tmp_path).compare_images(str(unicode_dir / "ref.png"), str(unicode_dir / "ref.png"))


# --- #178 screenshot links ---------------------------------------------------

def _logged_html(mock_logger):
    return " ".join(str(call.args[0]) for call in mock_logger.info.call_args_list)


def test_screenshot_link_is_the_written_name_under_pabot(tmp_path):
    vt = _visual(tmp_path, take_screenshots=True)
    vt.PABOTQUEUEINDEX = "3"
    with patch("DocTest.VisualTest.robot_logger") as logger:
        vt.add_screenshot_to_log(np.zeros((10, 10, 3), np.uint8), "_combined")
    src = re.search(r'src="([^"]+)"', _logged_html(logger)).group(1)
    assert not Path(src).name.startswith("3-")
    assert (tmp_path / src).is_file()


def test_failed_screenshot_write_warns_and_links_nothing(tmp_path):
    vt = _visual(tmp_path, take_screenshots=True)
    with patch("DocTest.VisualTest.robot_logger") as logger, \
            patch("DocTest.image_io.imwrite", return_value=False):
        vt.add_screenshot_to_log(np.zeros((10, 10, 3), np.uint8), "_combined")
    assert "<img" not in _logged_html(logger)
    assert "Could not write screenshot" in str(logger.warn.call_args)


# --- #161 documents without pages --------------------------------------------

def test_two_empty_pdfs_fail(tmp_path):
    ref, cand = _empty_pdf(tmp_path / "ref.pdf"), _empty_pdf(tmp_path / "cand.pdf")
    with pytest.raises(AssertionError, match="reference document .* has no pages"):
        _visual(tmp_path).compare_images(ref, cand)


def test_empty_candidate_fails(tmp_path):
    ref, cand = _pdf(tmp_path / "ref.pdf", 1), _empty_pdf(tmp_path / "cand.pdf")
    with pytest.raises(AssertionError, match="candidate document .* has no pages"):
        _visual(tmp_path).compare_images(ref, cand)


def test_page_count_mismatch_names_both_counts(tmp_path):
    ref, cand = _pdf(tmp_path / "ref.pdf", 1), _pdf(tmp_path / "cand.pdf", 2)
    with pytest.raises(AssertionError, match="reference 1, candidate 2"):
        _visual(tmp_path).compare_images(ref, cand)


def test_pdf_keywords_reject_empty_documents(tmp_path):
    ref, cand = _empty_pdf(tmp_path / "ref.pdf"), _empty_pdf(tmp_path / "cand.pdf")
    pdf = PdfTest()
    pdf.output_directory = tmp_path
    pdf.reference_run = False
    with pytest.raises(AssertionError, match="has no pages"):
        pdf.compare_pdf_documents(ref, cand)
    with pytest.raises(AssertionError, match="has no pages"):
        pdf.compare_pdf_structure(ref, cand)


def test_pdf_documents_mismatch_names_both_counts(tmp_path):
    ref, cand = _pdf(tmp_path / "ref.pdf", 1), _pdf(tmp_path / "cand.pdf", 2)
    pdf = PdfTest()
    pdf.output_directory = tmp_path
    pdf.reference_run = False
    with pytest.raises(AssertionError, match="reference 1, candidate 2"):
        pdf.compare_pdf_documents(ref, cand)


def test_reference_run_never_promotes_an_empty_candidate(tmp_path):
    vt = _visual(tmp_path)
    vt.reference_run = True
    target = tmp_path / "baseline" / "ref.pdf"
    with pytest.raises(AssertionError, match="no pages"):
        vt.compare_images(str(target), _empty_pdf(tmp_path / "cand.pdf"))
    assert not target.exists()

    junk = tmp_path / "junk.pdf"
    junk.write_text("this is not a pdf")
    with pytest.raises(AssertionError, match="Cannot save candidate"):
        vt.compare_images(str(target), str(junk))
    assert not target.exists()


def test_pdf_reference_run_never_promotes_an_empty_candidate(tmp_path):
    pdf = PdfTest()
    pdf.output_directory = tmp_path
    pdf.reference_run = True
    target = tmp_path / "ref.pdf"
    with pytest.raises(AssertionError, match="no pages"):
        pdf.compare_pdf_documents(str(target), _empty_pdf(tmp_path / "cand.pdf"))
    assert not target.exists()


def test_reference_run_repairs_an_empty_reference(tmp_path):
    vt = _visual(tmp_path)
    vt.reference_run = True
    target = _empty_pdf(tmp_path / "ref.pdf")
    vt.compare_images(target, _pdf(tmp_path / "cand.pdf", 1))
    with pymupdf.open(target) as doc:
        assert doc.page_count == 1


def test_text_of_an_empty_pdf_is_empty(tmp_path):
    assert _visual(tmp_path).get_text_from_document(_empty_pdf(tmp_path / "empty.pdf")) == ""


def test_template_search_rejects_an_empty_document(tmp_path):
    template = tmp_path / "t.png"
    image_io.imwrite(template, np.zeros((5, 5, 3), np.uint8))
    with pytest.raises(AssertionError, match="has no pages"):
        _visual(tmp_path).image_should_contain_template(_empty_pdf(tmp_path / "e.pdf"), str(template))


# --- #183 exact template search ----------------------------------------------

def _crop_pair(tmp_path, source, x, y, size):
    image = cv2.imread(str(TESTDATA / source))
    image_path, crop_path = tmp_path / f"{source}.png", tmp_path / f"{source}_{x}_{y}.png"
    cv2.imwrite(str(image_path), image)
    cv2.imwrite(str(crop_path), image[y:y + size, x:x + size])
    return image, str(image_path), str(crop_path)


@pytest.mark.parametrize("source,x,y,size", [
    ("Beach_right.jpg", 112, 112, 150),
    ("small_A_reference.png", 37, 37, 50),
    ("Farm_left.jpg", 0, 0, 120),
    ("Beach_left.jpg", 300, 200, 100),
])
def test_exact_crop_is_found_at_threshold_zero(tmp_path, source, x, y, size):
    _, image, crop = _crop_pair(tmp_path, source, x, y, size)
    result = _visual(tmp_path).image_should_contain_template(image, crop, threshold=0.0, detection="template")
    assert result["pt1"] == (x, y) or result["confidence"] == pytest.approx(1.0)
    assert all(type(value) is int for value in result["pt1"] + result["pt2"])


def test_near_exact_region_is_not_exact(tmp_path):
    image, image_path, _ = _crop_pair(tmp_path, "small_A_reference.png", 37, 37, 50)
    template = image[37:87, 37:87].copy()
    template[10, 10] ^= 4                    # one pixel, 4 levels
    template_path = tmp_path / "altered.png"
    cv2.imwrite(str(template_path), template)
    real = cv2.matchTemplate

    def zero_at_best(img, tpl, method):
        result = real(img, tpl, method)
        result[37, 37] = 0.0          # OpenCV 5 reports exactly 0.0 here
        return result

    vt = _visual(tmp_path)
    with patch("DocTest.VisualTest.cv2.matchTemplate", side_effect=zero_at_best):
        with pytest.raises(AssertionError, match="match value"):
            vt.image_should_contain_template(image_path, str(template_path), threshold=0.0, detection="template")
    # a tolerant search accepts it without a pixel check
    vt.image_should_contain_template(image_path, str(template_path), threshold=0.1, detection="template")


def test_exact_position_wins_over_a_lower_noisy_value():
    image = np.zeros((40, 40), np.uint8)
    image[5:15, 5:15] = 200
    image[25:35, 25:35] = 200
    image[26, 26] = 201                     # near-exact copy
    template = image[5:15, 5:15].copy()
    result = np.ones((31, 31), np.float32)
    result[25, 25] = 0.0                    # noise ranks the near-exact copy first
    result[5, 5] = 2.5e-7
    assert VisualTest._exact_template_position(result, image, template) == (5, 5)


# --- #186 SSIM on small images and thin edge blocks --------------------------

def _write(tmp_path, name, image):
    path = tmp_path / name
    cv2.imwrite(str(path), image)
    return str(path)


def test_change_in_a_two_pixel_edge_strip_fails_cleanly(tmp_path):
    rng = np.random.default_rng(3)
    ref = cv2.GaussianBlur(rng.integers(0, 256, (64, 66, 3), dtype=np.uint8), (5, 5), 0)
    cand = ref.copy()
    cand[10:20, 65] = 0
    with pytest.raises(AssertionError, match="different"):
        _visual(tmp_path).compare_images(
            _write(tmp_path, "a.png", ref), _write(tmp_path, "b.png", cand),
            threshold=0.05, block_based_ssim=True,
        )


def test_repository_photos_complete_in_block_mode(tmp_path):
    try:
        _visual(tmp_path).compare_images(
            str(TESTDATA / "Beach_left.jpg"), str(TESTDATA / "Beach_right.jpg"),
            threshold=0.6, block_based_ssim=True,
        )
    except AssertionError:
        pass


@pytest.mark.parametrize("shape", [(5, 5), (2, 40), (40, 1)])
def test_images_smaller_than_the_window_fail_as_different(tmp_path, shape):
    ref = np.full(shape + (3,), 200, np.uint8)
    cand = ref.copy()
    cand[0, 0] = 0
    with pytest.raises(AssertionError, match="different"):
        _visual(tmp_path).compare_images(_write(tmp_path, "a.png", ref), _write(tmp_path, "b.png", cand))


def test_block_scores_of_blocks_of_three_pixels_or_more_are_unchanged():
    rng = np.random.default_rng(5)
    ref = cv2.GaussianBlur(rng.integers(0, 256, (70, 70, 3), dtype=np.uint8), (5, 5), 0)
    cand = ref.copy()
    cand[66:70, 66:70] = 0                  # only the 6x6 corner block differs
    ok, score = Page(ref, 1).block_based_ssim_comparison(cand, threshold=1.5, block_size=32)
    expected = metrics.structural_similarity(
        cv2.cvtColor(ref[64:70, 64:70], cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(cand[64:70, 64:70], cv2.COLOR_BGR2GRAY),
        win_size=5, data_range=255.0,
    )
    assert score == pytest.approx(expected, abs=1e-12)


def test_document_representation_still_raises_value_error_for_a_mismatch(tmp_path):
    one = DocumentRepresentation(_pdf(tmp_path / "one.pdf", 1))
    two = DocumentRepresentation(_pdf(tmp_path / "two.pdf", 2))
    try:
        with pytest.raises(ValueError, match="reference 1, candidate 2"):
            list(one.iter_page_pairs(two))
    finally:
        one.close()
        two.close()
