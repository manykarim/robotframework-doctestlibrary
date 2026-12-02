"""The library's SSIM reproduces the reference formula (issue #185).

Golden values were computed with scikit-image 0.27.0rc1
(``skimage.metrics.structural_similarity(a, b, full=True, data_range=255)``)
before the dependency was removed. PNG inputs only: JPEG decoding may differ
between OpenCV builds.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from DocTest.ssim import structural_similarity

ROOT = Path(__file__).parent.parent

# (reference, candidate, SSIM, SHA-256 of the Otsu threshold image)
GOLDEN_PAIRS = [
    ("testdata/Beach_left.png", "testdata/Beach_date.png", 0.970210371746,
     "79871f155cd6a22c1db40499822ae1a220f5a6c9e4ddf30ba25069f7d9c2a117"),
    ("testdata/small_A_reference.png", "testdata/small_A_moved.png", 0.509447054026,
     "cd27e7b8813c5abffb1ce7ab0aafb360acd7e4e312b923f9b0ca1a4339923a90"),
    ("testdata/Beach_date.png", "testdata/Beach_date_mask_partial.png", 0.456168404409,
     "6bbfe740062dd284b6ab0e50fcfa3e44c413734fc33fea7e39664b16e2018cf0"),
    ("utest/testdata/birthday_1080.png", "utest/testdata/birthday_1080_date_id.png", 0.98473206363,
     "97e5f015739c06c0bcf365f6e53768799344f1161b700d2c3bd437d3c4c2e684"),
    ("utest/testdata/birthday_left.png", "utest/testdata/birthday_right.png", 0.93460217891,
     "83f76c1328fd8752b58b958e337a46d30d10d78f02b1aad63efbcdd645a644b6"),
]

# Crops of Beach_left.png / Beach_date.png at (y=11, x=161): (height, width, window, SSIM)
GOLDEN_CROPS = [
    (3, 32, 3, 0.445510438924),
    (5, 32, 5, 0.364247016959),
    (32, 4, 3, 0.712256881115),
    (7, 7, 7, 0.000668431016),
    (32, 32, 7, 0.472877617588),
]


def _gray(path):
    return cv2.cvtColor(cv2.imread(str(ROOT / path)), cv2.COLOR_BGR2GRAY)


@pytest.mark.parametrize("reference,candidate,score,threshold_hash", GOLDEN_PAIRS)
def test_scores_and_regions_match_the_reference(reference, candidate, score, threshold_hash):
    mean, ssim_map = structural_similarity(_gray(reference), _gray(candidate), full=True)
    assert mean == pytest.approx(score, abs=1e-9)
    diff = (ssim_map * 255).astype("uint8")
    thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    assert hashlib.sha256(thresh.tobytes()).hexdigest() == threshold_hash


@pytest.mark.parametrize("height,width,window,score", GOLDEN_CROPS)
def test_small_windows_match_the_reference(height, width, window, score):
    a = _gray("testdata/Beach_left.png")[11:11 + height, 161:161 + width]
    b = _gray("testdata/Beach_date.png")[11:11 + height, 161:161 + width]
    assert structural_similarity(a, b, win_size=window) == pytest.approx(score, abs=1e-9)


def test_identical_images_score_one():
    image = _gray("testdata/small_A_reference.png")
    assert structural_similarity(image, image) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("a,b,options", [
    (np.zeros((10, 10), np.uint8), np.zeros((10, 11), np.uint8), {}),
    (np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10, 3), np.uint8), {}),
    (np.zeros((10, 10), np.uint8), np.zeros((10, 10), np.uint8), {"data_range": 0}),
    (np.zeros((10, 10), np.uint8), np.zeros((10, 10), np.uint8), {"win_size": 4}),
    (np.zeros((10, 10), np.uint8), np.zeros((10, 10), np.uint8), {"win_size": 1}),
    (np.zeros((5, 10), np.uint8), np.zeros((5, 10), np.uint8), {"win_size": 7}),
])
def test_invalid_inputs_raise(a, b, options):
    with pytest.raises(ValueError):
        structural_similarity(a, b, **options)


def test_library_does_not_import_scikit_image():
    import DocTest.DocumentRepresentation as representation

    source = Path(representation.__file__).read_text(encoding="utf-8")
    assert "skimage" not in source
