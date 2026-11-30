"""Failing pages whose changes are all below the region size still get regions."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from DocTest.VisualTest import VisualTest

FIVE_PIXELS = [(83, 59), (90, 61), (118, 120), (100, 200), (110, 218)]


def _sidecar(directory):
    paths = [p for p in (Path(directory) / "doctest_results").glob("*.json") if p.name != "run.json"]
    assert len(paths) == 1
    return json.loads(paths[0].read_text(encoding="utf-8"))


def _pair(tmp_path, pixels, delta=32):
    reference = np.full((300, 400, 3), 255, dtype=np.uint8)
    candidate = reference.copy()
    for x, y in pixels:
        candidate[y, x] = 255 - delta
    cv2.imwrite(str(tmp_path / "reference.png"), reference)
    cv2.imwrite(str(tmp_path / "candidate.png"), candidate)
    return str(tmp_path / "reference.png"), str(tmp_path / "candidate.png")


def _covers(region, x, y):
    return (region["x"] <= x < region["x"] + region["width"]
            and region["y"] <= y < region["y"] + region["height"])


def test_five_changed_pixels_are_outlined(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reference, candidate = _pair(tmp_path, FIVE_PIXELS)
    with pytest.raises(AssertionError):
        VisualTest(result_json=True).compare_images(reference, candidate)
    page = _sidecar(tmp_path)["pages"][0]
    regions = page["diff_regions"]
    assert regions, "a failing page must carry regions"
    assert all(r["width"] >= 8 and r["height"] >= 8 for r in regions)
    for x, y in FIVE_PIXELS:
        assert any(_covers(r, x, y) for r in regions), (x, y)
    assert any("outlined individually" in note for note in page["notes"])
    assert (tmp_path / page["images"]["candidate_with_diff"]).is_file()


def test_ordinary_failure_keeps_engine_rectangles(tmp_path, monkeypatch, testdata_dir):
    monkeypatch.chdir(tmp_path)

    def not_used(self, absolute_diff):
        raise AssertionError("fallback must not run when the engine found rectangles")

    monkeypatch.setattr(VisualTest, "_small_difference_regions", not_used)
    with pytest.raises(AssertionError, match="different"):
        VisualTest(result_json=True).compare_images(
            str(testdata_dir / "birthday_1080.png"), str(testdata_dir / "birthday_1080_date_id.png"))
    page = _sidecar(tmp_path)["pages"][0]
    assert page["diff_regions"]
    assert not any("outlined individually" in note for note in page["notes"])


def test_regions_are_capped_and_strongest_first():
    diff = np.zeros((420, 420), dtype=np.uint8)
    for index in range(400):
        diff[10 + (index // 20) * 20, 10 + (index % 20) * 20] = 1 + index % 250
    regions = VisualTest()._small_difference_regions(diff)
    assert len(regions) == 50
    strengths = [int(diff[r["y"]:r["y"] + r["height"], r["x"]:r["x"] + r["width"]].max()) for r in regions]
    assert strengths == sorted(strengths, reverse=True)
    assert strengths[0] == 250


def test_regions_are_deterministic_and_inside_the_page():
    diff = np.zeros((50, 60), dtype=np.uint8)
    diff[0, 0] = diff[49, 59] = diff[20, 30] = diff[21, 33] = 40
    tester = VisualTest()
    first = tester._small_difference_regions(diff)
    assert first == tester._small_difference_regions(diff.copy())
    for r in first:
        assert r["x"] >= 0 and r["y"] >= 0
        assert r["x"] + r["width"] <= 60 and r["y"] + r["height"] <= 50
        assert r["width"] >= 8 and r["height"] >= 8
    # the two nearby pixels merge into one box; the corners stay separate
    assert len(first) == 3


def test_no_change_gives_no_regions():
    assert VisualTest()._small_difference_regions(np.zeros((10, 10), dtype=np.uint8)) == []
    assert VisualTest()._small_difference_regions(None) == []
