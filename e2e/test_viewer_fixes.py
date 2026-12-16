"""Viewer journeys: fit in every mode and pane size, and honest labels.

J17 fit: side-by-side panes, mode switches that keep a chosen zoom, window
    resize, a tall capture below the 0.25x floor, a new-baseline capture
J18 labels: difference score (scientific for tiny values) in viewer and
    history, DPI only for rendered documents, small differences outlined
    with a note, the notice for failing pages without regions
"""

import json
import os
import re
import shutil
import time
from urllib.parse import quote

import cv2
import fitz
import numpy as np
import pytest
import robot
from e2e_helpers import robot_path, run_robot_suite
from helpers import REPO_ROOT
from playwright.sync_api import Page, expect
from test_journeys import ingest_via_ui
from test_review_coverage import FAKE_WEB_LIBRARY

TESTDATA = REPO_ROOT / "testdata"
FIVE_PIXELS = [(83, 259), (90, 261), (118, 320), (100, 400), (110, 418)]


def _run_id(page: Page) -> int:
    return int(re.findall(r"run (\d+):", page.get_by_test_id("ingest-message").inner_text())[-1])


def _comparison(api, run_id: int, test_name: str) -> int:
    rows = api.get(f"/api/runs/{run_id}/tests").json()["rows"]
    return next(row["comparison_id"] for row in rows if row["name"] == test_name)


def _ingest(page: Page, server_url, output_xml) -> int:
    ingest_via_ui(page, server_url, output_xml)
    return _run_id(page)


def _open(page: Page, server_url, comparison_id: int) -> None:
    page.goto(f"{server_url}/#/comparisons/{comparison_id}")
    expect(page.get_by_test_id("comparison-status")).to_be_visible()


def _inside(page: Page, pane_testid: str) -> bool:
    pane = page.get_by_test_id(pane_testid)
    box = pane.bounding_box()
    image = pane.locator("img").first.bounding_box()
    if not box or not image:
        return False
    slack = 1.5  # pane border and sub-pixel rounding
    return (image["x"] >= box["x"] - slack and image["y"] >= box["y"] - slack
            and image["x"] + image["width"] <= box["x"] + box["width"] + slack
            and image["y"] + image["height"] <= box["y"] + box["height"] + slack)


def _expect_inside(page: Page, *pane_testids: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(_inside(page, testid) for testid in pane_testids):
            return
        page.wait_for_timeout(100)
    raise AssertionError(f"image not inside {[t for t in pane_testids if not _inside(page, t)]}")


def _wheel(page: Page, pane_testid: str, delta_y: int) -> None:
    box = page.get_by_test_id(pane_testid).bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, delta_y)


def _write_pair(directory, size, changed_pixels, name="page", delta=32):
    width, height = size
    reference = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(reference, (40, 40), (width - 40, 120), (60, 60, 60), -1)
    candidate = reference.copy()
    for x, y in changed_pixels:
        candidate[y, x] = (255 - delta,) * 3
    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(directory / f"{name}_reference.png"), reference)
    cv2.imwrite(str(directory / f"{name}_candidate.png"), candidate)
    return directory / f"{name}_reference.png", directory / f"{name}_candidate.png"


def test_mask_editor_only_draws_masks_on_their_page(page: Page, server_url, workspace):
    document = workspace / "mask-pages.pdf"
    with fitz.open() as pdf:
        pdf.new_page(width=200, height=200)
        pdf.new_page(width=200, height=200)
        pdf.save(str(document))

    page.goto(f"{server_url}/#/editor?file={quote(str(document))}")
    expect(page.get_by_text("page 1/2", exact=True)).to_be_visible()
    page.get_by_test_id("add-area-mask").click()
    page.get_by_test_id("prop-page").fill("2")
    page.get_by_test_id("import-text").fill(json.dumps({
        "page": " 2 ", "type": "coordinates",
        "x": 0, "y": 0, "width": 2000, "height": 2000,
    }))
    page.get_by_test_id("import-button").click()
    expect(page.get_by_test_id("mask-row-1")).to_contain_text("coordinates")

    def expect_overlays(area, coordinates):
        page.wait_for_function(
            """expected => {
                const canvases = document.querySelectorAll('.editor-canvas canvas');
                if (canvases.length !== 3) return false;
                const alpha = (canvas, x, y) => canvas.getContext('2d').getImageData(
                    Math.floor(canvas.width * x), Math.floor(canvas.height * y), 1, 1
                ).data[3] > 0;
                return alpha(canvases[1], 0.5, 0.05) === expected[0]
                    && alpha(canvases[2], 0.5, 0.5) === expected[1];
            }""",
            arg=[area, coordinates],
        )

    expect_overlays(False, False)
    page.get_by_role("button", name="▶").click()
    expect(page.get_by_text("page 2/2", exact=True)).to_be_visible()
    expect_overlays(True, True)

    page.get_by_test_id("prop-page").fill("all")
    page.get_by_role("button", name="◀").click()
    expect(page.get_by_text("page 1/2", exact=True)).to_be_visible()
    expect_overlays(True, False)


def _compare_suite(pairs):
    tests = "\n".join(
        f"{name}\n    Run Keyword And Expect Error    *\n"
        f"    ...    Compare Images    {robot_path(reference)}    {robot_path(candidate)}\n"
        for name, (reference, candidate) in pairs.items())
    return ("*** Settings ***\nLibrary    DocTest.VisualTest    result_json=true    take_screenshots=false\n\n"
            "*** Test Cases ***\n" + tests)


def _run_fake_web(base, suite_body, output):
    library_dir = base / "lib"
    library_dir.mkdir(parents=True, exist_ok=True)
    (library_dir / "fakeweb.py").write_text(FAKE_WEB_LIBRARY, encoding="utf-8")
    suite = (
        "*** Settings ***\nLibrary    fakeweb\n"
        f"Library    DocTest.WebVisualTest    baseline_directory={robot_path(base / 'baselines')}"
        "    retry_timeout=0    take_screenshots=false\n\n"
        "*** Variables ***\n${DOCTEST_RESULT_JSON}    True\n\n*** Test Cases ***\n" + suite_body)
    run_dir = base / output
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "suite.robot").write_text(suite, encoding="utf-8")
    with open(os.devnull, "w") as devnull:
        rc = robot.run(str(run_dir / "suite.robot"), outputdir=str(run_dir), output="output.xml", log=None,
                       report=None, pythonpath=[str(library_dir)], stdout=devnull)
    assert rc == 0
    return run_dir / "output.xml"


def _rewrite_sidecars(run_dir, change):
    """Rewrite every comparison sidecar of a run (simulating an older result)."""
    for path in (run_dir / "doctest_results").glob("*.json"):
        if path.name == "run.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")


def test_j17_fit_follows_the_pane(page: Page, server_url, workspace, api):
    base = workspace / "j17"
    reference, candidate = _write_pair(base / "images", (1000, 700), [(500, 300 + i * 30) for i in range(10)])
    tall_reference, tall_candidate = _write_pair(base / "images", (1000, 6000), [(500, 3000)], name="tall")
    output_xml = run_robot_suite(_compare_suite({
        "Wide Page": (reference, candidate),
        "Tall Capture": (tall_reference, tall_candidate),
    }), base / "run")
    run_id = _ingest(page, server_url, output_xml)

    page.set_viewport_size({"width": 1280, "height": 900})
    _open(page, server_url, _comparison(api, run_id, "Wide Page"))
    _expect_inside(page, "pane-overlay")

    # a mode switch refits a still-fitted view to the narrower panes
    page.click('[data-testid="mode-side-by-side"]')
    _expect_inside(page, "pane-reference", "pane-candidate", "pane-diff")

    # Fit after 100% measures the panes on screen
    page.click('[data-testid="actual-size-button"]')
    page.click('[data-testid="fit-button"]')
    _expect_inside(page, "pane-reference", "pane-candidate", "pane-diff")

    # a chosen zoom survives a mode switch
    zoom = page.get_by_test_id("zoom-level")
    _wheel(page, "pane-reference", -300)
    chosen = zoom.inner_text()
    page.click('[data-testid="mode-overlay"]')
    expect(zoom).to_have_text(chosen)
    page.click('[data-testid="fit-button"]')
    _expect_inside(page, "pane-overlay")

    # a narrower window refits the still-fitted view
    page.click('[data-testid="mode-side-by-side"]')
    _expect_inside(page, "pane-reference", "pane-candidate", "pane-diff")
    page.set_viewport_size({"width": 820, "height": 900})
    _expect_inside(page, "pane-reference", "pane-candidate", "pane-diff")

    # a tall capture fits below 0.25x, and zooming out stays at the fitted scale
    page.set_viewport_size({"width": 1280, "height": 900})
    _open(page, server_url, _comparison(api, run_id, "Tall Capture"))
    page.click('[data-testid="mode-side-by-side"]')
    _expect_inside(page, "pane-reference", "pane-candidate", "pane-diff")
    fitted = zoom.inner_text()
    assert float(fitted.rstrip("×")) < 0.25
    _wheel(page, "pane-reference", 300)
    expect(zoom).to_have_text(fitted)


def test_j17_new_baseline_capture_is_fitted(page: Page, server_url, workspace, api):
    base = workspace / "j17-baseline"
    capture, _ = _write_pair(base / "images", (1600, 2400), [], name="capture")
    output_xml = _run_fake_web(base, (
        f"New Page Baseline\n    Show Image    {robot_path(capture)}\n"
        "    Compare Page To Baseline    tall-page\n"), "run")
    run_id = _ingest(page, server_url, output_xml)
    _open(page, server_url, _comparison(api, run_id, "New Page Baseline"))
    expect(page.get_by_test_id("single-image")).to_be_visible()
    _expect_inside(page, "pane-single")


def test_j18_labels_dpi_and_regionless_failures(page: Page, server_url, workspace, api):
    base = workspace / "j18"
    page.set_viewport_size({"width": 1280, "height": 900})

    # web comparison failing on five pixels, run twice for the history
    # a faint change on a large page: difference ~8e-6, below every region filter
    reference, candidate = _write_pair(base / "images", (1000, 700), FIVE_PIXELS, name="form", delta=8)
    body = (f"Create Baseline\n    Show Image    {robot_path(reference)}\n"
            "    Compare Page To Baseline    form\n\n"
            f"Five Pixels\n    Show Image    {robot_path(candidate)}\n"
            "    Run Keyword And Expect Error    The compared images are different.\n"
            "    ...    Compare Page To Baseline    form\n")
    _ingest(page, server_url, _run_fake_web(base, body, "run1"))
    second_xml = _run_fake_web(base, body, "run2")
    run_id = _ingest(page, server_url, second_xml)
    comparison_id = _comparison(api, run_id, "Five Pixels")
    _open(page, server_url, comparison_id)
    expect(page.get_by_test_id("dpi-banner")).to_have_count(0)
    expect(page.get_by_test_id("page-score")).to_contain_text("Difference (1 − SSIM)")
    expect(page.get_by_test_id("page-score")).to_contain_text("e-")
    expect(page.get_by_test_id("history-score-" + str(comparison_id))).to_contain_text("e-")
    expect(page.get_by_test_id("page-notes")).to_contain_text("outlined individually")
    expect(page.get_by_test_id("no-regions-notice")).to_have_count(0)
    expect(page.get_by_test_id("next-region")).to_be_enabled()
    assert page.locator('[data-testid^="region-outline-"]').count() >= 1

    # mask editor on a screenshot: no DPI for pixel masks, shown once a mask is in mm
    page.goto(f"{server_url}/#/editor?file={quote(str(reference))}")
    expect(page.locator(".editor-canvas canvas").first).to_be_visible()
    page.click('[data-testid="add-coordinates-mask"]')
    expect(page.get_by_test_id("prop-unit")).to_have_value("px")
    expect(page.get_by_test_id("editor-dpi")).to_have_count(0)
    page.select_option('[data-testid="prop-unit"]', "mm")
    expect(page.get_by_test_id("editor-dpi")).to_be_visible()

    # the same result from an older library: no regions, no note
    older = base / "run-older"
    shutil.copytree(base / "run2", older)

    def drop_regions(data):
        for record in data.get("pages", []):
            record["diff_regions"] = []
            record["notes"] = []

    _rewrite_sidecars(older, drop_regions)
    older_run = _ingest(page, server_url, older / "output.xml")
    _open(page, server_url, _comparison(api, older_run, "Five Pixels"))
    notice = page.get_by_test_id("no-regions-notice")
    expect(notice).to_contain_text("blink")
    expect(notice).to_contain_text("overlay")
    expect(notice).to_contain_text("the diff image")
    expect(notice).not_to_contain_text("highlight")
    expect(page.get_by_test_id("next-region")).to_be_disabled()
    expect(page.get_by_test_id("prev-region")).to_be_disabled()

    # size mismatch: no diff image, the library's note is shown
    small, _ = _write_pair(base / "images", (400, 300), [], name="small")
    large, _ = _write_pair(base / "images", (500, 300), [], name="large")
    mismatch_xml = run_robot_suite(_compare_suite({"Size Mismatch": (small, large)}), base / "mismatch")
    mismatch_run = _ingest(page, server_url, mismatch_xml)
    _open(page, server_url, _comparison(api, mismatch_run, "Size Mismatch"))
    expect(page.get_by_test_id("no-regions-notice")).to_be_visible()
    expect(page.get_by_test_id("no-regions-notice")).not_to_contain_text("diff image")
    expect(page.get_by_test_id("page-notes")).to_contain_text("Image dimensions are different")
    # the fit covers the larger candidate too
    page.click('[data-testid="mode-side-by-side"]')
    _expect_inside(page, "pane-reference", "pane-candidate")

    # a PDF result without recorded formats still shows its rendering DPI
    pdf_dir = base / "pdf"
    pdf_xml = run_robot_suite(_compare_suite({
        "Changed Pdf": (TESTDATA / "sample_1_page.pdf", TESTDATA / "sample_1_page_changed.pdf"),
    }), pdf_dir)

    def drop_formats(data):
        for role in ("reference", "candidate"):
            (data.get(role) or {}).pop("format", None)

    _rewrite_sidecars(pdf_dir, drop_formats)
    pdf_run = _ingest(page, server_url, pdf_xml)
    _open(page, server_url, _comparison(api, pdf_run, "Changed Pdf"))
    expect(page.get_by_test_id("dpi-banner")).to_contain_text("DPI")


def test_mask_editor_scale_resizes_canvas_and_keeps_masks_panel_left(page: Page, server_url, workspace):
    reference, _ = _write_pair(workspace / "scale", (1000, 700), [])
    page.set_viewport_size({"width": 1600, "height": 1000})
    page.goto(f"{server_url}/#/editor?file={quote(str(reference))}")
    canvas = page.locator(".editor-canvas canvas").first
    expect(canvas).to_be_visible()

    def canvas_width() -> float:
        return canvas.bounding_box()["width"]

    side_x = page.locator(".editor-side").bounding_box()["x"]
    assert side_x < canvas.bounding_box()["x"]
    assert page.locator(".editor-layout > *").first.get_attribute("class") == "editor-side"
    field = page.get_by_role("spinbutton", name="Scale in percent")
    slider = page.get_by_test_id("editor-scale")
    # fit: min(1, 900 / 1000, 640 / 700) = 0.9
    expect(field).to_have_value("90")
    assert abs(canvas_width() - 900) <= 2

    field.select_text()
    field.press_sequentially("1")
    expect(field).to_have_value("1")
    assert abs(canvas_width() - 900) <= 2
    field.press_sequentially("50")
    # a value within the limits applies while typing, before Enter
    expect(slider).to_have_value("150")
    assert abs(canvas_width() - 1500) <= 2
    field.press("Enter")
    expect(field).to_have_value("150")
    assert abs(canvas_width() - 1500) <= 2
    for percent, commit in [(50, "Enter"), (25, "Tab"), (300, "Tab")]:
        field.select_text()
        field.press_sequentially(str(percent))
        field.press(commit)
        expect(field).to_have_value(str(percent))
        expect(slider).to_have_value(str(percent))
        assert abs(canvas_width() - percent * 10) <= 2

    field.select_text()
    field.press("Backspace")
    expect(field).to_have_value("")
    field.press("Tab")
    expect(field).to_have_value("300")
    for typed, commit, clamped in [("5", "Tab", "10"), ("450", "Enter", "400")]:
        field.select_text()
        field.press_sequentially(typed)
        field.press(commit)
        expect(field).to_have_value(clamped)
        expect(slider).to_have_value(clamped)

    slider.focus()
    slider.press("Home")
    expect(field).to_have_value("10")
    slider.press("End")
    expect(field).to_have_value("400")
    assert page.locator(".editor-side").bounding_box()["x"] == side_x

    page.click('[data-testid="editor-scale-fit"]')
    expect(field).to_have_value("90")
    assert abs(canvas_width() - 900) <= 2

    # Mask coordinates remain image-relative after zooming and scrolling.
    field.select_text()
    field.press_sequentially("150")
    field.press("Enter")
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    box = canvas.bounding_box()
    page.mouse.move(box["x"] + 150, box["y"] + 900)
    page.mouse.down()
    page.mouse.move(box["x"] + 270, box["y"] + 960, steps=5)
    page.mouse.up()
    masks_file = workspace / "scale" / "masks.json"
    page.get_by_test_id("mask-file").fill(str(masks_file))
    page.get_by_test_id("save-masks").click()
    expect(page.get_by_test_id("editor-message")).to_contain_text("Saved 1 masks")
    mask = json.loads(masks_file.read_text())[0]
    for key, expected in {"x": 100, "y": 600, "width": 80, "height": 40}.items():
        assert abs(mask[key] - expected) <= 1

    small, _ = _write_pair(workspace / "scale", (400, 300), [], name="small")
    page.get_by_test_id("doc-file").fill(str(small))
    expect(field).to_have_value("100")
    expect(canvas).to_have_css("width", "400px")


@pytest.mark.parametrize("size", [(1654, 2339), (3508, 4961), (400, 18000)])
def test_mask_editor_high_dpi_zoom_stays_drawn(browser, server_url, workspace, size):
    reference, _ = _write_pair(workspace / f"scale-{size[0]}-{size[1]}", size, [])
    context = browser.new_context(viewport={"width": 1600, "height": 1000}, device_scale_factor=2)
    try:
        page = context.new_page()
        page.goto(f"{server_url}/#/editor?file={quote(str(reference))}")
        canvas = page.locator(".editor-canvas canvas").first
        expect(canvas).to_be_visible()
        field = page.get_by_test_id("editor-scale-input")
        slider = page.get_by_test_id("editor-scale")
        fitted_percent = round(min(1, 900 / size[0], 640 / size[1]) * 100)
        lowest = str(min(10, fitted_percent))
        expect(field).to_have_value(str(fitted_percent))
        expect(slider).to_have_value(str(fitted_percent))
        expect(field).to_have_attribute("min", lowest)
        expect(slider).to_have_attribute("min", lowest)
        maximum = int(field.get_attribute("max"))
        assert 10 <= maximum < 400
        expect(slider).to_have_attribute("max", str(maximum))
        field.select_text()
        field.press_sequentially("400")
        field.press("Enter")
        expect(field).to_have_value(str(maximum))
        expect(slider).to_have_value(str(maximum))
        assert abs(canvas.bounding_box()["width"] - size[0] * maximum / 100) <= 2
        page.wait_for_function("""() => {
          const canvas = document.querySelector('.editor-canvas canvas');
          return canvas.getContext('2d').getImageData(
            Math.floor(canvas.width / 2), Math.floor(canvas.height / 2), 1, 1
          ).data[3] === 255;
        }""")
        layers = page.locator(".editor-canvas canvas").evaluate_all(
            "canvases => canvases.map(c => [c.width, c.height])")
        assert len(layers) == 3
        for width, height in layers:
            assert width * height <= 50_000_000
            assert max(width, height) <= 32_767
        slider.focus()
        slider.press("Home")
        expect(field).to_have_value(lowest)
        slider.press("End")
        expect(field).to_have_value(str(maximum))
    finally:
        context.close()


def test_mask_editor_zoom_is_kept_between_document_pages(page: Page, server_url, workspace):
    document = workspace / "scale-pages.pdf"
    with fitz.open() as pdf:
        for _ in range(2):
            pdf.new_page(width=360, height=500)
        pdf.save(document)
    page.goto(f"{server_url}/#/editor?file={quote(str(document))}&dpi=72")
    expect(page.get_by_text("page 1/2", exact=True)).to_be_visible()
    field = page.get_by_test_id("editor-scale-input")
    field.select_text()
    field.press_sequentially("150")
    field.press("Enter")
    page.get_by_role("button", name="▶", exact=True).click()
    expect(page.get_by_text("page 2/2", exact=True)).to_be_visible()
    expect(field).to_have_value("150")
    expect(page.locator(".editor-canvas canvas").first).to_have_css("width", "540px")


def test_mask_editor_lowest_zoom_of_a_tall_page_is_its_fit(page: Page, server_url, workspace):
    # fit: 640 / 18000 = 3.56 %, shown as 4; drawn 640 px tall, while 4 % would be 720 px
    reference, _ = _write_pair(workspace / "scale-tall", (400, 18000), [], name="tall")
    page.set_viewport_size({"width": 1600, "height": 1000})
    page.goto(f"{server_url}/#/editor?file={quote(str(reference))}")
    canvas = page.locator(".editor-canvas canvas").first
    expect(canvas).to_be_visible()
    field = page.get_by_test_id("editor-scale-input")
    slider = page.get_by_test_id("editor-scale")

    def expect_fit():
        expect(field).to_have_value("4")
        expect(slider).to_have_value("4")
        assert abs(canvas.bounding_box()["height"] - 640) <= 2

    def zoom_to_50():
        field.select_text()
        field.press_sequentially("50")
        field.press("Enter")
        expect(slider).to_have_value("50")
        assert abs(canvas.bounding_box()["height"] - 9000) <= 2

    expect_fit()
    expect(field).to_have_attribute("min", "4")
    expect(slider).to_have_attribute("min", "4")

    zoom_to_50()
    slider.focus()
    slider.press("Home")
    expect_fit()

    zoom_to_50()
    field.select_text()
    field.press_sequentially("4")
    expect_fit()

    zoom_to_50()
    field.select_text()
    field.press_sequentially("1")
    field.press("Tab")
    expect_fit()

    zoom_to_50()
    field.press("ArrowUp")
    expect(field).to_have_value("51")
    expect(slider).to_have_value("51")


def test_mask_editor_zoom_stays_within_the_next_pages_limits(page: Page, server_url, workspace):
    # page 1 fits at 640 / 14000 = 4.6 %, page 2 at 100 % with a lowest zoom of 10 %
    document = workspace / "scale-mixed-pages.pdf"
    with fitz.open() as pdf:
        pdf.new_page(width=360, height=14000)
        pdf.new_page(width=360, height=500)
        pdf.save(document)
    page.goto(f"{server_url}/#/editor?file={quote(str(document))}&dpi=72")
    expect(page.get_by_text("page 1/2", exact=True)).to_be_visible()
    field = page.get_by_test_id("editor-scale-input")
    slider = page.get_by_test_id("editor-scale")
    expect(field).to_have_value("5")
    field.select_text()
    field.press_sequentially("6")
    field.press("Enter")
    expect(slider).to_have_value("6")

    page.get_by_role("button", name="▶", exact=True).click()
    expect(page.get_by_text("page 2/2", exact=True)).to_be_visible()
    expect(field).to_have_value("10")
    expect(slider).to_have_value("10")
    canvas = page.locator(".editor-canvas canvas").first
    assert abs(canvas.bounding_box()["height"] - 50) <= 2
