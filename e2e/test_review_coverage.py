"""Journeys for results beyond image comparisons (served dashboard, real robot runs).

J15 print-job ticket review: findings by page, document formats, no viewer,
    no recompare; a cross-format accept is refused
J16 web baselines: new-baseline filter with the capture alone; accepting a
    missing baseline creates it and clears the gate; rendering-only results
    are filtered and accepted
"""

import os
import subprocess
import sys

from e2e_helpers import CAND_IMAGE, REF_IMAGE, robot_path, run_robot_suite
from helpers import REPO_ROOT
from playwright.sync_api import Page, expect
from test_journeys import ingest_via_ui, ingested_run_row

TESTDATA = REPO_ROOT / "testdata"

FAKE_WEB_LIBRARY = '''
import shutil
from pathlib import Path

import DocTest.WebVisualTest as web

__all__ = ["show_image"]


class _Adapter:
    library_name = "Fake"
    image = None

    def describe(self):
        return {"library": "Fake", "browser": "fake", "viewport": "10x10"}

    def capture_page(self, path, full_page=True):
        shutil.copyfile(self.image, path)
        return Path(path)

    def capture_element(self, path, locator):
        return self.capture_page(path)

    def element_rects(self, locator):
        return []

    def capture_scale(self):
        return 1.0

    def device_pixel_ratio(self):
        return 1.0

    def dom_snapshot(self, locator=None):
        return '{"tag": "body", "children": ["unchanged"]}'


ADAPTER = _Adapter()
web.detect_adapter = lambda name=None: ADAPTER


def show_image(path):
    ADAPTER.image = path
'''


def _gate(workspace, run_id) -> int:
    return subprocess.run(
        [sys.executable, "-m", "doctest_dashboard.cli", "--data-dir", str(workspace / ".dashboard"),
         "gate", str(run_id)], capture_output=True).returncode


def _run_id(page: Page) -> int:
    import re
    return int(re.findall(r"run (\d+):", page.get_by_test_id("ingest-message").inner_text())[-1])


def test_j15_print_job_findings_and_refused_cross_format_accept(page: Page, server_url, workspace):
    import shutil

    base = workspace / "j15"
    artifacts = base / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    for name in ("invoice.pcl", "invoice_letterformat.pcl", "invoice.ps"):
        shutil.copyfile(TESTDATA / name, artifacts / name)
    suite = f"""*** Settings ***
Library    DocTest.PrintJobTests

*** Variables ***
${{DOCTEST_RESULT_JSON}}    True

*** Test Cases ***
Same Language Tickets
    Run Keyword And Expect Error    The compared print job tickets are different:*
    ...    Compare Print Job Tickets    {robot_path(artifacts / "invoice.pcl")}    {robot_path(artifacts / "invoice_letterformat.pcl")}

Cross Language Tickets
    Run Keyword And Expect Error    The compared print job tickets are different:*
    ...    Compare Print Job Tickets    {robot_path(artifacts / "invoice_letterformat.pcl")}    {robot_path(artifacts / "invoice.ps")}
"""
    output_xml = run_robot_suite(suite, base / "run")
    ingest_via_ui(page, server_url, output_xml)
    ingested_run_row(page).click()
    rows = page.locator('[data-testid="test-grid"] tr.clickable')
    expect(rows).to_have_count(2)

    rows.first.click()
    expect(page.get_by_test_id("comparison-keyword")).to_have_text("Compare Print Job Tickets")
    expect(page.get_by_test_id("findings-view")).to_be_visible()
    expect(page.get_by_test_id("findings-page-1")).to_contain_text("paper_size A4 → Letter")
    expect(page.get_by_test_id("format-reference")).to_have_text("pcl5")
    expect(page.get_by_test_id("settings-panel")).to_be_visible()
    expect(page.locator('[data-testid^="mode-"]')).to_have_count(0)
    expect(page.get_by_test_id("accept-page")).to_have_count(0)
    expect(page.get_by_test_id("add-mask-from-region")).to_have_count(0)

    page.go_back()
    page.locator('[data-testid="test-grid"] tr.clickable').nth(1).click()
    expect(page.get_by_test_id("format-candidate")).to_have_text("ps")
    before = (artifacts / "invoice_letterformat.pcl").read_bytes()
    page.click('[data-testid="accept-comparison"]')
    message = page.get_by_test_id("action-message")
    expect(message).to_contain_text("pcl5")
    expect(message).to_contain_text("ps document")
    assert (artifacts / "invoice_letterformat.pcl").read_bytes() == before


def test_j16_web_baselines_and_rendering_only(page: Page, server_url, workspace, api):
    import robot

    base = workspace / "j16"
    run_dir = base / "run"
    library_dir = base / "lib"
    library_dir.mkdir(parents=True, exist_ok=True)
    (library_dir / "fakeweb.py").write_text(FAKE_WEB_LIBRARY, encoding="utf-8")
    suite = f"""*** Settings ***
Library    fakeweb
Library    DocTest.WebVisualTest    baseline_directory=${{OUTPUT_DIR}}${{/}}baselines    retry_timeout=0
...        dom_analysis=True    accept_rendering_only=True    take_screenshots=false

*** Variables ***
${{DOCTEST_RESULT_JSON}}    True

*** Test Cases ***
New Page Baseline
    Show Image    {robot_path(REF_IMAGE)}
    Compare Page To Baseline    page

Rendering Only Change
    Show Image    {robot_path(CAND_IMAGE)}
    Compare Page To Baseline    page

Missing Baseline
    Run Keyword And Expect Error    *does not exist*
    ...    Compare Page To Baseline    checkout    on_missing_baseline=fail
"""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "suite.robot").write_text(suite, encoding="utf-8")
    with open(os.devnull, "w") as devnull:
        rc = robot.run(str(run_dir / "suite.robot"), outputdir=str(run_dir), output="output.xml", log=None,
                       report=None, pythonpath=[str(library_dir)], stdout=devnull)
    assert rc == 0
    ingest_via_ui(page, server_url, run_dir / "output.xml")
    run_id = _run_id(page)
    ingested_run_row(page).click()

    # new baseline: badge, filter, the capture alone
    page.select_option('[data-testid="baseline-filter"]', "created")
    rows = page.locator('[data-testid="test-grid"] tr.clickable')
    expect(rows).to_have_count(1)
    expect(rows.first.locator('img.thumb')).to_have_count(1)
    rows.first.click()
    expect(page.get_by_test_id("baseline-badge")).to_have_text("New baseline")
    expect(page.get_by_test_id("single-image")).to_be_visible()
    expect(page.locator('[data-testid^="mode-"]')).to_have_count(0)

    # missing baseline blocks the gate until accepted
    assert _gate(workspace, run_id) == 1
    page.go_back()
    page.select_option('[data-testid="baseline-filter"]', "missing")
    expect(rows).to_have_count(1)
    rows.first.click()
    expect(page.get_by_test_id("baseline-badge")).to_have_text("Missing baseline")
    page.click('[data-testid="accept-comparison"]')
    expect(page.get_by_test_id("action-message")).to_contain_text("Accepted")
    assert (run_dir / "baselines" / "checkout.png").is_file()
    assert _gate(workspace, run_id) == 0

    # rendering-only: filtered, DOM verdict shown, selectable and accepted
    page.go_back()
    page.select_option('[data-testid="baseline-filter"]', "")
    page.select_option('[data-testid="assessment-filter"]', "rendering_only")
    expect(rows).to_have_count(1)
    comparison_id = rows.first.get_attribute("data-testid").removeprefix("comparison-row-")
    expect(page.get_by_test_id(f"badge-rendering-only-{comparison_id}")).to_be_visible()
    page.check(f'[data-testid="select-{comparison_id}"]')
    page.click('[data-testid="accept-selected"]')
    page.click('[data-testid="confirm-batch-yes"]')
    expect(page.get_by_test_id("batch-message")).to_contain_text("Accepted 1")
    detail = api.get(f"/api/comparisons/{comparison_id}").json()
    assert detail["review_state"] == "accepted"
    page.goto(f"{server_url}/#/comparisons/{comparison_id}")
    expect(page.get_by_test_id("assessment-dom")).to_contain_text("DOM identical")
