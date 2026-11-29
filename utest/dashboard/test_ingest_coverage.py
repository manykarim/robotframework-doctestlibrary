"""Every DocTest comparison keyword is collected: web baselines, print jobs,
aliased libraries and user keywords wrapping comparisons. A real Robot run;
only the browser capture is replaced by a fake adapter serving image files."""

import os
import sqlite3
from pathlib import Path

import pytest

from doctest_dashboard.cli import main as cli_main
from doctest_dashboard.db import Database
from doctest_dashboard.ingest import ingest_output_xml
from helpers import CAND_IMAGE, REF_IMAGE, REPO_ROOT, robot_path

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

TESTDATA = REPO_ROOT / "testdata"

SUITE = f"""
*** Settings ***
Library    fakeweb
Library    DocTest.WebVisualTest    baseline_directory=${{OUTPUT_DIR}}${{/}}baselines    retry_timeout=0
...        dom_analysis=True    accept_rendering_only=True    take_screenshots=false
Library    DocTest.VisualTest    take_screenshots=false    AS    Visual
Library    DocTest.PrintJobTests

*** Variables ***
${{DOCTEST_RESULT_JSON}}    True

*** Keywords ***
Compare Twice
    Visual.Compare Images    {robot_path(REF_IMAGE)}    {robot_path(REF_IMAGE)}
    Visual.Compare Images    {robot_path(REF_IMAGE)}    {robot_path(REF_IMAGE)}

*** Test Cases ***
Web Baseline Created
    Show Image    {robot_path(REF_IMAGE)}
    Compare Page To Baseline    page

Web Rendering Only
    Show Image    {robot_path(CAND_IMAGE)}
    Compare Page To Baseline    page

Web Missing Baseline
    Run Keyword And Expect Error    *does not exist*
    ...    Compare Page To Baseline    other    on_missing_baseline=fail

Print Job Tickets
    Run Keyword And Expect Error    The compared print job tickets are different:*
    ...    Compare Print Job Tickets    {robot_path(TESTDATA / "invoice.pcl")}    {robot_path(TESTDATA / "invoice_letterformat.pcl")}

Alias Comparison
    Visual.Compare Images    {robot_path(REF_IMAGE)}    {robot_path(REF_IMAGE)}

Wrapped Twice
    Compare Twice
"""


@pytest.fixture(scope="module")
def coverage_output_xml(tmp_path_factory) -> Path:
    import robot

    out_dir = tmp_path_factory.mktemp("coverage_run")
    library_dir = out_dir / "lib"
    library_dir.mkdir()
    (library_dir / "fakeweb.py").write_text(FAKE_WEB_LIBRARY, encoding="utf-8")
    suite = out_dir / "suite.robot"
    suite.write_text(SUITE, encoding="utf-8")
    with open(os.devnull, "w") as devnull:
        rc = robot.run(str(suite), outputdir=str(out_dir), output="output.xml", log=None, report=None,
                       pythonpath=[str(library_dir)], stdout=devnull)
    assert rc == 0, f"robot run failed with rc={rc}"
    return out_dir / "output.xml"


def _comparisons(database, test_name):
    return database.query(
        "SELECT c.* FROM comparisons c JOIN tests t ON c.test_id = t.id WHERE t.name = ? ORDER BY c.id",
        (test_name,))


def test_every_comparison_is_collected(database, config, coverage_output_xml):
    summary = ingest_output_xml(database, config, coverage_output_xml)
    assert summary.comparisons == 7
    assert summary.degraded_comparisons == 0


def test_web_baseline_comparisons(database, config, coverage_output_xml):
    ingest_output_xml(database, config, coverage_output_xml)
    created = _comparisons(database, "Web Baseline Created")[0]
    assert created["library"] == "DocTest.WebVisualTest" and created["baseline_event"] == "created"
    assert created["keyword"] == "Compare Page To Baseline" and not created["degraded"]
    missing = _comparisons(database, "Web Missing Baseline")[0]
    assert missing["status"] == "FAIL" and missing["review_state"] == "unresolved"
    assert missing["baseline_event"] == "missing"


def test_rendering_only_pass_is_flagged(database, config, coverage_output_xml):
    ingest_output_xml(database, config, coverage_output_xml)
    row = _comparisons(database, "Web Rendering Only")[0]
    assert row["status"] == "PASS" and row["review_state"] == "passed"
    assert row["rendering_only"] == 1 and row["dom_verdict"] == "identical"


def test_print_job_comparison(database, config, coverage_output_xml):
    import json

    ingest_output_xml(database, config, coverage_output_xml)
    row = _comparisons(database, "Print Job Tickets")[0]
    assert row["library"] == "DocTest.PrintJobTests" and row["status"] == "FAIL"
    assert json.loads(row["sidecar_json"])["facets"][0]["facet"] == "ticket"


def test_alias_and_wrapper(database, config, coverage_output_xml):
    ingest_output_xml(database, config, coverage_output_xml)
    alias = _comparisons(database, "Alias Comparison")
    assert len(alias) == 1 and alias[0]["library"] == "Visual"
    wrapped = _comparisons(database, "Wrapped Twice")
    assert len(wrapped) == 2 and {row["library"] for row in wrapped} == {"Visual"}


def test_gate_blocks_on_missing_baseline_until_accepted(client, database, config, coverage_output_xml):
    summary = ingest_output_xml(database, config, coverage_output_xml)
    data_dir = str(config.data_dir)
    assert cli_main(["--data-dir", data_dir, "gate", str(summary.run_id)]) == 1
    for name in ("Web Missing Baseline", "Print Job Tickets"):
        row = _comparisons(database, name)[0]
        if name == "Print Job Tickets":
            client.post(f"/api/comparisons/{row['id']}/reject", json={"reason": "expected"})
        else:
            response = client.post(f"/api/comparisons/{row['id']}/accept", json={})
            assert response.status_code == 200, response.text
            assert Path(row["reference_path"]).is_file()
    assert cli_main(["--data-dir", data_dir, "gate", str(summary.run_id)]) == 0


def test_old_database_gains_columns(tmp_path):
    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE comparisons (id INTEGER PRIMARY KEY, test_id INTEGER NOT NULL, keyword TEXT NOT NULL, "
        "library TEXT, status TEXT NOT NULL, degraded INTEGER NOT NULL DEFAULT 0, "
        "review_state TEXT NOT NULL DEFAULT 'unresolved', sidecar_path TEXT, sidecar_json TEXT, "
        "reference_path TEXT, candidate_path TEXT, identity TEXT NOT NULL, images_json TEXT);"
        "INSERT INTO comparisons (test_id, keyword, status, identity) VALUES (1, 'Compare Images', 'FAIL', 'x');")
    connection.commit()
    connection.close()
    database = Database(path)
    try:
        columns = {row["name"] for row in database.query("PRAGMA table_info(comparisons)")}
        assert {"rendering_only", "dom_verdict", "llm_decision", "baseline_event"} <= columns
        assert database.query_one("SELECT rendering_only FROM comparisons")["rendering_only"] == 0
    finally:
        database.close()


def _synthetic_run(database, count=120):
    run_id = database.upsert_run("synthetic/output.xml", "synthetic", None, None)
    for index in range(count):
        test_id = database.insert_test(run_id, "Suite", f"T{index}", "PASS", "")
        flags = {"rendering_only": index % 2 == 0, "dom_verdict": "identical" if index % 2 == 0 else "changed",
                 "llm_decision": "approve" if index % 3 == 0 else None,
                 "baseline_event": "created" if index % 10 == 0 else None}
        database.insert_comparison(test_id, "Compare Page To Baseline", "DocTest.WebVisualTest",
                                   "PASS" if index % 2 == 0 else "FAIL", False, f"id{index}", flags=flags)
    return run_id


def test_filters_count_and_paginate_on_the_server(client, database):
    run_id = _synthetic_run(database)
    first = client.get(f"/api/runs/{run_id}/tests", params={"assessment": "rendering_only", "limit": 50}).json()
    second = client.get(f"/api/runs/{run_id}/tests",
                        params={"assessment": "rendering_only", "limit": 50, "offset": 50}).json()
    assert first["total"] == 60 and len(first["rows"]) == 50 and len(second["rows"]) == 10
    assert all(row["rendering_only"] == 1 for row in first["rows"] + second["rows"])
    assert client.get(f"/api/runs/{run_id}/tests", params={"assessment": "dom_identical"}).json()["total"] == 60
    assert client.get(f"/api/runs/{run_id}/tests", params={"assessment": "llm_approve"}).json()["total"] == 40
    assert client.get(f"/api/runs/{run_id}/tests", params={"baseline": "created"}).json()["total"] == 12
    combined = client.get(f"/api/runs/{run_id}/tests", params={"assessment": "llm_approve", "status": "FAIL"}).json()
    assert combined["total"] == 20


def test_unknown_filter_values_are_rejected(client, database):
    run_id = _synthetic_run(database, count=2)
    assert client.get(f"/api/runs/{run_id}/tests", params={"assessment": "nope"}).status_code == 422
    assert client.get(f"/api/runs/{run_id}/tests", params={"baseline": "nope"}).status_code == 422


def test_new_baseline_row_has_a_thumbnail(client, database, config, coverage_output_xml):
    summary = ingest_output_xml(database, config, coverage_output_xml)
    rows = client.get(f"/api/runs/{summary.run_id}/tests", params={"baseline": "created"}).json()["rows"]
    assert len(rows) == 1 and rows[0]["status"] == "PASS" and rows[0]["thumbnail"]
    missing = client.get(f"/api/runs/{summary.run_id}/tests", params={"baseline": "missing"}).json()["rows"]
    assert len(missing) == 1 and missing[0]["thumbnail"]
