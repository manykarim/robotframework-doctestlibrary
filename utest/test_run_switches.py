"""Run-wide switches: Robot truth rules and the ``${DOCTEST_RESULT_JSON}`` default."""

import os
import shutil
from pathlib import Path

import pytest

from DocTest import ResultWriter
from DocTest.PdfTest import PdfTest
from DocTest.ResultWriter import result_json_enabled, switch_is_on
from DocTest.VisualTest import VisualTest
from DocTest.WebVisualTest import WebVisualTest

TESTDATA = Path(__file__).parent / "testdata"
REFERENCE = TESTDATA / "birthday_1080.png"
CANDIDATE = TESTDATA / "birthday_1080_date_id.png"


def _sidecars(directory):
    results = Path(directory) / "doctest_results"
    if not results.exists():
        return []
    return [path for path in results.glob("*.json") if path.name != "run.json"]


@pytest.mark.parametrize("value", ["False", "false", "No", "off", "0", "NONE", "", False, None, 0])
def test_false_values(value):
    assert switch_is_on(value) is False


@pytest.mark.parametrize("value", ["True", "yes", "1", "on", True, 1])
def test_true_values(value):
    assert switch_is_on(value) is True


def _variables(monkeypatch, values):
    monkeypatch.setattr(ResultWriter, "robot_variable", lambda name, default=None: values.get(name, default))


def test_explicit_setting_wins_over_variable(monkeypatch):
    _variables(monkeypatch, {"${DOCTEST_RESULT_JSON}": "True"})
    assert result_json_enabled(None) is True
    assert result_json_enabled(False) is False
    assert result_json_enabled("False") is False


def test_variable_default_is_off(monkeypatch):
    _variables(monkeypatch, {})
    assert result_json_enabled(None) is False


def test_visual_test_follows_variable_at_comparison_time(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    values = {}
    _variables(monkeypatch, values)
    tester = VisualTest()
    tester.compare_images(str(REFERENCE), str(REFERENCE))
    assert not _sidecars(tmp_path)
    values["${DOCTEST_RESULT_JSON}"] = "true"   # e.g. Set Suite Variable after import
    tester.compare_images(str(REFERENCE), str(REFERENCE))
    assert len(_sidecars(tmp_path)) == 1


def test_visual_test_explicit_false_over_variable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _variables(monkeypatch, {"${DOCTEST_RESULT_JSON}": "True"})
    VisualTest(result_json=False).compare_images(str(REFERENCE), str(REFERENCE))
    VisualTest(result_json="False").compare_images(str(REFERENCE), str(REFERENCE))
    assert not _sidecars(tmp_path)


def test_set_result_json_parses_strings(monkeypatch):
    _variables(monkeypatch, {"${DOCTEST_RESULT_JSON}": "True"})
    tester = VisualTest()
    tester.set_result_json("False")
    assert tester.result_json is False
    pdf = PdfTest()
    pdf.set_result_json("no")
    assert pdf.result_json is False


def test_pdf_test_follows_variable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    values = {"${DOCTEST_RESULT_JSON}": "True"}
    _variables(monkeypatch, values)
    pdf = PdfTest()
    pdf.output_directory = tmp_path
    document = str(TESTDATA / "sample_1_page.pdf")
    pdf.compare_pdf_documents(document, document)
    assert len(_sidecars(tmp_path)) == 1
    PdfTest(result_json="False").compare_pdf_documents(document, document)
    assert len(_sidecars(tmp_path)) == 1


def test_web_visual_test_string_false_import_argument(tmp_path, monkeypatch):
    _variables(monkeypatch, {"${DOCTEST_RESULT_JSON}": "True"})
    web = WebVisualTest(baseline_directory=str(tmp_path), result_json="False")
    assert result_json_enabled(web.result_json) is False
    assert result_json_enabled(WebVisualTest(baseline_directory=str(tmp_path)).result_json) is True


def _run(suite_text, out_dir, variables=()):
    import robot

    out_dir.mkdir(parents=True, exist_ok=True)
    suite = out_dir / "suite.robot"
    suite.write_text(suite_text, encoding="utf-8")
    with open(os.devnull, "w") as devnull:
        return robot.run(str(suite), outputdir=str(out_dir), output="output.xml", log=None, report=None,
                         variable=list(variables), stdout=devnull, stderr=devnull)


def test_reference_run_false_on_command_line_does_not_promote(tmp_path):
    reference = tmp_path / "reference.png"
    shutil.copyfile(REFERENCE, reference)
    before = reference.read_bytes()
    suite = f"""*** Settings ***
Library    DocTest.VisualTest    take_screenshots=false

*** Test Cases ***
Difference Fails
    Run Keyword And Expect Error    The compared images are different.
    ...    Compare Images    {reference.as_posix()}    {CANDIDATE.as_posix()}
"""
    assert _run(suite, tmp_path / "out", ["REFERENCE_RUN:False"]) == 0
    assert reference.read_bytes() == before


def test_result_json_variable_on_command_line(tmp_path):
    suite = f"""*** Settings ***
Library    DocTest.VisualTest    take_screenshots=false

*** Test Cases ***
Comparison
    Compare Images    {REFERENCE.as_posix()}    {REFERENCE.as_posix()}
"""
    out = tmp_path / "out"
    assert _run(suite, out, ["DOCTEST_RESULT_JSON:True"]) == 0
    assert len(_sidecars(out)) == 1
