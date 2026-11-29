"""Result sidecars of the print-job comparison keywords (``${DOCTEST_RESULT_JSON}``)."""

import json
from pathlib import Path

import pytest

from DocTest import PrintJobTests as keywords
from DocTest import ResultWriter
from DocTest.PrintJobContent import tesseract_available
from DocTest.PrintJobParsing import find_ghostpcl, find_ghostscript
from DocTest.PrintJobTicket import ticket_differences

FIXTURES = Path(__file__).parent / "testdata" / "printjobs"
SAMPLES = Path(__file__).parent.parent / "testdata"
needs_gs = pytest.mark.skipif(find_ghostscript() is None, reason="Ghostscript is not installed")
needs_pcl = pytest.mark.skipif(find_ghostpcl() is None, reason="GhostPCL is not installed")
needs_ocr = pytest.mark.skipif(not tesseract_available(), reason="Tesseract is not installed")


def sample(name):
    return str(SAMPLES / name)


def fixture(name):
    return str(FIXTURES / name)


# -- facets -----------------------------------------------------------------

def test_findings_grouped_per_page_and_job():
    facets = keywords.findings_facets("ticket", [
        "page count 1 → 2", "page 1: duplex off → long", "page 3: input_tray auto → tray2",
        "page 1: orientation portrait → landscape"])
    assert [(f["facet"], f["data"]["page"]) for f in facets] == [("ticket", None), ("ticket", 1), ("ticket", 3)]
    assert facets[0]["description"] == "page count 1 → 2"
    assert facets[1]["description"] == "page 1: 2 differences"
    assert facets[1]["details"].splitlines() == ["page 1: duplex off → long", "page 1: orientation portrait → landscape"]
    assert facets[2]["data"]["differences"] == ["page 3: input_tray auto → tray2"]


def test_paired_pages_count_for_the_reference_page():
    facets = keywords.findings_facets("text", ["page 2/3: similarity 0.950 (reference: direct; candidate: ocr)",
                                               "page 2/3: - Total: 12.00"])
    assert len(facets) == 1 and facets[0]["data"]["page"] == 2


def test_real_ticket_differences():
    differences = ticket_differences(keywords._ticket(sample("invoice.pcl")),
                                     keywords._ticket(sample("invoice_letterformat.pcl")),
                                     keywords._ignored_names(None))
    facets = keywords.findings_facets("ticket", differences)
    assert [f["data"]["page"] for f in facets] == [1]
    assert "paper_size A4 → Letter" in facets[0]["details"]


def test_real_property_differences_grouped_by_page():
    differences = keywords.property_differences(keywords.get_pcl_print_job(sample("invoice.pcl")),
                                                keywords.get_pcl_print_job(sample("invoice_difftray.pcl")))
    facets = keywords.property_facets(differences)
    assert [(f["facet"], f["data"]["page"]) for f in facets] == [("properties", 1)]
    assert "paper_source" in facets[0]["details"]


def test_property_page_count_is_job_level():
    differences = keywords.property_differences(keywords.get_pcl_print_job(fixture("pcl5_one_page.pcl")),
                                                keywords.get_pcl_print_job(fixture("pcl5_two_pages.pcl")))
    facets = keywords.property_facets(differences)
    job = [f for f in facets if f["data"]["page"] is None]
    assert job and "page_count" in job[0]["details"]


def test_compare_properties_still_raises():
    with pytest.raises(AssertionError, match="The compared print jobs are different."):
        keywords.compare_properties(keywords.get_pcl_print_job(sample("invoice.pcl")),
                                    keywords.get_pcl_print_job(sample("invoice_difftray.pcl")))


# -- sidecars ---------------------------------------------------------------

@pytest.fixture
def results(tmp_path, monkeypatch):
    values = {"${DOCTEST_RESULT_JSON}": "True", "${OUTPUT DIR}": str(tmp_path)}
    monkeypatch.setattr(keywords, "robot_variable", lambda name, default=None: values.get(name, default))
    monkeypatch.setattr(ResultWriter, "robot_variable", lambda name, default=None: values.get(name, default))
    logged = []
    monkeypatch.setattr(keywords.robot_logger, "info", lambda message, *a, **k: logged.append(str(message)))

    def read():
        paths = [p for p in (tmp_path / "doctest_results").glob("*.json") if p.name != "run.json"]
        return [json.loads(p.read_text(encoding="utf-8")) for p in paths]

    read.logged = logged
    read.values = values
    return read


def test_no_sidecar_without_the_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(ResultWriter, "robot_variable", lambda name, default=None: default)
    monkeypatch.setattr(keywords, "robot_variable", lambda name, default=None: str(tmp_path) if "OUTPUT" in name else default)
    keywords.compare_print_jobs("pcl", sample("invoice.pcl"), sample("invoice.pcl"))
    assert not (tmp_path / "doctest_results").exists()


def test_compare_print_jobs_pass_and_fail(results):
    keywords.compare_print_jobs("pcl", sample("invoice.pcl"), sample("invoice.pcl"))
    with pytest.raises(AssertionError):
        keywords.compare_print_jobs("pcl", sample("invoice.pcl"), sample("invoice_difftray.pcl"))
    sidecars = sorted(results(), key=lambda d: d["status"])
    assert [d["status"] for d in sidecars] == ["FAIL", "PASS"]
    failed = sidecars[0]
    assert failed["keyword"] == "Compare Print Jobs" and failed["library"] == "DocTest.PrintJobTests"
    assert failed["pages"] == [] and failed["facets"][0]["facet"] == "properties"
    assert failed["reference"]["format"] == "pcl5" and failed["settings"]["type"] == "pcl"
    assert sum(1 for line in results.logged if line.startswith("DOCTEST_RESULT:")) == 2


def test_ticket_sidecar_with_ticket_dictionary(results):
    reference_ticket = keywords.get_print_job_ticket(sample("invoice.pcl"))
    with pytest.raises(AssertionError):
        keywords.compare_print_job_tickets(reference_ticket, sample("invoice_letterformat.pcl"))
    keywords.compare_print_job_tickets(sample("invoice.pcl"), sample("invoice.pcl"))
    failed = [d for d in results() if d["status"] == "FAIL"][0]
    assert "path" not in failed["reference"]
    assert failed["candidate"]["path"].endswith("invoice_letterformat.pcl")
    assert failed["facets"][0]["data"]["page"] == 1
    assert [d["status"] for d in results()].count("PASS") == 1


def test_pabot_index_prefixes_sidecar(results, tmp_path):
    results.values["${PABOTQUEUEINDEX}"] = "3"
    keywords.compare_print_jobs("pcl", sample("invoice.pcl"), sample("invoice.pcl"))
    names = [p.name for p in (tmp_path / "doctest_results").glob("*.json") if p.name != "run.json"]
    assert names and names[0].startswith("3-")


@needs_gs
def test_text_sidecar(results):
    keywords.compare_print_job_text(fixture("content_date_a.ps"), fixture("content_date_b.ps"),
                                    ignore_patterns="Date: .*")
    with pytest.raises(AssertionError):
        keywords.compare_print_job_text(fixture("content_total_a.ps"), fixture("content_total_b.ps"))
    failed = [d for d in results() if d["status"] == "FAIL"][0]
    assert failed["keyword"] == "Compare Print Job Text"
    assert failed["settings"]["similarity"] == 1.0 and failed["settings"]["ocr_language"] is None
    assert [f["data"]["page"] for f in failed["facets"]] == [2]
    assert "page 2: + Total: 13.00" in failed["facets"][0]["details"]
    assert failed["reference"]["format"] == "ps"
    passed = [d for d in results() if d["status"] == "PASS"][0]
    assert passed["facets"] == [] and passed["settings"]["ignore_patterns"] == ["Date: .*"]


@needs_pcl
def test_ink_sidecar(results):
    keywords.compare_print_job_ink_coverage(sample("invoice.pcl"), sample("invoice.pcl"))
    with pytest.raises(AssertionError):
        keywords.compare_print_job_ink_coverage(sample("invoice.pcl"), sample("invoice_no_logo.pcl"), tolerance=0.001)
    by_status = {d["status"]: d for d in results()}
    assert by_status["PASS"]["settings"]["tolerance"] == 0.005 and by_status["PASS"]["facets"] == []
    assert by_status["FAIL"]["facets"][0]["facet"] == "ink" and by_status["FAIL"]["facets"][0]["data"]["page"] == 1
