"""Document descriptors: format detected from the content, optional path, source URL."""

import json
import shutil
from pathlib import Path

import pytest

from DocTest.ResultWriter import ComparisonResultWriter, document_format

TESTDATA = Path(__file__).parent.parent / "testdata"
UTESTDATA = Path(__file__).parent / "testdata"


@pytest.mark.parametrize("name, expected", [
    ("invoice.pdf", "pdf"),
    ("invoice.ps", "ps"),
    ("invoice.pcl", "pcl5"),
    ("invoice_diff_format.pcl", "pclxl"),   # PJL-wrapped PCL XL
])
def test_formats_of_repository_documents(name, expected):
    assert document_format(TESTDATA / name) == expected


def test_spool_file_name_does_not_matter(tmp_path):
    spool = tmp_path / "job.prn"
    shutil.copyfile(TESTDATA / "invoice_diff_format.pcl", spool)
    assert document_format(spool) == "pclxl"


def test_images():
    assert document_format(UTESTDATA / "birthday_1080.png") == "image"
    assert document_format(TESTDATA / "Beach_left.jpg") == "image"


@pytest.mark.parametrize("content", [b"just some text\n", b"\x00\x01\x02\x03 binary", b""])
def test_unknown_content_has_no_format(tmp_path, content):
    path = tmp_path / "unknown.bin"
    path.write_bytes(content)
    assert document_format(path) is None


def test_missing_file_has_no_format(tmp_path):
    assert document_format(tmp_path / "missing.pdf") is None


def _write(tmp_path, reference, candidate, urls=None):
    writer = ComparisonResultWriter(tmp_path, keyword="Compare X", library="DocTest.Test")
    if urls:
        writer.set_source_urls(*urls)
    rel = writer.write(status="PASS", reference=reference, candidate=candidate, settings={})
    return json.loads((tmp_path / rel).read_text(encoding="utf-8"))


def test_descriptor_without_path_and_with_format(tmp_path):
    data = _write(tmp_path, {"path": None}, {"path": str(TESTDATA / "invoice.pcl")})
    assert "path" not in data["reference"]
    assert data["candidate"]["format"] == "pcl5"


def test_descriptor_records_source_url(tmp_path):
    local = str(UTESTDATA / "birthday_1080.png")
    data = _write(tmp_path, {"path": local}, {"path": local},
                  urls=("https://example.com/reference.png", local))
    assert data["reference"]["url"] == "https://example.com/reference.png"
    assert "url" not in data["candidate"]
    assert data["reference"]["format"] == "image"


def test_dashboard_model_parses_descriptor_without_path(tmp_path):
    pytest.importorskip("pydantic")
    from doctest_dashboard.models.sidecar import parse_sidecar

    data = _write(tmp_path, {"path": None}, {"path": str(TESTDATA / "invoice.ps")})
    parsed = parse_sidecar(data)
    assert parsed.reference.path is None
    assert parsed.candidate.format == "ps"


def test_visual_test_records_reference_url(tmp_path, monkeypatch):
    from DocTest import VisualTest as visual_module

    monkeypatch.chdir(tmp_path)
    local = UTESTDATA / "birthday_1080.png"
    downloaded = tmp_path / "downloaded.png"
    shutil.copyfile(local, downloaded)
    monkeypatch.setattr(visual_module, "download_file_from_url", lambda url: str(downloaded))
    tester = visual_module.VisualTest(result_json=True)
    tester.compare_images("https://example.com/reference.png", str(local))
    sidecar = [p for p in (tmp_path / "doctest_results").glob("*.json") if p.name != "run.json"][0]
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert data["reference"]["url"] == "https://example.com/reference.png"
    assert data["reference"]["path"] == str(downloaded)
