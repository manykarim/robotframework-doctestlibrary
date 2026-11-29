"""The sidecar ``llm`` object carries the complete assessment for both libraries."""

import json
from pathlib import Path

import pytest

from DocTest import PdfTest as pdf_module
from DocTest import VisualTest as visual_module
from DocTest._llm_flags import llm_payload
from DocTest.llm.types import LLMDecision, LLMDecisionLabel

UTESTDATA = Path(__file__).parent / "testdata"
TESTDATA = Path(__file__).parent.parent / "testdata"

DECISION = LLMDecision(decision=LLMDecisionLabel.REJECT, confidence=0.72,
                       reason="The date changed.", notes="Only the header differs.")


def _sidecar(directory):
    paths = [p for p in (Path(directory) / "doctest_results").glob("*.json") if p.name != "run.json"]
    assert len(paths) == 1
    return json.loads(paths[0].read_text(encoding="utf-8"))


def test_payload_fields():
    assert llm_payload(DECISION) == {"decision": "reject", "reason": "The date changed.",
                                     "confidence": 0.72, "notes": "Only the header differs."}
    assert llm_payload(None) is None


def _runtime(*_args, **_kwargs):
    return (lambda **kw: DECISION), (lambda *a, **kw: None), LLMDecisionLabel


def test_visual_sidecar_keeps_confidence_and_notes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(visual_module, "_load_visual_llm_runtime", _runtime)
    monkeypatch.setattr(visual_module.VisualTest, "_handle_llm_for_visual_differences",
                        lambda self, **kwargs: DECISION)
    tester = visual_module.VisualTest(result_json=True)
    with pytest.raises(AssertionError):
        tester.compare_images(str(UTESTDATA / "birthday_1080.png"),
                              str(UTESTDATA / "birthday_1080_date_id.png"), llm=True)
    assert _sidecar(tmp_path)["llm"] == llm_payload(DECISION)


def test_pdf_sidecar_includes_llm_assessment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pdf_module, "_load_pdf_llm_runtime", _runtime)
    monkeypatch.setattr(pdf_module.PdfTest, "_handle_llm_for_pdf_differences",
                        lambda self, **kwargs: DECISION)
    tester = pdf_module.PdfTest(result_json=True)
    tester.output_directory = tmp_path
    with pytest.raises(AssertionError):
        tester.compare_pdf_documents(str(TESTDATA / "invoice.pdf"), str(TESTDATA / "invoice_diff_date_id.pdf"),
                                     llm=True)
    assert _sidecar(tmp_path)["llm"] == llm_payload(DECISION)
