"""Accept only promotes a real reference file of the same format; it creates a
missing reference (and its directories); run-level accept covers rendering-only
results; accepting a web comparison updates its DOM snapshot."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from DocTest.WebVisualTest import WebVisualTest
from helpers import CAND_IMAGE, REF_IMAGE, REPO_ROOT

TESTDATA = REPO_ROOT / "testdata"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _comparison(database, reference, candidate, sidecar, status="FAIL", flags=None, sidecar_path=None, run=None):
    run_id = run or database.upsert_run(f"run-{id(sidecar)}/output.xml", "run", None, None)
    test_id = database.insert_test(run_id, "Suite", "Test", "FAIL" if status == "FAIL" else "PASS", "")
    return run_id, database.insert_comparison(
        test_id, "Compare X", "DocTest.Test", status, False, f"id-{id(sidecar)}",
        sidecar_path=sidecar_path, sidecar_json=sidecar,
        reference_path=str(reference) if reference else None,
        candidate_path=str(candidate) if candidate else None, flags=flags)


def _copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def test_cross_format_accept_refused(client, database, config, tmp_path):
    config.add_root(tmp_path)
    reference = _copy(TESTDATA / "invoice.pdf", tmp_path / "invoice.pdf")
    candidate = _copy(TESTDATA / "invoice.pcl", tmp_path / "invoice.pcl")
    before = reference.read_bytes()
    _, cid = _comparison(database, reference, candidate,
                         {"reference": {"path": str(reference), "format": "pdf"},
                          "candidate": {"path": str(candidate), "format": "pcl5"}})
    response = client.post(f"/api/comparisons/{cid}/accept", json={})
    assert response.status_code == 409
    assert "pdf" in response.text and "pcl5" in response.text
    assert reference.read_bytes() == before


def test_ticket_dictionary_reference_refused(client, database, config, tmp_path):
    config.add_root(tmp_path)
    candidate = _copy(TESTDATA / "invoice.pcl", tmp_path / "invoice.pcl")
    _, cid = _comparison(database, None, candidate,
                         {"reference": {}, "candidate": {"path": str(candidate), "format": "pcl5"}})
    response = client.post(f"/api/comparisons/{cid}/accept", json={})
    assert response.status_code == 409 and "not a file" in response.text


def test_url_reference_refused(client, database, config, tmp_path):
    config.add_root(tmp_path)
    reference = _copy(REF_IMAGE, tmp_path / "downloaded.png")
    candidate = _copy(CAND_IMAGE, tmp_path / "candidate.png")
    before = reference.read_bytes()
    _, cid = _comparison(database, reference, candidate,
                         {"reference": {"path": str(reference), "url": "https://example.com/ref.png"},
                          "candidate": {"path": str(candidate)}})
    response = client.post(f"/api/comparisons/{cid}/accept", json={})
    assert response.status_code == 409 and "https://example.com/ref.png" in response.text
    assert reference.read_bytes() == before


def test_reference_outside_roots_is_403(client, database, config, tmp_path):
    config.add_root(tmp_path / "inside")
    candidate = _copy(CAND_IMAGE, tmp_path / "inside" / "candidate.png")
    reference = _copy(REF_IMAGE, tmp_path / "outside" / "reference.png")
    _, cid = _comparison(database, reference, candidate,
                         {"reference": {"path": str(reference)}, "candidate": {"path": str(candidate)}})
    assert client.post(f"/api/comparisons/{cid}/accept", json={}).status_code == 403


@pytest.mark.parametrize("reference_exists", [False, True])
@pytest.mark.parametrize("page_accept", [False, True])
def test_reference_outside_roots_can_be_relocated(client, database, config, tmp_path, reference_exists, page_accept):
    root = tmp_path / "allowed"
    config.add_root(root)
    original = tmp_path / "outside" / "reference.png"
    if reference_exists:
        _copy(REF_IMAGE, original)
    replacement = _copy(REF_IMAGE, root / "baselines" / "reference.png")
    candidate = _copy(CAND_IMAGE, root / "candidate.png")
    _, cid = _comparison(database, original, candidate,
                         {"reference": {"path": str(original)}, "candidate": {"path": str(candidate)}})
    page_id = database.insert_page(cid, 1, "FAIL", None, None, [], {}, None)
    url = f"/api/pages/{page_id}/accept" if page_accept else f"/api/comparisons/{cid}/accept"
    before = replacement.read_bytes()

    problem = client.post(url, json={"check_reference": True})
    assert problem.status_code == (403 if reference_exists else 409)
    assert problem.json()["detail"]["code"] == (
        "reference_outside_roots" if reference_exists else "reference_missing")
    assert problem.json()["detail"]["reference_name"] == "reference.png"
    assert not problem.json()["detail"].get("can_use_recorded_path", False)
    assert client.post(url, json={}).status_code == 403

    wrong_name = _copy(REF_IMAGE, root / "baselines" / "wrong.png")
    assert client.post(url, json={"reference_path": str(wrong_name)}).status_code == 400
    outside = _copy(REF_IMAGE, tmp_path / "another" / "reference.png")
    assert client.post(url, json={"reference_path": str(outside)}).status_code == 403
    absent = root / "missing" / "reference.png"
    assert client.post(url, json={"reference_path": str(absent)}).status_code == 409
    assert replacement.read_bytes() == before
    assert client.get(f"/api/comparisons/{cid}/decisions").json() == []

    response = client.post(url, json={"reference_path": str(replacement), "check_reference": True})
    assert response.status_code == 200, response.text
    assert response.json()["reference_path"] == str(replacement)
    assert replacement.read_bytes() == candidate.read_bytes()
    if reference_exists:
        assert original.read_bytes() == before
    else:
        assert not original.exists()
    assert database.query_one("SELECT reference_path FROM comparisons WHERE id = ?", (cid,))["reference_path"] == str(original)


def test_reference_override_refused_when_original_is_accessible(client, database, config, tmp_path):
    config.add_root(tmp_path)
    reference = _copy(REF_IMAGE, tmp_path / "reference.png")
    other = _copy(REF_IMAGE, tmp_path / "other" / "reference.png")
    candidate = _copy(CAND_IMAGE, tmp_path / "candidate.png")
    _, cid = _comparison(database, reference, candidate,
                         {"reference": {"path": str(reference)}, "candidate": {"path": str(candidate)}})
    assert client.post(f"/api/comparisons/{cid}/accept", json={"reference_path": str(other)}).status_code == 409
    assert reference.read_bytes() == other.read_bytes()


@pytest.mark.parametrize("recorded", ["/ci/output/candidate.png", r"C:\agent\output\candidate.png"])
@pytest.mark.parametrize("page_accept", [False, True])
def test_missing_candidate_can_be_selected(client, database, config, tmp_path, recorded, page_accept):
    root = tmp_path / "allowed"
    config.add_root(root)
    reference = _copy(REF_IMAGE, root / "reference.png")
    replacement = _copy(CAND_IMAGE, root / "download" / "candidate.png")
    _, cid = _comparison(database, reference, recorded,
                         {"reference": {"path": str(reference)}, "candidate": {"path": recorded}})
    page_id = database.insert_page(cid, 1, "FAIL", None, None, [], {}, None)
    url = f"/api/pages/{page_id}/accept" if page_accept else f"/api/comparisons/{cid}/accept"
    before = reference.read_bytes()

    missing = client.post(url, json={})
    assert missing.status_code == 409
    assert missing.json()["detail"]["code"] == "candidate_missing"
    assert missing.json()["detail"]["candidate_name"] == "candidate.png"
    assert reference.read_bytes() == before

    wrong_name = _copy(CAND_IMAGE, root / "download" / "other.png")
    wrong = client.post(url, json={"candidate_path": str(wrong_name)})
    assert wrong.status_code == 400
    outside = _copy(CAND_IMAGE, tmp_path / "outside" / "candidate.png")
    assert client.post(url, json={"candidate_path": str(outside)}).status_code == 403
    absent = root / "missing" / "candidate.png"
    assert client.post(url, json={"candidate_path": str(absent)}).status_code == 409
    assert reference.read_bytes() == before
    assert client.get(f"/api/comparisons/{cid}/decisions").json() == []

    accepted = client.post(url, json={"candidate_path": str(replacement), "reason": "downloaded"})
    assert accepted.status_code == 200, accepted.text
    assert reference.read_bytes() == replacement.read_bytes()
    assert database.query_one("SELECT candidate_path FROM comparisons WHERE id = ?", (cid,))["candidate_path"] == recorded
    decisions = client.get(f"/api/comparisons/{cid}/decisions").json()
    assert decisions[0]["reason"] == "downloaded"
    assert decisions[0]["new_sha256"] == _sha(replacement)


def test_replacement_is_rejected_if_original_candidate_exists(client, database, config, tmp_path):
    config.add_root(tmp_path)
    reference = _copy(REF_IMAGE, tmp_path / "reference.png")
    candidate = _copy(CAND_IMAGE, tmp_path / "candidate.png")
    replacement = _copy(CAND_IMAGE, tmp_path / "download" / "candidate.png")
    _, cid = _comparison(database, reference, candidate,
                         {"reference": {"path": str(reference)}, "candidate": {"path": str(candidate)}})
    before = reference.read_bytes()
    response = client.post(f"/api/comparisons/{cid}/accept", json={"candidate_path": str(replacement)})
    assert response.status_code == 409
    assert reference.read_bytes() == before


@pytest.mark.parametrize("page_accept", [False, True])
def test_candidate_outside_roots_can_be_relocated(client, database, config, tmp_path, page_accept):
    root = tmp_path / "allowed"
    config.add_root(root)
    reference = _copy(REF_IMAGE, root / "reference.png")
    candidate = _copy(CAND_IMAGE, tmp_path / "outside" / "candidate.png")
    replacement = _copy(CAND_IMAGE, root / "download" / "candidate.png")
    _, cid = _comparison(database, reference, candidate,
                         {"reference": {"path": str(reference)}, "candidate": {"path": str(candidate)}})
    page_id = database.insert_page(cid, 1, "FAIL", None, None, [], {}, None)
    url = f"/api/pages/{page_id}/accept" if page_accept else f"/api/comparisons/{cid}/accept"
    before = reference.read_bytes()

    problem = client.post(url, json={})
    assert problem.status_code == 403
    assert problem.json()["detail"]["code"] == "candidate_outside_roots"
    assert problem.json()["detail"]["candidate_name"] == "candidate.png"
    assert reference.read_bytes() == before
    response = client.post(url, json={"candidate_path": str(replacement)})
    assert response.status_code == 200, response.text
    assert reference.read_bytes() == replacement.read_bytes()


def test_replacement_does_not_allow_reference_outside_roots(client, database, config, tmp_path):
    root = tmp_path / "allowed"
    config.add_root(root)
    reference = _copy(REF_IMAGE, tmp_path / "outside" / "reference.png")
    replacement = _copy(CAND_IMAGE, root / "candidate.png")
    recorded = "/ci/output/candidate.png"
    _, cid = _comparison(database, reference, recorded,
                         {"reference": {"path": str(reference)}, "candidate": {"path": recorded}})
    before = reference.read_bytes()
    response = client.post(f"/api/comparisons/{cid}/accept", json={"candidate_path": str(replacement)})
    assert response.status_code == 403
    assert reference.read_bytes() == before


def test_same_format_print_job_promoted(client, database, config, tmp_path):
    config.add_root(tmp_path)
    reference = _copy(TESTDATA / "invoice.pcl", tmp_path / "reference.pcl")
    candidate = _copy(TESTDATA / "invoice_difftray.pcl", tmp_path / "candidate.pcl")
    before = _sha(reference)
    _, cid = _comparison(database, reference, candidate,
                         {"reference": {"path": str(reference), "format": "pcl5"},
                          "candidate": {"path": str(candidate), "format": "pcl5"}})
    response = client.post(f"/api/comparisons/{cid}/accept", json={})
    assert response.status_code == 200, response.text
    assert reference.read_bytes() == candidate.read_bytes()
    decision = database.query_one("SELECT * FROM decisions WHERE comparison_id = ?", (cid,))
    assert decision["prev_sha256"] == before and decision["new_sha256"] == _sha(candidate)


def test_missing_baseline_created_in_new_split_directory(client, database, config, tmp_path):
    config.add_root(tmp_path)
    candidate = _copy(REF_IMAGE, tmp_path / "out" / "doctest_web" / "home-1b.png")
    reference = tmp_path / "visual_baselines" / "chromium" / "1280x720" / "home.png"
    _, cid = _comparison(database, reference, candidate,
                         {"reference": {"path": str(reference)},
                          "candidate": {"path": str(candidate), "format": "image"},
                          "context": {"baseline": "missing"}},
                         flags={"baseline_event": "missing"})
    prompt = client.post(f"/api/comparisons/{cid}/accept", json={"check_reference": True})
    assert prompt.status_code == 409
    assert prompt.json()["detail"]["can_use_recorded_path"] is True
    assert not reference.exists()
    response = client.post(f"/api/comparisons/{cid}/accept", json={})
    assert response.status_code == 200, response.text
    assert reference.read_bytes() == candidate.read_bytes()
    decision = database.query_one("SELECT * FROM decisions WHERE comparison_id = ?", (cid,))
    assert decision["prev_sha256"] is None


def test_run_accept_includes_rendering_only(client, database, config, tmp_path):
    config.add_root(tmp_path)
    run_id = database.upsert_run("mixed/output.xml", "mixed", None, None)
    for index in range(5):
        reference = _copy(REF_IMAGE, tmp_path / f"reference{index}.png")
        candidate = _copy(CAND_IMAGE, tmp_path / f"candidate{index}.png")
        rendering_only = index >= 2
        _comparison(database, reference, candidate,
                    {"reference": {"path": str(reference)}, "candidate": {"path": str(candidate)}},
                    status="PASS" if rendering_only else "FAIL",
                    flags={"rendering_only": rendering_only}, run=run_id)
    result = client.post(f"/api/runs/{run_id}/accept", json={}).json()
    assert len(result["accepted"]) == 5 and not result["skipped"]
    assert database.query_one("SELECT COUNT(*) AS n FROM decisions")["n"] == 5


def test_accept_updates_dom_snapshot(client, database, config, tmp_path):
    config.add_root(tmp_path)
    out = tmp_path / "out"
    candidate = _copy(CAND_IMAGE, out / "doctest_web" / "home-1b.png")
    snapshot = out / "doctest_web" / "home-1b.dom.json"
    snapshot.write_text('{"tag": "body", "children": ["Changed"]}', encoding="utf-8")
    reference = _copy(REF_IMAGE, tmp_path / "baselines" / "home.png")
    (tmp_path / "baselines" / "home.dom.json").write_text('{"tag": "body", "children": ["Hello"]}',
                                                          encoding="utf-8")
    sidecar_path = out / "doctest_results" / "abc.json"
    sidecar_path.parent.mkdir(parents=True)
    sidecar = {"reference": {"path": str(reference)}, "candidate": {"path": str(candidate)},
               "context": {"dom_snapshot": "doctest_web/home-1b.dom.json",
                           "dom_analysis": {"verdict": "changed"}}}
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    _, cid = _comparison(database, reference, candidate, sidecar, sidecar_path=str(sidecar_path))
    assert client.post(f"/api/comparisons/{cid}/accept", json={}).status_code == 200
    baseline_dom = tmp_path / "baselines" / "home.dom.json"
    assert baseline_dom.read_text(encoding="utf-8") == snapshot.read_text(encoding="utf-8")
    verdict = WebVisualTest(baseline_directory=str(tmp_path))._dom_verdict(baseline_dom, snapshot.read_text())
    assert verdict["verdict"] == "identical"


def _detail(client, cid):
    return client.get(f"/api/comparisons/{cid}").json()


def test_recompare_refused_for_print_jobs_pdf_and_missing_baselines(client, database, config, tmp_path):
    config.add_root(tmp_path)
    reference = _copy(TESTDATA / "invoice.pcl", tmp_path / "reference.pcl")
    candidate = _copy(TESTDATA / "invoice_letterformat.pcl", tmp_path / "candidate.pcl")
    cases = {
        "print job": {"keyword": "Compare Print Job Tickets", "library": "DocTest.PrintJobTests", "pages": [],
                      "reference": {"path": str(reference)}, "candidate": {"path": str(candidate)}},
        "pdf": {"keyword": "Compare Pdf Documents", "library": "DocTest.PdfTest", "pages": [],
                "reference": {"path": str(reference)}, "candidate": {"path": str(candidate)}},
        "missing": {"keyword": "Compare Page To Baseline", "library": "DocTest.WebVisualTest",
                    "pages": [{"page": 1, "status": "FAIL"}], "context": {"baseline": "missing"},
                    "reference": {"path": str(tmp_path / "none.png")}, "candidate": {"path": str(candidate)}},
    }
    for name, sidecar in cases.items():
        ref = tmp_path / "none.png" if name == "missing" else reference
        _, cid = _comparison(database, ref, candidate, sidecar)
        response = client.post("/api/recompare", json={"comparison_id": cid})
        assert response.status_code == 409, name
        detail = _detail(client, cid)
        assert detail["recompare_allowed"] is False and detail["recompare_refusal"], name
        batch = client.post("/api/recompare-batch", json={"comparison_ids": [cid]}).json()
        assert batch["results"][0]["status"] == "ERROR", name


def test_image_recompare_still_allowed(client, database, config, tmp_path):
    config.add_root(tmp_path)
    reference = _copy(REF_IMAGE, tmp_path / "reference.png")
    candidate = _copy(CAND_IMAGE, tmp_path / "candidate.png")
    _, cid = _comparison(database, reference, candidate,
                         {"keyword": "Compare Images", "library": "DocTest.VisualTest",
                          "pages": [{"page": 1, "status": "FAIL"}],
                          "reference": {"path": str(reference)}, "candidate": {"path": str(candidate)}})
    assert _detail(client, cid)["recompare_allowed"] is True
    response = client.post("/api/recompare", json={"comparison_id": cid})
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "FAIL"
