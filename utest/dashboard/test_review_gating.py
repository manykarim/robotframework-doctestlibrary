"""Accept only promotes a real reference file of the same format; it creates a
missing reference (and its directories); run-level accept covers rendering-only
results; accepting a web comparison updates its DOM snapshot."""

import hashlib
import json
import shutil
from pathlib import Path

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
