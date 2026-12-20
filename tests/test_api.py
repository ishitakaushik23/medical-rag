import json

import pytest

from src import api
from src.build_index import build
from src.local_api import invoke
from src.retrieve import Retriever
from tests.fakes import fake_embed, make_cases


@pytest.fixture(scope="module", autouse=True)
def fake_index(tmp_path_factory):
    d = tmp_path_factory.mktemp("art")
    build(art_dir=d, cases=make_cases(), embed_fn=fake_embed)
    api.set_retriever(Retriever(art_dir=d, embed_fn=fake_embed))


def call(method, path, payload=None):
    r = invoke(method, path, payload)
    return r["statusCode"], json.loads(r["body"])


def test_health():
    assert call("GET", "/health") == (200, {"status": "ok"})


def test_analyze_structures_a_report():
    code, body = call("POST", "/analyze", {"text": "No pneumothorax. Small right pleural effusion. Possible pneumonia."})
    got = {(f["concept"], f["assertion"]) for f in body["findings"]}
    assert code == 200 and got == {("pneumothorax", "ABSENT"), ("pleural effusion", "PRESENT"),
                                   ("pneumonia", "UNCERTAIN")}
    eff = next(f for f in body["findings"] if f["concept"] == "pleural effusion")
    assert (eff["severity"], eff["laterality"]) == ("small", "right")


def test_search_is_assertion_aware():
    code, body = call("POST", "/search", {"query": "no pneumothorax", "k": 8})
    assert code == 200 and body["understood"] == [{"concept": "pneumothorax", "status": "ABSENT"}]
    assert {r["case_id"] for r in body["results"]} == {"A", "C", "H"}


@pytest.mark.parametrize("payload", [{"query": ""}, {"query": "x", "k": 50}, {"query": "x", "system": "magic"}, {}])
def test_invalid_requests_are_rejected(payload):
    assert call("POST", "/search", payload)[0] == 422


def test_unknown_route_is_404():
    assert call("GET", "/nope")[0] == 404


def test_logs_and_metrics_are_emitted(capsys, caplog):
    caplog.set_level("INFO")
    r = invoke("POST", "/search", {"query": "pneumothorax"})
    rid = json.loads(json.dumps(r))["statusCode"] and api.logger.get_correlation_id()
    assert rid                                              # request id became the correlation id
    assert any(rec.getMessage() == "search" for rec in caplog.records)
    emf = [json.loads(l) for l in capsys.readouterr().out.splitlines() if '"_aws"' in l]
    names = {m["Name"] for e in emf for d in e["_aws"]["CloudWatchMetrics"] for m in d["Metrics"]}
    assert {"SearchLatency", "ResultsReturned"} <= names
    assert all(e["_aws"]["CloudWatchMetrics"][0]["Namespace"] == "MedicalRAG" for e in emf)


def test_report_text_is_never_logged(caplog):
    caplog.set_level("INFO")
    invoke("POST", "/analyze", {"text": "Small right pleural effusion."})
    assert "Small right" not in caplog.text
