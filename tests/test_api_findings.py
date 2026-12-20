import base64
import json

import pytest

from src import api
from src.build_index import build
from src.findings import display_status
from src.image_index import build_image_index
from src.image_search import ImageSearch
from src.local_api import invoke, response_body, response_headers
from src.retrieve import Retriever
from tests.fakes import fake_embed, fake_image_encoder, make_cases, make_images

PRESETS = {
    "negation_rule_out": "68M presenting during severe winter smog exacerbation with dyspnea. No pleural effusion "
                         "or pneumothorax. Rule out acute pulmonary embolism. Mild bibasilar atelectasis.",
    "temporal_no_change": "Follow-up chest CT during cold-wave respiratory flare: Right lower lobe 6mm pulmonary "
                          "nodule unchanged compared to prior exam; mild bilateral bronchial wall thickening; "
                          "no pericardial effusion.",
    "acute_pneumonia": "72F with fever and hypoxia. Left lower lobe consolidation measuring 3.4 cm, concerning for "
                       "community-acquired pneumonia. Small left-sided pleural effusion. No right-sided infiltrate.",
}
EXPECTED = {   # finding -> (status, size, side)
    "negation_rule_out": {"pleural effusion": ("Negated", None, None), "pneumothorax": ("Negated", None, None),
                          "pulmonary embolism": ("Uncertain", None, None),
                          "atelectasis": ("Present", None, "Bilateral")},
    "temporal_no_change": {"nodule": ("Unchanged", "6mm", "Right"),
                           "bronchial wall thickening": ("Present", None, "Bilateral"),
                           "pericardial effusion": ("Negated", None, None)},
    "acute_pneumonia": {"consolidation": ("Present", "3.4cm", "Left"), "pneumonia": ("Uncertain", None, None),
                        "pleural effusion": ("Present", None, "Left"), "opacity": ("Negated", None, "Right")},
}
ROW_KEYS = {"finding", "status", "size", "side", "evidence_span"}


@pytest.fixture(scope="module", autouse=True)
def index(tmp_path_factory):
    d = tmp_path_factory.mktemp("art")
    build(art_dir=d, cases=make_images(make_cases(), d / "images"), embed_fn=fake_embed)
    build_image_index(art_dir=d, backend="clip", encoder=fake_image_encoder)
    R = Retriever(art_dir=d, embed_fn=fake_embed)
    api.set_retriever(R)
    api.set_image_search(ImageSearch(R, encoder=fake_image_encoder))
    return d


def post(path, payload, **kw):
    r = invoke("POST", path, payload, **kw)
    return r["statusCode"], json.loads(r["body"])


# ---- /analyze -----------------------------------------------------------------
@pytest.mark.parametrize("name", PRESETS)
def test_presets_produce_expected_findings(name):
    code, body = post("/analyze", {"text": PRESETS[name]})
    assert code == 200
    got = {f["finding"]: (f["status"], f["size"], f["side"]) for f in body["findings"]}
    assert got == EXPECTED[name]


@pytest.mark.parametrize("name", PRESETS)
def test_every_row_has_the_schema_and_a_real_evidence_span(name):
    _, body = post("/analyze", {"text": PRESETS[name]})
    for f in body["findings"]:
        assert ROW_KEYS <= set(f)
        assert f["status"] in {"Present", "Negated", "Uncertain", "Unchanged", "Resolved"}
        assert f["side"] in {None, "Left", "Right", "Bilateral", "Midline"}
        assert f["evidence_span"] and f["evidence_span"].lower() in PRESETS[name].lower()
        assert f["finding"].split()[0] in f["evidence_span"].lower() or f["surface"] in f["evidence_span"].lower()


def test_legacy_fields_are_kept():
    _, body = post("/analyze", {"text": "Small right pleural effusion."})
    f = body["findings"][0]
    assert (f["concept"], f["assertion"], f["severity"], f["laterality"]) == ("pleural effusion", "PRESENT", "small", "right")


def test_status_mapping():
    assert display_status("PRESENT", "stable") == "Unchanged"
    assert display_status("PRESENT", "") == "Present"
    assert (display_status("ABSENT", ""), display_status("UNCERTAIN", ""), display_status("RESOLVED", "")) == \
        ("Negated", "Uncertain", "Resolved")


def test_size_variants():
    _, body = post("/analyze", {"text": "Left upper lobe nodule measuring 1.2 x 0.8 cm. Midline sternal fracture."})
    got = {f["finding"]: (f["size"], f["side"]) for f in body["findings"]}
    assert got == {"nodule": ("1.2x0.8cm", "Left"), "fracture": (None, "Midline")}


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": 123}, {"text": "x" * 5001}, {"report": "No effusion."}])
def test_analyze_rejects_malformed_payloads(payload):
    assert invoke("POST", "/analyze", payload)["statusCode"] == 422


def test_analyze_logs_metadata_only(caplog):
    caplog.set_level("INFO")
    for text in PRESETS.values():
        post("/analyze", {"text": text})
    assert "pericardial" not in caplog.text and "smog" not in caplog.text and "hypoxia" not in caplog.text
    assert any(r.getMessage() == "report analyzed" for r in caplog.records)


# ---- /search: naive vs assertion-aware, text and image ----------------------------
def test_text_compare_shows_naive_contradictions_and_none_for_aware():
    code, body = post("/search", {"query": "no pneumothorax", "k": 8, "compare": True})
    assert code == 200 and body["mode"] == "text"
    assert body["summary"]["aware_contradictions"] == 0 and body["summary"]["naive_contradictions"] >= 1
    assert all(r["query_consistency"] == "consistent" for r in body["results"])
    assert any(r["query_consistency"] == "contradicts" for r in body["naive"])


def test_compare_flag_is_optional_and_old_shape_unchanged():
    _, body = post("/search", {"query": "no pneumothorax"})
    assert "naive" not in body and {"understood", "results"} <= set(body)


def test_image_search_by_dataset_case_with_report_filter():
    code, body = post("/search", {"image_case_id": "B", "query": "no pneumothorax", "k": 8, "compare": True})
    assert code == 200 and body["mode"] == "image+text"
    assert {r["case_id"] for r in body["results"]} == {"A", "C", "H"}
    assert body["naive"][0]["case_id"] == "D" and body["naive"][0]["query_consistency"] == "contradicts"


def test_image_search_by_upload(index):
    b64 = base64.b64encode((index / "images" / "B.jpg").read_bytes()).decode()
    code, body = post("/search", {"image_base64": "data:image/jpeg;base64," + b64, "k": 2})
    assert code == 200 and body["mode"] == "image" and body["results"][0]["case_id"] == "D"


@pytest.mark.parametrize("payload,code", [({"query": ""}, 422), ({"image_case_id": "ZZZ"}, 404),
                                          ({"image_base64": "not-an-image"}, 400)])
def test_search_errors(payload, code):
    assert invoke("POST", "/search", payload)["statusCode"] == code


def test_image_search_without_index_is_503(tmp_path):
    build(art_dir=tmp_path, cases=make_cases(), embed_fn=fake_embed)
    old_r, old_s = api._retriever, api._image_search
    api.set_retriever(Retriever(art_dir=tmp_path, embed_fn=fake_embed))
    try:
        assert invoke("POST", "/search", {"image_case_id": "A"})["statusCode"] == 503
    finally:
        api.set_retriever(old_r)
        api.set_image_search(old_s)


# ---- supporting routes, headers, CORS ----------------------------------------------
def test_cases_and_image_routes():
    r = invoke("GET", "/cases", query={"limit": "3"})
    body = json.loads(r["body"])
    assert body["image_search"] and len(body["cases"]) == 3
    img = invoke("GET", "/cases/B/image")
    assert img["statusCode"] == 200 and response_body(img)[:2] == b"\xff\xd8"     # JPEG magic bytes
    assert invoke("GET", "/cases/ZZZ/image")["statusCode"] == 404


def test_request_id_latency_and_cors_headers():
    r = invoke("GET", "/health", headers={"Origin": "http://localhost:8000"})
    h = {k.lower(): v for k, v in response_headers(r).items()}
    assert json.loads(r["body"]) == {"status": "ok"}
    assert h["x-request-id"] and float(h["x-latency-ms"]) >= 0
    assert h["access-control-allow-origin"] == "*" and "X-Request-Id" in h["access-control-expose-headers"]
    pre = invoke("OPTIONS", "/search", headers={"Origin": "http://localhost:8000",
                                                 "Access-Control-Request-Method": "POST"})
    assert pre["statusCode"] == 204
