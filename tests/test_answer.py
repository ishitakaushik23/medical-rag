import pytest
from botocore.exceptions import ClientError

from src.answer import generate_answer
from src.build_index import build
from src.llm import BedrockClient, LLMError, LLMNotConfigured
from src.retrieve import Retriever
from src.verify import verify_claims
from tests.fakes import FakeLLM, fake_embed, make_cases


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    d = tmp_path_factory.mktemp("art")
    build(art_dir=d, cases=make_cases(), embed_fn=fake_embed)
    return Retriever(art_dir=d, embed_fn=fake_embed).search("no pneumothorax", k=3)


def claim(**kw):
    base = {"statement": "No pneumothorax.", "concept": "pneumothorax", "status": "ABSENT",
            "case_id": "A", "excerpt": "No pneumothorax or pleural effusion"}
    return {**base, **kw}


def payload(*claims, verdict="ANSWERED", summary="ok"):
    return {"verdict": verdict, "summary": summary, "claims": list(claims)}


def test_verified_claim_passes(results):
    a = generate_answer("no pneumothorax", results, client=FakeLLM(payload(claim())))
    assert a.verdict == "ANSWERED" and len(a.claims) == 1 and not a.rejected and a.summary == "ok"


@pytest.mark.parametrize("bad,why", [
    (claim(case_id="ZZZ"), "not among the retrieved"),
    (claim(excerpt="Large left pneumothorax with tension"), "not verbatim"),
    (claim(status="PRESENT"), "contradicts|reads as"),
    (claim(excerpt="Heart size is normal"), "does not mention"),
    (claim(excerpt="No"), "too short"),
    (claim(status="MAYBE"), "status is not one of"),
])
def test_bad_claims_are_rejected(results, bad, why):
    a = generate_answer("q", results, client=FakeLLM(payload(bad)))
    assert a.verdict == "INSUFFICIENT_EVIDENCE" and not a.claims
    assert a.rejected and __import__("re").search(why, " ".join(a.rejected[0][1]))


def test_mixed_claims_become_partial_and_hide_unverified_summary(results):
    a = generate_answer("q", results, client=FakeLLM(payload(claim(), claim(case_id="ZZZ"), summary="free text")))
    assert a.verdict == "PARTIAL" and len(a.claims) == 1 and len(a.rejected) == 1 and a.summary == ""


def test_concept_outside_lexicon_is_accepted_but_unchecked(results):
    c = claim(concept="hilar fullness", excerpt="No pneumothorax or pleural effusion")
    [chk] = verify_claims([c], results)
    assert chk.ok and not chk.machine_checked


def test_model_can_decline(results):
    a = generate_answer("q", results, client=FakeLLM(payload(verdict="INSUFFICIENT_EVIDENCE", summary="nothing relevant")))
    assert a.verdict == "INSUFFICIENT_EVIDENCE" and "enough evidence" in a.message


def test_no_results_never_calls_the_model():
    llm = FakeLLM()
    a = generate_answer("q", [], client=llm)
    assert a.verdict == "INSUFFICIENT_EVIDENCE" and llm.calls == []


def test_prompt_contains_case_ids_and_match_labels(results):
    llm = FakeLLM(payload(claim()))
    generate_answer("no pneumothorax", results, client=llm)
    assert '<case id="A"' in llm.calls[0]["user"] and 'match="exact"' in llm.calls[0]["user"]


def test_llm_failures_are_reported_not_raised(results):
    class Boom:
        def converse(self, *a):
            raise LLMError("Bedrock access denied")
    assert generate_answer("q", results, client=Boom()).verdict == "UNAVAILABLE"


def test_bedrock_requires_model_id(monkeypatch):
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    with pytest.raises(LLMNotConfigured):
        BedrockClient()


class FakeBoto:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.kwargs = resp, exc, None

    def converse(self, **kw):
        self.kwargs = kw
        if self.exc:
            raise self.exc
        return self.resp


TOOL = {"name": "t", "description": "d", "inputSchema": {"json": {"type": "object"}}}


def test_bedrock_request_shape_and_parsing():
    fb = FakeBoto({"output": {"message": {"content": [{"toolUse": {"input": {"x": 1}}}]}}})
    out = BedrockClient(model_id="m", client=fb).converse("sys", "hi", TOOL)
    assert out == {"x": 1}
    k = fb.kwargs
    assert k["modelId"] == "m" and k["toolConfig"]["toolChoice"] == {"tool": {"name": "t"}}
    assert k["inferenceConfig"]["temperature"] == 0.0 and k["system"] == [{"text": "sys"}]


def test_bedrock_error_mapping_and_missing_tool_use():
    err = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "x"}}, "Converse")
    with pytest.raises(LLMError, match="access denied"):
        BedrockClient(model_id="m", client=FakeBoto(exc=err)).converse("s", "u", TOOL)
    with pytest.raises(LLMError, match="no structured answer"):
        BedrockClient(model_id="m", client=FakeBoto({"output": {"message": {"content": [{"text": "hi"}]}}})).converse("s", "u", TOOL)
