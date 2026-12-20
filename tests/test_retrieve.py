import pytest

from src.build_index import build
from src.evaluate import evaluate, first_hit_rank
from src.retrieve import Retriever, parse_query
from tests.fakes import fake_embed, make_cases


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    d = tmp_path_factory.mktemp("art")
    build(art_dir=d, cases=make_cases(), embed_fn=fake_embed)
    return Retriever(art_dir=d, embed_fn=fake_embed)


def uids(results):
    return [r["uid"] for r in results]


def test_query_understanding():
    assert parse_query("no pneumothorax").constraints == [("pneumothorax", "ABSENT")]
    assert parse_query("possible pneumonia").constraints == [("pneumonia", "UNCERTAIN")]


def test_absence_query_never_returns_present_or_conflicting_cases(R):
    got = uids(R.search("no pneumothorax", k=8))
    assert set(got) == {"A", "C", "H"}          # B says present, D contradicts itself
    assert "B" not in got and "D" not in got


def test_presence_query_returns_present_cases_only(R):
    got = uids(R.search("pneumothorax", k=8))
    assert set(got) == {"B", "D"}


def test_uncertain_and_resolved(R):
    assert uids(R.search("possible pneumonia", k=5)) == ["E"]
    assert uids(R.search("pneumonia resolved", k=5)) == ["F"]


def test_related_fallback_is_labeled(R):
    res = R.search("pneumonia", k=5)           # no PRESENT pneumonia: consolidation is related
    assert [r["uid"] for r in res] == ["G"] and res[0]["match"] == "related"


def test_multi_constraint_gives_partial_matches_after_exact(R):
    res = R.search("no pneumothorax or pleural effusion", k=8)
    assert res[0]["uid"] == "A" and res[0]["match"] == "exact"
    assert all(r["match"].startswith("partial") for r in res[1:])
    assert "B" not in uids(res) and "D" not in uids(res)


def test_regex_baseline_is_polarity_aware(R):
    # tiny corpus: use small k so only genuinely matching sentences compete
    assert set(uids(R.search("no pneumothorax", k=4, system="sentence_regex"))) == {"A", "C", "D", "H"}
    assert set(uids(R.search("pneumothorax", k=2, system="sentence_regex"))) == {"B", "D"}


def test_results_carry_evidence(R):
    r = R.search("no pneumothorax", k=1)[0]
    assert r["evidence"] and r["evidence"][0]["mentions"]


def test_metric_helpers():
    assert first_hit_rank([False, True, True]) == 0.5 and first_hit_rank([False]) == 0.0


def test_evaluation_harness_runs_end_to_end(R, tmp_path):
    summary = evaluate(k=5, retriever=R, min_labeled=1, out_dir=tmp_path)
    assert (tmp_path / "eval_summary.csv").exists()
    assert summary.loc[("ABSENT", "meaning"), "contradiction10"] == 0.0


def test_label_hit_uses_problems_column():
    from src.evaluate import label_hit
    assert label_hit(make_cases(), "pneumothorax").tolist() == [False, True, False, True, False, False, False, False]
