import numpy as np
import pytest
from PIL import Image

from src.build_index import build
from src.evaluate_images import evaluate_images, label_sets
from src.image_index import build_image_index
from src.image_search import ImageSearch
from src.retrieve import Retriever
from tests.fakes import fake_embed, fake_image_encoder, make_cases, make_images


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    d = tmp_path_factory.mktemp("art")
    cases = make_images(make_cases(), d / "images")
    build(art_dir=d, cases=cases, embed_fn=fake_embed)
    build_image_index(art_dir=d, backend="clip", encoder=fake_image_encoder, batch=3)
    return d


@pytest.fixture(scope="module")
def S(art):
    return ImageSearch(Retriever(art_dir=art, embed_fn=fake_embed), encoder=fake_image_encoder)


def uid_of(S, uid):
    return int(np.flatnonzero(S.R.cases["uid"].to_numpy() == uid)[0])


def test_index_built_for_every_case(S):
    assert S.available and S.backend == "clip" and S.has.all() and len(S.emb) == 8


def test_similar_image_ranks_first_and_query_case_is_excluded(S):
    res, _ = S.search(case=uid_of(S, "B"), k=3)
    assert res[0]["uid"] == "D" and "B" not in [r["uid"] for r in res]


def test_report_filter_keeps_only_matching_status(S):
    res, info = S.search(case=uid_of(S, "B"), text="pneumothorax", k=5)
    assert [r["uid"] for r in res] == ["D"] and info["constraints"] == [("pneumothorax", "PRESENT")]
    res, _ = S.search(case=uid_of(S, "B"), text="no pneumothorax", k=8)
    assert {r["uid"] for r in res} == {"A", "C", "H"}            # D contradicts itself, so excluded
    assert all(r["match"] == "image + report filter" for r in res)


def test_uploaded_copy_of_dataset_image_is_detected(S, art):
    img = Image.open(art / "images" / "B.jpg")
    res, info = S.search(image=img, k=3)
    assert info["duplicate_of"] == "B" and res[0]["uid"] == "D"


def test_missing_index_is_reported(tmp_path):
    build(art_dir=tmp_path, cases=make_cases(), embed_fn=fake_embed)
    assert not ImageSearch(Retriever(art_dir=tmp_path, embed_fn=fake_embed)).available


def test_label_sets_drop_unusable():
    assert label_sets(["normal", "Pneumothorax; Cardiomegaly", "No Indexing"]) == \
        [{"normal"}, {"pneumothorax", "cardiomegaly"}, None]


def test_image_evaluation_beats_random_on_synthetic(art, tmp_path):
    df = evaluate_images(art_dir=art, backend="clip", k=3, out_dir=tmp_path, min_label=2)
    row = df.iloc[0]
    assert row["image_search"] > row["random_baseline"]
    assert (tmp_path / "image_eval_clip.csv").exists()
