import json

import numpy as np
import pytest

from src.build_index import build
from tests.fakes import fake_embed, make_cases


def test_build_writes_artifacts_and_manifest(tmp_path):
    m = build(art_dir=tmp_path, cases=make_cases(), embed_fn=fake_embed)
    for name in ("cases.pkl", "sents.pkl", "mentions.pkl", "sent_emb.npy", "case_emb.npy", "manifest.json"):
        assert (tmp_path / name).exists()
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert saved["counts"]["cases"] == 8 and saved["counts"]["mentions"] > 8
    assert "CC BY-NC-ND" in saved["dataset"]["license"]
    assert np.load(tmp_path / "sent_emb.npy").shape[1] == saved["embedding_dim"] == m["embedding_dim"]


def test_build_rejects_unnormalised_embeddings(tmp_path):
    with pytest.raises(ValueError, match="normalised"):
        build(art_dir=tmp_path, cases=make_cases(), embed_fn=lambda t: fake_embed(t) * 3)


def test_build_rejects_corpus_without_findings(tmp_path):
    cases = make_cases([("Z", "Heart size is normal.", "No acute disease.", "normal")])
    with pytest.raises(ValueError, match="No finding mentions"):
        build(art_dir=tmp_path, cases=cases, embed_fn=fake_embed)
