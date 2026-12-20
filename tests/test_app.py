from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.build_index import build
from src.retrieve import Retriever
from tests.fakes import FakeLLM, fake_embed, make_cases

APP = str(Path(__file__).resolve().parent.parent / "app.py")
GOOD = {"verdict": "ANSWERED", "summary": "Three reports state no pneumothorax.",
        "claims": [{"statement": "No pneumothorax.", "concept": "pneumothorax", "status": "ABSENT",
                    "case_id": "A", "excerpt": "No pneumothorax or pleural effusion"},
                   {"statement": "Invented.", "concept": "pneumothorax", "status": "ABSENT",
                    "case_id": "A", "excerpt": "Massive right tension pneumothorax"}]}


@pytest.fixture
def patched(tmp_path, monkeypatch):
    import streamlit as st
    st.cache_resource.clear()
    build(art_dir=tmp_path, cases=make_cases(), embed_fn=fake_embed)
    R = Retriever(art_dir=tmp_path, embed_fn=fake_embed)
    monkeypatch.setattr("src.retrieve.Retriever", lambda: R)
    monkeypatch.setattr("src.answer.make_client", lambda: FakeLLM(GOOD))


def test_app_shows_cases_then_verified_answer(patched):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Understood" in i.value for i in at.info)
    assert any("Case A" in m.value for m in at.markdown)
    assert not any("Case B" in m.value for m in at.markdown)       # present-pneumothorax case excluded
    next(b for b in at.button if b.label.startswith("Generate")).click().run()
    assert not at.exception
    shown = [m.value for m in at.markdown if '> "' in m.value]     # claim cards with a quoted excerpt
    assert len(shown) == 1 and "No pneumothorax." in shown[0]
    assert any("Invented." in m.value and "not verbatim" in m.value for m in at.markdown)  # listed only as removed
    assert any("removed by verification" in e.label for e in at.expander)


def test_app_without_llm_config_still_retrieves(patched, monkeypatch):
    from src.llm import LLMNotConfigured

    def nope():
        raise LLMNotConfigured("LLM not configured: set BEDROCK_MODEL_ID")
    monkeypatch.setattr("src.answer.make_client", nope)
    at = AppTest.from_file(APP, default_timeout=30).run()
    next(b for b in at.button if b.label.startswith("Generate")).click().run()
    assert any("not configured" in w.value for w in at.warning)


def test_image_tab_finds_similar_xray_with_report_filter(tmp_path, monkeypatch):
    import streamlit as st
    from src.image_index import build_image_index
    from tests.fakes import fake_image_encoder, make_images
    st.cache_resource.clear()
    build(art_dir=tmp_path, cases=make_images(make_cases(), tmp_path / "images"), embed_fn=fake_embed)
    build_image_index(art_dir=tmp_path, backend="clip", encoder=fake_image_encoder)
    R = Retriever(art_dir=tmp_path, embed_fn=fake_embed)
    monkeypatch.setattr("src.retrieve.Retriever", lambda: R)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox(key="img_case").set_value("B").run()
    assert not at.exception
    img_cards = [m.value for m in at.markdown if "match: image" in m.value]
    assert img_cards and "Case D" in img_cards[0]
    at.text_input(key="img_filter").set_value("no pneumothorax").run()
    img_cards = [m.value for m in at.markdown if "match: image + report filter" in m.value]
    assert {c.split("**Case ")[1].split("**")[0] for c in img_cards} == {"A", "C", "H"}
