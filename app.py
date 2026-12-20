from pathlib import Path

import streamlit as st

from src.answer import generate_answer
from src.retrieve import Retriever, parse_query

st.set_page_config(page_title="Chest X-ray case search", layout="wide")

SYSTEM_LABELS = {"meaning": "Meaning-aware (concepts + assertion)",
                 "sentence": "Sentence embeddings only",
                 "report": "Whole-report embeddings only"}
COLORS = {"PRESENT": "green", "ABSENT": "red", "UNCERTAIN": "orange", "RESOLVED": "blue"}
DEMO = ["no pneumothorax", "pneumothorax", "small right pleural effusion", "possible pneumonia",
        "stable cardiomegaly", "no focal consolidation, effusion or pneumothorax",
        "atelectasis versus pneumonia", "calcified granuloma left upper lobe"]


@st.cache_resource(show_spinner="Loading index...")
def load():
    return Retriever()


def tag(label):
    return f":{COLORS.get(label, 'gray')}[{label}]"


R = load()
st.session_state.setdefault("q", DEMO[0])

with st.sidebar:
    st.header("Settings")
    system = st.radio("Retrieval method", list(SYSTEM_LABELS), format_func=SYSTEM_LABELS.get)
    k = st.slider("Cases to retrieve", 3, 10, 5)
    api_key = st.text_input("Anthropic API key (optional)", type="password")
    st.subheader("Try these")
    for d in DEMO:
        st.button(d, key=f"demo_{d}", on_click=lambda d=d: st.session_state.update(q=d))

st.title("Chest X-ray case search")
st.caption("Research demo on the public Open-i dataset (CC BY-NC-ND). "
           "Retrieval of similar reports only. Not for clinical use.")

q = st.text_input("Ask about a finding", key="q")
if q.strip():
    pq = parse_query(q)
    if pq.constraints:
        parts = [f"**{c}** → reports that say it is {tag(w)}" for c, w in pq.constraints]
        attrs = {a: v for a, v in pq.attrs.items() if v}
        st.info("Understood: " + "; ".join(parts) + (f" · attributes: {attrs}" if attrs else ""))
    else:
        st.info("No known finding recognised, using plain semantic search.")

    results = R.search(q, k=k, system=system)
    if not results:
        st.warning("No matching cases.")
    else:
        with st.spinner("Writing answer..."):
            answer = generate_answer(q, results, api_key or None)
        st.subheader("Answer")
        if answer:
            st.write(answer)
        else:
            st.caption("Add an Anthropic API key in the sidebar for a written answer. "
                       "The retrieved cases below work without it.")

        st.subheader("Retrieved cases")
        for n, r in enumerate(results, 1):
            with st.container(border=True):
                c1, c2 = st.columns([1, 3])
                if Path(r["image_path"]).exists():
                    c1.image(r["image_path"], width=240)
                c2.markdown(f"**[{n}] Case {r['uid']}** · score {r['score']:.2f} · match: {r['match']}")
                if r["indication"]:
                    c2.caption(f"Indication: {r['indication']}")
                for e in r["evidence"]:
                    tags = " ".join(f"{tag(a)} {c}" for c, a in e["mentions"])
                    c2.markdown(f"- *{e['section']}*: {e['sent']}  \n  {tags}")
                with c2.expander("Full report"):
                    st.write(f"**Findings:** {r['findings']}")
                    st.write(f"**Impression:** {r['impression']}")
                    st.caption(f"Dataset labels: {r['problems']}")