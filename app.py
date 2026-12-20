from pathlib import Path

import streamlit as st

from src import answer as ans
from src.image_search import ImageSearch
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


@st.cache_resource(show_spinner="Loading image index...")
def load_images(_R):
    return ImageSearch(_R)


def tag(label):
    return f":{COLORS.get(label, 'gray')}[{label}]"


def show_case(r, n):
    with st.container(border=True):
        c1, c2 = st.columns([1, 3])
        if Path(r["image_path"]).exists():
            c1.image(r["image_path"], width=240)
        c2.markdown(f"**Case {r['uid']}** · rank {n} · score {r['score']:.2f} · match: {r['match']}")
        if r["indication"]:
            c2.caption(f"Indication: {r['indication']}")
        for e in r["evidence"]:
            tags = " ".join(f"{tag(a)} {c}" for c, a in e["mentions"])
            c2.markdown(f"- *{e['section']}*: {e['sent']}  \n  {tags}")
        with c2.expander("Full report"):
            st.write(f"**Findings:** {r['findings']}")
            st.write(f"**Impression:** {r['impression']}")
            st.caption(f"Dataset labels: {r['problems']}")


def show_answer(a):
    if a.verdict == "UNAVAILABLE":
        st.warning(a.message)
    elif a.verdict == "INSUFFICIENT_EVIDENCE":
        st.info(a.message or "Insufficient evidence in the retrieved reports.")
        if a.summary:
            st.caption(a.summary)
    else:
        if a.verdict == "PARTIAL":
            st.warning("Partly verified: only claims that match the cited reports are shown.")
        if a.summary:
            st.write(a.summary)
        for c in a.claims:
            st.markdown(f"{tag(c['status'])} **{c['concept']}**: {c['statement']}  \n"
                        f"> \"{c['excerpt']}\"  \n> case {c['case_id']}")
    if a.rejected:
        with st.expander(f"{len(a.rejected)} claim(s) removed by verification"):
            for claim, reasons in a.rejected:
                st.write(f"- {claim.get('statement', '')} ({'; '.join(reasons)})")
    st.caption(a.disclaimer)


R = load()
st.session_state.setdefault("q", DEMO[0])
st.session_state.setdefault("answers", {})

with st.sidebar:
    st.header("Settings")
    system = st.radio("Retrieval method", list(SYSTEM_LABELS), format_func=SYSTEM_LABELS.get)
    k = st.slider("Cases to retrieve", 3, 10, 5)
    st.subheader("Try these")
    for d in DEMO:
        st.button(d, key=f"demo_{d}", on_click=lambda d=d: st.session_state.update(q=d))

st.title("Chest X-ray case search")
st.caption("Research demo on the Open-i dataset (CC BY-NC-ND 4.0, via ykumards/open-i). "
           "For private/portfolio use; do not redistribute. Retrieval of similar reports only. Not for clinical use.")

tab_text, tab_image = st.tabs(["Search by question", "Search by X-ray image"])

with tab_text:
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
            st.subheader("Answer")
            key = f"{q}|{system}|{k}"
            if st.button("Generate evidence-grounded answer"):
                with st.spinner("Asking the model and verifying its citations..."):
                    st.session_state["answers"][key] = ans.generate_answer(q, results)
            if key in st.session_state["answers"]:
                show_answer(st.session_state["answers"][key])
            else:
                st.caption("The cases below are retrieved without any language model. "
                           "The button adds a written answer whose citations are checked against the reports.")

            st.subheader("Retrieved cases")
            for n, r in enumerate(results, 1):
                show_case(r, n)

with tab_image:
    IS = load_images(R)
    if not IS.available:
        st.info("Image search is not built yet. Run: python -m src.image_index")
    else:
        st.caption(f"Finds cases whose frontal X-ray looks similar ({IS.backend} embeddings), then optionally "
                   "keeps only cases whose report states a finding with the status you ask for.")
        c1, c2 = st.columns(2)
        upload = c1.file_uploader("Upload a chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])
        uids = R.cases.loc[IS.has, "uid"].tolist()
        pick = c2.selectbox("...or use an X-ray from the dataset", [""] + uids[:300], key="img_case")
        filt = st.text_input("Optional report filter, e.g. 'no pneumothorax' or 'cardiomegaly'", key="img_filter")
        query_img, query_case = None, None
        if upload is not None:
            from PIL import Image
            query_img = Image.open(upload)
        elif pick:
            query_case = int(R.cases.index[R.cases["uid"] == pick][0])
        if query_img is not None or query_case is not None:
            shown = query_img if query_img is not None else R.cases.loc[query_case, "image_path"]
            st.image(shown, width=260, caption="Query X-ray")
            with st.spinner("Comparing images..."):
                res, info = IS.search(image=query_img, case=query_case, text=filt, k=k)
            if info["duplicate_of"]:
                st.info(f"This image is already in the dataset (case {info['duplicate_of']}); it is excluded from results.")
            if info["constraints"]:
                st.info("Report filter: " + "; ".join(f"**{c}** is {tag(w)}" for c, w in info["constraints"]))
            elif filt.strip():
                st.warning("No known finding recognised in the filter; showing image matches only.")
            if not res:
                st.warning("No similar cases satisfy the report filter.")
            for n, r in enumerate(res, 1):
                show_case(r, n)
            st.caption("Visual similarity to other patients' X-rays is not a diagnosis. Research demo only.")
