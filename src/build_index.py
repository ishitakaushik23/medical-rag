"""Build retrieval artifacts: sentence table, mention table, embeddings, manifest."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.assertion import analyze
from src.config import ART, MODEL_NAME
from src.data import build_sentence_table, load_cases

SRC = Path(__file__).parent
DATASET = {
    "name": "ykumards/open-i (Hugging Face), derived from Open-i",
    "source_url": "https://huggingface.co/datasets/ykumards/open-i",
    "license": "CC BY-NC-ND 4.0 (as stated on the dataset card)",
    "note": "Artifacts are derived from licensed data: keep private, do not redistribute.",
}


def default_embed_fn(model_name=MODEL_NAME):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=64,
                                      show_progress_bar=True)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _check_embeddings(name, emb, n_rows):
    if emb.shape[0] != n_rows:
        raise ValueError(f"{name}: {emb.shape[0]} vectors for {n_rows} rows")
    norms = np.linalg.norm(emb, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"{name}: embeddings are not L2-normalised")


def build(art_dir=ART, cases=None, embed_fn=None, model_name=MODEL_NAME):
    art_dir = Path(art_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    cases = load_cases() if cases is None else cases
    sents = build_sentence_table(cases)
    print(len(cases), "cases,", len(sents), "sentences")

    rows = []
    for sid, r in sents.iterrows():
        for m in analyze(r["sent_clean"]):
            rows.append({"sid": sid, "case": r["case"], "section": r["section"], **m})
    mentions = pd.DataFrame(rows)
    if mentions.empty:
        raise ValueError("No finding mentions detected: check the lexicon and the input data.")
    print(mentions.groupby(["concept", "assertion"]).size().unstack(fill_value=0))

    embed_fn = embed_fn or default_embed_fn(model_name)
    sent_emb = np.asarray(embed_fn(sents["sent_clean"].tolist()), dtype="float32")
    case_emb = np.asarray(embed_fn(cases["text_clean"].tolist()), dtype="float32")
    _check_embeddings("sentences", sent_emb, len(sents))
    _check_embeddings("cases", case_emb, len(cases))

    cases.to_pickle(art_dir / "cases.pkl")
    sents.to_pickle(art_dir / "sents.pkl")
    mentions.to_pickle(art_dir / "mentions.pkl")
    np.save(art_dir / "sent_emb.npy", sent_emb)
    np.save(art_dir / "case_emb.npy", case_emb)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "dataset": DATASET,
        "embedding_model": model_name,
        "embedding_dim": int(sent_emb.shape[1]),
        "counts": {"cases": len(cases), "sentences": len(sents), "mentions": len(mentions),
                   "by_assertion": mentions["assertion"].value_counts().to_dict()},
        "code_hashes": {"lexicon.py": _sha(SRC / "lexicon.py"),
                        "assertion.py": _sha(SRC / "assertion.py")},
    }
    (art_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Saved to", art_dir)
    return manifest


if __name__ == "__main__":
    build()
