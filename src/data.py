import re

import pandas as pd

from src.config import DATA_DIR

TEXT_COLS = ["indication", "comparison", "findings", "impression", "problems", "mesh"]
XXXX = re.compile(r"\bx{2,}\b", re.I)
SPLIT = re.compile(r"(?<=[.!?])\s+")


def _as_str(x):
    if isinstance(x, (list, tuple)):
        return "; ".join(map(str, x))
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    return str(x)


def clean(text):
    """Remove de-identification placeholders (XXXX) and collapse whitespace."""
    return re.sub(r"\s+", " ", XXXX.sub(" ", text)).strip()


def load_cases(path=DATA_DIR / "cases.jsonl"):
    df = pd.read_json(path, lines=True, dtype={"uid": str})
    for col in TEXT_COLS:
        df[col] = df[col].map(_as_str) if col in df.columns else ""
    df["image_path"] = df["uid"].map(lambda u: str(DATA_DIR / "images" / f"{u}.jpg"))
    df["text"] = ("Findings: " + df["findings"] + " Impression: " + df["impression"]).str.strip()
    df["text_clean"] = df["text"].map(clean)
    return df.reset_index(drop=True)


def build_sentence_table(df):
    rows = []
    for case, r in df.iterrows():
        for section in ("findings", "impression"):
            for s in SPLIT.split(r[section]):
                s = s.strip()
                c = clean(s)
                if len(c) > 3:
                    rows.append({"case": case, "uid": r["uid"], "section": section,
                                 "sent": s, "sent_clean": c})
    return pd.DataFrame(rows).reset_index(drop=True)