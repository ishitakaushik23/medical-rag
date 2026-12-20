"""Hand-labeled gold set for the assertion engine.
  python -m src.gold sample   -> writes data/gold_assertion.csv (label column empty)
  python -m src.gold score    -> compares the engine and the old regex against your labels"""
import re
import sys

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.assertion import analyze
from src.config import DATA_DIR, REPORTS
from src.data import build_sentence_table, clean, load_cases
from src.legacy import legacy_label
from src.lexicon import CONCEPTS

GOLD = DATA_DIR / "gold_assertion.csv"
LABELS = ["PRESENT", "ABSENT", "UNCERTAIN", "RESOLVED"]
HINT = re.compile(r"\b(?:no|without|not|absent|resolved|cleared|change|possible|likely|versus|"
                  r"cannot|stable|unchanged|may)\b")


def sample(n=150, seed=0):
    sents = build_sentence_table(load_cases())
    pool = []
    for _, r in sents.iterrows():
        for m in analyze(r["sent_clean"]):
            pool.append({"sentence": r["sent"], "concept": m["concept"],
                         "hard": bool(HINT.search(r["sent_clean"].lower()))})
    df = (pd.DataFrame(pool).drop_duplicates(["sentence", "concept"])
          .sample(frac=1, random_state=seed).groupby("concept").head(30))
    hard = df[df["hard"]].head(int(n * 0.7))
    easy = df[~df["hard"]].head(n - len(hard))
    out = pd.concat([hard, easy]).sample(frac=1, random_state=seed)[["sentence", "concept"]]
    out["label"] = ""
    out.to_csv(GOLD, index=False)
    print(f"Wrote {len(out)} rows to {GOLD}. Fill 'label' with one of: {', '.join(LABELS)}")


def score():
    gold = pd.read_csv(GOLD).dropna(subset=["label"])
    gold["label"] = gold["label"].str.strip().str.upper()
    unknown = set(gold["label"]) - set(LABELS)
    if unknown:
        sys.exit(f"Unknown labels: {unknown}")
    if "annotator" in gold and gold["annotator"].astype(str).str.contains("LLM", case=False).any():
        print("WARNING: some labels were written by an LLM and are not human-verified.\n"
              "Treat these scores as agreement with a silver set, not as accuracy against ground truth.")
    engine, legacy = [], []
    for r in gold.itertuples():
        text = clean(r.sentence)
        first = {}
        for m in analyze(text):
            first.setdefault(m["concept"], m["assertion"])
        engine.append(first.get(r.concept, "NOT_FOUND"))
        legacy.append(legacy_label(text, CONCEPTS[r.concept]["exact"]))
    for name, pred in (("ENGINE", engine), ("OLD REGEX (only knows PRESENT/ABSENT)", legacy)):
        print(f"\n=== {name} ===")
        print(classification_report(gold["label"], pred, labels=LABELS, zero_division=0))
        print(confusion_matrix(gold["label"], pred, labels=LABELS))
    hard = gold["sentence"].str.lower().str.contains(HINT).to_numpy()
    ok = (gold["label"].to_numpy() == pd.Series(engine, index=gold.index).to_numpy())
    print(f"\nEngine agreement by stratum: hard sentences {ok[hard].mean():.2f} (n={hard.sum()}), "
          f"plain sentences {ok[~hard].mean():.2f} (n={(~hard).sum()})")
    REPORTS.mkdir(exist_ok=True)
    wrong = gold.assign(engine=engine)[gold["label"] != pd.Series(engine, index=gold.index)]
    wrong.to_csv(REPORTS / "assertion_errors.csv", index=False)
    print(f"\n{len(wrong)} engine errors saved to {REPORTS / 'assertion_errors.csv'}")


if __name__ == "__main__":
    {"sample": sample, "score": score}[sys.argv[1]]()