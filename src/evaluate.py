import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REPORTS
from src.lexicon import EXACT2CONCEPT, LABEL_KEYS
from src.retrieve import Retriever

SYSTEMS = ["report", "sentence", "sentence_regex", "meaning"]
PRESENT_Q = ["{c}", "cases with {c}"]
ABSENT_Q = ["no {c}", "without {c}", "{c} not seen"]
MIN_LABELED = 10


def label_hit(cases, concept):
    pat = "|".join(re.escape(k) for k in LABEL_KEYS[concept])
    return cases["problems"].str.contains(pat, case=False, regex=True).to_numpy()


def mentioned(cases, concept):
    aliases = sorted((a for a, c in EXACT2CONCEPT.items() if c == concept), key=len, reverse=True)
    pat = r"\b(?:%s)\b" % "|".join(map(re.escape, aliases))
    return cases["text_clean"].str.contains(pat, case=False, regex=True).to_numpy()


def first_hit_rank(rel):
    for i, r in enumerate(rel, 1):
        if r:
            return 1 / i
    return 0.0


def evaluate(k=10, retriever=None, min_labeled=MIN_LABELED, out_dir=REPORTS):
    R = retriever or Retriever()
    cases = R.cases
    usable = []
    for c in LABEL_KEYS:
        n = int(label_hit(cases, c).sum())
        print(f"{c:18s} cases labeled with it: {n}")
        if min_labeled <= n <= len(cases) - min_labeled:
            usable.append(c)
    print("Evaluating concepts:", usable)

    rows = []
    for c in usable:
        lab, men = label_hit(cases, c), mentioned(cases, c)
        for qtype, templates in (("PRESENT", PRESENT_Q), ("ABSENT", ABSENT_Q)):
            # PRESENT: relevant = labeled with the finding.
            # ABSENT: relevant = NOT labeled with it, but the report does discuss it.
            rel_mask = lab if qtype == "PRESENT" else (~lab & men)
            for t in templates:
                q = t.format(c=c)
                for system in SYSTEMS:
                    ids = [r["case"] for r in R.search(q, k=k, system=system)]
                    rel = rel_mask[ids] if ids else np.array([], dtype=bool)
                    rows.append({
                        "qtype": qtype, "concept": c, "query": q, "system": system,
                        "p5": rel[:5].sum() / 5, "p10": rel[:10].sum() / 10,
                        "mrr": first_hit_rank(rel),
                        # share of results labeled WITH the finding when the query asked for its absence
                        "contradiction10": (float(lab[ids].mean()) if ids else 0.0)
                        if qtype == "ABSENT" else np.nan})
    df = pd.DataFrame(rows)
    summary = (df.groupby(["qtype", "system"])[["p5", "p10", "mrr", "contradiction10"]]
               .mean().round(3))
    print(summary.to_string())
    print("PRESENT relevance = dataset `problems` label. ABSENT relevance is a PROXY (not labeled with "
          "the finding but its report discusses it); contradiction10 is the primary ABSENT metric.")
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "eval_queries.csv", index=False)
    summary.to_csv(out_dir / "eval_summary.csv")
    return summary


if __name__ == "__main__":
    evaluate()