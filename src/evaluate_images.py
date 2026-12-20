"""Does image similarity find cases with the same dataset labels (`problems`)?
Leave-one-out: each case's X-ray queries all others; compared with a random-ranking baseline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ART, REPORTS
from src.image_index import paths

UNUSABLE = {"no indexing", ""}


def label_sets(problems):
    out = []
    for p in problems:
        labs = {x.strip().lower() for x in str(p).split(";")}
        out.append(None if labs & UNUSABLE else labs)
    return out


def evaluate_images(art_dir=ART, backend="clip", k=10, out_dir=REPORTS, min_label=20):
    art_dir = Path(art_dir)
    cases = pd.read_pickle(art_dir / "cases.pkl")
    emb_p, has_p, _ = paths(art_dir, backend)
    emb, has = np.load(emb_p), np.load(has_p)
    labels = label_sets(cases["problems"])
    use = np.array([h and l is not None for h, l in zip(has, labels)])
    idx = np.flatnonzero(use)
    E, L = emb[idx], [labels[i] for i in idx]
    n = len(idx)
    k = min(k, n - 1)
    abn = [l - {"normal"} for l in L]
    is_abn = np.array([bool(a) for a in abn])

    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    top = np.argsort(-S, axis=1)[:, :k]

    # neighbour shares at least one abnormal label (abnormal queries only)
    share = np.array([[bool(abn[i] & abn[j]) for j in range(n)] for i in range(n)])
    np.fill_diagonal(share, False)
    q = np.flatnonzero(is_abn)
    p_label = share[q[:, None], top[q]].mean()
    base_label = (share[q].sum(1) / (n - 1)).mean()

    # neighbour has the same normal/abnormal status (all queries)
    same = is_abn[top] == is_abn[:, None]
    base_same = np.mean([((is_abn == is_abn[i]).sum() - 1) / (n - 1) for i in range(n)])

    rows = [{"metric": f"label overlap P@{k} (abnormal queries, n={len(q)})",
             "image_search": round(float(p_label), 3), "random_baseline": round(float(base_label), 3)},
            {"metric": f"normal/abnormal agreement @{k} (all queries, n={n})",
             "image_search": round(float(same.mean()), 3), "random_baseline": round(float(base_same), 3)}]
    counts = pd.Series([x for a in abn for x in a]).value_counts()
    for lab in counts[counts >= min_label].index[:8]:
        has_lab = np.array([lab in a for a in abn])
        qi = np.flatnonzero(has_lab)
        rows.append({"metric": f"P@{k} for '{lab}' (n={len(qi)})",
                     "image_search": round(float(has_lab[top[qi]].mean()), 3),
                     "random_baseline": round(float((has_lab.sum() - 1) / (n - 1)), 3)})
    df = pd.DataFrame(rows)
    print(f"Image retrieval ({backend}), {n} cases with image and usable labels")
    print(df.to_string(index=False))
    print("Labels are the dataset's `problems` field; the baseline is the expected score of a random ranking.")
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / f"image_eval_{backend}.csv", index=False)
    return df


if __name__ == "__main__":
    evaluate_images(backend=sys.argv[1] if len(sys.argv) > 1 else "clip")
