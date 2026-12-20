import re
from dataclasses import dataclass, field

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.assertion import analyze, tokenize
from src.config import ART, MODEL_NAME
from src.legacy import legacy_is_negated
from src.lexicon import EXACT2CONCEPT, related_concepts

ATTR_KEYS = ("severity", "laterality", "location", "change")


@dataclass
class ParsedQuery:
    text: str
    constraints: list = field(default_factory=list)   # [(concept, wanted assertion)]
    attrs: dict = field(default_factory=dict)
    wants_normal: bool = False


def parse_query(q):
    """Run the same assertion engine on the question: 'no pneumothorax' -> (pneumothorax, ABSENT)."""
    seen, cons = set(), []
    attrs = {k: "" for k in ATTR_KEYS}
    for m in analyze(q):
        if m["concept"] in seen:
            continue
        seen.add(m["concept"])
        cons.append((m["concept"], m["assertion"]))
        for k in ATTR_KEYS:
            if not attrs[k] and m[k]:
                attrs[k] = m[k]
    return ParsedQuery(q, cons, attrs, "normal" in tokenize(q) and not cons)


class Retriever:
    def __init__(self):
        self.cases = pd.read_pickle(ART / "cases.pkl")
        self.sents = pd.read_pickle(ART / "sents.pkl")
        self.mentions = pd.read_pickle(ART / "mentions.pkl")
        self.sent_emb = np.load(ART / "sent_emb.npy").astype("float32")
        self.case_emb = np.load(ART / "case_emb.npy").astype("float32")
        self.model = SentenceTransformer(MODEL_NAME)
        self.sent_index = faiss.IndexFlatIP(self.sent_emb.shape[1])
        self.sent_index.add(self.sent_emb)
        self.case_index = faiss.IndexFlatIP(self.case_emb.shape[1])
        self.case_index.add(self.case_emb)
        self.by_concept = {c: g for c, g in self.mentions.groupby("concept")}
        self.by_sid = {s: g for s, g in self.mentions.groupby("sid")}

    def _embed(self, q):
        return self.model.encode([q], normalize_embeddings=True).astype("float32")

    def search(self, q, k=5, system="meaning"):
        qv = self._embed(q)
        if system == "report":
            return self._report(qv, k)
        if system == "sentence":
            return self._sentence(qv, k)
        if system == "sentence_regex":
            return self._sentence(qv, k, q=q, regex_filter=True)
        return self._meaning(parse_query(q), qv, k)

    # --- baselines -------------------------------------------------------------
    def _report(self, qv, k):
        scores, ids = self.case_index.search(qv, k)
        return [self._result(int(c), float(s), [], "report") for s, c in zip(scores[0], ids[0]) if c >= 0]

    def _sentence(self, qv, k, q="", regex_filter=False, pool=200):
        scores, ids = self.sent_index.search(qv, pool)
        terms = []
        if regex_filter:
            terms = [a for a in EXACT2CONCEPT if re.search(rf"\b{re.escape(a)}\b", q.lower())]
        per_case = {}
        for s, sid in zip(scores[0], ids[0]):
            if sid < 0:
                continue
            row = self.sents.loc[int(sid)]
            if terms:
                low = row["sent_clean"].lower()
                hits = [a for a in terms if a in low]
                if hits and any(legacy_is_negated(low, a) for a in hits):
                    continue
            d = per_case.setdefault(int(row["case"]), [float(s), []])
            d[1].append(int(sid))
        ranked = sorted(per_case.items(), key=lambda kv: -kv[1][0])[:k]
        return [self._result(c, sc, sids, "semantic") for c, (sc, sids) in ranked]

    # --- meaning-aware retrieval -----------------------------------------------
    def _score(self, concept, wanted, qv, attrs):
        g = self.by_concept.get(concept)
        if g is None:
            return {}
        out = {}
        for r in g[g["assertion"] == wanted].to_dict("records"):
            sim = float(self.sent_emb[r["sid"]] @ qv[0])
            for key in ("laterality", "severity"):
                if attrs.get(key) and r[key] == attrs[key]:
                    sim += 0.05
            if attrs.get("location") and set(attrs["location"].split()) & set(str(r["location"]).split()):
                sim += 0.03
            if attrs.get("change") and r["change"] == attrs["change"]:
                sim += 0.03
            case, sid = int(r["case"]), int(r["sid"])
            cur = out.get(case)
            if cur is None:
                out[case] = [sim, [sid]]
            elif sim > cur[0]:
                out[case] = [sim, [sid] + cur[1]]
            else:
                cur[1].append(sid)
        return out

    def _meaning(self, pq, qv, k):
        if not pq.constraints:
            return self._sentence(qv, k)
        scored = [self._score(c, w, qv, pq.attrs) for c, w in pq.constraints]
        cases = set(scored[0]).intersection(*scored[1:])
        ranked = []
        for c in cases:
            sc = float(np.mean([d[c][0] for d in scored]))
            ranked.append((c, sc, [s for d in scored for s in d[c][1]], "exact"))
        if len(pq.constraints) == 1 and pq.constraints[0][1] == "PRESENT" and len(ranked) < k:
            taken = {x[0] for x in ranked}
            for rc in related_concepts(pq.constraints[0][0]):
                for c, (sc, sids) in self._score(rc, "PRESENT", qv, pq.attrs).items():
                    if c not in taken:
                        ranked.append((c, sc - 0.15, sids, "related"))
                        taken.add(c)
        ranked.sort(key=lambda x: -x[1])
        return [self._result(c, sc, sids, match) for c, sc, sids, match in ranked[:k]]

    def _result(self, case, score, sids, match):
        row = self.cases.loc[case]
        evidence = []
        for sid in list(dict.fromkeys(sids))[:3]:
            s = self.sents.loc[sid]
            ms = self.by_sid.get(sid)
            evidence.append({"section": s["section"], "sent": s["sent"],
                             "mentions": [] if ms is None else list(zip(ms["concept"], ms["assertion"]))})
        return {"case": int(case), "uid": row["uid"], "score": float(score), "match": match,
                "image_path": row["image_path"], "indication": row["indication"],
                "findings": row["findings"], "impression": row["impression"],
                "problems": row["problems"], "evidence": evidence}