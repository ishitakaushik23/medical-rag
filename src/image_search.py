"""Find cases whose X-ray looks similar, optionally keeping only cases whose report
states a finding with the wanted status (e.g. image + 'no pneumothorax')."""
from pathlib import Path

import numpy as np

from src.image_index import ENCODERS, paths
from src.retrieve import CONFLICTS, parse_query

PREFERENCE = ("biomedclip", "clip")
DUPLICATE_SIM = 0.995


class ImageSearch:
    def __init__(self, retriever, backend=None, encoder=None):
        self.R = retriever
        art = Path(getattr(retriever, "art_dir", "artifacts"))
        options = [backend] if backend else PREFERENCE
        self.backend = next((b for b in options if paths(art, b)[0].exists()), None)
        self.encoder = encoder
        if self.backend:
            emb_p, has_p, _ = paths(art, self.backend)
            self.emb, self.has = np.load(emb_p), np.load(has_p)
            if len(self.emb) != len(retriever.cases):
                raise ValueError("Image index does not match the text index: rebuild with python -m src.image_index")
        m = retriever.mentions
        self.sids_by_case = m.groupby("case")["sid"].apply(list).to_dict()

    @property
    def available(self):
        return self.backend is not None

    def _satisfies(self, case, constraints):
        for concept, wanted in constraints:
            s = self.R.assertions.get((case, concept), set())
            if wanted not in s or s & CONFLICTS.get(wanted, set()):
                return False
        return True

    def _evidence_sids(self, case, constraints):
        if not constraints:
            return self.sids_by_case.get(case, [])
        m = self.R.mentions
        hits = m[(m["case"] == case)]
        keep = [sid for c, w in constraints
                for sid in hits[(hits["concept"] == c) & (hits["assertion"] == w)]["sid"]]
        return keep or self.sids_by_case.get(case, [])

    def search(self, image=None, case=None, text="", k=5):
        """Query with a dataset case (case=row index) or an uploaded PIL image."""
        if not self.available:
            raise RuntimeError("No image index: run python -m src.image_index")
        info = {"backend": self.backend, "duplicate_of": None}
        exclude = set()
        if case is not None:
            qv = self.emb[case]
            exclude.add(case)
        else:
            if self.encoder is None:
                self.encoder = ENCODERS[self.backend]()
            qv = np.asarray(self.encoder([image.convert("RGB")]), dtype="float32")[0]
        sims = self.emb @ qv
        sims[~self.has] = -np.inf
        if case is None:
            top = int(np.argmax(sims))
            if sims[top] >= DUPLICATE_SIM:       # uploaded image is already in the dataset
                info["duplicate_of"] = str(self.R.cases.loc[top, "uid"])
                exclude.add(top)
        constraints = parse_query(text).constraints if text.strip() else []
        info["constraints"] = constraints
        results = []
        for c in np.argsort(-sims):
            c = int(c)
            if not np.isfinite(sims[c]) or len(results) == k:
                break
            if c in exclude or not self._satisfies(c, constraints):
                continue
            match = "image + report filter" if constraints else "image"
            results.append(self.R._result(c, float(sims[c]), self._evidence_sids(c, constraints), match))
        return results, info
