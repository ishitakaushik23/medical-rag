"""Phrase triage: tag mined n-grams by what they are instead of deleting stopwords."""
import re
from collections import defaultdict

import pandas as pd

from src.lexicon import (ALIASES, CHANGE, COORD, LATERALITY, LOCATION, NEG, SEVERITY,
                         UNCERTAIN)

TOK = re.compile(r"[a-z']+")
FUNCTION = {"the", "a", "an", "of", "in", "is", "are", "was", "were", "to", "with", "there",
            "this", "that", "at", "on", "for", "by", "as", "be", "has", "have", "from", "xxxx"}
CONCEPT_PAT = re.compile(r"\b(?:%s)\b" % "|".join(
    sorted(map(re.escape, ALIASES), key=len, reverse=True)))
GROUPS = [("neg", NEG), ("uncertain", UNCERTAIN), ("change", CHANGE), ("severity", SEVERITY),
          ("side", LATERALITY), ("location", LOCATION), ("coord", COORD), ("concept", ALIASES)]


def ngrams(tokens, n_max=3):
    for n in range(1, n_max + 1):
        for i in range(len(tokens) - n + 1):
            yield " ".join(tokens[i:i + n])


def mine(sents_df, window=3):
    """Count each phrase once per case; adjacency = share of its cases where it sits next to a finding."""
    bg, near = defaultdict(set), defaultdict(set)
    for case, sent in zip(sents_df["case"], sents_df["sent_clean"]):
        low = sent.lower()
        for g in ngrams(TOK.findall(low)):
            bg[g].add(case)
        for m in CONCEPT_PAT.finditer(low):
            pre = TOK.findall(low[:m.start()])[-window:]
            post = TOK.findall(low[m.end():])[:window]
            for g in list(ngrams(pre)) + list(ngrams(post)):
                near[g].add(case)
    rows = [(g, len(c), max(len(bg[g]), 1)) for g, c in near.items()]
    out = pd.DataFrame(rows, columns=["phrase", "near_cases", "all_cases"])
    out["adjacency"] = (out["near_cases"] / out["all_cases"]).round(2)
    return out


def has(phrase, terms):
    p = f" {phrase} "
    return any(f" {t} " in p for t in terms)


def tag(phrase):
    tags = [name for name, terms in GROUPS if has(phrase, terms)]
    if not tags:
        tags = ["noise" if set(phrase.split()) <= FUNCTION else "review"]
    return "+".join(tags)