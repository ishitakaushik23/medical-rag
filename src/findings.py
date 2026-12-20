"""Turn report text into display-ready findings: finding, status, size, side, evidence_span."""
import re

from src.assertion import analyze
from src.data import SPLIT, clean

STATUS = {"ABSENT": "Negated", "UNCERTAIN": "Uncertain", "RESOLVED": "Resolved"}
UNCHANGED = {"stable", "unchanged"}
SIZE_RE = re.compile(r"(\d+(?:\.\d+)?(?:\s*x\s*\d+(?:\.\d+)?)*)\s*(mm|cm)\b", re.I)
SIDE_RE = re.compile(r"\b(bilateral(?:ly)?|bibasilar|both|left|right|midline)\b", re.I)
SIDE_MAP = {"bilateral": "Bilateral", "bilaterally": "Bilateral", "bibasilar": "Bilateral",
            "both": "Bilateral", "left": "Left", "right": "Right", "midline": "Midline"}
CLAUSE_HARD = re.compile(r"[;:]")
CLAUSE_SOFT = re.compile(r"[;:,]")


def display_status(assertion, change):
    if assertion == "PRESENT":
        return "Unchanged" if change in UNCHANGED else "Present"
    return STATUS.get(assertion, assertion.title())


def _bounds(text, start, end, splitter):
    left = max([m.end() for m in splitter.finditer(text, 0, start)] or [0])
    right = min([m.start() for m in splitter.finditer(text, end)] or [len(text)])
    return left, right


def _nearest(matches, start, end, max_after=30):
    before = [m for m in matches if m.end() <= start]
    if before:
        return before[-1]
    after = [m for m in matches if m.start() >= end and m.start() - end <= max_after]
    return after[0] if after else None


def _size(clause, start, end):
    m = _nearest(list(SIZE_RE.finditer(clause)), start, end)
    if not m:
        return None
    return re.sub(r"\s+", "", m.group(1)).lower() + m.group(2).lower()


def _side(clause, start, end, engine_side):
    if engine_side:
        return {"bilateral": "Bilateral", "left": "Left", "right": "Right"}.get(engine_side)
    m = _nearest(list(SIDE_RE.finditer(clause)), start, end)
    return SIDE_MAP[m.group(1).lower()] if m else None


def extract_findings(text):
    rows = []
    for raw in SPLIT.split(text):
        sent = clean(raw)
        if not sent:
            continue
        low, pos = sent.lower(), 0
        for m in analyze(sent):
            hit = re.search(r"\b" + r"[\s-]+".join(map(re.escape, m["surface"].split())) + r"\b", low[pos:])
            if hit:
                s, e = pos + hit.start(), pos + hit.end()
                pos = e
            else:
                s, e = 0, len(sent)
            hs, he = _bounds(sent, s, e, CLAUSE_HARD)
            cs, ce = _bounds(sent, s, e, CLAUSE_SOFT)
            clause = sent[cs:ce]
            rows.append({
                **m,
                "sentence": sent,
                "finding": m["concept"],
                "status": display_status(m["assertion"], m["change"]),
                "size": _size(clause, s - cs, e - cs),
                "side": _side(clause, s - cs, e - cs, m["laterality"]),
                "evidence_span": sent[hs:he].strip(" .")[:160],
            })
    return rows
