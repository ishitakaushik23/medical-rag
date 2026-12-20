"""Assertion engine: finds finding mentions in a sentence and labels each
PRESENT / ABSENT / UNCERTAIN / RESOLVED, plus attributes (severity, side, location, change).

A compact ConText-style algorithm: triggers have a direction and a scope, terminators cut the
scope, pseudo-triggers (e.g. 'no change') cancel a trigger, and the closest trigger wins."""
import re
from collections import defaultdict
from dataclasses import dataclass

from src.lexicon import BLOCKED_PREFIX, EXACT2CONCEPT, LATERALITY, LOCATION, SEVERITY

TOKEN_RE = re.compile(r"\d+\.\d+[a-z]*|[a-z0-9]+(?:['-][a-z0-9]+)*|[;:.,()/]")   # keeps 3.4 / 3.4cm whole
PUNCT = {",", ";", ":", ".", "(", ")", "/"}
HARD = {";", ":", "."}
COORD = {"and", "or", "nor"}
COPULA = {"is", "are", "was", "were", "remains", "appears"}
CLAUSE_END = {"present", "seen", "noted", "identified", "visualized", "demonstrated",
              "evident", "unchanged", "stable", "enlarged", "normal", "clear"}
ATTR_CHANGE = {"stable", "unchanged", "new", "increased", "decreased", "improved",
               "worsened", "persistent", "progression"}
PRIORITY = ["RESOLVED", "ABSENT", "UNCERTAIN"]
KIND_LABEL = {"NEG": "ABSENT", "UNC": "UNCERTAIN", "RES": "RESOLVED"}

NEG_FWD = ["no evidence of", "no evidence for", "no", "without", "negative for", "free of",
           "absence of", "clear of"]
NEG_BWD = ["not seen", "not identified", "not visualized", "not demonstrated", "not present",
           "not evident", "not appreciated", "is absent", "are absent", "absent", "ruled out"]
UNC_FWD = ["possible", "possibly", "probable", "probably", "likely", "suspicious for",
           "suggestive of", "concerning for", "may represent", "could represent", "may reflect",
           "could reflect", "question of", "questionable", "cannot exclude", "cannot rule out",
           "suspected", "suggests", "suggesting", "favoring", "favors", "may be", "might be",
           "could be", "differential diagnosis includes", "rule out", "to rule out", "rule-out",
           "evaluate for", "assess for"]
UNC_BWD = ["cannot be excluded", "cannot be ruled out", "not excluded", "is not excluded",
           "is possible", "is questionable"]
UNC_BI = ["versus", "vs"]
RES_FWD = ["interval resolution of", "resolution of", "interval clearing of", "clearing of"]
RES_BWD = ["has resolved", "have resolved", "has cleared", "have cleared", "resolved", "cleared",
           "no longer seen", "no longer visualized", "no longer identified",
           "no longer present", "no longer evident"]
STOPS = ["but", "however", "although", "though", "except", "aside from", "apart from",
         "other than", "there is", "there are", "there has been", "demonstrates", "shows",
         "is present", "are present", "is seen", "are seen", "is noted", "are noted",
         "is identified", "are identified"]
PERSIST = [("not", "resolved"), ("has", "not", "resolved"), ("have", "not", "resolved"),
           ("not", "cleared"), ("has", "not", "cleared"), ("unresolved",)]


@dataclass(frozen=True)
class Rule:
    phrase: tuple
    kind: str        # NEG, UNC, RES, STOP, PSEUDO
    direction: str   # fwd, bwd, bi, none
    scope: int = 8   # max words covered
    effect: str = ""  # PSEUDO only: change attribute to set


def _rules(phrases, kind, direction, scope=8):
    return [Rule(tuple(p.split()), kind, direction, scope) for p in phrases]


def _stable_phrases():
    mods = [(), ("significant",), ("interval",), ("significant", "interval"), ("appreciable",),
            ("further",), ("definite",), ("radiographic",), ("significant", "radiographic"),
            ("interval", "radiographic")]
    heads = ("change", "changes", "progression", "increase", "decrease")
    out = [(pre,) + m + (h,) for pre in ("no", "without") for m in mods for h in heads]
    return out + [("not", "changed"), ("not", "significantly", "changed")]


RULES = (
    _rules(NEG_FWD, "NEG", "fwd", 12) + _rules(NEG_BWD, "NEG", "bwd", 8)
    + _rules(UNC_FWD, "UNC", "fwd", 8) + _rules(UNC_BWD, "UNC", "bwd", 8)
    + _rules(UNC_BI, "UNC", "bi", 5)
    + _rules(RES_FWD, "RES", "fwd", 10) + _rules(RES_BWD, "RES", "bwd", 6)
    + _rules(STOPS, "STOP", "none")
    + [Rule(p, "PSEUDO", "fwd", 8, "stable") for p in _stable_phrases()]
    + [Rule(p, "PSEUDO", "bwd", 6, "persistent") for p in PERSIST]
)
BY_FIRST = defaultdict(list)
for _r in RULES:
    BY_FIRST[_r.phrase[0]].append(_r)
for _v in BY_FIRST.values():
    _v.sort(key=lambda r: -len(r.phrase))


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


ALIAS_BY_FIRST = defaultdict(list)
for _alias, _concept in EXACT2CONCEPT.items():
    _toks = tuple(tokenize(_alias))
    ALIAS_BY_FIRST[_toks[0]].append((_toks, _concept))
for _v in ALIAS_BY_FIRST.values():
    _v.sort(key=lambda x: -len(x[0]))


def _new_clause(W, j):
    """A comma opens a new clause when the next phrase has its own verb and no coordinator:
    'no pneumothorax, edema is mild' (new clause) vs 'no pneumothorax, effusion or mass is seen'."""
    k = j + 1
    if k < len(W) and W[k] in COORD:
        return False
    while k < len(W) and W[k] not in PUNCT:
        if W[k] in COPULA:
            return True
        if W[k] in COORD:
            return False
        k += 1
    return False


def _in_disjunction(W, mentions, mi):
    """'X or Y' (no comma before 'or') is a differential, not two confirmed findings."""
    ms, me, _ = mentions[mi]
    if me < len(W) and W[me] == "or":
        return True
    j, steps = ms - 1, 0
    while j >= 0 and steps < 3 and W[j] not in PUNCT:
        if W[j] == "or":
            return not (j > 0 and W[j - 1] == ",")
        j, steps = j - 1, steps + 1
    return False


def find_mentions(W):
    out, i = [], 0
    while i < len(W):
        hit = None
        for phrase, concept in ALIAS_BY_FIRST.get(W[i], ()):
            if (tuple(W[i:i + len(phrase)]) == phrase
                    and not (i > 0 and W[i - 1] in BLOCKED_PREFIX.get(concept, ()))):
                hit = (i, i + len(phrase), concept)
                break
        if hit:
            out.append(hit)
            i = hit[1]
        else:
            i += 1
    return out


def find_triggers(W, mentions):
    inside = {j for s, e, _ in mentions for j in range(s, e)}
    out, i = [], 0
    while i < len(W):
        if i in inside:
            i += 1
            continue
        hit = None
        for rule in BY_FIRST.get(W[i], ()):
            n = len(rule.phrase)
            if tuple(W[i:i + n]) == rule.phrase and not any(j in inside for j in range(i, i + n)):
                hit = (i, i + n, rule)
                break
        if hit:
            out.append(hit)
            i = hit[1]
        else:
            i += 1
    return out


def _attributes(W, mentions, mi, forced_change):
    ms, me, _ = mentions[mi]
    others = {j for k, (s, e, _) in enumerate(mentions) if k != mi for j in range(s, e)}
    before, j = [], ms - 1
    while j >= 0 and len(before) < 4 and W[j] not in PUNCT and j not in others:
        before.append(W[j])
        j -= 1
    after, j = [], me
    while (j < len(W) and len(after) < 5 and W[j] not in PUNCT
           and W[j] not in COORD and j not in others):
        after.append(W[j])
        j += 1
    near = before + after
    side = {t for t in near if t in LATERALITY}
    if "bilateral" in side or "bilaterally" in side or {"left", "right"} <= side:
        laterality = "bilateral"
    elif "left" in side:
        laterality = "left"
    elif "right" in side:
        laterality = "right"
    else:
        laterality = ""
    severity = next((t for t in before if t in SEVERITY), "")
    loc = [t for t in list(reversed(before)) + after if t in LOCATION]
    return {"severity": severity, "laterality": laterality,
            "location": " ".join(dict.fromkeys(loc)),
            "change": forced_change or next((t for t in near if t in ATTR_CHANGE), "")}


def analyze(sentence):
    """Return one dict per finding mention: concept, surface, assertion, severity, laterality, location, change."""
    W = tokenize(sentence)
    mentions = find_mentions(W)
    if not mentions:
        return []
    trigs = find_triggers(W, mentions)
    kinds = ("NEG", "UNC", "RES")
    stop_idx = {j for s, e, r in trigs if r.kind == "STOP" for j in range(s, e)}
    stop_starts = {s for s, e, r in trigs if r.kind == "STOP"}
    kind_idx = {k: {j for s, e, r in trigs if r.kind == k for j in range(s, e)} for k in kinds}
    kind_starts = {k: {s for s, e, r in trigs if r.kind == k} for k in kinds}

    def fwd_end(e, rule):
        others = [kind_starts[k] for k in kinds if k != rule.kind]
        words, j = 0, e
        while j < len(W):
            t = W[j]
            if t in HARD or j in stop_starts or any(j in o for o in others):
                break
            if t == "," and _new_clause(W, j):
                break
            if t not in PUNCT:
                words += 1
                if words > rule.scope:
                    break
            j += 1
        return j

    def bwd_start(s, rule):
        others = [kind_idx[k] for k in kinds if k != rule.kind]
        words, j = 0, s - 1
        while j >= 0:
            t = W[j]
            if t in HARD or j in stop_idx or any(j in o for o in others):
                break
            if t == "," and j > 0 and W[j - 1] in CLAUSE_END:
                break
            if t not in PUNCT:
                words += 1
                if words > rule.scope:
                    break
            j -= 1
        return j + 1

    cands, changes = defaultdict(list), {}
    for s, e, r in trigs:
        if r.kind == "STOP":
            continue
        label = KIND_LABEL.get(r.kind)
        if r.direction in ("fwd", "bi"):
            end = fwd_end(e, r)
            for mi, (ms, me, _) in enumerate(mentions):
                if e <= ms < end:
                    if label:
                        cands[mi].append((ms - e, label))
                    else:
                        changes[mi] = r.effect
        if r.direction in ("bwd", "bi"):
            start = bwd_start(s, r)
            for mi, (ms, me, _) in enumerate(mentions):
                if start <= ms and me <= s:
                    if label:
                        cands[mi].append((s - me, label))
                    else:
                        changes[mi] = r.effect

    out = []
    for mi, (ms, me, concept) in enumerate(mentions):
        label = "PRESENT"
        if cands[mi]:
            label = min(cands[mi], key=lambda x: (x[0], PRIORITY.index(x[1])))[1]
        elif _in_disjunction(W, mentions, mi):
            label = "UNCERTAIN"
        out.append({"concept": concept, "surface": " ".join(W[ms:me]), "assertion": label,
                    **_attributes(W, mentions, mi, changes.get(mi, ""))})
    return out