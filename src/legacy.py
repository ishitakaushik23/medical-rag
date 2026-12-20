import re

_TRIG = re.compile(r"\b(no|without|not|negative for|free of|absence of|absent|resolved)\b")
_STOP = re.compile(r"\b(?:but|however|although|though|except|consistent with|compatible with|"
                   r"due to|secondary to)\b|;")
_PSEUDO = re.compile(r"\b(?:no|without) (?:significant |interval |appreciable |substantial )*"
                     r"(?:change|increase|decrease|progression)\b|"
                     r"\bnot (?:significantly )?(?:changed|increased|decreased)\b")


def legacy_is_negated(sent, term, window=8):
    s = sent.lower()
    pos = s.find(term.lower())
    if pos == -1:
        return False
    before = _STOP.split(s[:pos])[-1]
    before = _PSEUDO.sub(" ", before)
    return bool(_TRIG.search(" ".join(before.split()[-window:])))


def legacy_label(sent, aliases):
    low = sent.lower()
    for a in aliases:
        if a in low:
            return "ABSENT" if legacy_is_negated(low, a) else "PRESENT"
    return "NOT_FOUND"