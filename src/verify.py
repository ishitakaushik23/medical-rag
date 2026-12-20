"""Check every claim the model makes against the retrieved reports."""
import re
from dataclasses import dataclass, field

from src.assertion import analyze
from src.text import clean
from src.lexicon import CONCEPTS

STATUSES = {"PRESENT", "ABSENT", "UNCERTAIN", "RESOLVED"}
MIN_EXCERPT = 8


def norm(text):
    return re.sub(r"\s+", " ", clean(str(text))).lower().strip(" .")


@dataclass
class ClaimCheck:
    claim: dict
    ok: bool
    reasons: list = field(default_factory=list)
    machine_checked: bool = False


def verify_claims(claims, results):
    by_uid = {str(r["uid"]): r for r in results}
    out = []
    for c in claims:
        reasons, checked = [], False
        status = str(c.get("status", "")).upper()
        r = by_uid.get(str(c.get("case_id", "")))
        if status not in STATUSES:
            reasons.append("status is not one of PRESENT/ABSENT/UNCERTAIN/RESOLVED")
        if r is None:
            reasons.append("case_id is not among the retrieved cases")
        else:
            report = norm(" ".join([r["indication"], r["findings"], r["impression"]]))
            ex = norm(c.get("excerpt", ""))
            if len(ex) < MIN_EXCERPT:
                reasons.append("excerpt missing or too short")
            elif ex not in report:
                reasons.append("excerpt is not verbatim in the cited report")
            elif c.get("concept") in CONCEPTS:
                found = {m["assertion"] for m in analyze(clean(c["excerpt"]))
                         if m["concept"] == c["concept"]}
                checked = True
                if not found:
                    reasons.append("excerpt does not mention the claimed finding")
                elif status in STATUSES and status not in found:
                    reasons.append(f"claimed {status} but the excerpt reads as {'/'.join(sorted(found))}")
        out.append(ClaimCheck(c, not reasons, reasons, checked))
    return out
