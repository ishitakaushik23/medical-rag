"""Text cleaning shared by indexing and answer verification (no heavy imports)."""
import re

XXXX = re.compile(r"\bx{2,}\b", re.I)


def clean(text):
    """Remove de-identification placeholders (XXXX) and collapse whitespace."""
    return re.sub(r"\s+", " ", XXXX.sub(" ", text)).strip()
