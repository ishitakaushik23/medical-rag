"""Synthetic fixtures: invented reports, a hash-based fake embedder, a scripted fake LLM."""
import re
import zlib

import numpy as np
import pandas as pd

from src.data import prepare_cases

DIM = 64


def fake_embed(texts):
    """Bag-of-words hashing: texts sharing words get similar vectors. Deterministic, no model."""
    out = np.zeros((len(texts), DIM), dtype="float32")
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z]+", t.lower()):
            out[i, zlib.crc32(w.encode()) % DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norms, 1e-9)


ROWS = [
    ("A", "No pneumothorax or pleural effusion. Heart size is normal.", "No acute disease.", "normal"),
    ("B", "Small right pneumothorax. Mild cardiomegaly.", "Right pneumothorax.", "Pneumothorax; Cardiomegaly"),
    ("C", "No pneumothorax. Small left pleural effusion.", "Left pleural effusion.", "Pleural Effusion"),
    ("D", "No pneumothorax.", "Small apical pneumothorax.", "Pneumothorax"),
    ("E", "Possible pneumonia in the right lower lobe.", "Possible right lower lobe pneumonia.", "Pneumonia"),
    ("F", "Pneumonia has resolved. Lungs are clear.", "Interval resolution of pneumonia.", "normal"),
    ("G", "Focal consolidation in the left lower lobe.", "Left lower lobe consolidation.", "Consolidation"),
    ("H", "Calcified granuloma in the left upper lobe. No pneumothorax.", "Granuloma.", "Granuloma"),
]


def make_cases(rows=ROWS):
    raw = pd.DataFrame([{"uid": u, "indication": "synthetic", "comparison": "None",
                         "findings": f, "impression": i, "problems": p, "mesh": p}
                        for u, f, i, p in rows])
    return prepare_cases(raw)


class FakeLLM:
    """Returns scripted tool-call payloads (dicts) and records what it was sent."""

    def __init__(self, *payloads):
        self.payloads = list(payloads)
        self.calls = []

    def converse(self, system, user_text, tool):
        self.calls.append({"system": system, "user": user_text})
        if not self.payloads:
            raise RuntimeError("FakeLLM has no scripted response left")
        return self.payloads.pop(0)


# --- synthetic X-ray stand-ins: B and D share one pattern, everyone else another ---
PATTERN_OF = {"B": "vertical", "D": "vertical"}


def make_images(cases, folder):
    from PIL import Image, ImageDraw
    folder.mkdir(parents=True, exist_ok=True)
    cases = cases.copy()
    for i, uid in enumerate(cases["uid"]):
        img = Image.new("L", (64, 64), 0)
        d = ImageDraw.Draw(img)
        if PATTERN_OF.get(uid) == "vertical":
            d.rectangle([0, 0, 31, 63], fill=255)
        else:
            d.rectangle([0, 0, 63, 31], fill=255)
        d.rectangle([40 + i, 40, 44 + i, 44], fill=128)       # small per-case difference
        path = folder / f"{uid}.jpg"
        img.convert("RGB").save(path)
        cases.loc[cases["uid"] == uid, "image_path"] = str(path)
    return cases


def fake_image_encoder(imgs):
    out = []
    for im in imgs:
        v = np.asarray(im.convert("L").resize((8, 8)), dtype="float32").ravel()
        v = v - v.mean()
        out.append(v / max(np.linalg.norm(v), 1e-9))
    return np.vstack(out)
