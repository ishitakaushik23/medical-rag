"""Embed every case's frontal X-ray once, so similar images can be found later.
  python -m src.image_index              # general CLIP via sentence-transformers (no new installs)
  python -m src.image_index biomedclip   # optional: pip install open_clip_torch"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import ART

MODELS = {"clip": "sentence-transformers/clip-ViT-B-32",
          "biomedclip": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"}


def clip_encoder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("clip-ViT-B-32")
    return lambda imgs: model.encode(imgs, batch_size=32, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)


def biomedclip_encoder():
    import open_clip
    import torch
    model, preprocess = open_clip.create_model_from_pretrained("hf-hub:" + MODELS["biomedclip"])
    model.eval()

    def enc(imgs):
        with torch.no_grad():
            f = model.encode_image(torch.stack([preprocess(i) for i in imgs]))
            return (f / f.norm(dim=-1, keepdim=True)).numpy()
    return enc


ENCODERS = {"clip": clip_encoder, "biomedclip": biomedclip_encoder}


def load_image(path):
    return Image.open(path).convert("RGB")


def paths(art_dir, backend):
    art_dir = Path(art_dir)
    return (art_dir / f"img_emb_{backend}.npy", art_dir / f"img_has_{backend}.npy",
            art_dir / f"image_manifest_{backend}.json")


def build_image_index(art_dir=ART, backend="clip", encoder=None, batch=32):
    cases = pd.read_pickle(Path(art_dir) / "cases.pkl")
    encoder = encoder or ENCODERS[backend]()
    has = np.array([Path(p).exists() for p in cases["image_path"]])
    idx = np.flatnonzero(has)
    if len(idx) == 0:
        raise ValueError("No images found: check data/images/ and the image_path column.")
    chunks = []
    for i in range(0, len(idx), batch):
        chunks.append(np.asarray(encoder([load_image(cases["image_path"][j]) for j in idx[i:i + batch]]),
                                 dtype="float32"))
        print(f"\r{min(i + batch, len(idx))}/{len(idx)} images", end="", flush=True)
    print()
    vecs = np.vstack(chunks)
    if not np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-3):
        raise ValueError("Image embeddings are not L2-normalised")
    emb = np.zeros((len(cases), vecs.shape[1]), dtype="float32")
    emb[idx] = vecs
    emb_p, has_p, man_p = paths(art_dir, backend)
    np.save(emb_p, emb)
    np.save(has_p, has)
    man = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "backend": backend, "model": MODELS.get(backend, backend), "dim": int(emb.shape[1]),
           "cases": int(len(cases)), "with_image": int(has.sum()),
           "note": "Derived from licensed Open-i images (CC BY-NC-ND 4.0): keep private."}
    man_p.write_text(json.dumps(man, indent=2))
    print(f"Saved {has.sum()} image embeddings ({backend}) to {art_dir}")
    return man


if __name__ == "__main__":
    build_image_index(backend=sys.argv[1] if len(sys.argv) > 1 else "clip")
