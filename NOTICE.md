# Data provenance and licence

- Source: Hugging Face dataset `ykumards/open-i` (https://huggingface.co/datasets/ykumards/open-i),
  derived from the Open-i collection of the U.S. National Library of Medicine.
- Licence stated on the dataset card: CC BY-NC-ND 4.0 (non-commercial, no derivatives). Re-check the card before any use beyond private research.
- Local subset: the first N examinations streamed from the dataset; frontal images downscaled to 512 px,
  report text cleaned (XXXX placeholders removed for indexing).
- Derived files (`data/`, `artifacts/`, `reports/assertion_errors.csv`, notebook outputs) are adaptations of the licensed data.
  They are git-ignored and must not be published. The repository contains code only, plus synthetic test data.
- `artifacts/manifest.json` records dataset, model, code hashes and counts for each build.
- Assertion labels in `data/gold_assertion.csv` were written by an LLM and are not human-verified (silver set).
