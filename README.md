# Chest X-ray case search (Open-i)

Retrieval-augmented search over chest X-ray reports with explicit handling of negation,
uncertainty, resolution and anatomy. Built on the Open-i dataset (CC BY-NC-ND 4.0), so data
and images are not included. Research demo, not for clinical use.

## How it works
report sentences -> finding mentions (concept lexicon) -> assertion (PRESENT / ABSENT /
UNCERTAIN / RESOLVED) + attributes -> mention table + sentence embeddings (FAISS) ->
query parsed with the same engine -> concept + assertion filter, embedding rank -> LLM answer
with case citations.

## Run
    pip install -r requirements.txt
    python -m pytest -q            # assertion unit tests
    python -m src.build_index      # needs data/cases.jsonl and data/images/
    python -m src.evaluate         # retrieval metrics, 4 systems
    streamlit run app.py

## Results
(paste reports/eval_summary.csv here)

## Limitations
Small curated lexicon, rule-based assertion, implicit negation ("lungs are clear") not handled.

