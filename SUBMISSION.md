# Assertion-Aware Medical RAG on Open-i chest X-rays

## Problem
Search over radiology reports fails on the words that matter most. "No pneumothorax" and "pneumothorax"
look almost identical to an embedding model, so a plain RAG system returns reports that contradict the question
and an LLM then summarises the wrong evidence. Reports also hedge ("possible pneumonia", "atelectasis versus
pneumonia") and describe change ("pneumonia has resolved").

## What I built
1. Concept layer: 18 chest findings with synonyms, exact vs related terms kept separate.
2. Assertion engine (ConText-style): each mention is PRESENT, ABSENT, UNCERTAIN or RESOLVED, with scope,
   terminators ("but", "there is") and pseudo-triggers ("no change in").
3. Mention-level index: retrieval filters by concept + status, then ranks by sentence-embedding similarity (FAISS);
   cases that contradict themselves are excluded.
4. Image search: a chest X-ray (uploaded or from the dataset) finds visually similar cases (CLIP embeddings),
   optionally restricted to reports with a given finding status, e.g. similar images whose report says "no pneumothorax".
5. Answer layer (Amazon Bedrock, Converse API, forced structured output): every claim must cite a case and a
   verbatim excerpt; claims with wrong case IDs, non-verbatim excerpts or a status that contradicts the excerpt
   are removed before display. Unit-tested with fake model outputs; live use needs Bedrock model access.
6. REST API built with Powertools for AWS Lambda (open source): validated routes for search and report
   structuring, structured logs with correlation IDs, CloudWatch EMF metrics. Runs locally; SAM template for a
   container-image Lambda is included but not deployed.
7. Single-file web UI (report analyzer with status, size, side and evidence; naive vs assertion-aware comparison for text and X-ray queries), Streamlit app, 78 automated tests on synthetic data (no dataset or cloud credentials needed).

## Results (real run, 1,433 cases)
- Absence queries: contradiction@10 falls from 0.543 (whole-report embeddings) and 0.305 (negation regex) to 0.000.
- Presence queries: P@10 0.907 vs 0.596 (whole-report) and 0.829 (regex baseline).
- Assertion engine: 0.98 agreement with a 150-sentence silver set (LLM-written labels, not human-verified).
- Image search: see README (leave-one-out label overlap vs random baseline).

## Limitations
Lexicon of 18 findings; rule-based assertion; implicit negation ("lungs are clear") not handled; image similarity uses a
general-purpose CLIP model; silver labels need human verification. Research demo, not for clinical use.

## Data, tools and credits
Open-i chest X-ray collection (NLM) via Hugging Face `ykumards/open-i`, CC BY-NC-ND 4.0. Data is not redistributed.
AWS: Powertools for AWS Lambda (used, runs locally); Amazon Bedrock Converse API (implemented and tested with fakes;
not run live, no AWS account yet); SAM template (written, not deployed). AI tools used: Claude (code and design assistance).
