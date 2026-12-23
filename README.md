# Assertion-Aware Multimodal Medical RAG (Open-i chest X-rays)


#Demo video:https://www.youtube.com/watch?v=tW5hBDDYULY

Retrieval and report structuring for chest X-ray reports that respects **clinical assertion status**:
whether a finding is present, negated, uncertain, unchanged or resolved. Standard embedding search treats
"no pleural effusion" and "pleural effusion" as near-identical; this system does not.

> Research software on a public dataset. It retrieves and structures report text; it does not diagnose and is
> not for clinical use.

## Architecture

```mermaid
flowchart LR
    UI["Client UI<br/>frontend/index.html"] -->|"REST / JSON"| PT
    subgraph PT["AWS Lambda Powertools (Python)"]
        EH["Event Handler<br/>APIGatewayRestResolver + Pydantic validation"]
        LG["Redacted JSON Logger<br/>request-ID correlation, no report text"]
        MT["CloudWatch EMF Metrics<br/>latency, results, contradictions, findings"]
    end
    PT --> ENG
    subgraph ENG["Assertion-Aware Multimodal Engine"]
        CN["Concept normalisation<br/>18 findings, synonyms"]
        AS["Assertion detection<br/>ConText-style scope, terminators, pseudo-triggers"]
        IX["Mention-level index + FAISS<br/>sentence and X-ray embeddings"]
    end
    ENG --> OUT["Structured Findings<br/>& Ranked Search"]
```

Pipeline: report sentences → finding mentions (lexicon) → assertion (PRESENT / ABSENT / UNCERTAIN / RESOLVED)
+ attributes (size, side, severity, location, change) → mention table and embeddings. Queries go through the
same engine, so "no pneumothorax" becomes *pneumothorax must be ABSENT*; candidates are filtered by concept and
status (self-contradicting cases removed), then ranked by similarity. X-ray queries rank by image embedding and
can be filtered by report status.

## API

| Route | Purpose |
|---|---|
| `GET /health` | Liveness |
| `POST /analyze` | Raw report text → findings table: `finding`, `status` (Present, Negated, Uncertain, Unchanged, Resolved), `size`, `side` (Left, Right, Bilateral, Midline or null), `evidence_span` |
| `POST /search` | Text query and/or X-ray (`image_case_id` or `image_base64`); `compare: true` adds a naive baseline and contradiction counts |
| `GET /cases` | Dataset cases with images (for the UI picker) |
| `GET /cases/{case_id}/image` | Case X-ray (JPEG) |

Malformed requests return **422** (Pydantic); unknown cases **404**; invalid images **400**; image search without an
index **503**. Every response carries `X-Request-Id` and `X-Latency-Ms` headers. Logs contain metadata only
(route, counts, parsed constraints, latency), never report text or image bytes.
`Resolved` is kept as its own status: a resolved finding is not the same as a negated one.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# one-time build (needs data/cases.jsonl and data/images/, not distributed)
python -m src.build_index          # text index: sentences, mentions, embeddings
python -m src.image_index          # X-ray embeddings (CLIP)

# API + UI
python -m src.local_api            # http://127.0.0.1:3000  (serves frontend/index.html at /)
```

`frontend/index.html` can also be opened directly from disk; it then calls `http://127.0.0.1:3000`
(override with `?api=<url>`). CORS is enabled (`ALLOWED_ORIGIN`, default `*`). A Streamlit app (`streamlit run app.py`)
offers the same retrieval with an optional Amazon Bedrock answer layer.

### Recorded walkthrough
`demo/record_demo.py` starts the API, runs the test suite, then drives the UI and API in a headless browser and
records a ~2.5 minute walkthrough with title cards and captions (`demo/out/demo.webm`, plus `demo.mp4` if ffmpeg is
installed). Every result shown is produced live by the running system.

    pip install playwright && python -m playwright install chromium
    python demo/record_demo.py

### Sample requests

```bash
curl -s localhost:3000/health

curl -s localhost:3000/analyze -H 'Content-Type: application/json' \
  -d '{"text":"Right lower lobe 6mm pulmonary nodule unchanged compared to prior exam; no pericardial effusion."}'

curl -s localhost:3000/search -H 'Content-Type: application/json' \
  -d '{"query":"no pleural effusion","k":5,"compare":true}'

curl -s localhost:3000/search -H 'Content-Type: application/json' \
  -d '{"image_case_id":"<uid>","query":"no pneumothorax","k":5,"compare":true}'

curl -s -o /dev/null -w '%{http_code}\n' localhost:3000/search -H 'Content-Type: application/json' -d '{"query":"","k":50}'   # 422
```

## Tests

```bash
python -m pytest -q
```
```
78 passed
```
All tests use synthetic reports, synthetic images and fake embedders/LLMs: no dataset, model download or cloud
credentials are needed. Coverage: assertion rules, findings schema and the three clinical presets, retrieval
filters, image search, API validation and error codes, CORS and tracing headers, log redaction, EMF metrics,
Streamlit flows, and claim verification for generated answers.

## Evaluation

Ground truth for retrieval is the dataset's human-indexed `problems` field (independent of the engine).
Reproduce with `python -m src.evaluate`, `python -m src.evaluate_images`, `python -m src.gold score`.

### Text retrieval (1,433 cases, 14 findings, k = 10)
| Query type | System | P@5 | P@10 | MRR | Contradiction@10 |
|---|---|---|---|---|---|
| Absence ("no X") | Whole-report embeddings | 0.386 | 0.393 | 0.485 | 0.543 |
| Absence | Sentence embeddings | 0.538 | 0.529 | 0.615 | 0.471 |
| Absence | Sentence + negation regex | 0.471 | 0.445 | 0.599 | 0.305 |
| Absence | **Assertion-aware** | **0.629** | **0.600** | **0.714** | **0.000** |
| Presence ("X") | Whole-report embeddings | 0.629 | 0.596 | 0.784 | n/a |
| Presence | Sentence embeddings | 0.686 | 0.689 | 0.801 | n/a |
| Presence | Sentence + negation regex | 0.879 | 0.829 | 0.958 | n/a |
| Presence | **Assertion-aware** | **0.936** | **0.907** | **0.982** | n/a |

Contradiction@10: share of top-10 results labeled *with* a finding the query asked to be absent. Absence-query
precision uses a proxy relevance (not labeled with the finding, but the report discusses it).

### Assertion engine (147 labeled sentences, silver labels written by an LLM)
| Status | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| PRESENT | 0.96 | 0.98 | 0.97 | 47 |
| ABSENT | 1.00 | 1.00 | 1.00 | 81 |
| UNCERTAIN | 0.94 | 0.89 | 0.91 | 18 |
| RESOLVED | 1.00 | 1.00 | 1.00 | 1 |

Agreement 0.98 (macro-F1 0.97) vs 0.85 (macro-F1 0.45) for a negation regex that cannot express uncertainty or
resolution (it labels all 18 uncertain sentences as present). Agreement is 1.00 on sentences with negation or
hedge cues (n = 104) and 0.93 on plain sentences (n = 43). These labels are not human-verified, so this is
agreement, not validated accuracy; RESOLVED has a single example.

### X-ray retrieval (leave-one-out, 1,393 cases with an image and usable labels, k = 10)
| Metric | CLIP image search | Random baseline |
|---|---|---|
| Label overlap P@10 (abnormal queries, n = 861) | 0.122 | 0.119 |
| Normal/abnormal agreement @10 (n = 1,393) | 0.543 | 0.528 |
| P@10, cardiomegaly (n = 106) | 0.095 | 0.075 |
| P@10, calcified granuloma (n = 105) | 0.099 | 0.075 |
| P@10, thoracic vertebrae (n = 88) | 0.089 | 0.062 |
| P@10, opacity (n = 160) | 0.099 | 0.114 |
| P@10, pulmonary atelectasis (n = 125) | 0.092 | 0.089 |

A general-purpose CLIP model is close to chance at finding X-rays with the same findings (0.122 vs 0.119), with
small gains for cardiomegaly, calcified granuloma and spine labels and none for opacity. The useful part of
X-ray search is therefore the report-status filter, which guarantees every returned case's report states the
requested finding status; visual ranking needs a medical image encoder (e.g. BiomedCLIP, supported via
`python -m src.image_index biomedclip`).

## Deployment

`template.yaml` (AWS SAM) and `Dockerfile.lambda` define a container-image Lambda behind API Gateway with the
same handler (`src.api.lambda_handler`); in Lambda, the structured logs and EMF metrics flow to CloudWatch Logs
and Metrics without code changes. `deploy/iam-policy.json` is a least-privilege Bedrock policy for the optional
answer layer. See `DEPLOY.md`.

## Limitations

Lexicon of 18 findings; rule-based assertion detection; implicit negation ("lungs are clear") is not expanded;
X-ray similarity uses a general-purpose CLIP model and is near chance on label overlap; silver labels need human verification; evaluation uses a
1,433-case subset.

## Data and licence

Open-i chest X-ray collection (U.S. National Library of Medicine) via Hugging Face `ykumards/open-i`,
CC BY-NC-ND 4.0. Data, derived indexes and images are not distributed with this repository; see `NOTICE.md`.
Built with help from an AI assistant (Claude).

Used Claude for UI scaffolding, test generation, and documentation

