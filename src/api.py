"""Lambda-ready REST API over the retrieval engine, built with Powertools for AWS Lambda.
Routes: GET /health, POST /analyze, POST /search, GET /cases, GET /cases/{case_id}/image.
Runs locally via `python -m src.local_api`; deployable as a container Lambda (see template.yaml)."""
import base64
import binascii
import io
import os
import time
from pathlib import Path
from typing import Literal, Optional

from aws_lambda_powertools import Logger, Metrics
from aws_lambda_powertools.event_handler import APIGatewayRestResolver, CORSConfig, Response
from aws_lambda_powertools.event_handler.exceptions import BadRequestError, NotFoundError, ServiceError
from aws_lambda_powertools.logging import correlation_paths
from aws_lambda_powertools.metrics import MetricUnit
from pydantic import BaseModel, Field, model_validator

from src.findings import extract_findings
from src.retrieve import CONFLICTS, parse_query

logger = Logger(service="medical-rag")
metrics = Metrics(namespace="MedicalRAG", service="medical-rag")
cors = CORSConfig(allow_origin=os.environ.get("ALLOWED_ORIGIN", "*"),
                  expose_headers=["X-Request-Id", "X-Latency-Ms"], max_age=300)
app = APIGatewayRestResolver(enable_validation=True, cors=cors)

_retriever = None
_image_search = None


def set_retriever(r):
    global _retriever, _image_search
    _retriever, _image_search = r, None


def set_image_search(s):
    global _image_search
    _image_search = s


def get_retriever():
    global _retriever
    if _retriever is None:                 # loaded once per container (cold start)
        from src.retrieve import Retriever
        t = time.perf_counter()
        _retriever = Retriever()
        logger.info("index loaded", extra={"load_ms": round((time.perf_counter() - t) * 1000)})
    return _retriever


def get_image_search():
    global _image_search
    if _image_search is None:
        from src.image_search import ImageSearch
        _image_search = ImageSearch(get_retriever())
    return _image_search


def timing_headers(app, next_middleware):
    t = time.perf_counter()
    resp = next_middleware(app)
    resp.headers["X-Request-Id"] = app.current_event.request_context.request_id or ""
    resp.headers["X-Latency-Ms"] = f"{(time.perf_counter() - t) * 1000:.1f}"
    return resp


app.use(middlewares=[timing_headers])


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class SearchRequest(BaseModel):
    query: str = Field(default="", max_length=300)
    k: int = Field(default=5, ge=1, le=10)
    system: Literal["meaning", "sentence", "sentence_regex", "report"] = "meaning"
    image_case_id: Optional[str] = Field(default=None, max_length=64)
    image_base64: Optional[str] = Field(default=None, max_length=8_000_000)
    compare: bool = False

    @model_validator(mode="after")
    def needs_query_or_image(self):
        if not self.query.strip() and not (self.image_case_id or self.image_base64):
            raise ValueError("provide a query, an image, or both")
        return self


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze_report(req: AnalyzeRequest):
    findings = extract_findings(req.text)
    counts = {}
    for f in findings:
        counts[f["status"]] = counts.get(f["status"], 0) + 1
    for status, n in counts.items():
        metrics.add_metric(name=f"Findings{status}", unit=MetricUnit.Count, value=n)
    logger.info("report analyzed", extra={"chars": len(req.text), "findings": len(findings), "by_status": counts})
    return {"findings": findings}


def _consistency(R, case, constraints):
    if not constraints:
        return None
    verdicts = []
    for concept, wanted in constraints:
        s = R.assertions.get((case, concept), set())
        if not s:
            verdicts.append("not_mentioned")
        elif wanted in s and not s & CONFLICTS.get(wanted, set()):
            verdicts.append("consistent")
        else:
            verdicts.append("contradicts")
    if "contradicts" in verdicts:
        return "contradicts"
    return "consistent" if all(v == "consistent" for v in verdicts) else "not_mentioned"


def _serialize(R, results, constraints):
    return [{"case_id": r["uid"], "score": round(r["score"], 4), "match": r["match"],
             "impression": r["impression"], "evidence": r["evidence"],
             "has_image": Path(r["image_path"]).exists(),
             "query_consistency": _consistency(R, r["case"], constraints)} for r in results]


def _image_query(req, R):
    IS = get_image_search()
    if not IS.available:
        raise ServiceError(503, "Image index not built: run python -m src.image_index")
    if req.image_case_id:
        hits = R.cases.index[R.cases["uid"] == req.image_case_id]
        if len(hits) == 0:
            raise NotFoundError(f"Unknown case_id {req.image_case_id}")
        return IS, {"case": int(hits[0])}
    try:
        from PIL import Image
        raw = req.image_base64.split(",", 1)[-1]          # tolerate data: URLs
        return IS, {"image": Image.open(io.BytesIO(base64.b64decode(raw, validate=True))).convert("RGB")}
    except (binascii.Error, ValueError, OSError):
        raise BadRequestError("image_base64 is not a valid PNG/JPEG image")


@app.post("/search")
def search(req: SearchRequest):
    t = time.perf_counter()
    R = get_retriever()
    pq = parse_query(req.query) if req.query.strip() else None
    constraints = pq.constraints if pq else []
    naive = None
    if req.image_case_id or req.image_base64:
        IS, q = _image_query(req, R)
        mode = "image+text" if req.query.strip() else "image"
        results, _ = IS.search(text=req.query, k=req.k, **q)
        if req.compare:
            naive, _ = IS.search(text="", k=req.k, **q)
    else:
        mode = "text"
        results = R.search(req.query, k=req.k, system=req.system)
        if req.compare:
            naive = R.search(req.query, k=req.k, system="sentence")
    ms = (time.perf_counter() - t) * 1000
    metrics.add_dimension(name="mode", value=mode)
    metrics.add_metric(name="SearchLatency", unit=MetricUnit.Milliseconds, value=ms)
    metrics.add_metric(name="ResultsReturned", unit=MetricUnit.Count, value=len(results))
    if not results:
        metrics.add_metric(name="EmptySearch", unit=MetricUnit.Count, value=1)
    body = {"mode": mode, "understood": [{"concept": c, "status": w} for c, w in constraints],
            "results": _serialize(R, results, constraints)}
    if naive is not None:
        body["naive"] = _serialize(R, naive, constraints)
        body["summary"] = {k: sum(r["query_consistency"] == "contradicts" for r in body[v])
                           for k, v in (("aware_contradictions", "results"), ("naive_contradictions", "naive"))}
        metrics.add_metric(name="NaiveContradictions", unit=MetricUnit.Count,
                           value=body["summary"]["naive_contradictions"])
    # metadata only: never report text or image bytes
    logger.info("search", extra={"mode": mode, "system": req.system, "constraints": constraints,
                                 "results": len(results), "compare": req.compare, "latency_ms": round(ms, 1)})
    return body


@app.get("/cases")
def list_cases():
    R = get_retriever()
    limit = min(int(app.current_event.get_query_string_value("limit", default_value="40") or 40), 200)
    IS = get_image_search()
    rows = R.cases[IS.has] if IS.available else R.cases.iloc[0:0]
    return {"image_search": IS.available, "image_backend": IS.backend,
            "cases": [{"case_id": r.uid, "impression": r.impression[:120]} for r in rows.head(limit).itertuples()]}


@app.get("/cases/<case_id>/image")
def case_image(case_id: str):
    R = get_retriever()
    hits = R.cases[R.cases["uid"] == case_id]
    if hits.empty or not Path(hits.iloc[0]["image_path"]).exists():
        raise NotFoundError(f"No image for case {case_id}")
    return Response(status_code=200, content_type="image/jpeg",
                    body=Path(hits.iloc[0]["image_path"]).read_bytes())


@logger.inject_lambda_context(correlation_id_path=correlation_paths.API_GATEWAY_REST, log_event=False)
@metrics.log_metrics(capture_cold_start_metric=True)
def lambda_handler(event, context):
    return app.resolve(event, context)
