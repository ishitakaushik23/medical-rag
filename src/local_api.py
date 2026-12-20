"""Run the Lambda handler on your laptop: each HTTP request becomes an API Gateway event.
Also serves the demo UI (frontend/index.html) at http://127.0.0.1:3000/
  python -m src.local_api"""
import base64
import json
import os
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from src.api import lambda_handler

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@dataclass
class LocalContext:
    function_name: str = "medical-rag-api"
    memory_limit_in_mb: int = 3008
    invoked_function_arn: str = "arn:aws:lambda:local:000000000000:function:medical-rag-api"
    aws_request_id: str = ""


def make_event(method, path, body=None, request_id=None, query=None, headers=None):
    return {"resource": path, "path": path, "httpMethod": method,
            "headers": {"Content-Type": "application/json", **(headers or {})}, "multiValueHeaders": {},
            "queryStringParameters": query or None, "multiValueQueryStringParameters": None,
            "pathParameters": None, "stageVariables": None,
            "requestContext": {"requestId": request_id or str(uuid.uuid4()), "stage": "local",
                               "httpMethod": method, "path": path, "resourcePath": path},
            "body": body, "isBase64Encoded": False}


def invoke(method, path, payload=None, query=None, headers=None):
    rid = str(uuid.uuid4())
    body = json.dumps(payload) if payload is not None else None
    return lambda_handler(make_event(method, path, body, rid, query, headers), LocalContext(aws_request_id=rid))


def response_headers(resp):
    out = dict(resp.get("headers") or {})
    for k, v in (resp.get("multiValueHeaders") or {}).items():
        out[k] = ", ".join(v)
    return out


def response_body(resp):
    body = resp.get("body") or ""
    return base64.b64decode(body) if resp.get("isBase64Encoded") else body.encode()


class Handler(BaseHTTPRequestHandler):
    def _run(self, method):
        url = urlsplit(self.path)
        if method == "GET" and url.path in ("/", "/index.html"):
            return self._static()
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n).decode() if n else None
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        hdrs = {k: v for k, v in self.headers.items() if k.lower() in ("origin", "access-control-request-method")}
        rid = str(uuid.uuid4())
        resp = lambda_handler(make_event(method, url.path, body, rid, query, hdrs), LocalContext(aws_request_id=rid))
        self.send_response(resp["statusCode"])
        for k, v in response_headers(resp).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(response_body(resp))

    def _static(self):
        data = FRONTEND.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._run("GET")

    def do_POST(self):
        self._run("POST")

    def do_OPTIONS(self):
        self._run("OPTIONS")

    def log_message(self, *args):
        pass                                  # Powertools already logs every request


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", message="No application metrics")   # /health emits none
    port = int(os.environ.get("PORT", 3000))
    print(f"API + demo UI on http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
