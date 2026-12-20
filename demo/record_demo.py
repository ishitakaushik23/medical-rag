"""Record a ~2.5 min walkthrough of the running app (real API, real data) with title cards and captions.

  pip install playwright && python -m playwright install chromium
  python demo/record_demo.py            -> demo/out/demo.webm  (+ demo.mp4 if ffmpeg is installed)

It starts `python -m src.local_api`, warms the index up, runs the test suite for the real pass count,
then drives the UI and the API and records the browser window."""
import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W, H = 1280, 720
LOGS = []
PRESET_MARKERS = ["smog", "hypoxia", "pericardial effusion", "bibasilar"]

OVERLAY_JS = r"""
(() => {
  if (window.__demo) return;
  const st = document.createElement('style');
  st.textContent = `
  #demoCard{position:fixed;inset:0;z-index:100;background:#0b1016;display:flex;flex-direction:column;justify-content:center;
    padding:0 120px;opacity:0;pointer-events:none;transition:opacity .5s}
  #demoCard.on{opacity:1}
  #demoCard .k{color:#4fb3d9;font:600 15px/1 ui-monospace,Menlo,monospace;letter-spacing:2px;margin-bottom:22px}
  #demoCard h1{font:700 42px/1.15 -apple-system,Inter,sans-serif;color:#eef4f9;margin:0 0 18px;max-width:1000px}
  #demoCard p{font:400 22px/1.45 -apple-system,Inter,sans-serif;color:#9fb2c4;margin:0 0 26px;max-width:1000px}
  #demoCard .l{font:500 18px/1.5 -apple-system,Inter,sans-serif;color:#dbe5ee;padding:6px 0 6px 16px;border-left:3px solid #4fb3d9;margin:6px 0}
  #demoCard .bar{width:90px;height:4px;background:#4fb3d9;margin-bottom:26px}
  #demoCap{position:fixed;left:50%;bottom:26px;transform:translateX(-50%);z-index:90;max-width:1080px;background:rgba(6,12,18,.92);
    color:#eef4f9;border:1px solid #2b4152;border-radius:10px;padding:12px 20px;font:500 18px/1.4 -apple-system,Inter,sans-serif;
    text-align:center;opacity:0;transition:opacity .35s;pointer-events:none;box-shadow:0 8px 30px rgba(0,0,0,.5)}
  #demoCap.on{opacity:1}
  #demoCap b{color:#4fb3d9}
  #demoTag{position:fixed;top:84px;right:24px;z-index:90;background:#4fb3d9;color:#04141c;font:700 13px/1 ui-monospace,Menlo,monospace;
    padding:8px 12px;border-radius:6px;opacity:0;transition:opacity .3s;pointer-events:none}
  #demoTag.on{opacity:1}
  #demoConsole{position:fixed;inset:70px 24px 100px 24px;z-index:80;background:#070b10;border:1px solid #22303f;border-radius:12px;
    padding:18px 22px;font:13px/1.55 ui-monospace,Menlo,monospace;color:#c9d6e2;overflow:hidden;opacity:0;transition:opacity .4s;pointer-events:none;
    display:grid;grid-template-columns:1fr 1fr;gap:22px}
  #demoConsole.on{opacity:1}
  #demoConsole.one{grid-template-columns:1fr}
  #demoConsole h4{margin:0 0 10px;color:#4fb3d9;font:600 12px/1 ui-monospace,Menlo,monospace;letter-spacing:1.5px}
  #demoConsole pre{margin:0;white-space:pre-wrap;word-break:break-word}
  #demoConsole .req{color:#e0a43c}#demoConsole .ok{color:#3fb27f}#demoConsole .bad{color:#e0605e}#demoConsole .dim{color:#6d8193}
  #demoConsole .hl{color:#0b1016;background:#4fb3d9;border-radius:3px;padding:0 3px}
  #understood,#findings{scroll-margin-top:84px}
  .demo-focus{outline:3px solid #4fb3d9 !important;outline-offset:3px;border-radius:8px;transition:outline .2s}
  `;
  document.head.appendChild(st);
  const mk = id => { const d = document.createElement('div'); d.id = id; document.body.appendChild(d); return d; };
  const card = mk('demoCard'), cap = mk('demoCap'), tag = mk('demoTag'), con = mk('demoConsole');
  window.__demo = {
    card(step, title, sub, lines) {
      card.innerHTML = `<div class="k">${step}</div><div class="bar"></div><h1>${title}</h1><p>${sub}</p>` +
        (lines || []).map(l => `<div class="l">${l}</div>`).join('');
      card.classList.add('on');
    },
    hideCard() { card.classList.remove('on'); },
    caption(t) { if (t) cap.innerHTML = t; cap.classList.toggle('on', !!t); },
    tag(t) { if (t) tag.textContent = t; tag.classList.toggle('on', !!t); },
    console(h, one) { if (h) con.innerHTML = h; con.classList.toggle('one', !!one); con.classList.toggle('on', !!h); },
    focus(sel, block) {
      document.querySelectorAll('.demo-focus').forEach(e => e.classList.remove('demo-focus'));
      const e = sel && document.querySelector(sel);
      if (e) { e.classList.add('demo-focus'); e.scrollIntoView({block: block || 'center', behavior: 'smooth'}); }
    },
  };
})();
"""

FETCH_JS = """async ([m, p, b]) => {
  const r = await fetch(p, b === null ? {method: m} : {method: m, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b)});
  const t = await r.text();
  return {status: r.status, rid: r.headers.get('X-Request-Id'), ms: r.headers.get('X-Latency-Ms'), body: t};
}"""


def esc(s):
    return html.escape(str(s))


def read_logs(proc):
    for line in proc.stdout:
        LOGS.append(line.rstrip("\n"))


def http(method, url, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def wait_healthy(base, seconds=120):
    t = time.time()
    while time.time() - t < seconds:
        try:
            if http("GET", base + "/health", timeout=3)[0] == 200:
                return
        except Exception:
            time.sleep(1)
    sys.exit("API did not become healthy: check that `python -m src.local_api` works on its own.")


def run_tests():
    out = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True).stdout
    m = re.search(r"(\d+) passed", out)
    failed = re.search(r"(\d+) failed", out)
    if failed:
        print("WARNING: some tests failed:\n", out[-1500:])
    return int(m.group(1)) if m else None


def api_code_snippet():
    src = (ROOT / "src" / "api.py").read_text().splitlines()
    start = next(i for i, l in enumerate(src) if l.startswith("class SearchRequest"))
    end = next(i for i in range(start, len(src)) if src[i].strip() == "return self")
    lines = src[start:end + 1]
    route = next(i for i, l in enumerate(src) if l.startswith('@app.post("/search")'))
    lines += ["", src[route], src[route + 1], "    ..."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=3000)
    ap.add_argument("--server-cmd", default=f"{sys.executable} -u -m src.local_api")
    ap.add_argument("--out", default=str(ROOT / "demo" / "out"))
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--chrome", default=None, help="path to a Chrome/Chromium binary (optional)")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"

    n_tests = None if a.skip_tests else run_tests()
    print("tests passed:", n_tests)

    env = {**os.environ, "PORT": str(a.port), "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(a.server_cmd.split(), cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    threading.Thread(target=read_logs, args=(proc,), daemon=True).start()
    try:
        wait_healthy(base)
        print("warming up the index (first request loads the model)...")
        http("POST", base + "/search", {"query": "no pleural effusion", "k": 5, "compare": True})
        http("POST", base + "/analyze", {"text": "No pneumothorax."})
        record(base, a, n_tests)
    finally:
        proc.terminate()


def record(base, a, n_tests):
    from playwright.sync_api import sync_playwright
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        kw = {"args": ["--no-proxy-server"]}
        if a.chrome:
            kw["executable_path"] = a.chrome
        browser = p.chromium.launch(**kw)
        ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(out),
                                  record_video_size={"width": W, "height": H})
        pg = ctx.new_page()
        pg.goto(base + "/")
        pg.wait_for_timeout(600)
        pg.evaluate(OVERLAY_JS)
        D = lambda js, *args: pg.evaluate(f"(a) => window.__demo.{js}(...a)", list(args))
        wait = pg.wait_for_timeout

        # ---- Card 1 (0:00-0:20) ------------------------------------------------------------
        D("card", "01 / 06 · THE PROBLEM", "Winter Respiratory &amp; Radiology RAG",
          "Standard RAG fails on “No pleural effusion” or “Nodule unchanged”: "
          "vector search matches the words, not the clinical meaning.",
          ["“No pleural effusion” and “Pleural effusion” embed almost identically",
           "So naive retrieval returns reports that say the opposite of the question",
           "This system tracks assertion status: Present · Negated · Uncertain · Unchanged"])
        wait(11000)
        D("hideCard")
        D("caption", "Live system: single-page UI → <b>Powertools REST API</b> → assertion-aware engine over 1,433 Open-i chest X-ray reports")
        D("focus", "#statusPill")
        wait(5000)
        D("focus", ".tabs")
        wait(3500)

        # ---- Card 2 (0:20-0:55): POST /search -------------------------------------------
        D("caption", "")
        D("focus", None)
        D("card", "02 / 06 · POST /search", "Assertion-Aware Multimodal Search",
          "Separates Present, Negated, Uncertain &amp; Unchanged findings, for text queries and X-ray queries.", [])
        wait(3500)
        D("hideCard")
        pg.click('[data-tab="search"]')
        D("tag", "POST /search · compare=true")
        pg.fill("#query", "")
        pg.type("#query", "no pleural effusion", delay=55)
        D("focus", "#searchBtn")
        pg.click("#searchBtn")
        pg.wait_for_selector("#compare .col")
        wait(500)
        D("focus", "#understood")
        D("caption", "The query is parsed by the same engine: <b>pleural effusion must be NEGATED</b>")
        wait(4500)
        scores = pg.eval_on_selector_all("#compare .score", "els => els.map(e => e.textContent)")
        naive_s, aware_s = (scores + ["?", "?"])[:2]
        D("focus", "#understood", "start")
        D("caption", f"Standard vector RAG (left): <b>{esc(naive_s)}</b> results say the patient HAS an effusion (red). "
                     f"Assertion-aware (right): <b>{esc(aware_s)}</b>")
        wait(7000)
        pg.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
        opts = pg.eval_on_selector_all("#caseSelect option", "els => els.map(e => e.value).filter(Boolean)")
        if opts:
            pg.fill("#query", "")
            pg.type("#query", "no pneumothorax", delay=50)
            pg.select_option("#caseSelect", opts[0])
            D("focus", "#imgPreview")
            D("caption", "Multimodal: an X-ray as the query, plus a report filter: <b>“no pneumothorax”</b>")
            wait(3500)
            pg.click("#searchBtn")
            wait(1500)
            D("focus", "#understood", "start")
            D("caption", "Left: nearest X-rays only. Right: nearest X-rays <b>whose report states no pneumothorax</b>")
            wait(7500)
        D("tag", "")

        # ---- Card 3 (0:55-1:35): POST /analyze -------------------------------------------
        D("caption", "")
        D("focus", None)
        D("card", "03 / 06 · POST /analyze", "Clinical Report Analyzer",
          "Extracts structured Status, Size &amp; Side from raw clinical notes, with the evidence span for every finding.", [])
        wait(3500)
        D("hideCard")
        pg.evaluate("window.scrollTo(0, 0)")
        pg.click('[data-tab="analyze"]')
        D("tag", "POST /analyze")
        steps = [
            (0, "Rule-out is not a positive: <b>pulmonary embolism → Uncertain</b> · “No effusion or pneumothorax” → <b>Negated</b> for both"),
            (1, "Temporal tracking: <b>nodule → Unchanged · 6mm · Right</b> · pericardial effusion → Negated"),
            (2, "Consolidation <b>3.4cm · Left</b> · “concerning for” pneumonia → <b>Uncertain</b> · right-sided infiltrate → <b>Negated</b>"),
        ]
        for i, cap in steps:
            D("focus", f'[data-preset="{i}"]')
            pg.click(f'[data-preset="{i}"]')
            pg.wait_for_selector("#findings table")
            wait(600)
            D("focus", "#findings")
            D("caption", cap)
            wait(10500)
        D("tag", "")

        # ---- Card 4 (1:35-2:15): Powertools -----------------------------------------------
        D("caption", "")
        D("focus", None)
        D("card", "04 / 06 · AWS LAMBDA POWERTOOLS", "AWS Lambda Powertools Integration",
          "Powertools for AWS Lambda: APIGatewayRestResolver routing + Pydantic validation; invalid input is rejected with 422 before it reaches the engine.", [])
        wait(3500)
        D("hideCard")
        code = esc(api_code_snippet())
        left = f"<div><h4>src/api.py (excerpt)</h4><pre>{code}</pre></div>"
        calls = [("GET", "/health", None),
                 ("POST", "/analyze", {"text": "Small left-sided pleural effusion."}),
                 ("POST", "/search", {"query": "", "k": 50}),
                 ("POST", "/search", {"query": "no pneumothorax", "system": "magic"}),
                 ("POST", "/analyze", {"text": ""})]
        shown = []
        D("caption", "Lambda handler <b>src.api.lambda_handler</b> (Powertools) running locally · <b>template.yaml</b> deploys it to AWS Lambda + API Gateway")
        for m, path, body in calls:
            r = pg.evaluate(FETCH_JS, [m, path, body])
            cls = "ok" if r["status"] < 400 else "bad"
            try:
                parsed = json.loads(r["body"])
                if r["status"] == 422:
                    parsed = {"statusCode": 422, "detail": [f"{'.'.join(map(str, d.get('loc', [])[1:])) or 'body'}: {d.get('msg') or d.get('type')}"
                                                            for d in parsed.get("detail", [])]}
                elif "findings" in parsed:
                    parsed = {"findings": [{k: f[k] for k in ("finding", "status", "size", "side")} for f in parsed["findings"]]}
                body_txt = json.dumps(parsed)[:260]
            except Exception:
                body_txt = r["body"][:200]
            shown.append(f"<span class='req'>$ {m} {esc(path)}</span>"
                         + (f" <span class='dim'>{esc(json.dumps(body))}</span>" if body is not None else "")
                         + f"\n<span class='{cls}'>→ {r['status']}</span>"
                         + (f" <span class='dim'>x-request-id {esc(r['rid'][:8])} · {esc(r['ms'])} ms</span>" if r['rid'] else " <span class='dim'>rejected by validation before the route ran</span>")
                         + f"\n{esc(body_txt)}\n")
            D("console", left + f"<div><h4>LIVE REQUESTS</h4><pre>{''.join(shown)}</pre></div>", False)
            if r["status"] == 422:
                D("caption", "Malformed payload → <b>422</b> from Pydantic, with the exact field that failed")
            wait(5200)
        wait(3000)
        D("console", "")

        # ---- Card 5 (2:15-2:35): logs + EMF ------------------------------------------------
        D("caption", "")
        D("card", "05 / 06 · OBSERVABILITY", "Privacy-First Logging &amp; CloudWatch EMF",
          "Correlated JSON logs (raw patient text never logged) + Embedded Metric Format metrics.", [])
        wait(3000)
        D("hideCard")
        recent = [l for l in LOGS if l.startswith("{")][-60:]
        logs = [l for l in recent if '"message"' in l][-3:]
        emf = [l for l in recent if '"_aws"' in l][-2:]
        leaked = [m for m in PRESET_MARKERS if any(m in l.lower() for l in LOGS)]

        def fmt(line):
            t = esc(line)
            for key in ("correlation_id", "SearchLatency", "ResultsReturned", "FindingsNegated", "FindingsPresent",
                        "NaiveContradictions", "message"):
                t = t.replace(f"&quot;{key}&quot;", f"<span class='hl'>&quot;{key}&quot;</span>")
            return t
        check = (f"<span class='ok'>✓ scanned {len(LOGS)} server log lines: no report text found</span>" if not leaked
                 else f"<span class='bad'>report text found in logs: {esc(leaked)}</span>")
        body = ("<div><h4>SERVER STDOUT · STRUCTURED JSON LOGS (POWERTOOLS LOGGER)</h4><pre>"
                + "\n\n".join(fmt(l)[:700] for l in logs)
                + "</pre><h4 style='margin-top:18px'>CLOUDWATCH EMBEDDED METRIC FORMAT (POWERTOOLS METRICS)</h4><pre>"
                + "\n\n".join(fmt(l)[:600] for l in emf) + f"</pre><pre style='margin-top:16px'>{check}</pre></div>")
        D("console", body, True)
        D("caption", "Every request is traceable by <b>correlation_id</b>; in Lambda these lines become CloudWatch Logs and Metrics unchanged")
        wait(15000)
        D("console", "")
        D("caption", "")

        # ---- Card 6 (2:35-2:45) --------------------------------------------------------------
        tests = f"{n_tests} passing tests" if n_tests else "Automated test suite"
        D("card", "06 / 06 · RESULTS", f"{tests} · Built Dec 17–20, 2026",
          "Measured on 1,433 Open-i reports against the dataset’s own labels.",
          ["Absence queries: contradicting results in top 10 &nbsp; 0.543 → 0.000",
           "Presence queries: precision@10 &nbsp; 0.596 → 0.907",
           "Assertion engine agreement 0.98 (silver labels) · X-ray search near chance with general CLIP: next, a medical image encoder",
           "Next: clinical-registry structuring · research use only, not for clinical decisions"])
        wait(10000)
        video = pg.video.path()
        ctx.close()
        browser.close()
    final = out / "demo.webm"
    shutil.move(video, final)
    print("saved", final)
    if shutil.which("ffmpeg"):
        mp4 = out / "demo.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(final), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "20", "-pix_fmt", "yuv420p", str(mp4)], check=False)
        if mp4.exists():
            print("saved", mp4)


if __name__ == "__main__":
    main()
