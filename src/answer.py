import os

SYSTEM = (
    "You answer questions about chest X-ray cases using ONLY the numbered cases provided. "
    "Cite the cases you rely on like [1]. Each matched sentence is tagged with a status "
    "(PRESENT, ABSENT, UNCERTAIN, RESOLVED); respect the tags, for example ABSENT means the "
    "report states the finding is not there. If the cases do not answer the question, reply "
    "exactly: Not found in the retrieved cases. Never diagnose or give medical advice. "
    "XXXX marks text removed for de-identification. Keep the answer under 150 words."
)


def _fmt_evidence(e):
    tags = ", ".join(f"{c}: {a}" for c, a in e["mentions"])
    return f"  - [{e['section']}] {e['sent']} ({tags})"


def build_context(results):
    blocks = []
    for n, r in enumerate(results, 1):
        ev = "\n".join(_fmt_evidence(e) for e in r["evidence"]) or "  (none)"
        blocks.append(f"[{n}] case {r['uid']} (match: {r['match']})\n"
                      f"Indication: {r['indication']}\nFindings: {r['findings']}\n"
                      f"Impression: {r['impression']}\nMatched sentences:\n{ev}")
    return "\n\n".join(blocks)


def generate_answer(question, results, api_key=None, model="claude-haiku-5-5"):
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key or not results:
        return None
    try:
        from anthropic import Anthropic
        client = Anthropic(api_key=key)
        msg = client.messages.create(
            model=model, max_tokens=500, system=SYSTEM,
            messages=[{"role": "user",
                       "content": f"Cases:\n{build_context(results)}\n\nQuestion: {question}"}])
        return msg.content[0].text
    except Exception as e:
        return f"(Answer generation failed: {e})"