"""A stand-in for the OpenAI chat API, to click through the app without a key or cost.

    python tests/fake_openai.py                                             (from backend/, listens on :9999)
    OPENAI_API_KEY=fake OPENAI_BASE_URL=http://localhost:9999/v1 uvicorn api.main:app

It does no reasoning: it copies sentences out of the sources it is sent, in the reply format each prompt asks for.
Use it to check the plumbing (HTTP client, parsing, citations, UI). It says NOTHING about answer quality.
"""
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SRC = re.compile(r'<source id="(S\d+)">\ndocument=(\S+)[^\n]*\n(.*?)\n</source>', re.S)


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if 40 < len(s.strip()) < 260 and "|" not in s]


def reply(system: str, user: str) -> str:
    src = [(i, d, _sentences(t)) for i, d, t in SRC.findall(user)]
    src = [s for s in src if s[2]]
    if "direct opposite" in system:
        return f"It is not true that {user}"
    if "grade a RAG answer" in system:
        return json.dumps({"complete": True, "consistent": True, "used_outside_knowledge": False, "notes": "fake judge"})
    if "extraction engine" in system:
        return json.dumps([{"source_id": i, "fact": s[0][:60], "quote": " ".join(s[0].split()[:25])} for i, _, s in src])
    if "claim-verification" in system:
        ev = [{"source_id": i, "stance": st, "quote": s[0]} for (i, _, s), st in zip(src, ("supports", "contradicts"))]
        return json.dumps({"verdict": "supported", "confidence": 80, "reasoning": "Fake verdict for testing.", "evidence": ev, "caveats": ["fake model"]})
    words = set(re.findall(r"[a-z]{4,}|\d+", user.rsplit("\n\n", 1)[-1].lower()))
    best = sorted(((len(words & set(re.findall(r"[a-z]{4,}|\d+", s.lower()))), i, s) for i, _, ss in src for s in ss), reverse=True)[:3]
    if not best or best[0][0] == 0:
        return "I cannot find this in the provided documents."
    head = "## Executive Summary\n" if "memos" in system else ""
    return head + "\n".join(f"- {s} [{i}]" for _, i, s in best)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = reply(body["messages"][0]["content"], body["messages"][1]["content"])
        out = json.dumps({"id": "fake", "object": "chat.completion", "created": 0, "model": body["model"],
                          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                          "usage": {"prompt_tokens": len(str(body)) // 4, "completion_tokens": len(text) // 4, "total_tokens": 0}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("fake OpenAI API on http://localhost:9999/v1")
    ThreadingHTTPServer(("0.0.0.0", 9999), Handler).serve_forever()
