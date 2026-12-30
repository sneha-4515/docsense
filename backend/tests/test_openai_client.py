"""Verifies the OpenAI wiring without network: request shape, temperature fallback, retry policy."""
import httpx
import openai
import pytest
from types import SimpleNamespace

from core import llm


def _resp(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class FakeClient:
    def __init__(self, script):
        self.calls, self.script = [], list(script)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        out = self.script.pop(0)
        if isinstance(out, Exception):
            raise out
        return _resp(out)


def _bad_request(msg):
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return openai.BadRequestError(msg, response=httpx.Response(400, request=req), body=None)


def test_request_shape(monkeypatch):
    fake = FakeClient(["hello"])
    monkeypatch.setattr(llm, "_client", fake)
    assert llm._call_llm("SYS", "USER", 321) == "hello"
    k = fake.calls[0]
    assert k["max_completion_tokens"] == 321 and k["temperature"] == 0.0
    assert k["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]


def test_temperature_fallback_for_reasoning_models(monkeypatch):
    fake = FakeClient([_bad_request("Unsupported value: 'temperature' does not support 0.0 with this model."), "ok"])
    monkeypatch.setattr(llm, "_client", fake)
    assert llm._call_llm("s", "u") == "ok"
    assert "temperature" in fake.calls[0] and "temperature" not in fake.calls[1]


def test_other_bad_requests_are_not_swallowed_or_retried(monkeypatch):
    fake = FakeClient([_bad_request("model_not_found"), "never reached"])
    monkeypatch.setattr(llm, "_client", fake)
    with pytest.raises(openai.BadRequestError):
        llm._call_llm("s", "u")
    assert len(fake.calls) == 1


def test_transient_errors_are_retried(monkeypatch):
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    rate = openai.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)
    fake = FakeClient([rate, "recovered"])
    monkeypatch.setattr(llm, "_client", fake)
    monkeypatch.setattr(llm._call_llm.retry, "wait", lambda *_: 0)     # don't sleep in tests
    assert llm._call_llm("s", "u") == "recovered" and len(fake.calls) == 2


def test_empty_content_returns_empty_string(monkeypatch):
    fake = FakeClient([None])
    monkeypatch.setattr(llm, "_client", fake)
    assert llm._call_llm("s", "u") == ""


def test_openai_embedding_encoder_normalises_and_batches(monkeypatch):
    import numpy as np
    from core import embedder

    calls = []

    class FakeEmb:
        def create(self, model, input):
            calls.append(len(input))
            return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0, 4.0, 0.0]) for _ in input])

    monkeypatch.setattr(openai, "OpenAI", lambda **kw: SimpleNamespace(embeddings=FakeEmb()))
    enc = embedder.OpenAIEncoder("text-embedding-3-small")
    out = enc.encode(["a"] * 200 + [""])
    assert calls == [96, 96, 9] and out.shape == (201, 3)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0) and np.allclose(out[0], [0.6, 0.8, 0.0])
