import time
import pytest
from fastapi.testclient import TestClient
from core import llm


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["embedding_backend"] == "hash" and r["llm_configured"] is True


def test_health_reports_missing_openai_key(client, monkeypatch):
    from api.main import s
    monkeypatch.setattr(s, "openai_api_key", " ")
    assert client.get("/health").json()["llm_configured"] is False


def test_upload_rejects_non_pdf(client):
    r = client.post("/api/ingest/upload", files=[("files", ("x.txt", b"hello", "text/plain"))])
    assert r.status_code == 400


def test_upload_rejects_fake_pdf(client):
    r = client.post("/api/ingest/upload", files=[("files", ("fake.pdf", b"not a pdf at all", "application/pdf"))])
    assert r.status_code == 400


def test_upload_query_delete_roundtrip(client, pdfs, monkeypatch):
    with open(pdfs["acme"], "rb") as f:
        r = client.post("/api/ingest/upload", files=[("files", ("acme_annual_report.pdf", f.read(), "application/pdf"))])
    assert r.status_code == 202
    jid = r.json()["job_id"]
    for _ in range(60):
        j = client.get(f"/api/ingest/jobs/{jid}").json()
        if j["status"] == "done": break
        time.sleep(0.2)
    assert j["files"]["acme_annual_report.pdf"]["status"] == "ready"
    docs = client.get("/api/ingest/documents").json()
    assert any(d["doc_name"] == "acme_annual_report.pdf" and d["pages"] == 4 for d in docs)

    monkeypatch.setattr(llm, "_call_llm", lambda *a, **k: "ACME reported total revenue of $4.2 billion in fiscal 2023 per the filing [S1].")
    q = client.post("/api/query", json={"question": "What was ACME total revenue in fiscal 2023?"}).json()
    assert q["citations"][0]["doc_name"] == "acme_annual_report.pdf" and "hits" not in q

    assert client.delete("/api/ingest/documents/acme_annual_report.pdf").json()["chunks_deleted"] > 0


def test_validation(client):
    assert client.post("/api/query", json={"question": "x"}).status_code == 422
    assert client.post("/api/compare", json={"topic": "risk", "doc_names": ["only-one.pdf"]}).status_code == 422


def test_api_key_enforced(monkeypatch, client):
    from core.config import get_settings
    monkeypatch.setattr(get_settings(), "api_key", "secret")
    assert client.get("/api/stats").status_code == 401
    assert client.get("/api/stats", headers={"X-API-Key": "secret"}).status_code == 200


def test_rejected_upload_leaves_no_files_behind(client):
    from core.config import get_settings
    raw = get_settings().raw_dir
    before = set(p.name for p in raw.glob("*")) if raw.exists() else set()
    r = client.post("/api/ingest/upload", files=[("files", ("junk.pdf", b"not a pdf", "application/pdf"))])
    assert r.status_code == 400 and r.json()["detail"]["rejected"][0]["reason"] == "not a valid PDF"
    after = set(p.name for p in raw.glob("*")) if raw.exists() else set()
    assert after == before            # neither junk.pdf nor the .part temp file remain


def test_upload_does_not_hold_file_handles(client, pdfs, monkeypatch):
    """Windows-style check: fail the test if unlink/replace is attempted on a file that is still open."""
    import os, pathlib
    opened = set()
    real_open = pathlib.Path.open

    def tracking_open(self, *a, **k):
        f = real_open(self, *a, **k)
        opened.add(f)
        return f
    monkeypatch.setattr(pathlib.Path, "open", tracking_open)
    real_replace, real_unlink = os.replace, pathlib.Path.unlink

    def guarded_replace(src, dst):
        assert all(f.closed for f in opened), "os.replace called while a handle is still open"
        return real_replace(src, dst)

    def guarded_unlink(self, *a, **k):
        assert all(f.closed for f in opened), "unlink called while a handle is still open"
        return real_unlink(self, *a, **k)
    monkeypatch.setattr(os, "replace", guarded_replace)
    monkeypatch.setattr(pathlib.Path, "unlink", guarded_unlink)
    client.post("/api/ingest/upload", files=[("files", ("bad.pdf", b"nope", "application/pdf"))])
    with open(pdfs["globex"], "rb") as f:
        client.post("/api/ingest/upload", files=[("files", ("globex_policy.pdf", f.read(), "application/pdf"))])
