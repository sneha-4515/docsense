"""api/jobs.py — in-memory ingestion job tracker (single-process).
For multi-worker deployments swap for Redis/RQ/Celery — see docs/PRODUCTION_READINESS.md."""
import threading, uuid, time
_jobs: dict = {}
_lock = threading.Lock()


def create(files: list) -> str:
    jid = uuid.uuid4().hex[:12]
    with _lock:
        _jobs[jid] = {"job_id": jid, "status": "running", "created": time.time(),
                      "files": {f: {"status": "queued"} for f in files}}
    return jid


def update(jid: str, fname: str, **kw):
    with _lock:
        _jobs[jid]["files"][fname].update(kw)
        if all(v["status"] in ("ready", "error") for v in _jobs[jid]["files"].values()):
            _jobs[jid]["status"] = "done"


def get(jid: str): return _jobs.get(jid)
